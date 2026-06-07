# Chapter 05 — Reductions and fused softmax

## TL;DR

A reduction collapses an axis of a block down to a scalar (or a lower-rank block) — `tl.sum`, `tl.max`, `tl.min` over some `axis=`. Softmax is the canonical reduction kernel: it reads a row, finds the row max, subtracts it, exponentiates, sums, and divides. The interesting part is not the math — it is that a naive PyTorch softmax round-trips the whole tensor through HBM five or six times, and a fused Triton kernel reads the row *once*, keeps every intermediate in registers and SRAM, and writes once. That is a memory-bandwidth win of roughly 4x for a memory-bound op. This chapter is about how reductions work inside a block, the non-negotiable numerical-stability move (subtract the max before `exp`), why padded lanes must be masked with `-inf` and not `0.0`, and why "fuse the whole thing into one kernel" is the entire point. It is the on-ramp to matmul accumulation (Ch.07) and online softmax (Ch.11).

---

## Why this matters

You have a softmax in your model's hot path. In PyTorch it is one line, `torch.softmax(x, dim=-1)`, and the profiler says it is taking far longer than a single read-and-write of the tensor should. The reason is that eager PyTorch executes it as a sequence of separate ops: a max kernel, a subtract kernel, an exp kernel, a sum kernel, a divide kernel. Each one launches, reads the tensor (or the intermediate) from HBM, does a trivial amount of arithmetic per element, and writes the result back to HBM. For an `M × N` input the eager path reads on the order of `5MN` elements and writes on the order of `3MN`. The arithmetic is free; the HBM traffic is the bill.

A fused kernel deletes that bill. One kernel loads each row once into fast on-chip memory, does max → subtract → exp → sum → divide without ever spilling an intermediate to HBM, and writes the result once. Ideal traffic drops to `MN` in and `MN` out — the theoretical ceiling for any op that has to touch every element. That is the 4x. And the same fuse-the-pipeline instinct you build here is exactly what makes FlashAttention possible (Ch.11): the entire reason online softmax exists is to avoid materializing an `N × N` score matrix in HBM. Get softmax right and you understand the load-bearing idea behind the most important kernel in modern ML.

---

## The concept

### A reduction collapses an axis

Everything in a Triton kernel is a block — a small tensor that lives in registers and SRAM (Ch.02, Ch.03). A reduction takes a block and an axis and returns the block with that axis collapsed:

- `tl.sum(x, axis=N)` — sum along axis `N`.
- `tl.max(x, axis=N)` / `tl.min(x, axis=N)` — max / min along axis `N`.

If `x` is a 1D block of length `BLOCK_SIZE`, `tl.max(x, axis=0)` returns a scalar — the max over the whole block. If `x` is a 2D `[BLOCK_M, BLOCK_N]` block, `tl.sum(x, axis=1)` returns a `[BLOCK_M]` block — one sum per row. The axis you reduce over is the axis that disappears. The PyTorch reference you are matching reduces the last dim — `x.max(dim=1)`, `numerator.sum(dim=1)` — so in a per-row kernel where each program loads one row as a 1D block, you reduce over `axis=0` of that block. Same semantics, different framing: PyTorch reduces the row dimension of the whole matrix; your kernel reduces the only axis of the one row it holds.

Under the hood the compiler turns a reduction into a tree of warp-shuffle and shared-memory steps across the threads that hold the block. You do not write that tree. You write `tl.sum(x, axis=0)` and the compiler emits the hardware-appropriate reduction for your block size and `num_warps` (Ch.04). That is the whole pitch of Triton: block-level semantics, the compiler handles the intra-SM choreography.

### Softmax, the whole sequence

Here is softmax as five lines of block math. The PyTorch definition is `exp(x - max(x)) / sum(exp(x - max(x)))`, computed row-wise:

```python
row_minus_max = row - tl.max(row, axis=0)   # shift so the largest entry becomes 0
numerator     = tl.exp(row_minus_max)        # exp() — fast but approximate, think __expf
denominator   = tl.sum(numerator, axis=0)    # the normalizer, one scalar per row
softmax_out   = numerator / denominator      # the answer, same shape as the row
```

`tl.exp` is the fast hardware exponential — comparable to CUDA's `__expf`: a few ulps of error, much faster than a correctly-rounded `exp`. For softmax that is fine; the result feeds a probability distribution, not a financial ledger. If you ever need bit-exact `exp`, that is a different intrinsic and a real slowdown — ask your AI partner for the current name and when it matters.

### Subtract the max — the one rule you cannot skip

Look again at line 1. Why subtract the max before exponentiating? Because softmax is *invariant* to adding a constant to every logit: `exp(x - c) / sum(exp(x - c))` equals `exp(x) / sum(exp(x))` for any `c`. Choosing `c = max(x)` is the numerically safe choice: it forces the largest exponent to be `exp(0) = 1`, and every other exponent is `exp(negative) ≤ 1`. Nothing overflows.

Skip it and you have a time bomb. In fp16 anything above roughly `65504` is `inf`, and `exp` crosses that at a logit of about `11.1` (`ln(65504) ≈ 11.09`); `exp(12)` already blows past it. A logit of 12 or 20 — utterly ordinary in a trained network — produces `inf` in the numerator, `inf` in the denominator, and `inf / inf = nan`. The kernel runs, returns `nan`, and your loss goes to `nan` three steps into training. The bug is invisible until you feed it a large logit, which production will.

```mermaid
flowchart TD
    ROW["Load row into a block"] --> MAX["m = tl.max(row, axis=0)"]
    MAX --> SUB["row - m   (largest entry -> 0)"]
    SUB --> EXP["tl.exp(...)  (all values in (0, 1])"]
    EXP --> SUM["d = tl.sum(..., axis=0)"]
    SUM --> DIV["numerator / d"]
    DIV --> STORE["Store row, masked"]
```

This is not a Triton quirk; it is true of every softmax implementation ever written. Triton just makes the shift explicit because you are writing the kernel by hand. Remember the shape — subtract the max, then exp — because it returns in Ch.11 as the *running* max in online softmax, where you cannot see the whole row at once and must rescale as you go.

### Power-of-two blocks and the padded tail

Triton blocks must be powers of two. A softmax row of `n_cols = 768` cannot be a 768-wide block; you round up: `BLOCK_SIZE = triton.next_power_of_2(n_cols)`, which gives `1024`. Now your block has 1024 lanes but the row only has 768 real elements. The other 256 lanes are off the end of the row — reading them is an out-of-bounds access (the illegal-memory-access lesson from Ch.03), and worse, if they held garbage they would poison the reduction.

So you mask. Build a per-lane column index, compare it against the real width, and use that mask on both the load and the store:

```python
import triton
import triton.language as tl

@triton.jit
def softmax_kernel(out_ptr, in_ptr, in_row_stride, out_row_stride,
                   n_cols, BLOCK_SIZE: tl.constexpr):
    row_idx = tl.program_id(axis=0)              # one program per row
    col_offsets = tl.arange(0, BLOCK_SIZE)       # 0 .. BLOCK_SIZE-1
    mask = col_offsets < n_cols                  # real lanes vs. padding

    in_ptrs = in_ptr + row_idx * in_row_stride + col_offsets
    # other=-inf: padding must NEVER win the max and must contribute 0 to the sum
    row = tl.load(in_ptrs, mask=mask, other=-float('inf'))

    row = row - tl.max(row, axis=0)              # the stability shift
    numerator = tl.exp(row)
    denominator = tl.sum(numerator, axis=0)
    softmax_out = numerator / denominator

    out_ptrs = out_ptr + row_idx * out_row_stride + col_offsets
    tl.store(out_ptrs, softmax_out, mask=mask)   # only write the real lanes
# the shape, not your final kernel — strides, dtype, and launch are yours to fill in
```

### Why padding is `-inf`, not `0.0`

The `other=-float('inf')` is the subtle part, and it is the single most common softmax bug. The padding value flows through the whole pipeline, so it has to be chosen so it changes *nothing*.

Pad with `-inf` and the chain is clean: `-inf` can never be the max (so the row max is correct), and `exp(-inf - max) = exp(-inf) = 0`, so padding contributes exactly `0` to the denominator. The masked store then drops those lanes entirely. Perfect.

Pad with `0.0` and you have corrupted the math twice over. If every real logit is negative — common after the max-shift, common in many layers — then `0.0` is now the largest value in the block, so `tl.max` returns `0` instead of the true row max, and the whole distribution is wrong. Even when `0` does not win the max, `exp(0 - max)` is a positive number that gets added into the denominator, inflating the normalizer and shrinking every real probability. The kernel runs, returns plausible-looking numbers, and is silently wrong. This is why the rule is "the fill value depends on the reduction": softmax's max needs `-inf`; matmul's sum-reduction needs `0.0` (Ch.07), because there a zero contributes nothing to a dot product. Same `other=` knob, opposite value, because the reduction is different.

### Fusion: the whole reason this is fast

Step back and count the HBM traffic for the kernel above. It loads the row once. Everything after — the max, the subtract, the exp, the sum, the divide — happens in registers and SRAM, on chip, at register speed. Then it stores the row once. Ideal traffic: `MN` in, `MN` out.

```mermaid
flowchart LR
    subgraph EAGER["Eager PyTorch: ~5MN read + 3MN write"]
        H1["HBM"] --> K1["max"] --> H2["HBM"] --> K2["sub"] --> H3["HBM"] --> K3["exp"] --> H4["HBM"] --> K4["sum/div"] --> H5["HBM"]
    end
    subgraph FUSED["Fused Triton: ~MN read + MN write"]
        F1["HBM"] --> KF["one kernel: max->sub->exp->sum->div in SRAM"] --> F2["HBM"]
    end
```

Softmax is *memory-bandwidth-bound* — the arithmetic per byte is tiny, so the wall-clock time is dominated by HBM traffic, not by the exp units. Cutting traffic from `~(8MN)` to `~(2MN)` is the `~4x` you measure. The Triton tutorial benchmarks this in GB/s (fixing `M = 4096` and sweeping `N`) precisely because GB/s, not TFLOPS, is the meaningful axis for a bandwidth-bound kernel — a point Ch.16 makes general with the roofline. The published result: the fused kernel is "4x faster than the Torch JIT" and noticeably faster than `torch.softmax`. The lesson generalizes far past softmax: *if an op is memory-bound, the win is fusion, and fusion means one kernel that touches HBM as few times as the math allows* (Ch.09 is the whole chapter on fusion).

### One program per row, and the grid

The natural decomposition for softmax is one program per row. The grid is then `(n_rows,)`, `tl.program_id(axis=0)` is the row index, and each program owns one independent row — no cross-program communication, which is exactly the embarrassingly-parallel shape Triton loves (Ch.02). Each program's block holds one row; the reduction is entirely within that block.

```python
import torch
def softmax(x):
    n_rows, n_cols = x.shape
    BLOCK_SIZE = triton.next_power_of_2(n_cols)   # power-of-two block per row
    out = torch.empty_like(x)
    softmax_kernel[(n_rows,)](                     # grid: one program per row
        out, x, x.stride(0), out.stride(0), n_cols,
        BLOCK_SIZE=BLOCK_SIZE,
        num_warps=8,                               # spread one row over more threads
    )
    return out
# the launcher, not your final code — pass strides explicitly, never assume contiguity
```

This works only while a row fits in a single block (and in SRAM). When `N` is enormous, one block can no longer hold a row, and you must either tile the row and combine partial reductions, or switch to the streaming formulation — which is the door into online softmax (Ch.11). For the common case where a row fits, one-program-per-row is the right and simple answer.

### Tuning knobs: num_warps and num_stages

A softmax kernel has the same three compiler knobs every Triton kernel has (Ch.04), and the right values are workload-dependent:

- `BLOCK_SIZE: tl.constexpr` — the block width, here forced to `next_power_of_2(n_cols)`. As a `constexpr` it is baked into the compiled kernel; a new `N` recompiles (Ch.04).
- `num_warps` — how many warps cooperate on one program's block. Wider rows want more warps so the reduction and the elementwise work spread over more threads; `num_warps=8` is a common choice for big rows. Too many warps on a tiny row wastes threads.
- `num_stages` — the software-pipelining depth (Ch.08), how many loop iterations the compiler keeps in flight to hide memory latency. The tutorial picks it by shared-memory size — something like `4 if SIZE_SMEM > 200000 else 2` — because more stages costs more SRAM, and you only pay for the deeper pipeline when there is room.

Do not guess these by reasoning. Measure them (Ch.16), or hand them to `triton.autotune` and let it sweep (Ch.08). The point here is only to know which knobs exist and what they trade.

### The persistent variant, briefly

There is a more advanced launch shape worth knowing exists. Instead of `n_rows` programs each doing one row, you launch a *fixed* small number of programs — `NUM_SM * occupancy`, roughly one resident wave on the machine — and each program loops over many rows with `tl.range(start, n_rows, step, num_stages=...)`. This is a *persistent kernel* (Ch.08, Ch.20): it amortizes launch overhead and keeps the SMs continuously fed.

The cost is that you now have to compute `occupancy` yourself — how many copies of your kernel fit on one SM at once — from the kernel's register and shared-memory footprint. After a `.warmup()` you can read `kernel.n_regs` and `kernel.metadata.shared`, then compute something like `occupancy = NUM_REGS // (n_regs * WARP_SIZE * num_warps)` and cap it by `SIZE_SMEM // size_smem`. You do not need this for a first softmax. You need to know it exists so that when one-program-per-row leaves the SMs idle on a tall-skinny matrix, you know the name of the fix and where it lives (Ch.20 owns persistent kernels in full).

### The numerical-stability pattern recurs

The max-shift in softmax is one instance of a pattern you will meet again whenever a reduction can overflow or lose precision:

- **Softmax** subtracts the row max before `exp` so nothing overflows. (This chapter.)
- **Matmul** accumulates the K-loop dot product in fp32 even with fp16 inputs, because summing thousands of fp16 products loses mantissa bits and drifts (Ch.07, Ch.06).
- **LayerNorm / RMSNorm** add an `eps` inside the `sqrt` — `x * tl.rsqrt(var + eps)` — so a near-zero variance does not divide by zero (Ch.06, and the layer-norm tutorial).

The common thread: *a reduction is the place where numerical trouble concentrates*, because that is where many values combine into one. Whenever you write a reduction, ask the stability question before you ask the speed question. A fast kernel that returns `nan` or drifts past `torch.allclose` is worthless (Ch.18). Ch.06 is the whole chapter on numerics and dtypes; this is your first taste of why it earns a chapter.

---

## Real-system notes

- **Triton tutorials are the home reference for this chapter.** `02-fused-softmax.py` is the canonical worked kernel for everything above: the max-shift, the `next_power_of_2` block, the `-inf` padding, the `num_warps`/`num_stages` choices, the GB/s benchmark against `torch.softmax`, and the persistent-kernel variant with the `occupancy` calculation. Read it line by line — it is short and it is the source the chapter is built on.
- **Liger-Kernel** is the strongest production reference for reduction/normalization kernels: its RMSNorm and fused linear+cross-entropy kernels show the same fuse-the-pipeline instinct applied to training, plus careful `eps` placement and dtype casting. Its fused-cross-entropy in particular is a softmax-shaped reduction (log-sum-exp) fused with the loss to avoid materializing the logits — the chunked-reduction memory savings are the production payoff of this chapter's ideas.
- **flash-attention** (Dao-AILab) is where the max-shift grows up into the *running* max of online softmax: you cannot hold a full attention row at once, so you stream the K/V blocks and rescale the running sum every time you see a larger max. Same invariance trick, applied incrementally. That is Ch.11's subject; this chapter is the prerequisite.
- **unsloth** ships applied fused kernels (cross-entropy, RoPE, layernorm) for LLM finetuning and is a good place to see real bf16-vs-fp32 reduction trade-offs and autotune configs on consumer GPUs — the same knobs from the "tuning" section, chosen for actual hardware.
- The benchmark framing matters: the softmax tutorial reports **GB/s**, not TFLOPS, because the kernel is bandwidth-bound. When you benchmark your own reduction (Ch.16), compute achieved bandwidth and compare it to your GPU's peak HBM bandwidth — that ratio, not raw milliseconds, tells you whether there is anything left to win.

---

## Common failure cases

*These failures are durable; their fixes evolve fastest — each names the pattern and leaves current specifics to you and your AI partner.*

- **No max-shift, so `exp` overflows.** Large logits push `exp` past the fp16 (or even fp32) ceiling, the numerator and denominator both go `inf`, and you get `inf / inf = nan` that propagates into the loss. *Fix: always subtract the row max before `tl.exp` — softmax's shift-invariance makes it free and mandatory.*
- **Padding with `0.0` instead of `-inf`.** The fill value leaks into the reduction: `0.0` can beat the true max when logits are negative, and it always inflates the sum. The kernel returns plausible, wrong numbers. *Fix: pad with `other=-float('inf')` for max-reductions; the fill value must be the identity for the reduction you are doing.*
- **Non-power-of-two `BLOCK_SIZE`.** Passing the raw `n_cols` as a block width is illegal — Triton blocks must be powers of two. *Fix: `BLOCK_SIZE = triton.next_power_of_2(n_cols)`, then mask the padded tail.*
- **Forgetting the mask entirely.** Without `mask = col_offsets < n_cols` you read off the end of the row — an illegal memory access (Ch.03), or silent garbage that corrupts the reduction. *Fix: mask both the `tl.load` and the `tl.store`, every time the block is wider than the data.*
- **A row that does not fit in one block (or in SRAM).** For very large `N`, one-program-per-row overflows the block size or shared memory and the launch fails or falls over. *Fix: tile the row and combine partial reductions, or move to the streaming online-softmax formulation (Ch.11).*
- **Fast but wrong, never verified.** A reduction kernel that compiles and is faster than PyTorch can still be numerically wrong in ways that only large or adversarial inputs reveal. *Fix: gate every kernel behind `torch.allclose` against the reference and run it under `TRITON_INTERPRET=1` before you trust it (Ch.18).*

---

## Pair with your agent

A few prompts that work well on this chapter — point your agent at *your* kernel, not a toy:

- *"Here is my PyTorch op that does a row-wise reduction (softmax / logsumexp / normalize). Write the fused Triton kernel as one-program-per-row with `next_power_of_2` blocking and `-inf` masking, then verify it against `torch.softmax` with `torch.allclose` and tell me the largest absolute error."*
- *"Benchmark my fused softmax against `torch.softmax` in GB/s for `M=4096` sweeping `N`, and tell me what fraction of my GPU's peak HBM bandwidth I'm hitting — is there anything left to win, or am I already bandwidth-bound?"*
- *"Deliberately remove the max-shift from my softmax and feed it logits around 20 in fp16. Show me exactly where the `nan` appears, then put the shift back and prove the output is identical to the shifted version for small logits."*
- *"Sweep `num_warps` in {2, 4, 8, 16} and `num_stages` in {2, 3, 4} for my softmax on my actual row widths, and show me the GB/s for each — then explain which one the autotuner would pick and why (set me up for Ch.08)."*
- *"My rows are larger than one block can hold. Walk me from the one-program-per-row kernel to a tiled version that combines partial maxes and sums correctly — and show me how that same combine step becomes the online-softmax rescale in Ch.11."*

---

## What's next

You now know how a reduction collapses an axis, why the max-shift is mandatory, why padding is `-inf` for a max and `0.0` for a sum, and why fusing the whole softmax pipeline into one kernel is a `~4x` win for a bandwidth-bound op. The thread you pulled twice — subtract the max for stability, accumulate in a wider dtype for accuracy — is the through-line of Ch.06, which is the full treatment of numerics and dtypes: fp16 vs bf16 vs fp32, where you accumulate, where you cast, where `eps` goes, and how to tell whether your error is a bug or just floating point. After that, Ch.07 takes the fp32-accumulation idea you met here into the matmul K-loop, and Ch.11 takes the max-shift into streaming attention. Reductions are where all three roads start.
