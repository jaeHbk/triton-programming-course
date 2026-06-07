# Chapter 06 — Numerics and data types

## TL;DR

A GPU kernel is a tiny pile of floating-point arithmetic running a few million times. The dtype you compute in decides whether the answer is correct, and the dtype you store in decides how fast it loads. These are two different choices, and the most important numerical idiom in all of Triton is *splitting them*: load in `fp16`/`bf16`, accumulate in `fp32`, cast back at the end. On top of that sit three small disciplines that separate a kernel that passes `torch.allclose` from one that quietly emits `nan` — subtract the max before `tl.exp` so softmax never overflows, add an `eps` inside the `rsqrt` so normalization never divides by zero, and pick the right fill value for masked-off lanes (`-inf` for a max-reduction, `0.0` for a dot product). None of this is exotic. It is the difference between a kernel that's "fast and wrong" and one you can actually ship.

---

## Why this matters

The block-SPMD model (Ch.02) and coalesced loads (Ch.03) make a kernel *fast*. None of that machinery makes it *correct*. A perfectly coalesced, perfectly tiled matmul that accumulates in `fp16` will run at full bandwidth and produce numbers that drift far enough to fail every tolerance check you throw at it — and it will do so silently, with no error, no `nan`, just an answer that's quietly off by a few percent.

The failure mode that actually wakes you up is worse: a softmax that overflows to `inf`, divides `inf/inf`, and poisons your entire attention output with `nan`. Your loss goes to `nan` on step 300 of a training run, and you spend a day bisecting the model when the bug was a missing four-character subtraction in a kernel. Numerics is where most "the kernel is wrong" bugs actually live. This chapter is the set of habits that make those bugs structurally impossible — and where each one *must* go, because the compiler will not warn you.

---

## The concept

### Storage dtype is not compute dtype

The single most important sentence in this chapter: the type you keep a tensor in is a separate decision from the type you do math in. Half-precision formats (`fp16`, `bf16`) exist to move data cheaply — half the bytes means half the HBM traffic and twice the effective bandwidth, and on tensor cores they're what the hardware multiplies natively. But half precision is a *terrible* place to accumulate a long running sum, because every add throws away bits.

So the idiom, everywhere in real Triton, is to decouple them:

- **Store** activations and weights in `fp16` or `bf16` — cheap to load, cheap to keep resident.
- **Compute** the reduction — the sum, the dot product, the variance — in `fp32`.
- **Cast back** to the storage dtype only at the very end, once, on the final result.

Get this split right and most numerical problems never appear. Get it wrong and you've built a fast kernel that lies.

### A field guide to the dtypes you'll actually use

You don't need the IEEE spec. You need a feel for the trade each format makes between *range* (how big a number it can hold before overflow) and *precision* (how many significant bits it keeps).

| dtype | bits | mantissa | range | use it for |
|---|---|---|---|---|
| `fp32` | 32 | 23 | wide | accumulators, reductions, the safe default |
| `tf32` | 19* | 10 | wide (fp32 exponent) | fast `tl.dot` inputs on Ampere+ when you can spare precision |
| `bf16` | 16 | 7 | wide (fp32 exponent) | training storage — same range as fp32, fewer mantissa bits |
| `fp16` | 16 | 10 | narrow (~65504 max) | inference storage — more precision than bf16, but *overflows* |
| `fp8` | 8 | 2–3 | very narrow | aggressive inference, needs scaling; ask your AI partner for current support |

The load-bearing contrast is `fp16` vs `bf16`. They're both 16 bits, but they split the budget differently: `fp16` spends more bits on precision and less on range, so it overflows around 65504 — which is exactly why softmax without a max-subtract blows up in `fp16`. `bf16` keeps `fp32`'s full exponent range (it can't overflow on normal activations) but has only 7 mantissa bits, so it's *coarse*. That coarseness is why you still accumulate in `fp32` even when your inputs are `bf16`. The exact `fp8` variants (`e4m3`, `e5m2`) and which hardware/Triton version supports them change fast — when you reach for `fp8`, confirm the current story with your AI partner rather than trusting a table.

### Why fp16 accumulation drifts

Picture summing a thousand products into one number. In `fp16` you have ~10 mantissa bits — about three or four decimal digits. Once your running sum gets large, adding a small product to it rounds the small one partly or entirely away (this is *swamping*). Do that a thousand times across a matmul's K-dimension and the error compounds into a relative drift big enough to fail `torch.allclose`.

`fp32` has 23 mantissa bits — roughly seven decimal digits — so the running partial sum stays accurate across hundreds or thousands of adds. This is *exactly* why tensor cores are built the way they are: they take `fp16`/`bf16` inputs and accumulate the products in `fp32` internally. Triton's `tl.dot` mirrors the hardware — its accumulator is `fp32`. Your job is just to not fight it:

```python
import triton
import triton.language as tl

# The shape of every Triton matmul K-loop — not your final kernel.
@triton.jit
def matmul_kernel(a_ptr, b_ptr, c_ptr, M, N, K, ..., BLOCK_K: tl.constexpr):
    # Accumulator is fp32 even though a and b are fp16/bf16. This is the rule.
    accumulator = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k in range(0, tl.cdiv(K, BLOCK_K)):
        a = tl.load(a_ptrs)  # fp16/bf16 tile
        b = tl.load(b_ptrs)
        # 3-arg form: multiply in fp16/bf16, add into the fp32 accumulator.
        accumulator = tl.dot(a, b, accumulator)
        a_ptrs += BLOCK_K * stride_ak
        b_ptrs += BLOCK_K * stride_bk
    # Cast back to storage dtype ONCE, at the very end.
    c = accumulator.to(tl.float16)
    tl.store(c_ptrs, c)
```

If you initialize `accumulator` as `fp16`, the kernel still runs, still passes a quick eyeball, and still fails the moment you compare it against a real reference. (Older tutorials wrote `acc += tl.dot(a, b)`; the 3-arg `tl.dot(a, b, acc)` is the current form and is semantically the same — version note, ask your partner which your Triton wants.)

### The accumulator pattern, generalized

The matmul case is just the most famous instance of one rule: *any reduction over many elements accumulates in `fp32`.* This is the numerical backbone of half the kernels you'll write.

- A matmul sums `K` products → `fp32` accumulator.
- A softmax sums `N` exponentials → `fp32` denominator (Ch.07's online-softmax keeps a running `fp32` sum and max).
- A LayerNorm/RMSNorm computes a mean and variance over the feature dim → `fp32` mean/var, even on `bf16` activations.
- A cross-entropy sums a log-sum-exp over the vocabulary → `fp32`.

Whenever you see a `tl.sum`, `tl.dot`, or a hand-rolled running total over more than a handful of elements, the accumulator should be `fp32`. Liger-Kernel's normalization and fused-cross-entropy kernels are a clean catalog of this discipline applied to production LLM layers.

### Softmax and the max-subtract: stability by invariance

Softmax is `exp(x_i) / Σ exp(x_j)`. The trap is `exp`: feed it a logit of 100 and in `fp16` you get `inf` (overflow at ~65504), then `inf / inf = nan`, and the `nan` spreads through everything downstream.

The fix exploits a property of softmax: it's *invariant to a constant shift*. Subtract any constant from every logit and the output is identical, because the constant cancels between numerator and denominator. So subtract the row's max. Now the largest exponent is `exp(0) = 1`, everything else is `exp(negative) ≤ 1`, and overflow is structurally impossible.

```python
@triton.jit
def softmax_kernel(out_ptr, in_ptr, n_cols, BLOCK_SIZE: tl.constexpr):
    row = tl.load(in_ptr + tl.arange(0, BLOCK_SIZE), mask=..., other=-float('inf'))
    # The four characters that prevent nan. Subtract the max before exp.
    row_minus_max = row - tl.max(row, axis=0)
    numerator = tl.exp(row_minus_max)        # fast but approximate, like __expf
    denominator = tl.sum(numerator, axis=0)  # accumulates over the row
    tl.store(out_ptr + tl.arange(0, BLOCK_SIZE), numerator / denominator, mask=...)
```

`tl.exp` is the fast, approximate exponential (think CUDA's `__expf`) — fine for softmax, but don't expect bit-exact agreement with a high-precision reference. The max-subtract is non-negotiable; omitting it is the single most common way to ship a softmax that trains fine on small logits and explodes on large ones.

### Masked lanes: the fill value is a numerical decision

Triton blocks are fixed-size and usually a power of two, so the edge of a tensor leaves *padding lanes* — positions past the real data. You guard them with a `mask` (Ch.03), and `tl.load(ptr, mask=mask, other=FILL)` decides what those off-the-end lanes hold. The `FILL` value is not cosmetic. It must be the *identity element of whatever reduction consumes it.*

- For a **max-reduction** (softmax, finding a row max), fill with `-float('inf')`. Negative infinity never wins a `max`, so padding can't corrupt the result. Filling with `0.0` here is a classic, brutal bug: if your real data is all negative, a stray `0.0` becomes the max and poisons both the max and the sum.
- For a **sum / dot product** (matmul K-tail), fill with `0.0`. Zero contributes nothing to a sum and multiplies to nothing in a dot product, so the masked lanes vanish cleanly.

```mermaid
flowchart TD
    A["Masked load: tl.load(ptr, mask=m, other=FILL)"] --> B{"What reduction<br/>consumes this?"}
    B -->|"max / softmax"| C["other = -inf<br/>(identity of max)"]
    B -->|"sum / dot product"| D["other = 0.0<br/>(identity of add)"]
    C --> E["padding cannot win the max"]
    D --> F["padding contributes nothing"]
    E --> G["correct reduction"]
    F --> G
```

Same `mask=` mechanism, opposite fill value, because the reduction is different. Internalize "the fill is the identity element" and you'll never guess wrong.

### Epsilon: the other division you must protect

Softmax overflow is one stability trap; division by a near-zero denominator is the other. Normalization layers divide by the standard deviation, and a feature row that happens to be constant has zero variance — so `1/sqrt(var)` is `1/0 = inf`. The fix is a tiny `eps` *inside* the square root:

```python
# RMSNorm / LayerNorm core — mean and variance in fp32, eps inside the rsqrt.
mean = tl.sum(x, axis=0) / n
var = tl.sum((x - mean) * (x - mean), axis=0) / n
x_norm = (x - mean) * tl.rsqrt(var + eps)   # eps (e.g. 1e-5) prevents div-by-zero
```

The placement matters: `eps` goes *inside* the `rsqrt`, added to the variance, not bolted onto the result afterward. Typical values are `1e-5` or `1e-6`, and the exact value is a model-matching detail — match whatever the reference layer uses, because eps placement and magnitude both affect the output. This is tutorial 05 (layer-norm) territory; Liger-Kernel and Unsloth's normalization kernels are the production reference for exactly where eps lives and how the `fp32` mean/var threads through.

### tf32: the precision dial on tl.dot

For `fp32` *inputs* to a matmul, the hardware gives you a speed/precision dial. On Ampere and newer, tensor cores can run `fp32` inputs through `tf32` — a 19-bit format that keeps `fp32`'s exponent but truncates the mantissa to 10 bits. You get most of tensor-core speed at reduced input precision, and the accumulation is still `fp32`.

Triton exposes this on `tl.dot`. The exact knob is version-dependent: older Triton used `tl.dot(a, b, acc, allow_tf32=True)`; current Triton uses `input_precision=` with values `"tf32"` (the default for `fp32` inputs on Ampere+), `"tf32x3"` (three tf32 passes for more precision), or `"ieee"` (full `fp32`, slower). This is *not* shown in the published matmul tutorial, so treat it as something to confirm — ask your AI partner what your installed Triton accepts. The mental model is what's durable: `tf32` trades input mantissa bits for speed, the accumulator stays `fp32`, and if a result is mysteriously imprecise on `fp32` inputs, `input_precision="ieee"` is the diagnostic.

### Casting: where, and how often

Every cast is an opportunity to lose precision, so cast *deliberately and rarely*. The pattern is a precision sandwich: cast up at the boundary going in (or just let `tl.load` hand you the storage dtype), do all your math in `fp32` in the middle, cast down once at the very end before `tl.store`. Casting back and forth inside a loop is both slow and lossy — each round-trip through `fp16` discards bits you can't recover.

```python
# Sandwich: load (fp16) -> compute (fp32) -> store (fp16). Cast down ONCE.
x = tl.load(x_ptr, mask=m, other=0.0)   # fp16/bf16 in
acc = tl.zeros((BLOCK,), dtype=tl.float32)
acc += x.to(tl.float32)                  # compute in fp32
# ... more fp32 math ...
tl.store(y_ptr, acc.to(tl.float16), mask=m)   # one cast down, at the end
```

`tl.dot` already does this sandwich for you internally; the rule above is for the reductions you write by hand.

### bf16 vs fp16 in practice: training vs inference

The format choice tracks the workload. **Training** overwhelmingly uses `bf16` — its `fp32`-range exponent means activations and gradients don't overflow even when they spike, which matters because training is dynamic and you can't bound the values ahead of time. You pay in mantissa bits, but the `fp32` accumulators absorb that. **Inference** can favor `fp16` (more precision in a fixed range) when you've confirmed the activation range stays well under 65504, or push to `fp8` with explicit scaling for maximum throughput. Unsloth's fine-tuning kernels are a good real-world reference for the `bf16`-storage / `fp32`-accumulate trade under training pressure.

The compute side doesn't change with this choice: you still accumulate in `fp32`. Only the storage dtype and the overflow risk move.

### Memory traffic is a dtype decision too

This chapter is mostly about correctness, but the storage dtype is also a *bandwidth* lever, and it composes directly with the fusion argument from Ch.03. A `bf16` tensor is half the bytes of `fp32`, so it loads twice as fast from HBM — and for the memory-bound kernels (softmax, normalization, elementwise), the kernel's wall-clock time is dominated by exactly that load. Halving the storage dtype can nearly halve the runtime of a bandwidth-bound kernel, *for free*, as long as your `fp32` accumulators keep the math honest. So the dtype split isn't only a correctness discipline; it's also why a fused `bf16` kernel with `fp32` accumulation is the standard shape for production LLM layers.

---

## Real-system notes

- **Triton tutorials** are the home reference for this entire chapter. `02-fused-softmax.py` is the canonical max-subtract + `-inf` padding + `fp32` denominator; `03-matrix-multiplication.py` is the canonical `fp32` accumulator with `0.0` K-tail fill and `tf32`-adjacent input handling; `05-layer-norm.py` is the canonical `eps`-inside-`rsqrt` with `fp32` mean/variance. Read these three first.
- **flash-attention** (Dao-AILab) is the strongest reference for numerics *under fusion*: it accumulates attention scores in `fp32`, runs an online softmax with a running `fp32` max and sum (Ch.07), and never materializes the `N×N` score matrix — so its stability tricks are doing double duty as memory savings.
- **liger-kernel** (LinkedIn) is the production catalog of the accumulator + eps + casting disciplines applied to real LLM layers: RMSNorm, RoPE, SwiGLU, and a fused-linear-cross-entropy that chunks the reduction to save memory while keeping the `fp32` accumulation correct. Best place to see *where* eps and casts actually go in shippable code.
- **unsloth** (fast finetuning) grounds the `bf16`-storage / `fp32`-accumulate trade under training, plus the autotune configs that pair with it. Good for seeing the format choices a real training stack makes and why.
- Across all four: the accumulator is `fp32`, the storage is half-precision, and the cast-down happens exactly once. If a reference seems to violate this, it's almost always doing the `fp32` accumulation implicitly inside `tl.dot` — look closer before copying.

---

## Common failure cases

*These failures are durable; their fixes evolve fastest — each names the pattern and leaves current specifics to you and your AI partner.*

- **fp16/bf16 accumulator silently drifts.** A matmul or hand-rolled sum initialized in half precision passes a glance but fails `torch.allclose` by a few percent, with no error. *Fix: initialize every reduction with `tl.zeros(..., dtype=tl.float32)` and cast down only at the end.*
- **Softmax overflows to nan.** Skipping the max-subtract works on small logits and explodes when a logit gets large in `fp16`, turning `exp(x)` into `inf` and the output into `nan`. *Fix: the row-max-subtract before `tl.exp`, relying on softmax's shift-invariance.*
- **Wrong padding fill corrupts a reduction.** Padding a masked load with `0.0` before a max-reduction (or `-inf` before a sum) lets the off-the-end lanes win or poison the result. *Fix: fill with the reduction's identity — `-inf` for max, `0.0` for sum/dot.*
- **Division by zero in normalization.** A constant feature row has zero variance, so `rsqrt(var)` is `inf` and the normalized output is `nan`. *Fix: `eps` added inside the `rsqrt`, matching the reference layer's value and placement.*
- **Forgotten K-tail mask reads garbage into the dot.** When `K` isn't a multiple of `BLOCK_SIZE_K`, the last tile loads past the end; without a mask, garbage enters the accumulator. *Fix: mask the K-tail load with `other=0.0` so the over-read lanes contribute nothing.*
- **Mysterious imprecision on fp32 inputs.** A `fp32`-input matmul is slightly off because the hardware ran it through `tf32` by default. *Fix: set the `tl.dot` precision knob to full IEEE when you need it, and treat `tf32` as the speed default otherwise — confirm the current argument name with your partner.*

---

## Pair with your agent

A few prompts that work well on this chapter:

- *"Take my Triton kernel and audit every reduction. For each `tl.sum`, `tl.dot`, or running total, tell me whether the accumulator is `fp32`. Flag any that aren't and show the one-line fix."*
- *"Write me a minimal softmax kernel two ways — one with the max-subtract, one without — and a test that feeds both a row with a logit of 100 in `fp16`. Show me exactly where the `nan` appears in the broken version."*
- *"My LayerNorm output has occasional `nan`s. Walk through where `eps` should sit relative to the `rsqrt`, confirm my `mean`/`var` are computed in `fp32`, and check whether a zero-variance row is the cause."*
- *"For my matmul, tell me what `tl.dot` precision options my installed Triton version supports (`allow_tf32` vs `input_precision`), and write a quick benchmark comparing `tf32` vs `ieee` on `fp32` inputs for both speed and max relative error."*
- *"I'm switching my kernel from `fp16` to `bf16` storage for training. Explain what changes in my overflow risk and what stays the same in my accumulators, then make the edits and re-run my `allclose` check."*

---

## What's next

You now know how to keep a single kernel's arithmetic correct: split storage from compute, accumulate in `fp32`, subtract the max, add the `eps`, and fill masked lanes with the right identity. The next layer of difficulty is *reductions that don't fit in one pass* — when a row is too long to hold in SRAM, or when you want to fuse the softmax into the matmul that feeds it without ever writing the intermediate to HBM. Ch.07 takes the `fp32`-accumulator and max-subtract habits from this chapter and turns them into the online-softmax algorithm: a running max and a running sum that let you compute an exact softmax in a single streaming pass — the numerical heart of fused attention.
