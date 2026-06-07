# Chapter 11 — Fused attention

## TL;DR

Attention's textbook form computes an N×N score matrix, softmaxes it, and multiplies by V. The score matrix is the problem: for a sequence of length N it is N² numbers, and writing it to HBM and reading it back is the entire cost — quadratic memory traffic that swamps the quadratic-but-cheap arithmetic. Fused attention (the FlashAttention algorithm, and the subject of the official `06-fused-attention.py` tutorial, which implements FlashAttention v2) never materializes that matrix. It keeps a query block resident in SRAM, streams the K/V tiles past it, and carries the softmax forward with running state — a running max, a running denominator, and a running output accumulator — rescaling the accumulator each time a larger value appears. This is Ch.05's online softmax promoted from one row to a tiled block, fused with the two matmuls around it. This chapter is the algorithm, the numerics that keep it stable (max-subtraction and the `exp2`/`log2e` trick), how causality folds in as a `STAGE` constexpr, why the backward pass recomputes instead of stores, and why neither direction needs atomics. The aim: understand the kernel that defines the field, well enough to read it, modify it, and know when not to write your own.

---

## Why this matters

The naive attention you would write in PyTorch is `softmax(Q @ K.T * scale) @ V`. It is three lines, it is correct, and it is the reason long-context models were expensive for years. The middle term — `Q @ K.T` — is a `[N, N]` tensor. For a 8K-token sequence that is 64M entries *per head*, written to HBM by the matmul kernel, read back by the softmax kernel, written again, read a third time by the `@ V` kernel. The arithmetic is O(N²·d); the memory traffic is also O(N²), and on real hardware the traffic is what you wait on. You hit out-of-memory before you hit slow.

FlashAttention's insight, and the reason it rewired the entire field, is that the N×N matrix is an *intermediate* — nobody needs it after the softmax. Ch.09 taught you that intermediates should stay in SRAM and never touch HBM; this is that principle applied to the most consequential intermediate in deep learning. The fused kernel computes the same output, exactly, while the largest thing it ever holds is one `BLOCK_M × BLOCK_N` tile of scores. Memory drops from O(N²) to O(N), and because the bytes were the bottleneck, the kernel gets faster *and* fits sequences that previously OOM'd.

You will rarely hand-write this kernel — FlashAttention and the tutorial already exist, tuned harder than you will tune. You learn it because it is the capstone of Ch.05 through Ch.10: online softmax, fp32 accumulation, tiling, autotuning, fusion, and recompute, all composed in one place. If you understand this kernel, you understand the language.

---

## The concept

### The problem is the N×N matrix, not the FLOPs

Anchor on this before anything else. Attention does roughly the same FLOPs whether you fuse it or not — two matmuls and a softmax. What fusion removes is the *materialization* of the score matrix `S = Q @ K.T`. Unfused, that matrix is born in HBM, read by softmax, and read again by the value matmul: three round-trips of an N² tensor. Fused, it is born in registers one tile at a time, consumed immediately, and never stored. The win is identical in spirit to Ch.09's LayerNorm — bandwidth, not arithmetic — just on a tensor whose size grows with the *square* of the sequence length, which is why the payoff is enormous and why it unlocked long context.

### Online softmax, promoted to a block

Ch.05 introduced online softmax for a single row: walk the row in chunks, carry a running max `m` and a running denominator `l`, and rescale as you go so you never need the whole row resident at once. Fused attention is that exact recurrence, but the "row" is a block of queries and each chunk is a tile of keys, and instead of just accumulating a scalar denominator you are also accumulating the *output* — the weighted sum of value vectors.

The per-query-block state is three things, all in SRAM/registers:

- `m_i` — the running max of the scores seen so far, initialized to `-inf`.
- `l_i` — the running sum of `exp` of (shifted) scores, initialized to `1.0`.
- `acc` — the running output accumulator, shape `[BLOCK_M, HEAD_DIM]`, in **fp32** (Ch.06 — the accumulator is always fp32 even when Q/K/V are fp16/bf16).

```mermaid
flowchart TD
    INIT["m_i = -inf<br/>l_i = 1.0<br/>acc = 0  (fp32)"] --> LOOP{"more K/V tiles?"}
    LOOP -->|yes| QK["qk = tl.dot(q, k)"]
    QK --> NEWMAX["m_ij = max(m_i, rowmax(qk))"]
    NEWMAX --> ALPHA["alpha = exp2(m_i - m_ij)"]
    ALPHA --> RESCALE["acc = acc * alpha<br/>(correct the old partial sum)"]
    RESCALE --> P["p = exp2(qk - m_ij)"]
    P --> ACCUM["acc = tl.dot(p, v, acc)<br/>l_i = l_i*alpha + rowsum(p)<br/>m_i = m_ij"]
    ACCUM --> LOOP
    LOOP -->|no| EPI["acc = acc / l_i<br/>(epilogue: one division)"]
    EPI --> STORE["tl.store(out)"]
```

The load-bearing move is the rescale. When a new tile contains a larger score than anything seen before, the old `acc` and `l_i` were computed against a smaller max and are now under-weighted; multiply both by `alpha = exp2(m_i - m_ij)` to retroactively correct them, then fold in the new tile. The final output for the block is `acc / l_i` — the accumulated weighted values divided by the accumulated denominator, computed once in the epilogue.

### The inner loop, in code

```python
import triton
import triton.language as tl

# The shape, not your final kernel — the online-softmax inner loop over K/V tiles.
# q is already resident in SRAM; we stream k, v tiles past it.
@triton.jit
def _attn_inner(acc, l_i, m_i, q, K_ptr, V_ptr,
                qk_scale, lo, hi,
                BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, HEAD_DIM: tl.constexpr):
    for start_n in tl.range(lo, hi, BLOCK_N):          # walk the key axis in tiles
        k = tl.load(K_ptr + start_n)                   # [HEAD_DIM, BLOCK_N] tile
        qk = tl.dot(q, k) * qk_scale                   # [BLOCK_M, BLOCK_N] scaled scores, fp32 acc

        m_ij = tl.maximum(m_i, tl.max(qk, 1))          # running max over the *scaled* tile
        qk = qk - m_ij[:, None]                         # subtract max BEFORE exp (same domain as m_ij)
        p = tl.math.exp2(qk)                           # exp2, not exp — see the log2e trick
        l_ij = tl.sum(p, 1)                            # this tile's denominator contribution

        alpha = tl.math.exp2(m_i - m_ij)               # correction factor for old state
        l_i = l_i * alpha + l_ij                       # rescale running denominator
        acc = acc * alpha[:, None]                     # rescale running output

        v = tl.load(V_ptr + start_n)                   # [BLOCK_N, HEAD_DIM] tile
        acc = tl.dot(p.to(v.dtype), v, acc)            # fold tile into output, fp32 acc
        m_i = m_ij                                     # advance the running max
    return acc, l_i, m_i
```

This is the heart of `06-fused-attention.py`. Note what is *absent*: there is no `[N, N]` array anywhere. Only `qk`, one `BLOCK_M × BLOCK_N` tile, ever exists, and it is overwritten every iteration. The query block `q` is loaded once before the loop and stays resident the entire time.

### Stability: subtract the max before you exponentiate

The single numerical rule that makes attention work in float: never exponentiate a raw score. Scores can be tens or hundreds; `exp(80)` overflows fp32 to `inf`, and `inf / inf` is `NaN`. Online softmax subtracts the running max first — `qk - m_ij[:, None]` — so the largest exponent in any tile is `exp(0) = 1` and everything else is in `(0, 1]`. No overflow, ever. This is the same trick as the plain softmax in Ch.05; the only addition is that because the max is *running*, you must rescale the already-accumulated `acc` and `l_i` whenever the max grows. Forget the max-subtraction and the kernel produces `NaN` on long sequences with large scores — and it will look fine on your tiny test case, which is the trap.

### The exp2 / log2e trick

You will notice the kernel calls `tl.math.exp2`, not a natural `exp`. GPUs have a fast hardware path for base-2 exponentials; base-e goes through it but with extra work. So FlashAttention folds the change of base into the scale constant. The user's softmax scale `sm_scale` is typically `1/sqrt(head_dim)`; the kernel uses

```python
qk_scale = sm_scale * 1.44269504   # 1.44269504 = 1/ln(2) = log2(e)
```

and then every exponential is `exp2(qk * qk_scale ...)`, which equals `exp(qk * sm_scale)` exactly because `2^(x·log2 e) = e^x`. The `1.44269504` is load-bearing: drop it and you are computing softmax with the wrong temperature — a subtly wrong kernel that passes shape checks and fails `allclose`. Ask your AI partner to confirm the constant and where the scale is applied for your tutorial version; the trick is stable, the exact line it lives on is not.

### Nothing N×N is ever resident

```mermaid
flowchart LR
    subgraph HBM["HBM (global)"]
        Q["Q [N, d]"]
        K["K [N, d]"]
        V["V [N, d]"]
        O["O [N, d]"]
    end
    subgraph SRAM["SRAM (one program)"]
        qb["q block [BLOCK_M, d]<br/>resident whole loop"]
        tile["qk tile [BLOCK_M, BLOCK_N]<br/>overwritten each step"]
        st["m_i, l_i, acc"]
    end
    Q -->|load once| qb
    K -->|stream tiles| tile
    V -->|stream tiles| st
    st -->|store once| O
```

The grid is one program per `(query block, head, batch)`. Each program loads its query block once, loops over the key/value tiles with `for start_n in tl.range(lo, hi, BLOCK_N)`, and stores its output block once. The peak SRAM footprint is the query block plus one score tile — independent of N. That is the whole reason memory is O(N) instead of O(N²).

### Causality as a STAGE constexpr

A causal mask says query `i` may only attend to keys `j ≤ i`. The naive way is to compute the full tile and mask out the upper triangle — but that wastes work on tiles that are *entirely* in the future, which for a causal pattern is nearly half of them. FlashAttention splits the key range into a `STAGE` (a `tl.constexpr`, `3 if causal else 1`):

- **Off-diagonal, fully unmasked** (`lo, hi = 0, start_m * BLOCK_M`): every key in these tiles is strictly before the query block, so no masking is needed — pure `tl.dot` and accumulate.
- **Diagonal, partially masked** (`lo, hi = start_m * BLOCK_M, (start_m + 1) * BLOCK_M`): only here does the triangular boundary cut through a tile, so only here do you pay for the mask:

```python
# The shape, not your final kernel — the diagonal tile's causal mask.
mask = offs_m[:, None] >= (start_n + offs_n[None, :])    # query index >= key index
qk = qk + tl.where(mask, 0, -1.0e6)                      # forbidden -> ~-inf before exp2
```

The `-1.0e6` drives forbidden positions to ~`exp2(-inf) = 0` after the max-subtraction, contributing nothing to the softmax. Tiles strictly in the future are never even visited — the `hi` bound stops the loop. This is how causal attention stays roughly 2× cheaper than full attention instead of doing the work and throwing it away. The `STAGE` constexpr means the compiler generates a specialized kernel per case (Ch.04 — `constexpr` drives compile-time specialization), so the non-causal path carries zero masking overhead.

### The epilogue: log-sum-exp and the final divide

After the K/V loop finishes, two things happen. The output is normalized — `acc = acc / l_i[:, None]` — turning the accumulated weighted values into the true softmax-weighted average. And the kernel stores the *log-sum-exp* statistic for the backward pass: `m_i += tl.math.log2(l_i)`. That single number per query row (the running max plus the log of the denominator) is everything the backward pass needs to reconstruct the softmax probabilities without re-reading or re-storing the N×N matrix — which is the next idea.

### The backward pass recomputes, it does not store

Ch.09's recompute-vs-store trade-off is the spine of the backward pass. To compute gradients you need the attention probabilities `P` from the forward pass. Storing them would mean keeping the N×N matrix — exactly the thing the whole algorithm exists to avoid. So the backward *recomputes* `P` from Q, K, V and the saved log-sum-exp statistic, tile by tile, keeping K and V resident in SRAM. FLOPs are cheap; the N² bytes are expensive (Ch.09); recompute wins decisively.

The tutorial splits the backward into a preprocessing pass and two kernels:

- **Preprocess** computes a per-row scalar `delta = tl.sum(o * do, axis=1)` — `D = rowsum(dO ∘ O)`, a quantity that recurs in both gradient kernels.
- **`_attn_bwd_dkdv`** keeps K, V resident and sweeps queries, recomputing `pT = exp2(qkT - m)` and forming `dsT = pT * (dpT - Di)` to accumulate dK and dV.
- **`_attn_bwd_dq`** keeps Q resident and sweeps keys, forming `ds = p * (dp - Di)` to accumulate dQ.

### No atomics, in either direction

Ch.10's headache — concurrent programs racing on a shared gradient buffer, solved by locks or atomics — does not appear here. The reason is structural: in the forward, distinct programs own distinct query blocks and write distinct output rows. In the backward, the work is partitioned so that `_attn_bwd_dkdv` programs each own distinct K/V rows and `_attn_bwd_dq` programs each own distinct Q rows. No two programs ever write the same output element, so plain `tl.store` is correct and contention-free — no `tl.atomic_add`, no spin-locks. Contrast this directly with LayerNorm's backward (Ch.10), where the *shared* weight gradient forces a cross-row reduction and therefore locks. Attention's gradients are not shared across the parallel axis, so the race never exists. This is a design lesson: partition the work so each program owns its outputs, and the atomics question disappears.

### Autotuning the tile shapes

The forward kernel is autotuned (Ch.08) over the tile dimensions and launch parameters:

```python
import triton

# The shape, not your final config list — what the tutorial sweeps.
configs = [
    triton.Config({"BLOCK_M": BM, "BLOCK_N": BN}, num_stages=s, num_warps=w)
    for BM in [64, 128]
    for BN in [32, 64, 128]
    for s in [3, 4]
    for w in [4, 8]
]

@triton.autotune(configs=configs, key=["N_CTX", "HEAD_DIM"])  # re-tune when shape changes
@triton.jit
def _attn_fwd(...):
    tl.static_assert(BLOCK_N <= HEAD_DIM)   # a real constraint the kernel relies on
    ...
```

The `key` is the autotune trigger from Ch.08 — change `N_CTX` or `HEAD_DIM` and Triton re-benchmarks all configs on-device and caches the winner; reuse the same shape and it returns the cached choice. `BLOCK_M` is the query block (rows of work per program), `BLOCK_N` is the key tile (the inner-loop stride). `num_stages` pipelines the K/V loads against the `tl.dot` compute (Ch.08 — too high and you overflow shared memory and fail to compile, which bites hard here because attention already uses a lot of SRAM). The `tl.static_assert(BLOCK_N <= HEAD_DIM)` is a compile-time guard: the kernel's tiling assumes the key tile is no wider than the head dimension, and asserting it turns a silent miscompile into a clear error.

### Where it sits in the dependency chain

```mermaid
flowchart TD
    C05["Ch.05 online softmax<br/>(running max + denom, one row)"] --> C11["Ch.11 fused attention"]
    C06["Ch.06 fp32 accumulation"] --> C11
    C07["Ch.07 tiled matmul<br/>(tl.dot, fp32 acc)"] --> C11
    C08["Ch.08 autotuning + pipelining"] --> C11
    C09["Ch.09 fusion + recompute-vs-store"] --> C11
    C10["Ch.10 backward<br/>(but here: no atomics needed)"] --> C11
```

Fused attention is not a new primitive — it is the composition of six earlier chapters. If any piece of this kernel feels unfamiliar, the diagram tells you which chapter to revisit. That compositional nature is exactly why the course put it last in the "Composition" group: it is the exam for everything before it.

### When not to write your own

The honest note. FlashAttention is among the most heavily optimized kernels in existence, maintained against every new GPU generation, with variants for sliding windows, ALiBi, GQA, paged KV caches, and more. For standard attention you should *call* it (via PyTorch's `scaled_dot_product_attention`, the `flash-attn` package, or the kernel libraries of Ch.14), not reimplement it. You write your own only when your attention pattern is genuinely non-standard — a custom mask, a fused bias, a novel score function — and even then you start from the tutorial or the FlashAttention source and modify, never from scratch. The reason to *understand* the kernel is to read those sources, to debug when an integration goes wrong, and to know what is and is not cheap to change.

---

## Real-system notes

- **triton** is the home reference for this chapter: `06-fused-attention.py` is a clean, readable implementation of FlashAttention **v2** (the Tri Dao algorithm, written by the OpenAI/Triton kernel team). It is the single best worked example of online softmax fused with two matmuls, the `STAGE`-constexpr causal split, the `exp2`/`log2e` trick, and an atomics-free backward. Read it alongside `02-fused-softmax.py` (the one-row version of the softmax) and `03-matrix-multiplication.py` (the `tl.dot` tiling it builds on).
- **flash-attention** (Dao-AILab) is the production-grade reference and the origin of the algorithm — the paper introduced it, the repo ships the battle-tested CUDA/Triton kernels with every variant (causal, sliding window, GQA/MQA, ALiBi, paged KV, FP8). When the tutorial's clean version isn't enough, this is where the real-world masking and head-grouping live. It is the home reference for Ch.20's hardware-feature deep dive too.
- **unsloth** and **liger-kernel** consume attention rather than reimplementing the core, but they show the *integration* patterns — how a fused attention kernel slots into a finetuning or training loop next to fused RMSNorm, RoPE, and cross-entropy. Useful for seeing attention as one kernel among many in a real stack (Ch.14).
- **Version-specific frontier features** (Triton 3.x, recent tutorial): FP8 attention (`tl.float8e5`) requires a transposed V layout; the non-transposed FP8 `tl.dot` path is Blackwell-only and unsupported on Hopper, and the FP8 backward is skipped entirely. The tutorial also uses host-side `TensorDescriptor` (TMA) on Hopper and newer. These are Ch.20 territory and move fast — confirm what your GPU and Triton version actually support with your AI partner before relying on them.

---

## Common failure cases

*These failures are durable; their fixes evolve fastest — each names the pattern and leaves current specifics to you and your AI partner.*

- **NaNs on long sequences, fine on short ones.** You exponentiated raw scores; a large score overflowed `exp` to `inf` and the softmax became `NaN`. The small test case never produced a large-enough score to trip it. *Fix: running-max subtraction — subtract `m_ij` before every `exp2`, and rescale `acc` and `l_i` by `alpha` whenever the max grows.*
- **Wrong outputs that pass shape checks but fail `allclose`.** You used `exp2` but forgot the `1.44269504` log2(e) factor in the scale, so you computed softmax at the wrong temperature. *Fix: the log2e scale — `qk_scale = sm_scale * 1.44269504`, and make sure it is applied exactly once.*
- **Causal kernel is as slow as full attention.** You masked the upper triangle but still computed and visited every key tile, including ones entirely in the future. *Fix: the STAGE split — bound the loop so future tiles are never visited, and only mask the single diagonal tile (Ch.04 constexpr specialization).*
- **Backward pass OOMs or is mysteriously slow.** You stored the N×N probability matrix from the forward to reuse it in the backward, reintroducing the quadratic memory the forward was built to avoid. *Fix: recompute-not-store — recompute `P` tile-by-tile in the backward from Q/K/V and the saved log-sum-exp, keeping K/V resident (Ch.09).*
- **Out-of-bounds reads when N is not a multiple of the block.** Boundary key/value tiles run past the end of the sequence with no mask, reading garbage and corrupting the softmax. *Fix: masked boundary loads — `mask=`/`other=0.0` on the tail tiles, the same discipline as every other kernel (Ch.03).*
- **`num_stages` too high won't compile, or spills.** Attention already consumes a lot of SRAM for the resident query block and score tile; over-deep pipelining overflows shared memory or registers. *Fix: back off `num_stages` and let autotuning pick — start lower than you would for a plain matmul (Ch.08).*

---

## Pair with your agent

A few prompts that work well on this chapter, pointed at your own kernel:

- *"Walk me through `06-fused-attention.py`'s inner loop line by line and map each line back to the online-softmax recurrence from Ch.05 — show me exactly where the running max, the rescale, and the denominator update live."*
- *"I have a custom attention bias I want to add to the scores before the softmax. Show me where in the fused kernel the bias load and add would go so it never materializes the N×N matrix, and confirm it stays inside the tile loop."*
- *"Write a `torch.allclose` test that compares my modified fused-attention kernel against the naive `softmax(Q@K.T*scale)@V` reference on a sequence long enough to trip overflow, and run it under `TRITON_INTERPRET=1` first to check the logic on CPU (Ch.18)."*
- *"Explain why the FlashAttention backward needs no atomics while the LayerNorm backward (Ch.10) needs locks — in terms of which programs own which output rows. Then check whether my custom backward partitioning preserves that property."*
- *"Benchmark fused vs. naive attention on my GPU across sequence lengths with `do_bench` (Ch.16), and show me where the naive version OOMs and where the fused version's O(N) memory keeps it alive."*

---

## What's next

You now have the full composition story: a forward pass that never spills its intermediates, a backward pass that recomputes instead of storing, and the numerics that keep both stable. Everything so far has lived inside the kernel. The next group is about the *boundary* — how a Triton kernel stops being a standalone script and becomes part of a real model. Ch.12 is first: wrapping your kernel in a `torch.autograd.Function` so the forward and backward you just learned plug into PyTorch's autograd, with the saved tensors, the `ctx`, and the gradient contract that makes your kernel a first-class differentiable op.
