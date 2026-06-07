# Chapter 10 — Backward passes and atomics

## TL;DR

A backward pass is the forward pass run in reverse: gradients flow from outputs to inputs, and along the way some of them *converge*. The tricky part is exactly there — at the convergence. When a parameter is shared across every row of a batch (a LayerNorm weight, an embedding, an attention projection), its gradient is a *sum over all the rows that touched it*, and your forward kernel launched one program per row. Now many programs want to add into the same memory at the same time. That is a race condition, and on a GPU it is silent: no crash, no error, just a `dW` that is wrong by a different amount every run. This chapter covers what makes a gradient a reduction, why `tl.atomic_add` is the obvious-but-flawed answer, the locked partial-accumulation pattern that tutorial 05 uses instead, the two-stage split it forces, and how a well-tiled backward (like attention's) can dodge atomics entirely by partitioning so no two programs ever own the same output.

---

## Why this matters

The first time you write a backward kernel, the forward math is the easy half. You already understand `tl.load`, masking (Ch.05), tiling (Ch.07). The gradient of a normalize-and-scale is just calculus. You write it, you run it, the `dx` (gradient w.r.t. the input) matches PyTorch to 1e-5, and you ship it.

Then someone trains with it and the loss curve is subtly worse than the reference. Not broken — *worse*. You diff against `torch.autograd` and find `dW` (the gradient w.r.t. the shared weight) is off by 3% on a good run and 11% on a bad one. The number changes every time you launch. There is no exception to catch, no NaN to trace. You have written the most expensive class of GPU bug: a correctness bug that only shows up in aggregate, only under concurrency, and never reproduces exactly.

The fix is not more cleverness in the math. The math was right. The fix is recognizing *which gradients are reductions across your parallel programs* and giving those — and only those — a coordination strategy. That recognition is the whole chapter. Get it and your backward kernels are as reliable as your forward ones. Miss it and you chase a ghost for a week.

---

## The concept

### A backward pass is a forward pass with the arrows reversed

For every forward op `y = f(x, w)`, the backward computes two things from the incoming gradient `dy` (also called the upstream gradient or `dO` near the loss): the gradient w.r.t. the input, `dx`, and the gradient w.r.t. each parameter, `dw`. The shapes tell you everything. `dx` has the same shape as `x` — one gradient per input element, no sharing. `dw` has the same shape as `w` — and `w` was *broadcast* across the batch in the forward, so `dw` is a *sum back down* across the batch in the backward.

That asymmetry is the entire source of difficulty. `dx` is embarrassingly parallel: program `i` reads row `i`, writes row `i`, done. `dw` is a reduction: every program contributes a partial, and the partials must be summed.

### What makes a gradient a reduction

Trace the broadcast. In LayerNorm (tutorial 05), one weight vector `w` of length `N` is applied to *every* row of the input. Forward, each of `M` rows reads the same `w`. Backward, each row produces a partial `dw` of length `N`, and the true gradient is

```
dW = sum over all M rows of  (dy_row * x_hat_row)
```

The sum runs over the batch dimension you parallelized. So the moment you launch one program per row — the natural, correct forward layout — you have `M` programs each holding a piece of the same `dW` and no built-in way to combine them.

```mermaid
flowchart TD
    R0["program row 0<br/>partial dW_0"] --> ACC["shared dW<br/>(length N)"]
    R1["program row 1<br/>partial dW_1"] --> ACC
    R2["program row 2<br/>partial dW_2"] --> ACC
    R3["program row M-1<br/>partial dW_3"] --> ACC
    ACC --> FINAL["final dW = sum of partials"]
    style ACC fill:#5b8def,color:#fff
    style FINAL fill:#2f9e6f,color:#fff
```

Every arrow into `dW` is a concurrent program. Unmanaged, those arrows collide.

### The race, concretely

A read-modify-write — `dW += partial` — is three steps under the hood: read the current `dW` into a register, add the partial, write it back. Two programs interleave their three steps and one of the additions vanishes. This is the classic lost-update. It is *exactly* the shared-state hazard from agentic systems — two workers mutating one record without a lock — except a GPU runs thousands of them at once and never tells you.

Because the lost updates depend on scheduling, the corruption is non-deterministic. That is why the bug from "Why this matters" changes magnitude every run.

### Option 1 — `tl.atomic_add` (correct, but it has a price)

Triton gives you atomics. `tl.atomic_add(ptr, value, mask=...)` makes the read-modify-write indivisible: no other program can interleave. Used naively, the backward becomes simple:

```python
import triton
import triton.language as tl

@triton.jit
def _ln_bwd_atomic(DW, DY, X_hat, ...):
    # the shape of the idea, not your final kernel
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_SIZE)
    mask = cols < N
    dy    = tl.load(DY    + row * N + cols, mask=mask, other=0.0)
    xhat  = tl.load(X_hat + row * N + cols, mask=mask, other=0.0)
    partial = dy * xhat                       # this row's contribution to dW
    # every row atomically folds its partial into the shared dW vector
    tl.atomic_add(DW + cols, partial, mask=mask)
```

This is *correct*. It is also two problems waiting:

1. **Contention.** Every one of `M` programs serializes on the same `N` addresses. The reduction that should be parallel becomes (partly) sequential, and throughput craters as `M` grows.
2. **Non-determinism.** Floating-point addition is not associative — `(a+b)+c != a+(b+c)` in the last bits. Atomics commit in scheduling order, which varies run to run, so `dW` differs in the low bits each launch. Correct enough to train, annoying for bit-exact reproducibility, and a real problem for debugging.

Atomics are the right tool when contention is low (few programs hitting any given address). For a batch-wide reduction, contention is the *whole point*, so the tutorials reach for something better.

### Option 2 — locked partial accumulation (what tutorial 05 does)

Tutorial 05's LayerNorm backward never calls `tl.atomic_add` for `dW`/`dB`. Instead it spreads the contention across a small number of partial buffers and guards each with a lock. The idea:

- Allocate partial buffers `_dw` and `_db` shaped `(GROUP_SIZE_M, N)` — `GROUP_SIZE_M` copies of the gradient, kept hot in L2.
- Map each row to one buffer: `lock_id = row % GROUP_SIZE_M`. Now at most `M / GROUP_SIZE_M` programs ever contend for a given buffer instead of all `M`.
- Guard each buffer with a spin-lock so the contending programs take turns adding into it.

```python
@triton.jit
def _layer_norm_bwd_dx_fused(DX, DY, DW, DB, X, W, Mean, Rstd, Lock,
                             stride, N, GROUP_SIZE_M: tl.constexpr,
                             BLOCK_SIZE_N: tl.constexpr):
    # the shape of the idea — names match the tutorial, details are yours to confirm
    row  = tl.program_id(0)
    cols = tl.arange(0, BLOCK_SIZE_N)
    mask = cols < N
    # ... load x, dy, mean, rstd; compute xhat and dx for this row ...
    # (dx is embarrassingly parallel — just tl.store it, no lock needed)

    partial_dw = (dy * xhat).to(W.dtype.element_ty)
    partial_db = dy.to(W.dtype.element_ty)

    lock_id = row % GROUP_SIZE_M                 # which partial buffer this row owns
    Lock  += lock_id
    Count  = Lock + GROUP_SIZE_M                 # a flag stored just past the locks
    DW    += lock_id * N                         # this buffer's slice of the partials
    DB    += lock_id * N

    # spin until we win the lock
    while tl.atomic_cas(Lock, 0, 1) == 1:
        pass
    count = tl.load(Count)
    if count == 0:
        tl.atomic_xchg(Count, 1)                 # first writer: store, don't add
    else:
        partial_dw += tl.load(DW + cols, mask=mask)
        partial_db += tl.load(DB + cols, mask=mask)
    tl.store(DW + cols, partial_dw, mask=mask)
    tl.store(DB + cols, partial_db, mask=mask)

    tl.debug_barrier()                           # make the stores visible
    tl.atomic_xchg(Lock, 0)                       # release
```

Three pieces make this work, and each is a named pattern worth remembering:

- **`tl.atomic_cas` spin-lock.** `atomic_cas(Lock, 0, 1)` reads `Lock`, and *only if* it was `0` sets it to `1`, returning the old value. Loop while it returns `1` (someone else holds it). This is compare-and-swap — the same CAS primitive that backs lock-free coordination everywhere.
- **A `Count` flag for first-writer-stores.** The first program to grab a buffer *stores* its partial (the buffer was uninitialized garbage); every later program *adds*. The `Count` flag, parked `GROUP_SIZE_M` slots past the lock, tracks whether this buffer has been written yet. This avoids needing a separate zeroing pass.
- **`tl.debug_barrier()` then `tl.atomic_xchg(Lock, 0)` to release.** The barrier forces the stores to land before the lock is freed, so the next program reads what you wrote, not a stale value.

You traded `M`-way contention for `GROUP_SIZE_M`-way contention plus a cheap second pass. That trade is almost always a win.

### Why this forces a two-stage kernel

The locked kernel above only produces `GROUP_SIZE_M` *partial* sums of `dW`/`dB`. Someone still has to reduce those partials down to the final length-`N` gradient. That is a second kernel:

```python
@triton.jit
def _layer_norm_bwd_dwdb(DW, DB, FINAL_DW, FINAL_DB,
                         M: tl.constexpr, N: tl.constexpr,
                         BLOCK_SIZE_M: tl.constexpr, BLOCK_SIZE_N: tl.constexpr):
    # stage 2: collapse the GROUP_SIZE_M partial rows into one final gradient
    pid  = tl.program_id(0)
    cols = pid * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)
    dw = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32)
    db = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32)
    for i in range(0, M, BLOCK_SIZE_M):
        rows = i + tl.arange(0, BLOCK_SIZE_M)
        mask = (rows[:, None] < M) & (cols[None, :] < N)
        dw += tl.load(DW + rows[:, None] * N + cols[None, :], mask=mask, other=0.)
        db += tl.load(DB + rows[:, None] * N + cols[None, :], mask=mask, other=0.)
    tl.store(FINAL_DW + cols, tl.sum(dw, axis=0), mask=cols < N)   # column-wise reduction
    tl.store(FINAL_DB + cols, tl.sum(db, axis=0), mask=cols < N)
```

This stage-1/stage-2 split is the durable shape of any *parallel reduction with sharing*: stage 1 computes per-worker partials with bounded contention; stage 2 deterministically folds the partials. The same skeleton shows up in tree reductions, histogramming, and scatter-add everywhere on GPUs — it is the GPU cousin of the map/partial-aggregate/final-aggregate pattern.

### The dx half is the easy half

Do not let the `dW` drama distract you. The `dx` gradient (input gradient) is fully parallel and needs no lock at all — program `i` reads row `i`, computes `dx_row`, and `tl.store`s it. In the LayerNorm backward this is folded into the *same* stage-1 kernel (`_layer_norm_bwd_dx_fused` computes both `dx` and the locked partial `dw`/`db` in one launch — fusion, Ch.09). The math uses an intra-row reduction `c1 = tl.sum(xhat * wdy, axis=0) / N` and `tl.where(mask, xhat, 0.)` to keep masked-out lanes from polluting the sum. Note the reduction here is *within* a row (axis 0 over the `N` columns the program already owns) — no cross-program hazard, no lock.

### Numerical stability carries over from the forward

Backward math reuses the forward's saved quantities, so the forward's stability tricks (Ch.06) matter twice. LayerNorm saves `mean` and `rstd = 1 / tl.sqrt(var + eps)` from the forward and reloads them in the backward rather than recomputing `var` from scratch — that `+ eps` is what keeps `rstd` finite when a row is constant. Accumulate partials in fp32 even when the weights are fp16/bf16; cast down only at the final store. A backward that accumulates a batch-wide sum in fp16 will lose precision in exactly the place a gradient most needs it.

### How attention's backward dodges atomics entirely

Tutorial 06 (FlashAttention v2) has a backward too, and it uses *no atomics and no locks*. Why does it get to skip the whole apparatus? Because it partitions the work so that **distinct programs own distinct outputs**. There is no sharing to coordinate.

The backward splits into two kernels by *what they own*:

- `_attn_bwd_dkdv` — one program per K/V block, keeping `K` and `V` resident in SRAM, looping over the query blocks that attend to them, recomputing `pT = exp2(qkT - m)` and `dsT = pT * (dpT - Di)`. Each program writes its own `dK`/`dV` rows; no other program touches them.
- `_attn_bwd_dq` — one program per query block, computing `ds = p * (dp - Di)` and writing its own `dQ` rows.

There is a small preprocessing kernel first: `delta = tl.sum(o * do, axis=1)` (the per-row `D = rowsum(dO ∘ O)`), reused by both. Because every output address has exactly one writer, the backward is plain `tl.store` throughout. Tutorial 06 even hard-codes the launch shape (`NUM_WARPS, NUM_STAGES = 4, 5`, tiles `32, 128, 128, 32`) — when ownership is clean you do not need to autotune the coordination away.

```mermaid
flowchart TD
    DO["dO (upstream gradient)"] --> PRE["preprocess: D = rowsum(dO . O)"]
    PRE --> KDV["_attn_bwd_dkdv<br/>one program per K/V block<br/>owns dK, dV rows"]
    PRE --> DQ["_attn_bwd_dq<br/>one program per Q block<br/>owns dQ rows"]
    KDV --> OUT1["dK, dV  (plain tl.store)"]
    DQ  --> OUT2["dQ      (plain tl.store)"]
    style KDV fill:#2f9e6f,color:#fff
    style DQ fill:#2f9e6f,color:#fff
```

The lesson generalizes: **before reaching for atomics, ask whether you can re-tile so the sharing disappears.** Owning-by-partition beats coordinating-by-lock whenever the math lets you choose the partition. LayerNorm cannot — every row genuinely contributes to the one `dW` — so it locks. Attention can, so it does not.

### The decision: partition, lock, or atomic

Three strategies, in order of preference:

```mermaid
stateDiagram-v2
    [*] --> CanPartition
    CanPartition --> Partition: distinct programs own distinct outputs
    CanPartition --> Contention: outputs are genuinely shared
    Partition --> [*]: plain tl.store (attention bwd)
    Contention --> LowContention: few writers per address
    Contention --> HighContention: many writers per address
    LowContention --> Atomic: tl.atomic_add
    HighContention --> Locked: locked partials + stage-2 reduce (layernorm bwd)
    Atomic --> [*]
    Locked --> [*]
```

Pick partition if you can, atomics if contention is genuinely low, locked partials when a batch-wide reduction forces high contention. The wrong move is to always reach for the same one.

### Atomics are still the right tool sometimes

Do not read this chapter as "atomics bad." `tl.atomic_add`, `tl.atomic_cas`, `tl.atomic_xchg`, `tl.atomic_max` and friends are exactly right for sparse scatter-adds (embedding-bag gradients where only a few rows are touched), low-collision histograms, and the *implementation of* the lock itself (the spin-lock above is built from `atomic_cas`). The judgment is about contention, not morality: an atomic on an address two programs touch is cheap; an atomic on an address ten thousand programs touch is a serialization bottleneck wearing a parallel costume.

### Masking does not go away in the backward

Everything from Ch.05 still applies. Boundary loads of `dy`, `x_hat`, and friends need `mask=` with `other=0.0` so the out-of-range lanes contribute zero to the gradient — a garbage value in a masked lane becomes a garbage *gradient*, which corrupts the reduction just as surely as a race does. And `tl.store` of the gradients needs the same mask so you never write past the tensor. The backward is a second place to get masking wrong, with the same OOB and NaN consequences.

---

## Real-system notes

- **Tutorial 05 (`05-layer-norm.py`) is the strong home reference for this chapter.** It is the canonical example of a gradient that is a cross-row reduction and of the *locked partial-accumulation* answer: `_layer_norm_bwd_dx_fused` (stage 1, computes `dx` plus locked partial `dw`/`db` via `atomic_cas` spin-lock and a `Count` first-writer flag) and `_layer_norm_bwd_dwdb` (stage 2, reduces the `GROUP_SIZE_M` partials with `tl.sum(..., axis=0)`). It deliberately does *not* use `tl.atomic_add` for the weight gradient — read it to see why the lock beats the atomic here.
- **Tutorial 06 (`06-fused-attention.py`) is the strong home reference for the no-atomics-by-partition approach.** Its backward (`_attn_bwd_preprocess`, `_attn_bwd_dkdv`, `_attn_bwd_dq`) reuses `D = rowsum(dO ∘ O)` and writes every gradient with plain `tl.store` because distinct programs own distinct rows. The contrast with tutorial 05 — same problem (a backward pass), opposite coordination strategy — is the most instructive pairing in the tutorials.
- **liger-kernel (LinkedIn)** productionizes fused forward+backward kernels for RMSNorm, LayerNorm, SwiGLU, RoPE, and cross-entropy used in real LLM training. Its norm backward kernels are the place to study how the locked/partial-reduction pattern is hardened past the tutorial — look at how it manages the weight-gradient reduction across realistic batch and sequence sizes.
- **unsloth** ships hand-tuned backward kernels for finetuning (its fused cross-entropy and norm gradients are the headline). It is a good reference for *which* gradients are worth fusing and where the accumulation precision (fp32 partials) actually moves the loss curve.
- **flash-attention (Dao-AILab)** is the production lineage of tutorial 06's backward — the recompute-in-SRAM, own-your-own-rows design that avoids materializing the `N×N` attention matrix *and* avoids atomic coordination on the gradients. The Triton tutorial is the readable version; the Dao-AILab repo is the optimized one.

---

## Common failure cases

*These failures are durable; their fixes evolve fastest — each names the pattern and leaves current specifics to you and your AI partner.*

- **`dW` is wrong by a different amount every run.** Concurrent programs read-modify-write the shared weight gradient with no coordination; the lost updates depend on scheduling, so the corruption is silent and non-reproducible. *Fix: recognize the cross-row reduction and serialize it — locked partial accumulation with a stage-2 reduce, or an atomic if contention is genuinely low.*
- **The backward is correct but crawls.** You reached for `tl.atomic_add` on a batch-wide reduction and every program now serializes on the same handful of addresses. *Fix: spread contention across `GROUP_SIZE_M` partial buffers (`lock_id = row % GROUP_SIZE_M`) and reduce them in a second kernel.*
- **Gradients differ in the low bits between runs and break bit-exact tests.** Atomic float adds commit in scheduling order, and float addition is not associative. *Fix: use the deterministic two-stage reduce, or accept and document the non-determinism if you only chose atomics for a low-contention path.*
- **Masked-out lanes poison the gradient.** A boundary load without `other=0.0`, or a store without a mask, lets garbage into the reduction or writes past the tensor — the same OOB hazard as the forward, now corrupting `dx`/`dW`. *Fix: mask every boundary load and store in the backward, exactly as in Ch.05; use `tl.where(mask, val, 0.)` before any in-kernel reduction.*
- **The lock deadlocks or reads stale partials.** A spin-lock without a release on every path, or a missing barrier before release, hangs the kernel or lets the next program read a partial that has not landed. *Fix: `tl.debug_barrier()` before `tl.atomic_xchg(Lock, 0)`, and make sure every control-flow path through the critical section releases the lock.*
- **fp16 accumulation drifts the loss curve.** Accumulating a batch-wide gradient sum in fp16/bf16 loses precision in the place gradients most need it. *Fix: accumulate partials in fp32, cast to the weight dtype only at the final store — the same fp32-accumulator discipline as the matmul epilogue (Ch.08).*

---

## Pair with your agent

A few prompts that work well on this chapter:

- *"For my backward kernel, list every gradient output and label each as 'parallel (one writer per address)' or 'reduction (many writers)'. For the reductions, tell me whether I can re-tile to make the sharing disappear or whether I genuinely need coordination."*
- *"Take my weight-gradient reduction that currently uses `tl.atomic_add` and rewrite it as the locked partial-accumulation pattern from tutorial 05 — `GROUP_SIZE_M` partial buffers, `atomic_cas` spin-lock, a `Count` first-writer flag, and a stage-2 reduction kernel. Then write a determinism test that launches it 100 times and asserts bit-identical `dW`."*
- *"Compare two implementations of my backward — atomic_add vs. locked partials — at batch sizes 8, 64, and 512. Plot throughput vs. batch size and show me where the atomic version's contention starts to dominate."*
- *"Walk me through tutorial 06's attention backward and explain exactly why it needs no atomics. Then check whether my kernel's output partition is as clean — does any output address have more than one writer?"*
- *"Audit my backward for masking bugs: every boundary `tl.load` should have `other=0.0`, every `tl.store` should be masked, and any in-kernel reduction should run through `tl.where` first. Show me each site and whether it is safe."*

---

## What's next

You can now write a backward pass that is as trustworthy as your forward pass — you know which gradients are reductions, when to partition, when to lock, and when an atomic is honestly fine. Ch.11 brings the forward and backward together at full scale with fused attention: the online-softmax forward (Ch.06) and the own-your-own-rows backward you just met, combined into the kernel that made long-context training affordable. It is where every concept in the course so far — block-SPMD, coalescing, masking, tiling, online-softmax, autotuning, fusion, and now backward coordination — shows up in one file.
