# Chapter 09 — Kernel fusion

## TL;DR

Every separate kernel you launch is a round-trip to HBM: read the inputs, compute, write the outputs, and the next kernel reads those same outputs straight back. For memory-bound work — and almost all elementwise, normalization, and activation work is memory-bound — that round-trip *is* the cost. Fusion is the discipline of doing more inside one kernel launch so intermediate values never leave SRAM and registers. This chapter covers what fusion actually saves (HBM traffic, not FLOPs), the three shapes it takes (epilogue fusion, vertical fusion of a pipeline, horizontal fusion across a reduction), how to decide what *can* fuse versus what forces a kernel boundary, and the failure modes — register spills, recompute-vs-store trade-offs, and the temptation to fuse things that should stay apart. The aim: fuse the chain of ops that share data, and recognize the boundary where fusion stops paying.

---

## Why this matters

You wrote a LayerNorm in PyTorch. It calls `mean`, then `sub`, then `var`, then `rsqrt`, then `mul`, then `add` — six ops, six kernel launches, and every one of them reads the entire activation tensor from HBM and writes it back. The arithmetic is trivial; the tensor moves across the memory bus six times. On an A100 with ~2 TB/s of bandwidth, that traffic, not the math, sets your wall-clock time. The GPU's compute units sit idle waiting on memory the whole time.

Fuse those six ops into one kernel and the tensor crosses the bus *twice* — once in, once out. The mean, the variance, the normalized values, the affine transform all happen in registers and shared memory and never touch HBM. That is a 3× reduction in the thing that was actually limiting you, and it is why fused LayerNorm, fused RMSNorm, fused SwiGLU, and fused cross-entropy exist as named kernels in every serious LLM training stack.

Fusion is the first optimization that is *yours* to make and the compiler's to refuse. `torch.compile` (Ch.13) will fuse some of this automatically; the moment it can't — a reduction it doesn't recognize, a custom op, a backward pass — you reach for Triton and fuse it by hand. The rest of this chapter is what fusion buys, what it costs, and where the seams are.

---

## The concept

### Fusion saves bandwidth, not arithmetic

The single fact to anchor on: fusion does not make the GPU do fewer FLOPs. It makes the GPU move fewer bytes. A fused kernel computes exactly the same mean, the same normalized value, the same activation as the unfused chain — it just keeps the intermediates in fast memory instead of spilling them to HBM and reading them back.

This is why fusion is a *memory-bound* optimization. If your op is already compute-bound (a big dense matmul saturating the tensor cores), fusing a cheap activation onto its tail barely moves the needle — the matmul was the cost. But the long tail of deep-learning ops — normalizations, activations, elementwise pointwise chains, dropout, residual adds — are memory-bound, and for them, every eliminated HBM round-trip is close to pure profit. Ch.15's roofline model is the formal version of this: fusion slides you left along the roofline by raising arithmetic intensity (FLOPs per byte), and that only helps while you are still under the memory-bandwidth ceiling.

### The memory hierarchy is the whole game

```mermaid
flowchart TD
    A["HBM / global memory<br/>~TB/s, large, slow"] -->|tl.load| B["SRAM + registers<br/>~10× faster, tiny"]
    B -->|compute in-place| B
    B -->|tl.store| A
    subgraph fused["One fused kernel"]
        B
    end
```

A Triton kernel's job, viewed through fusion, is to pull a block of data up the hierarchy once, do *everything* you can with it while it is up there, and write the final result back down once. Each `tl.load` is a trip down to HBM; each `tl.store` is a trip back. An unfused pipeline of N ops does N loads and N stores of the same data. A fused kernel does one load and one store and keeps the chain of intermediates resident.

The constraint that makes this interesting: SRAM and registers are *tiny*. You cannot hoist an arbitrarily long pipeline into them. Fusion is bounded by how much state a single program (Ch.02's block-SPMD unit) can hold without spilling — which is exactly the tension the rest of this chapter circles.

### Shape 1 — epilogue fusion

The cheapest, most common fusion: glue a pointwise op onto the *tail* of a heavier kernel, applied to the result while it is still in registers, before the store. The matmul tutorial (`03-matrix-multiplication.py`) does precisely this — it fuses an activation onto the GEMM epilogue.

```python
import triton
import triton.language as tl

# The shape, not your final kernel — an epilogue-fused matmul tail.
@triton.jit
def matmul_kernel(..., ACTIVATION: tl.constexpr):
    # ... the K-loop accumulates into fp32 for accuracy ...
    accumulator = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k in range(0, tl.cdiv(K, BLOCK_K)):
        a = tl.load(a_ptrs, mask=offs_k[None, :] < K - k * BLOCK_K, other=0.0)
        b = tl.load(b_ptrs, mask=offs_k[:, None] < K - k * BLOCK_K, other=0.0)
        accumulator = tl.dot(a, b, accumulator)   # acc stays fp32
        # ... advance pointers ...

    # FUSE the activation HERE — while the accumulator is still fp32,
    # before any cast or store. No second kernel, no HBM round-trip.
    if ACTIVATION == "leaky_relu":
        accumulator = tl.where(accumulator >= 0, accumulator, 0.01 * accumulator)

    c = accumulator.to(tl.float16)   # cast AFTER the fused epilogue
    tl.store(c_ptrs, c, mask=c_mask)
```

The note from Ch.07 carries straight in: the accumulator stays in fp32 "for higher accuracy," and the fused activation is applied *while the accumulator is still in fp32*, then cast on the way out. Epilogue fusion is free real estate — the data is already in registers; you are just inserting one more op before the store you were going to do anyway.

### Shape 2 — vertical fusion (collapse a pipeline)

Vertical fusion collapses a *sequence* of dependent ops into one pass. LayerNorm forward is the canonical example: load the row, compute its mean, compute its variance, normalize, apply the affine `w`/`b`, store — all in one kernel, one program per row.

```python
import triton
import triton.language as tl

# The shape, not your final kernel — fused LayerNorm forward, one row per program.
@triton.jit
def layer_norm_fwd(X, Y, W, B, stride, N, eps, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    X += row * stride
    Y += row * stride
    cols = tl.arange(0, BLOCK_SIZE)
    mask = cols < N

    x = tl.load(X + cols, mask=mask, other=0.0).to(tl.float32)   # ONE load
    mean = tl.sum(x, axis=0) / N
    xc = tl.where(mask, x - mean, 0.0)
    var = tl.sum(xc * xc, axis=0) / N
    rstd = 1.0 / tl.sqrt(var + eps)        # stability: eps inside the sqrt

    w = tl.load(W + cols, mask=mask)
    b = tl.load(B + cols, mask=mask)
    y = (xc * rstd) * w + b                # normalize + affine, all in registers
    tl.store(Y + cols, y, mask=mask)       # ONE store
```

Six PyTorch ops, one kernel, one load and one store of the activation. The mean, the centered values, the variance, the reciprocal-std, the affine — every intermediate lives in registers and dies there. This is the bandwidth win from "Why this matters," made concrete. Tutorial `05-layer-norm.py` is the home reference for this shape.

### Shape 3 — horizontal fusion (fuse across a reduction)

Vertical fusion chains ops that depend on each other. Horizontal fusion is subtler: a reduction (`tl.sum`, `tl.max`) sits in the middle of the pipeline, and you fuse the work *before* and *after* it into the same kernel so the reduced-over data is loaded once. Fused softmax (`02-fused-softmax.py`, your Ch.05 anchor) is exactly this: load the row, find its max (reduction), subtract and exp (pointwise), sum the exps (reduction), divide (pointwise) — load once, two reductions and the pointwise work all fused.

The catch with horizontal fusion is that a reduction forces all the data being reduced over to be resident at once (or to be re-streamed). When the reduction axis is too large to hold, you either tile it and carry running state — Ch.05's online softmax and Ch.11's flash attention are the two-pass-becomes-one-pass version of this — or you accept a kernel boundary. The reduction is the hinge fusion turns on.

### What forces a kernel boundary

Not everything fuses. Three hard boundaries:

```mermaid
flowchart TD
    Q["Want to fuse op B onto op A?"] --> R{"Does B need a value<br/>A hasn't finished<br/>producing globally?"}
    R -->|"yes — cross-block dependency"| BND["Kernel boundary required"]
    R -->|no| S{"Does the fused state<br/>fit in SRAM/registers?"}
    S -->|"no — would spill"| BND
    S -->|yes| T{"Are A and B<br/>both memory-bound?"}
    T -->|"no — A is compute-bound"| LOW["Fuse, but small payoff"]
    T -->|yes| FUSE["Fuse — clear win"]
```

- **Cross-block / global dependencies.** If op B for block *i* needs a result that op A produced in block *j*, a single kernel cannot guarantee A finished before B reads it — there is no global barrier inside a Triton grid. The classic case is a full-tensor reduction feeding a normalization across *all* rows: you split into two kernels (reduce, then apply). This is also why the LayerNorm *backward* needs a two-stage scheme (Ch.10).
- **Capacity.** The fused intermediate state must fit. A pipeline long enough to exhaust registers spills to local memory (which lives in HBM) — at which point you have *reintroduced* the round-trip you were trying to remove, plus overhead. See "register pressure" below.
- **Different parallelization.** If A is best parallelized one-row-per-program and B is best one-column-per-program, fusing them forces one of the two into an awkward layout. Sometimes the right answer is two kernels with the right grid each.

### Recompute vs. store — the backward-pass trade-off

Fusion's deepest trick is choosing to *recompute* a value rather than store it. In a backward pass you often need an intermediate from the forward pass. You have two choices: store it during forward (costs HBM, costs a round-trip) or recompute it during backward from inputs you already have in SRAM (costs FLOPs, saves the round-trip). For memory-bound ops, recompute usually wins — the FLOPs are cheap and the bytes are expensive.

This is the load-bearing idea behind flash attention's backward (Ch.11): rather than store the giant N×N attention matrix from the forward pass, it *recomputes* the relevant tiles during backward, keeping K and V resident in SRAM. Fusion and recompute are the same instinct: keep data in fast memory; spend arithmetic to avoid spilling.

### Register pressure is the ceiling

The reason you cannot fuse forever: every live intermediate occupies registers, and registers are a fixed, small budget per SM. Push too much state into one kernel and the compiler *spills* — it parks registers in local memory, which physically lives in HBM. Now your "fused" kernel is doing covert HBM round-trips, and it may also drop occupancy (Ch.15) because fewer programs fit on an SM at once.

The symptoms: a kernel that fused more ops but got *slower*, or one that won't compile. The dials are the block size (smaller blocks hold less state) and `num_stages` (Ch.08 — more pipelining stages buy latency hiding but cost shared memory and registers; too many overflow). When fusion stops paying, register pressure is the first suspect. Ask your AI partner to read the kernel's register usage from the compiler output for your current Triton version — the exact flag rots, the concept does not.

### Fp32 accumulation survives fusion

A subtle correctness rule that fusion makes easy to get wrong: when you fuse an op onto a reduction or a matmul, apply it *while the accumulator is still in high precision*. The matmul tutorial casts to fp16 only *after* the fused activation; the LayerNorm forward computes mean and variance in fp32 even when the input is fp16. If you cast down first and fuse second, you have thrown away the precision the fp32 accumulator existed to protect (Ch.06). Fuse in fp32, cast on the way out.

### Fusion is the producer-consumer pattern in one kernel

```mermaid
sequenceDiagram
    participant HBM
    participant K as Fused kernel (SRAM/regs)
    HBM->>K: tl.load inputs (once)
    Note over K: produce intermediate 1
    Note over K: consume 1, produce 2
    Note over K: consume 2, produce result
    K->>HBM: tl.store result (once)
```

Every fused kernel is a tiny producer-consumer chain where the buffer between stages is a register, not an HBM tensor. The mental test for "should these fuse?" is: *does the consumer run on the same block of data the producer just made, without needing data from other blocks?* If yes, the intermediate can stay in registers and they should fuse. If the consumer needs a globally-reduced value or another block's output, you have hit a boundary from above.

### How much does it actually buy?

A back-of-envelope for a memory-bound pipeline of N pointwise ops over a tensor of S bytes: unfused moves roughly `2·N·S` bytes (read+write per op); fused moves `2·S` (one read, one write). The speedup ceiling is therefore about N×, and you approach it to the degree the op was memory-bound to begin with. LayerNorm's six-ops-to-one is a ~3× traffic cut in practice once you account for weights and the affine params; fused softmax and fused activations land similar. The honest move, every time: measure with `do_bench` (Ch.16) before and after, and confirm the kernel was memory-bound in the first place. Fusion applied to a compute-bound kernel is effort spent where the roofline says it cannot help.

### When *not* to fuse

Fusion is composition, and like all composition it can be overdone:

- **The ops don't share data.** Fusing two unrelated kernels into one just to "save a launch" buys you a launch-overhead saving (microseconds) while complicating the code. Launch overhead matters only for very small, very frequent kernels.
- **The fused kernel spills.** Covered above — if fusion drops occupancy or spills registers, the unfused version may genuinely be faster.
- **`torch.compile` already fused it.** Inductor (Ch.13) auto-fuses many pointwise chains. Check whether the framework already did the work before you hand-write a Triton kernel to do the same thing. Reach for hand-fusion when the compiler *can't* — custom reductions, backward passes, novel ops.

---

## Real-system notes

- **triton tutorials** are the home reference for every fusion shape. `03-matrix-multiplication.py` shows *epilogue fusion* (activation applied to the fp32 accumulator before the cast). `05-layer-norm.py` shows *vertical fusion* (load → mean/var → normalize → affine in one forward pass). `02-fused-softmax.py` shows *horizontal fusion* around the max/sum reductions. Start here.
- **liger-kernel** (LinkedIn) is the productionized form: drop-in fused RMSNorm, LayerNorm, RoPE, SwiGLU, and a fused linear+cross-entropy that famously avoids materializing the full logits tensor. It is the reference for "what does fusion look like when it ships in an LLM training loop," and it leans hard on the recompute-vs-store trade-off to cut memory.
- **unsloth** fuses normalization, RoPE, and MLP activations for fast, low-memory finetuning — the same patterns, tuned for the finetuning regime where memory is the binding constraint.
- **flash-attention** (Dao-AILab) is the most ambitious fusion in the field: QK^T, the softmax, and the ×V multiply are fused into a single kernel so the N×N attention matrix *never* exists in HBM. It is the canonical example of fusion-plus-recompute, and it is the whole subject of Ch.11 — treat this chapter as the warm-up for it.
- The boundary cases — when fusion *can't* happen because of a cross-block reduction — show up most clearly in `05-layer-norm.py`'s backward, which splits into two kernels precisely because the weight/bias gradients are a reduction across all rows. That two-stage pattern is Ch.10.

---

## Common failure cases

*These failures are durable; their fixes evolve fastest — each names the pattern and leaves current specifics to you and your AI partner.*

- **You fused more ops and the kernel got slower.** The fused state overflowed the register budget; the compiler spilled to local memory (which lives in HBM), reintroducing the round-trips you were eliminating and likely dropping occupancy. *Fix: register-pressure budgeting — shrink the block size or `num_stages`, read the compiler's register/spill report, and back off the fusion until it fits.*
- **You cast to fp16 and then fused the activation.** Fusing after the down-cast discards the precision the fp32 accumulator existed to protect, so the fused result is needlessly lossy. *Fix: fuse-in-fp32-cast-on-exit — apply the fused op while the accumulator is still high-precision, then cast on the store (Ch.06, Ch.07).*
- **You tried to fuse across a global reduction.** A normalization that needs a statistic reduced over *all* blocks cannot fuse into one kernel — there is no global barrier inside a Triton grid, so blocks read stale or garbage partials. *Fix: the two-kernel split — reduce in kernel one, apply in kernel two (Ch.10).*
- **You fused two kernels that share no data.** The only saving was launch overhead (microseconds), and you paid for it in a tangled kernel and worse register usage. *Fix: the shared-data test — fuse only ops whose consumer runs on the same block the producer just made.*
- **You hand-fused what the framework already fused.** `torch.compile`/Inductor had already collapsed the pointwise chain, so your Triton kernel reimplemented existing work and may be slower than the auto-fused version. *Fix: profile-the-baseline-first — confirm the framework did *not* fuse it before hand-writing (Ch.13, Ch.16).*
- **You fused onto a compute-bound kernel and saw no speedup.** The heavy kernel was already saturating the tensor cores; the fused tail was never the bottleneck. *Fix: roofline-first — confirm memory-bound before fusing for bandwidth (Ch.15).*

---

## Pair with your agent

A few prompts that work well on this chapter, pointed at your own kernel:

- *"Here's my PyTorch model code. Find the longest chain of memory-bound pointwise/normalization ops that all run on the same tensor, and tell me how many HBM round-trips fusing them into one Triton kernel would eliminate."*
- *"Take this unfused sequence of ops I'm running. Write the single fused Triton kernel — one `tl.load`, all intermediates in registers, one `tl.store` — and walk me through where each PyTorch op landed in the kernel."*
- *"Benchmark my fused kernel against the unfused PyTorch chain with `do_bench`, report the achieved bandwidth for both, and tell me whether the speedup matches the round-trip count we predicted — and if not, check for register spills."*
- *"My fused kernel got slower than the unfused version. Read the compiler's register-usage output for my Triton version and tell me whether I'm spilling, then propose the smallest block-size or `num_stages` change to fix it."*
- *"Show me how Liger-Kernel's fused RMSNorm decides what to recompute in the backward instead of storing it, and translate that recompute-vs-store decision to my own kernel."*

---

## What's next

Fusion gets you a fast forward pass that never spills its intermediates. The moment you want gradients, the picture changes: backward passes introduce *cross-row reductions* — gradients for shared weights are a sum over the whole batch — and concurrent programs writing the same gradient buffer race. Ch.10 covers backward passes and atomics: why LayerNorm's backward splits into two kernels, the locked partial-accumulation scheme that avoids serialized global atomics, and when `tl.atomic_add` is the right tool versus when it silently corrupts your gradients.
