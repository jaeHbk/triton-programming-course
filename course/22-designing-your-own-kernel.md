# Chapter 22 — Designing your own kernel

You have read twenty-one chapters. This one is not another. It is a design canvas — a way to translate everything from Ch.01 through Ch.21 into the specific shape of *your* kernel. Lead with intent, not architecture: what operation, what shapes and dtypes, what hardware, which bound you live under, the baseline you must beat, the metric you measure, and the worst-case mistake. Once intent is crisp, the kernel is mostly a matter of picking which earlier-chapter techniques are load-bearing and which can wait.

Tutorials usually have everyone write the same vector-add. That is useful for grading; it is not useful for taste, ownership, or shipping a kernel you actually need. GPU kernels are broad — fused norms, custom attention variants, quantized matmuls, sparse scatter-gather, op-specific epilogues, things that do not have a category yet. The course gave you the building blocks; this chapter helps you decide which of them your kernel actually needs.

The other thing this chapter does deliberately: it stops writing kernels. Every prior chapter has been a map; this one is a compass. The smallest credible first version has a correct reference, one block shape, a `mask=` on every ragged load, fp32 accumulation where it matters, and one number from `do_bench`. The kernel will come from your conversations with your AI partner, against your problem.

---

## The concept

### The whole system in one frame

```mermaid
flowchart TD
    Op["Your operation"] --> First["First kernel: load/compute/store (Ch.01)"]
    First --> Model["Block-SPMD program model (Ch.02)"]
    Model --> Mask["Memory access and masking (Ch.03)"]
    Model --> Contract["The compiler contract: constexpr, recompile (Ch.04)"]
    Op --> Reduce["Reductions and softmax (Ch.05)"]
    Op --> Matmul["Tiled matmul and tl.dot (Ch.07)"]
    Reduce --> Numerics["Numerics and dtypes: fp32 accum (Ch.06)"]
    Matmul --> Numerics
    Contract --> Autotune["Autotuning and pipelining (Ch.08)"]
    Mask --> Fusion["Kernel fusion (Ch.09)"]
    Reduce --> Fusion
    Matmul --> Backward["Backward passes and atomics (Ch.10)"]
    Reduce --> Attn["Fused attention: online softmax (Ch.11)"]
    Matmul --> Attn
    Backward --> Torch["PyTorch integration: autograd.Function (Ch.12)"]
    Fusion --> Torch
    Torch --> Compile["torch.compile and Inductor (Ch.13)"]
    Torch --> Libs["Kernel libraries as units (Ch.14)"]
    Autotune --> Exec["GPU execution model: SMs, warps, occupancy (Ch.15)"]
    Exec --> Profile["Profiling and benchmarking: roofline (Ch.16)"]
    Profile --> Optim["Optimization strategy: find the one limiter (Ch.17)"]
    Optim --> Debug["Correctness and debugging (Ch.18)"]
    Optim --> Port["Portability and operations (Ch.19)"]
    Autotune --> HW["Advanced HW: TMA, fp8, persistent, warp-spec (Ch.20)"]
    HW --> Frontier["Frontier: MLIR, multi-backend, Gluon (Ch.21)"]
    Debug -.->|correctness gates every speed claim| Optim
    Profile -.->|measure before you tune| Optim
```

Read it as a checklist of *what could be load-bearing*, not a blueprint of *what must be present*. Your first kernel will use maybe five of these boxes — the program model, masking, the compiler contract, one core pattern (reduction, matmul, or elementwise), and a `do_bench` number. Most of the rest are layers you add when the workload justifies them. Ch.16 and Ch.17 are the spine that tells you *whether* the next box is worth adding; Ch.18 is the gate that says a fast kernel is worthless until it is a correct one; Ch.20 and Ch.21 are the hardware-specific frontier you reach for only when the roofline says the plain kernel has run out of room.

If you can name every box and explain to a colleague what it does, you are ready to build.

### Intent first — the kernel canvas

Before any block-size decision, answer these. None of the questions in this canvas is about *how*; all of them are about *what* and *why*.

- **Operation.** In one sentence, what does the kernel compute? *"Fused RMSNorm followed by a SwiGLU gate, in one pass"* is an operation. *"A fast kernel"* is not.
- **Shapes, dtypes, regimes.** What are the real tensor shapes — and are they fixed, or do they vary at runtime? bf16 in, fp32 accumulate, fp16 out? Is the hot shape a tall-skinny reduction, a square GEMM, a long-sequence attention? The regime decides the whole design (Ch.04: shapes that vary trigger recompilation; Ch.06: dtypes decide your accumulator).
- **Target hardware.** Ampere (A100), Hopper (H100), Blackwell, or AMD CDNA? This is not cosmetic. TMA and warp specialization need Hopper+ capability gates (Ch.20); fp8 needs capability ≥ 9; block-scaled MXFP matmul needs 5th-gen tensor cores or AMD CDNA4. If you cannot name the GPU, you cannot name the features.
- **Memory-bound or compute-bound.** Compute arithmetic intensity and place it on the roofline (Ch.16). This single answer decides which *family* of optimization is even relevant: memory-bound favors fusion and coalescing (Ch.03, Ch.09); compute-bound favors `tl.dot`, tiling, and pipelining (Ch.07, Ch.08). Pull the wrong family's lever and you waste an afternoon (Ch.17).
- **Baseline to beat.** What are you measuring against? PyTorch eager? A `torch.compile`/Inductor kernel (Ch.13)? cuBLAS/`CublasLt` for a GEMM? An existing library kernel from liger-kernel or flash-attention (Ch.14)? If the baseline is already at peak, the honest answer may be *don't write the kernel* (Ch.17).
- **Success metric.** GB/s for a memory-bound kernel, TFLOP/s for a compute-bound one, % of peak or % of cuBLAS, memory saved (the real win for fused training kernels), or end-to-end wall-clock. Pick the number before you start so you cannot move the goalposts later.
- **Worst-case mistake.** What is the worst plausible thing the kernel does? *"It's 10% slower than I hoped"* is recoverable; *"it silently returns wrong numbers on non-multiple shapes because I dropped a mask"* (Ch.03) or *"it overflows to NaN because I forgot the max-subtraction in softmax"* (Ch.05) corrupts a training run for hours before anyone notices. The answer here decides how much of Ch.18 you front-load.

Seven questions, ten minutes of writing. If any are vague, the design decisions that follow will be vague too. If they are all crisp, the kernel mostly composes itself.

### The technique canvas — walk through this with your agent

Once intent is locked, sit down with your AI partner and walk through these together. Each item points at the chapter that has the full treatment; the agent can read those alongside you. The goal is not to answer every question now — it is to know which techniques you have decided on and which you have deferred.

- **Program model and launch (Ch.02).** What does one program instance compute? What is the grid — 1D over elements, 2D over output tiles, or a fixed persistent grid capped at the SM count (Ch.20)? What is `tl.program_id` indexing into?
- **Masking and strides (Ch.03).** Every ragged load and store needs a `mask=`; every multi-dim access needs the right strides. This is the difference between a correct kernel and an illegal memory access. Decide it once, at the start.
- **The compiler contract (Ch.04).** Which arguments are `tl.constexpr`? What triggers recompilation? Are `BLOCK_SIZE`, `num_warps`, `num_stages` fixed or autotuned?
- **Reduction shape (Ch.05).** Is there a reduction (sum, max, mean, softmax)? Does the reduced axis fit in one block, or must you loop and carry running state (the online-softmax pattern)?
- **Numerics (Ch.06).** What dtype do you accumulate in? fp32 is almost always the answer even when inputs and outputs are bf16/fp16. Where do you cast down? Where can a sum overflow?
- **Matmul core (Ch.07).** Is there a `tl.dot`? What are the tile dimensions `BLOCK_M/N/K`? Is the K-loop tiled with fp32 accumulation? Do you need `GROUP_SIZE_M` L2 swizzling?
- **Autotuning (Ch.08).** What is the config space — block sizes, `num_warps ∈ [4,8]`, `num_stages ∈ [2,3,4]`? What is the `key=` that picks the config? Will `num_stages` too deep fail to compile on a small-SMEM GPU?
- **Fusion boundaries (Ch.09).** Which adjacent ops can collapse into one kernel so the intermediate never leaves SRAM? Every kernel boundary is an HBM round-trip.
- **Backward and atomics (Ch.10).** Does the kernel need a gradient? Are there scatter writes that need `tl.atomic_add` to avoid races? This is where silent correctness bugs hide.
- **Attention specifics (Ch.11).** If it is attention-like: online softmax with running max and sum, fp32 `acc`, causal masking via a `STAGE`, `exp2` scaling for speed. Forget the max-subtraction and you get NaN.
- **The PyTorch boundary (Ch.12, Ch.13).** Does it wrap in an `autograd.Function`? Does `torch.compile` already generate something competitive you should beat before hand-rolling?
- **Library reuse (Ch.14).** Before writing anything: does liger-kernel, flash-attention, or unsloth already ship this kernel for your exact shape? The cheapest kernel is the one you import.
- **Execution model and profiling (Ch.15, Ch.16, Ch.17).** What is your occupancy? Where is the roofline ceiling? What is the *one* limiter, and which single lever do you pull next?
- **Correctness gate (Ch.18).** What is your reference? `torch.allclose` against PyTorch eager across *ragged* shapes, plus `TRITON_INTERPRET=1` for CPU-side logic checks, *before* any speed number is trusted.
- **Portability and ops (Ch.19).** Does it need to run on more than one GPU generation? What is your autotune-cache and version-pinning story?
- **Advanced hardware (Ch.20).** Only if the roofline demands it: TMA bulk async loads (Hopper+, needs a global allocator), persistent kernels, warp specialization, fp8/block-scaled matmul. These are capability-gated and often experimental — pin a Triton version.
- **The frontier (Ch.21).** MLIR multi-backend reality, Gluon's lower-level layout control, and the fact that `torch.compile`'s Inductor emits Triton — context for where the language is heading.

You do not need answers to all of these. You need to know which ones you have decided, which you have deferred, and which you have not even thought about. The agent reading this with you can walk you through any of them in depth on demand.

### Choose an archetype

Five archetypes recur across production Triton kernels. Pick the one closest to your operation; the chapters that are load-bearing for that archetype, and the reference repo to study, are listed alongside.

- **Elementwise / fused-pointwise** — a chain of pointwise ops collapsed into one pass (activations, gating, residual adds, RoPE). Almost always **memory-bound**, so the win is fusion and coalescing, not arithmetic. Load-bearing: first kernel (Ch.01), masking (Ch.03), fusion (Ch.09), PyTorch integration (Ch.12), profiling and optimization (Ch.16–17). The strong home reference is **liger-kernel** (RoPE, SwiGLU) and **unsloth**; the triton `01-vector-add.py` tutorial is the seed.
- **Reduction / normalization** — softmax, LayerNorm, RMSNorm, cross-entropy. A reduction across an axis, often fused with the elementwise work around it; memory-bound, with numerics that bite (max-subtraction, fp32 sums). Load-bearing: reductions and softmax (Ch.05), numerics (Ch.06), masking (Ch.03), backward and atomics (Ch.10), correctness (Ch.18). The strong home reference is **liger-kernel** (fused RMSNorm and linear+cross-entropy); the triton `02-fused-softmax.py` and `05-layer-norm.py` tutorials.
- **Matmul / GEMM-like** — a `tl.dot` at the core, possibly with a custom epilogue the vendor library cannot do. **Compute-bound**: the game is feeding the tensor cores. Load-bearing: matmul tiling (Ch.07), numerics with fp32 accumulation (Ch.06), autotuning and pipelining (Ch.08), execution model and roofline (Ch.15–17), advanced HW for TMA and persistent grids (Ch.20). The strong home reference is the **triton tutorials** — `03-matrix-multiplication.py`, `08-grouped-gemm.py`, `09-persistent-matmul.py`.
- **Attention-like** — online softmax over K/V blocks, fp32 accumulator, causal masking, no materialized N×N matrix. The canonical compute-bound fusion. Load-bearing: reductions and softmax (Ch.05–06), matmul (Ch.07–08), fused attention (Ch.11), execution and profiling (Ch.15–18), advanced HW for fp8 and warp specialization (Ch.20). The strong home reference is **flash-attention** (Tri Dao) and the triton `06-fused-attention.py` tutorial.
- **Quantized / low-precision** — fp8 matmul, block-scaled MXFP4/MXFP8, 4-bit weight paths for finetuning. Compute-bound with heavy scaling machinery and hard hardware gates. Load-bearing: numerics (Ch.06), matmul (Ch.07), optimization (Ch.17), advanced HW — `tl.dot_scaled`, 5th-gen tensor cores or AMD CDNA4, PTX 8.7+ (Ch.20). The strong home reference is the triton `10-block-scaled-matmul.py` tutorial and **unsloth**'s QLoRA quantized paths.

These are lenses, not required builds. Most real kernels blend two — an attention kernel with an fp8 quantized inner dot, a reduction fused onto the epilogue of a GEMM. Pick the closer of the two and let the second come in as you outgrow the first.

### The skeleton your kernel grows from

Almost every kernel you design starts from the same five-line skeleton, regardless of archetype. The archetype only changes what happens between the load and the store.

```python
import triton
import triton.language as tl

# The shape of the contract, not your final kernel.
@triton.jit
def your_kernel(x_ptr, out_ptr, n_elements,
                BLOCK_SIZE: tl.constexpr):     # Ch.04: constexpr → compile-time
    pid = tl.program_id(axis=0)                # Ch.02: which program am I?
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements                   # Ch.03: never load past the edge
    x = tl.load(x_ptr + offs, mask=mask, other=0.0)
    # --- archetype-specific middle ---
    #   elementwise : out = f(x)
    #   reduction   : acc = tl.sum(x, axis=...) / tl.max(...), fp32 (Ch.05/06)
    #   matmul      : acc = tl.dot(a, b, acc) over a K-loop (Ch.07)
    #   attention   : online-softmax rescale of running max/sum/acc (Ch.11)
    out = x                                    # placeholder
    tl.store(out_ptr + offs, out, mask=mask)   # Ch.03: masked store too
```

When the design pressure grows, the canvas tells you exactly where the next layer attaches: wrap `@triton.autotune` around it with a config space and a `key=` (Ch.08); promote the launch to a 2D or persistent `grid=(...,)` (Ch.02, Ch.20); wrap the call in an `autograd.Function` so PyTorch can backprop through it (Ch.12). The skeleton never disappears — it is the same load/compute/store round-trip from Ch.01, with more between the load and the store.

---

## Final thought

The point of the course was never to make you memorize `tl.*` signatures that change between releases, or to reproduce someone else's kernel line for line. It was to give you a system map. Once you can name the block-SPMD model, the mask, the stride, the constexpr contract, the reduction, the fp32 accumulator, the tile, the autotune key, the fusion boundary, the atomic, the online-softmax rescale, the autograd wrapper, the roofline, the one limiter, the correctness gate, and the hardware capability that unlocks the frontier features, you can design your own kernel with much better instincts — and your agent can fill in the current API details, the autotune knobs that matter on your GPU, and the benchmark number from your hardware.

Go write a kernel that needs to exist. Measure it, prove it correct, and stop when you hit the roofline. The agent reading this with you is ready when you are.
