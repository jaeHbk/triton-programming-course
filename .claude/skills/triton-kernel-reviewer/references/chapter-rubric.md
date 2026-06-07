# Chapter Review Rubric

Use this after scope is known. Read relevant `course/*.md` files before citing them.

## Chapter Trigger Matrix

| Chapter | Trigger In Artifacts | Check For |
| --- | --- | --- |
| Ch.01 Your First Kernel | first `@triton.jit`, `tl.load`/`tl.store`, `program_id` | Is the per-program element range computed correctly? Is the launch grid right? |
| Ch.02 The Program Model | grid, `num_programs`, `cdiv`, block decomposition | Is the iteration space partitioned correctly? Does the grid cover all elements without overlap? |
| Ch.03 Memory Access & Masking | `mask=`, offsets, strides, boundary | Are all loads/stores masked at the tail? Are strides read from the tensor, not assumed contiguous? |
| Ch.04 The Compiler Contract | `tl.constexpr`, recompilation, `num_warps`/`num_stages` | Is the constexpr set deliberate? Will this recompile per shape and thrash the cache? |
| Ch.05 Reductions & Softmax | `tl.sum`/`tl.max`, axis, softmax, row reduction | Is the reduction axis right? Is softmax max-subtracted? Is the row fused into one pass? |
| Ch.06 Numerics & Dtypes | fp16/bf16/fp32, accumulator, `allow_tf32`, epsilon | Is accumulation in fp32? Is epsilon placed correctly? Are casts intentional, not accidental? |
| Ch.07 Matrix Multiplication | `tl.dot`, BLOCK_M/N/K, K-loop, group-M | Is the K-tail masked? Is the accumulator fp32? Is there L2-reuse grouping of program ids? |
| Ch.08 Autotuning & Pipelining | `triton.autotune`, `triton.Config`, `key=`, `num_stages` | Is the autotune `key` the set of shapes that change perf? Are configs covering the real regime? |
| Ch.09 Kernel Fusion | fused elementwise/norm/activation, HBM traffic | Is the fusion cutting real HBM round-trips, or just adding register pressure? |
| Ch.10 Backward Passes & Atomics | backward, `tl.atomic_add`, gradient reduction, lock | Are weight-gradient reductions correct across the batch? Are races avoided (atomics or two-pass)? |
| Ch.11 Fused Attention | attention, online softmax, running max/sum, causal | Is the running-max rescale correct? Is the N×N matrix never materialized? Is causal masking right? |
| Ch.12 PyTorch Integration | `autograd.Function`, `.contiguous()`, `.stride()`, wrapper | Is the wrapper checking device/dtype/contiguity? Does backward return correct grads? |
| Ch.13 torch.compile & Ecosystem | `torch.compile`, Inductor, `torch.library`, custom op | Does the kernel compose with compile/autograd? Is it registered so the graph can see it? |
| Ch.14 Kernel Libraries As Units | Liger, unsloth, xformers, reusable kernel | Should this be a library adoption instead of a rewrite? Is the kernel packaged for reuse? |
| Ch.15 GPU Execution Model | SM, warp, occupancy, registers, SRAM, HBM | Does block size fit registers/SRAM? Is occupancy reasonable? Is the access pattern coalesced? |
| Ch.16 Profiling & Benchmarking | `do_bench`, GB/s, TFLOP/s, Nsight, warmup | Is there a benchmark with warmup? Is the bottleneck measured before tuning? |
| Ch.17 Optimization Strategy | bottleneck, memory- vs compute-bound, block size | Is the kernel optimized against the *measured* bottleneck, not a guess? Roofline-aware? |
| Ch.18 Correctness & Debugging | `allclose`, `TRITON_INTERPRET`, `device_print`, NaN | Is there an `allclose` test against a reference? Are edge-case shapes/dtypes covered? |
| Ch.19 Portability & Operations | ROCm, Hopper/Ampere/Blackwell, version pin, CI | Will tuned configs survive a hardware change? Are triton/torch versions pinned? Is there a CI gate? |
| Ch.20 Advanced HW Features | TMA, fp8, persistent, warp specialization, block-scaled | Is the advanced feature actually needed for this hardware/regime, or premature? |
| Ch.21 The Evolving Frontier | MLIR, Gluon, multi-backend, upstream | Is the kernel relying on bleeding-edge APIs that may move? Is there a stable fallback? |
| Ch.22 Design Canvas | overall idea, design note, kernel spec | Are operation, shape regime, target hardware, baseline, success metric, and worst-case mistake explicit? |

## Chapter Selection Guard

Pick the smallest set of chapters that can explain the real risks, normally 3-6 chapters. This cap governs primary (deep-reviewed) chapters only — the report's Chapter Coverage table should still list every chapter the archetype rubric flagged as relevant, even if they were deferred. If more than 6 chapters look central as primary, do not review against the entire course in one pass. Flag the kernel as doing too much in one launch, split the review by concern, or ask which slice matters most.

## Scope-Aware Expectations

### Learning Kernel
Must have:
- One concrete operation.
- Correct masking and a correct launch grid.
- A clear next experiment.

Should not be forced to have:
- Autotuning, multi-GPU portability, CI gates, fp8/TMA.

### One-Off Speedup
Must have:
- Correct results (`allclose` against a reference).
- fp32 accumulation where numerics demand it.
- A benchmark showing it beats the baseline it claims to replace.

Should defer:
- Full autotune coverage, portability to other vendors, packaging.

### Reusable / Internal Kernel
Must have:
- Correctness tests across the real shape/dtype regime.
- An autotune `key` covering the shapes that change performance.
- A PyTorch wrapper that checks device/dtype/contiguity.
- A benchmark vs the baseline and the bottleneck identified.

### Shipping (Training/Inference Path) Kernel
Must have:
- Correctness tests including edge shapes (non-power-of-2, non-contiguous, large) and NaN/inf behavior.
- Numerics discipline (fp32 accumulation, stable softmax/online-softmax).
- Autotune coverage + cache behavior understood across target hardware.
- Backward pass correct and gradient-checked when used in training.
- Portability notes / version pins and a CI gate (Ch.19).

## Chapter Review Questions

Use these when writing findings.

### Foundations: Ch.01-Ch.04
- Does every program compute a correct, non-overlapping range of the iteration space?
- Is every load/store at a boundary masked, with a sane `other=` default?
- Are strides read from the tensor rather than assuming contiguity?
- Is the constexpr set deliberate, and will recompilation thrash the cache?

### Core Kernels: Ch.05-Ch.08
- Is the reduction axis and the fused-pass structure correct?
- Is softmax numerically stable (max subtracted)?
- Is matmul accumulated in fp32 with a masked K-tail?
- Does the autotune `key` capture the shapes that actually change performance?

### Composition: Ch.09-Ch.11
- Does fusion cut real HBM traffic rather than just adding register pressure?
- Are backward reductions race-free (atomics or two-pass) and numerically correct?
- Is attention's online-softmax rescale correct, and is the N×N matrix never materialized?

### The Boundary: Ch.12-Ch.14
- Does the wrapper validate device, dtype, and contiguity?
- Does backward return correct gradients for every input that needs one?
- Does the kernel compose with `torch.compile`/autograd, or should it adopt a library kernel?

### Performance: Ch.15-Ch.17
- Does block size fit the register/SRAM budget without killing occupancy?
- Is access coalesced?
- Was the bottleneck measured (memory- vs compute-bound) before optimizing?

### Quality & Ops: Ch.18-Ch.19
- Is there an `allclose` test against a trusted reference, including edge shapes?
- Will autotuned configs survive a hardware change?
- Are triton/torch versions pinned and is there a CI gate?

### Frontier: Ch.20-Ch.21
- Is each advanced hardware feature actually needed for the target GPU and regime?
- Does the kernel depend on APIs likely to move, without a stable fallback?

## Cross-Cutting Design Lenses

Use these lenses after chapter selection so the review catches failure modes that do not live neatly in one chapter.

| Lens | Ask | Usual Chapter Anchors |
| --- | --- | --- |
| Correctness-before-speed | Is there a reference comparison before any speed claim? | Ch.06, Ch.18, Ch.16 |
| Memory safety | Which loads/stores can go out of bounds, and what masks them? | Ch.03, Ch.07, Ch.18 |
| Numerics envelope | Where can precision silently degrade? | Ch.05, Ch.06, Ch.11 |
| Bottleneck discipline | What is the measured bottleneck, and does the optimization target it? | Ch.15, Ch.16, Ch.17 |
| Recompilation cost | What forces a recompile, and does it thrash the cache at runtime? | Ch.04, Ch.08 |
| Portability | Will tuned configs and advanced features survive a hardware change? | Ch.19, Ch.20, Ch.21 |

Failure-mode quick map:
- Wrong results: Ch.03 (masking/strides) plus Ch.06 (numerics) plus Ch.18 (no reference test).
- Illegal memory access: Ch.03 plus Ch.07 (K-tail) plus Ch.18.
- Slower than baseline: Ch.16 (no measurement) plus Ch.17 (wrong target) plus Ch.15 (occupancy/coalescing).
- Cache thrash / slow first call: Ch.04 plus Ch.08.
- Race in backward: Ch.10 plus Ch.18.
- Breaks on new GPU: Ch.19 plus Ch.20.

## Finding Construction

Every problem finding must include:
- Evidence: design-note section, code path, or observed omission.
- Course anchor: chapter and concept.
- Scope calibration: why it matters for this tier.
- Impact: concrete failure mode (wrong result, illegal access, slow, cache thrash).
- Fix: smallest change appropriate for current scope.

Every strength must include:
- What to preserve.
- Why it fits the course.
- What could break it later (a hardware change, a new shape regime).
