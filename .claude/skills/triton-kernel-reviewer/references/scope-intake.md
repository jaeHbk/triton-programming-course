# Scope Intake Rubric

Use this before writing any review. The goal is to prevent two failures: under-reviewing a kernel that will ship in a real training/inference path, and over-reviewing a learning exercise.

## Context Inventory

Check what the author provided:
- Design note, README, benchmark log, issue, plan, or idea file.
- Kernel code, diff, prototype, the PyTorch wrapper, autograd function, autotune configs, tests, benchmarks.
- Explicit target: review the design only, code only, both, or readiness to ship.

If artifacts are named but missing, ask for them or state that the review is partial.

For code review scope, read the `@triton.jit` kernel body, the launch grid, the host-side wrapper / autograd function, any `triton.autotune` configs, and tests/benchmarks when present. If the provided code is under 500 lines, read all of it. Record unread areas in the ledger.

## Fragment / Pre-Design Detection

Use fragment mode when the artifact is a short idea, loose notes, or a 1-2 paragraph concept with no concrete operation, shape regime, target hardware, success metric, or implementation plan.

Fragment mode output should:
- Name the likely archetype and scope tier.
- Avoid a full severity ladder unless there is an obvious high-risk claim.
- Ask up to 3 clarifying questions or provide a Ch.22 mini-canvas.
- Point at the right worked tutorial (e.g. `02-fused-softmax.py` for a normalization kernel) as the next step.

## Clarification Ledger

Record these fields before critique. Mark each field as `confirmed`, `inferred`, `assumed`, or `unknown`.

| Field | Required Question | Examples |
| --- | --- | --- |
| Operation | What op does the kernel compute? | "fused RMSNorm", not "a fast kernel" |
| Goal | What outcome matters? | lower latency, less memory, fewer HBM passes |
| Baseline | What does it replace? | PyTorch eager, a library op, cuBLAS, torch.compile |
| Shapes/dtypes | What does it actually run on? | (B, S, H) bf16; non-power-of-2 sequence lengths |
| Hardware | Which GPU(s)? | A100 (Ampere), H100 (Hopper), MI300 (ROCm), multiple |
| Maturity | What stage is this? | sketch, prototype, one-off speedup, reusable kernel, shipping |
| Correctness bar | How exact must it be? | bit-exact, `allclose` rtol=1e-2, training-stable |
| Worst-case mistake | What can go wrong? | silently-wrong numerics, illegal memory access, just slow |
| Autonomy of use | Where does it run? | a notebook, an offline batch job, a live training loop, inference serving |
| Archetype | Which Ch.22 lens fits? | elementwise/fused-pointwise, reduction/normalization, matmul/GEMM, attention, quantized |
| Success criteria | How is "good" measured? | GB/s, TFLOP/s, % of peak, memory saved, wall-clock vs baseline |
| Non-goals | What should not be built yet? | no fp8 in V0, no multi-vendor portability |

Ledger rules:
- Prefer facts discovered in provided notes/code over author questions.
- Ask the author for decisions, preferences, and the correctness bar that cannot be discovered.
- Treat `unknown` correctness bar, target hardware, shape regime, or run-context as material if the kernel uses atomics, low precision, or runs in a real training/inference path.
- Do not silently upgrade or downgrade the scope tier to make the review easier.
- Carry the ledger into the final report so the review can be audited later.

## Scope Tiers

Use the strictest matching tier.

### Tier 0: Learning Kernel
- Run in a notebook or script, no downstream consumer.
- Main risk is misunderstanding the model (grid, masking, the block abstraction).
- Review mainly Ch.01-Ch.04 plus whatever concept appears.
- Avoid demanding autotuning or portability. Suggest tiny experiments and a `do_bench`.

### Tier 1: One-Off Speedup
- Replaces a specific op in the author's own code, reversible, single GPU.
- Main risk is wrong results or being slower than the baseline it claims to beat.
- Review Ch.02-Ch.07 as relevant, plus Ch.16 (measure) and Ch.18 (verify).
- Require an `allclose` test and a benchmark vs the baseline. Mention portability only as future work.

### Tier 2: Reusable / Internal Kernel
- Used by teammates or across several call sites, several shapes/dtypes.
- Main risk is wrong results on an untested shape, cache thrash, or silent numerics drift.
- Review Ch.03-Ch.08, Ch.12, Ch.16-Ch.18, and Ch.19 where hardware varies.
- Require correctness tests across the regime, an autotune `key`, a validating wrapper, and a benchmark.

### Tier 3: Shipping Kernel (Training/Inference Path)
- Runs in a real training run or serving path; bad output corrupts a model or a response.
- Main risk is silently-wrong gradients/numerics, illegal memory access under load, or a regression on new hardware.
- Review Ch.02-Ch.19. Add Ch.20-Ch.21 if it uses advanced HW features or bleeding-edge APIs.
- Require edge-shape correctness tests, numerics discipline, gradient checks if used in training, autotune coverage, portability notes/version pins, and a CI gate.

### Tier 4: High-Impact / Irreversible
- Kernels whose wrong output is hard to detect and expensive to undo: training-loop kernels that silently degrade a long run, quantization kernels feeding production inference, anything with atomics under heavy concurrency.
- Main risk is irreversible, hard-to-detect corruption.
- Require gradient checks, deterministic reference comparisons, NaN/inf guards, and a documented rollback to a known-good kernel or the eager baseline.
- If these are missing, use `NOT READY TO SHIP` or `BLOCKER`.

## Archetype Mapping

| Archetype | Load-bearing chapters |
| --- | --- |
| Elementwise / fused-pointwise | Ch.01-Ch.04, Ch.09, Ch.12, Ch.16-Ch.17 |
| Reduction / normalization | Ch.01-Ch.06, Ch.10, Ch.12, Ch.16-Ch.18 |
| Matmul / GEMM-like | Ch.01-Ch.04, Ch.06-Ch.08, Ch.15-Ch.17, Ch.20 |
| Attention-like | Ch.05-Ch.08, Ch.11, Ch.15-Ch.18, Ch.20 |
| Quantized / low-precision | Ch.06, Ch.07, Ch.17, Ch.20 |

## Clarifying Question Gate

Ask up to 3 questions when any material unknown touches the correctness bar, the target hardware, the shape regime, or whether the kernel ships. These are the usual triggers:
- Learning exercise vs shipping kernel.
- Single GPU vs multiple vendors/generations.
- Whether the kernel uses atomics, low precision, or a backward pass.
- Whether it runs in a real training loop or inference path.
- Whether the author wants conceptual feedback or readiness-to-ship review.

Question format:

```markdown
Before I review, I need to calibrate scope so I do not over- or under-grade this:
1. <operation / baseline / success-metric question>
2. <correctness-bar / hardware question>
3. <archetype or target-stage question>
```

If the author refuses clarification, proceed only as an assumption-led review:
- State `Assumption-led review` in the scope section.
- List the refused or unanswered questions.
- Use the highest reasonable tier implied by the artifacts for kernels with atomics, low precision, backward passes, or a training/inference consumer.
- Lower the confidence if a different answer would change the verdict.
- Prefer `BLOCKED BY MISSING SCOPE` when the unknowns make the review impossible to calibrate.
