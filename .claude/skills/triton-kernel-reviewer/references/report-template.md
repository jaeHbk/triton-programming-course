# Report Template

Use this structure for final reviews. Keep it findings-first unless there are no issues.

Saved reports:
- Standalone deliverable requested by the author: `docs/triton-kernel-review-<slug>.md`.
- Project-bound review for something being built or handed off: `workspace/<project>/triton-kernel-review.md`.
- Conversation-only review: no file required; include `Scope I Used` in the reply.

```markdown
## Scope I Used

- Artifacts reviewed: <notes/code paths or descriptions>
- Inferred/confirmed goal: <one sentence: what op, what baseline it beats>
- Current scope tier: <learning kernel | one-off speedup | reusable/internal kernel | shipping kernel | high-impact/irreversible>
- Archetype: <elementwise | reduction/normalization | matmul/GEMM | attention | quantized | hybrid>
- Shapes/dtypes/hardware: <what it runs on>
- Worst plausible mistake: <silently-wrong numerics | illegal memory access | just slow>
- Clarification ledger: <confirmed/inferred/assumed fields, or path if saved>
- Assumption-led review: <yes/no; if yes, list unanswered questions that could change severity>
- Review confidence: <high | medium | low, with why>

## Verdict

<APPROVE FOR CURRENT SCOPE | APPROVE WITH CHANGES | NEEDS REVISION | BLOCKED BY MISSING SCOPE | NOT READY TO SHIP>

One-sentence reason.

## Findings

### BLOCKER

1. **<title>**
   - Evidence: `<file:line>` or `<note section>`
   - Course anchor: Ch.NN, <concept>
   - Impact: <concrete failure mode — wrong result, illegal access, race, regression>
   - Fix: <smallest appropriate change>

### HIGH

...

### MEDIUM

...

### LOW

...

## Strengths To Preserve

- **<title>**: <why this design is good, which chapter it aligns with, and what could break it later>

## Chapter Coverage

| Chapter | Reviewed? | Why / why not | Result |
| --- | --- | --- | --- |
| Ch.03 | yes | loads at the tail | missing mask on final block |
| Ch.08 | no | one-off speedup, single shape | defer autotuning |

## Suggested Next Step

<one to three concrete next actions, calibrated to scope — e.g. "add an allclose test for S not a multiple of BLOCK_S", "run do_bench and report GB/s vs eager">
```

## Severity Rules

Use `BLOCKER` when:
- The kernel cannot be reviewed honestly because scope is missing and assumptions would change the verdict.
- The author declined clarification and unknown correctness bar / hardware / run-context could change readiness severity.
- A shipping kernel has an unmasked out-of-bounds access, a race in an atomic accumulation, or silently-wrong numerics.
- The kernel produces wrong results on a shape it claims to support.
- The design note claims it is ready to ship while lacking correctness tests, fp32 accumulation, or gradient checks where required.

Use `HIGH` when:
- The kernel can silently produce a wrong result (wrong strides, missing mask, fp16 accumulation where fp32 is needed).
- The launch grid can leave elements uncomputed or double-computed.
- There is a race in a backward/atomic accumulation.
- The kernel is slower than the baseline it claims to replace, with no measurement explaining why.

Use `MEDIUM` when:
- Design is underspecified but not immediately wrong (no autotune `key`, untested shape regime).
- Missing benchmarks/tests make quality hard to prove.
- A chapter concept applies but can be deferred for V0 with explicit tracking.

Use `LOW` when:
- Naming, organization, or documentation would improve clarity.
- The issue is future-facing (portability to another vendor) and not needed for current scope.

Use `STRENGTH` when:
- The kernel chooses a simpler correct pattern over a fancy one for its scope.
- It defers an advanced concern (fp8, TMA) for a good reason.
- It masks defensively, accumulates in fp32, validates inputs at the wrapper, or ships an `allclose` test.

## Verdict Derivation

Use the first matching rule:

| Findings | Verdict | Notes |
| --- | --- | --- |
| Scope is missing and assumptions would change severity | `BLOCKED BY MISSING SCOPE` | Ask for the missing decision before a real approval-style review |
| Any `BLOCKER` in a shipping, high-impact, or irreversible scope | `NOT READY TO SHIP` | Includes wrong gradients, races under load, silent numerics corruption |
| Any other `BLOCKER` | `NEEDS REVISION` | The kernel can continue as a draft but not as an approved design |
| No blockers, at least one `HIGH` | `NEEDS REVISION` | High findings are current-scope problems, not polish |
| Only `MEDIUM` or `LOW` findings | `APPROVE WITH CHANGES` | The direction is acceptable if tracked fixes are made |
| No problem findings | `APPROVE FOR CURRENT SCOPE` | This is not approval for a broader future scope |

If the review is assumption-led, do not use `APPROVE FOR CURRENT SCOPE` unless the unresolved questions cannot affect correctness, numerics, memory safety, or readiness to ship.

## Review Style

- Be direct and useful.
- Do not bury serious findings after praise. Verify correctness before discussing speed.
- Do not use vague warnings like "make it faster". Name the bottleneck, the measurement, and the change.
- Do not recommend a rewrite when adopting a library kernel (Ch.14) is the better call — say so.
- When a concern is out of scope, say "defer until <scope change>" rather than pretending it is required now.
