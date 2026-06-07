---
name: triton-kernel-reviewer
description: Use when reviewing Triton kernel design notes, optimization plans, unfinished ideas, or Triton/GPU kernel code against the Triton Programming Course, especially when scope, kernel archetype, chapter relevance, or course-aligned design quality is uncertain.
---

# Triton Kernel Reviewer

## Overview

Review the provided notes and code against the course, but only after reconstructing the author's goal, the workload, the target hardware, the correctness bar, and the kernel archetype. The review must be course-grounded, scope-aware, and evidence-backed.

Core principle: **do not grade a learning vector-add like a production attention kernel, and do not wave through a kernel that will run in a training loop like a throwaway experiment.**

## When To Use

Use this skill for:
- Kernel design notes, optimization plans, benchmark plans, or idea files for Triton kernels.
- Codebases or diffs implementing Triton kernels: elementwise, reductions/normalization, matmul/GEMM, attention, quantized/low-precision, or their PyTorch wrappers and autograd functions.
- Requests like "review this kernel against the course", "is this kernel design good?", "what chapters does this miss?", "check my kernel/wrapper", or "is this production-ready?"

Do not use this skill for ordinary code review with no GPU-kernel concern. Use the normal code-review workflow for that.

## Required Resources

Resolve these paths relative to this `SKILL.md`. Load only what is needed:
- `references/scope-intake.md` - mandatory before review.
- `references/chapter-rubric.md` - mandatory after scope is known; read the relevant chapter rows.
- `references/report-template.md` - mandatory before writing the final report.
- `scripts/suggest-chapters.mjs` - optional helper to seed chapter selection from files; never treat it as authoritative.

## Review Flow

Follow this order: read provided notes, inspect provided code, write the scope ledger, ask or assume explicitly for material unknowns, select up to 6 primary chapters, open those course files, then write the findings-first report.

## Non-Negotiables

1. Read author-provided notes first. If a design note, plan, README, idea file, issue, or benchmark log exists, it defines intent until contradicted.
2. If code is provided, read enough to understand the kernel's grid/launch, block sizes, memory access pattern, masking, accumulation dtype, autotune configs, and the PyTorch wrapper / autograd boundary. At minimum, inspect the `@triton.jit` kernel body, the launch grid, the host-side wrapper, any `triton.autotune` configs, and tests/benchmarks when present. If the provided code is under 500 lines, read all of it. Note unread files in the ledger.
3. Establish and record scope before critique. Include workload, tensor shapes/dtypes, target hardware, archetype, current maturity, and worst plausible mistake (silently-wrong numerics vs merely slow).
4. Ask before reviewing when any material unknown touches the correctness bar, the target hardware, the shape regime, or whether the kernel runs in a real training/inference path. If the author declines, run an assumption-led review that clearly marks unresolved scope and confidence.
5. Read relevant course chapters before citing them. Naming chapters from memory is not enough.
6. Calibrate rigor. Learning kernels still need correct masking and a stop at the right shape, but not full autotuning, multi-GPU portability, or a CI gate. Production library kernels need explicit correctness tests, numerics discipline, autotune coverage, and portability notes.
7. Findings must include evidence, course reference, impact, and suggested fix. In the final report, the Findings section precedes Strengths unless there are no issues.
8. If reference systems are cloned under `references/` (e.g., triton, flash-attention, liger-kernel, unsloth), use them to ground findings with concrete file evidence for the pattern. Do not invent paths for references that are not cloned; describe the pattern from the chapter notes instead.

## Scope Clarification

Before reviewing, create a "clarification ledger" in your working notes and carry it into the final report. If the review is conversational, include a short `Scope I Used` section.

If the author asks for a saved standalone deliverable, write the report to `docs/triton-kernel-review-<slug>.md`. If the review is part of a kernel being built or handed off, write it inside that project, for example `workspace/<project>/triton-kernel-review-<slug>-<date>.md`, with any saved ledger next to it.

When explaining scope calibration during intake, prefer plain-language framing ("learning exercise" vs "one-off speedup" vs "kernel that ships in a training loop") over tier numbers — the author has not read the rubric.

If unclear, ask up to 3 batched questions. Favor questions that determine chapter relevance:
- What operation is this, and what does it replace (PyTorch eager? a library op? cuBLAS)?
- What shapes and dtypes does it actually run on, and on what GPU (Ampere / Hopper / AMD / multiple)?
- Is this a learning kernel, a one-off speedup, or a kernel that will ship in a real training/inference path?
- Which archetype is closest: elementwise/fused-pointwise, reduction/normalization, matmul/GEMM-like, attention-like, or quantized/low-precision?
- What is the worst plausible mistake — silently-wrong numerics, an illegal memory access, or just being slower than the baseline?

Use the answer, or your explicit assumptions if the author declines clarification, as review input. In an assumption-led review:
- Put `Assumption-led review` in `Scope I Used`.
- List the specific unanswered questions that could change severity.
- Avoid `APPROVE FOR CURRENT SCOPE` unless the unresolved questions cannot affect correctness, numerics, or production readiness.

Use `references/scope-intake.md` for the full checklist.

## Fragment / Pre-Design Mode

If the artifact is a short idea, no code, or no implementation plan, treat it as a fragment rather than a full review. Do not run the whole grading rubric. Read Ch.22 and any obvious concept chapter, identify the missing design decisions (shape regime, target hardware, baseline to beat, success metric), and give the author the smallest next step: 3 clarifying questions, a Ch.22 canvas fill-in, or a pointer to the right worked tutorial.

## Chapter Selection

Always start from the author's artifacts and the scope ledger. Use `references/chapter-rubric.md` as the authority for chapter triggers and checks.

Optional helper:

```bash
node .claude/skills/triton-kernel-reviewer/scripts/suggest-chapters.mjs <path> [...]
```

Select up to 6 **primary** chapters — the ones you read in full and write findings against. All other archetype-relevant chapters still appear in the report's Chapter Coverage table with a one-line rationale (reviewed / considered / deferred). The cap is on **depth**, not coverage. If more than 6 chapters look equally central for primary review, treat that as evidence the kernel is doing too much in one launch or the review needs multiple passes; name that as a finding.

Course files live under `course/` and are named by chapter number, for example `course/03-memory-access-masking.md` and `course/22-designing-your-own-kernel.md`. Open the chapter file before citing it in a finding or coverage table.

## Review Standards

Use code-review discipline:
- Report only issues you can ground in the artifacts and course.
- For code findings, cite exact file/line when possible.
- For design-note findings, cite section or heading.
- Do not manufacture issues to prove usefulness.
- Do not hide correctness or numerics gaps under "future work".
- Do not demand autotuning or multi-GPU portability for a one-off learning kernel; instead mark it as "defer until scope changes".
- If the design note and the code disagree about behavior (e.g., the note promises fp32 accumulation but the kernel accumulates in fp16, or the note claims masking but a load has no `mask=`), raise the drift as a HIGH finding (or BLOCKER for a shipping kernel), citing both the note section and the offending file:line.

Severity:
- `BLOCKER`: Cannot proceed safely for the stated scope (e.g., a shipping kernel with an unmasked out-of-bounds load, or silently-wrong numerics).
- `HIGH`: Likely to cause wrong results, an illegal memory access, a race, or a kernel slower than its baseline for no reason.
- `MEDIUM`: Important missing design detail or implementation gap (no autotune key, untested shape regime).
- `LOW`: Useful improvement, clarity issue, or deferred concern.
- `STRENGTH`: Good design worth preserving.

Use `references/report-template.md` for severity and verdict derivation.

## Common Mistakes

| Mistake | Correction |
| --- | --- |
| Reviewing before reading the author's design note or idea file | Read artifacts first, then code, then chapters |
| Applying every performance chapter to a learning kernel | Calibrate by workload / correctness bar / worst-case mistake |
| Skipping Ch.22 because it is "just design" | Use Ch.22 to reconstruct intent and archetype |
| Saying "make it faster" generically | Name the concrete bottleneck and the Ch.16/Ch.17 measurement or change |
| Citing chapters from memory | Open and read relevant chapter sections before citing |
| Treating the script output as the rubric | Script only suggests; the reviewer decides after reading |
| Reporting vague findings | Include evidence, impact, course anchor, and fix |
| Praising speed before verifying correctness | Confirm masking, strides, and numerics (Ch.03, Ch.06, Ch.18) before any speed claim |

## Quick Self-Check

Before final answer:
- [ ] Scope ledger is present, including assumptions and unread code areas.
- [ ] Relevant chapter files were opened before being cited.
- [ ] Fragment mode and the 6-chapter cap were considered.
- [ ] Correctness (masking, strides, numerics) was checked before any performance critique.
- [ ] Verdict follows `references/report-template.md`.
