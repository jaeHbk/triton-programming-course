# Triton Programming Course — Use Your Agent to Learn Triton

A 22-chapter skeleton course on how to write, optimize, and ship **Triton** GPU kernels — written to be read with your own AI partner at your side. [Triton](https://triton-lang.org) is an open-source language and compiler for writing highly efficient GPU code in Python: you write block-level programs, and the compiler handles memory coalescing, shared-memory allocation, and intra-SM scheduling for you. This course gives you the *skeleton* of the field — the load-bearing concepts — and your agent helps you put the muscles on it.

> **Heads up:** this course is modeled on the structure and pedagogy of the [Agentic System Course](https://github.com/bryanyzhu/agentic-ai-system-course), adapted to teach Triton instead of agentic systems. Same skeleton philosophy, different subject.

**This course is**:

- A *skeleton* — load-bearing concepts, patterns, and decisions, with trade-offs.
- Written to age slowly. SDK versions, intrinsic signatures, and GPU generations rot fast; the block-SPMD model, coalescing, tiling, online-softmax, and the roofline do not.
- A file pair (course + AGENTS.md) designed for AI consumption as much as human reading.

**This course is not**:

- A step-by-step tutorial. There is no single walked-through project.
- Tied to one GPU or one framework version. The course never pins "use Triton 3.x exactly like this." Your AI partner fills in the current API the day you write the kernel.
- A reference manual. When you need an exact intrinsic signature or autotune knob, ask your AI or read the docs at [triton-lang.org](https://triton-lang.org).

---

## How to start

You need an NVIDIA GPU (or a supported AMD/Intel backend) and a PyTorch install — Triton ships with PyTorch. Clone the repo, open it in your usual IDE to view course content. At the same time, point your AI agent (Claude Code / Codex) at the project root, and try one of these prompts when you study a chapter:

- *"Give me three real workloads where this technique is the difference between fast and unusable."*
- *"Suppose you are interviewing me for a GPU kernel role, quiz me on this chapter with five follow-up questions, easy to hard."*
- *"What's a question I should be asking about this kernel that I haven't?"*
- *"I just read about [pattern X]. I am writing a [your kernel]. Translate the pattern into the smallest kernel that actually runs on my GPU, and explain each line as you write it."*
- *"Forget my kernel for a moment — show me how FlashAttention (or Liger-Kernel) does this, and what we should borrow from it."*

You can also point your agent at Ch.22's design canvas and walk through it with your specific kernel in mind — that's the fastest path from "I have a slow PyTorch op" to "I have a kernel spec."

---

## Built-in skills

### `triton-kernel-reviewer`

Reviews kernel design notes, implementation plans, or Triton code against the course. You can run this skill on **any Triton kernel** to get course-grounded feedback — your own kernel, an open-source kernel you're studying, a design note before any code exists, or a coworker's kernel you want a second opinion on. The skill calibrates scope first (learning exercise / one-off speedup / production library kernel), picks the chapters that matter for the kernel's archetype, reads them, and produces a findings-first report with severity, evidence, course citations, and concrete fixes — not a generic "looks fine" or "make it faster" review.

In Claude Code, just describe what you want — *"review this kernel against the course"*, *"is this kernel design sound?"*, *"what chapters does this miss?"* — while the agent is pointed at the target repo or file. The skill auto-loads when its description matches your intent.

**Codex users:** use Codex's official `skill-creator` skill to port this skill over.

---

## Course structure

| Chapters | Theme |
|---|---|
| **Ch.00** | How to use this course with your AI partner |
| **Ch.01–04** | Foundations: first kernel → the program model → memory & masking → the compiler contract |
| **Ch.05–08** | Core kernels: reductions & softmax → numerics & dtypes → matmul → autotuning & pipelining |
| **Ch.09–11** | Composition: kernel fusion → backward passes & atomics → fused attention |
| **Ch.12–14** | The boundary: integrating with PyTorch → torch.compile & ecosystem → kernel libraries as units |
| **Ch.15–17** | Performance at scale: GPU execution model → profiling → optimization strategy |
| **Ch.18–19** | Quality and ops: correctness & debugging → portability & operations |
| **Ch.20–21** | Frontier: advanced hardware features → the evolving frontier |
| **Ch.22** | Design canvas: designing your own kernel |

The chapters are ordered so each one only assumes what came before. If you have a clear kernel in mind, skim chapters that do not apply yet and come back when they do. Suggested learning paths by kernel shape (elementwise, normalization, matmul, attention, quantized) are in `CLAUDE.md`.

The goal is not to finish the course. *The goal is to ship a kernel you wanted to ship anyway, and to understand every line of it.*

---

## Optional: reference systems

The course occasionally points at four open-source systems for grounded examples:

- **triton** — the official `triton-lang/triton` repo; its `python/tutorials/` are the canonical worked kernels (vector add, softmax, matmul, layer norm, fused attention, grouped/persistent/block-scaled matmul).
- **flash-attention** — Dao-AILab's production fused-attention kernels; the reference for online-softmax at scale.
- **liger-kernel** — LinkedIn's drop-in Triton kernels for LLM training (RMSNorm, RoPE, SwiGLU, fused linear+cross-entropy).
- **unsloth** — Triton kernels for fast, memory-efficient LLM finetuning.

You do **not** need to clone any of these to get value from the course; they are sanity checks. If you find yourself wanting grounded answers (*"how does FlashAttention actually tile the K/V loop?"*), your AI partner will offer to clone the relevant repo on demand, or you can run setup beforehand:

```bash
./setup.sh
```

This clones all four reference repos to `references/`. Idempotent (safe to re-run). Env-var-overridable if you want to point at forks or pinned commits. See the script for details.

If you want to ask questions about other sources, feel free to put them under `references/` and chat about it.

---

## Repository layout

```
course/         — 22 chapters (read-only by design — this is the skeleton)
CLAUDE.md       — Behavioral guide for your AI partner (read by Claude Code)
AGENTS.md       — Same content as CLAUDE.md, named for Codex / Cursor / other agents
README.md       — This file
setup.sh        — Optional: clone the four reference repos
.claude/skills/ — Built-in skills your AI partner can invoke (kernel reviewer)
docs/           — Written notes your AI partner produces on request (created on demand)
questions/      — Daily Q&A log your AI partner writes automatically (created on demand)
workspace/      — Kernels, exercises, and project builds (created on demand)
references/     — The four reference repos if you (or your agent) clone them
```

`CLAUDE.md` and `AGENTS.md` are duplicates — same content under two filenames because different agents look for different files by default. Both are structured the same way the course is: a durable, opinionated file any AI assistant can read in one pass and turn into useful behavior.

---

## One last thing before you start

You do not need permission to start. You do not need to read every chapter before opening your agent. You do not need to know which GPU you'll deploy on. The first kernel you write — a vector add — is small enough that none of those decisions matter, and once it's running and you can see its bandwidth, the next decision becomes obvious.

The people writing the fastest kernels today are not the ones who memorized the most PTX. **They are the ones who got into a tight loop with their AI partner first and stayed in it longest.** This course exists so that when you are in that loop, **you know what to ask**.

---

## License

See `LICENSE`. The course content is open for educational use. Reference systems retain their original licenses.
