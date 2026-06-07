# Chapter 00 — How to use this course

## TL;DR

You are about to learn how fast GPU kernels are actually designed — not by reading thousands of lines of someone else's CUDA, but by walking a map of the patterns that make a kernel fast and pairing with your own AI partner to apply them to whatever you actually want to make go faster. This chapter explains why the course is written the way it is, how to read it with an AI partner at your side, and how to personalize every chapter into a kernel you can ship. Everything is about you and your kernel.

---

## Why this course exists

In early 2026, I keep watching the same thing happen. Someone who has never written a GPU kernel opens Claude or Codex, describes an operation that is too slow in PyTorch, and forty minutes later is staring at a Triton kernel that runs and beats the eager-mode baseline — and they can read every line. A CUDA veteran who used to spend a week hand-tuning shared-memory tiling now sketches the block structure, asks their AI partner five sharp questions about coalescing and occupancy, and is profiling a working kernel the same afternoon. The starting points differ. The loop is the same: a curious human, an honest question, an AI partner that explains the memory model, scaffolds the `@triton.jit` function, and runs the benchmark right there in the conversation.

This way of learning is roughly **ten times faster** than watching a lecture series or following a fixed tutorial. Videos are passive and frozen on whatever GPU the presenter owned. Tutorials over-fit to one card, one Triton version, one shape, and rot the moment a new architecture ships or an API moves. An AI partner is the opposite — interactive, current, and tied to *your* GPU and *your* tensor shapes. The bottleneck is no longer information. The bottleneck is knowing what to ask.

That is what this course is for. It is the map an AI partner cannot hand you on its own. The official tutorials will not give you the map either, because each one is a worked example and not the theory of why it is shaped that way. After reading the most-cited Triton code in the field — the official tutorials, FlashAttention, Liger Kernel, Unsloth — what becomes obvious is that they share the same dozen or so ideas. Different ops, different file layouts, the same patterns underneath: a block-SPMD launch, coalesced loads, masked tails, tiled reductions, online softmax, occupancy budgeting, autotuning. This course is those patterns, written down once, in plain language, with the trade-offs that matter.

## What this course is, and is not

This course is a **spine** — the load-bearing concepts, patterns, and decisions that show up in every serious Triton kernel. It includes diagrams, vocabulary, failure modes, design choices, and notes from real production kernels. It is opinionated about *what to think about* and almost silent about *which exact function signature to call*.

This course is **not** a step-by-step tutorial. There is no "install this CUDA toolkit, then paste that." There is no single kernel we walk through together top to bottom on one fixed GPU. There are no quizzes, no capstone repo to clone, no notebooks that only run on one card.

That is on purpose. The details that age fastest — exact `tl.*` signatures, which `num_warps` is legal on which architecture, the current best `BLOCK_SIZE` for your card, Triton version quirks, GPU prices and memory bandwidth numbers — are the very details your AI partner has the freshest answers about, and can confirm against your actual hardware in seconds. The details that age slowest — what the block-SPMD model really is, why coalescing dominates a memory-bound kernel, when to tile and how big, why online softmax avoids materializing the attention matrix, how occupancy trades against register pressure, what autotuning is really searching over — are what you will find here.

Think of it like this: I am giving you the skeleton. Your AI partner will help you put the muscles on it, sized to your GPU.

## How to actually use this course

The course works the same whether you have written CUDA for a decade or have never launched a kernel in your life. The difference is which prompts you give your AI partner. Pick the ones that match where you are right now — and feel free to use the simplest ones for every chapter, no matter your background. *"Explain it to me like I've never heard of a warp"* never goes out of style.

```mermaid
flowchart TD
    A[Read a chapter: the concept] --> B[Ask your AI partner to explain it]
    B --> C[Apply it to YOUR kernel]
    C --> D[Run it / benchmark it on YOUR GPU]
    D --> E{Fast enough? Correct vs torch?}
    E -->|No| F[Ask: profile, compare to a reference system]
    F --> C
    E -->|Yes| G[Next chapter]
```

**To understand a chapter** (works for any reader, GPU-literate or not):

- *"Explain this chapter to me like I don't know any GPU jargon. Define each term — warp, block, SM, coalescing — the first time you use it."*
- *"Give me three real operations where this pattern is what makes the kernel fast."*
- *"What's the one thing I should remember from this chapter?"*
- *"What's a question about my GPU I should be asking that I haven't?"*

**To apply it to your kernel** (once you have an op in mind):

- *"I just read about [pattern X] in Ch.NN. I want to speed up [your operation]. Translate the pattern into the smallest `@triton.jit` kernel that actually runs on my GPU, and explain each piece — the grid, the `program_id`, the `mask` — as you write it."*
- *"Here are the failure modes Ch.NN warned about. Look at the kernel we wrote earlier and tell me which of these are already a risk on my shapes."*
- *"Show me two block sizes and the occupancy / register trade-off in three bullets each — not paragraphs — then autotune over them."*

**To compare against real systems** (when you want to ground an idea):

- *"Forget my kernel for a moment — show me how the official `06-fused-attention.py` tutorial (or FlashAttention, or Liger, or Unsloth) handles this, and what I should borrow."*

**To check your kernel is actually right and actually fast**:

- *"Write a `torch.allclose` test against the eager-mode reference, then a `triton.testing` benchmark, and tell me where I am on the roofline — memory-bound or compute-bound?"*

If you are new to GPUs, the prompts at the top of this list are the ones you'll use most. Your AI partner writes the kernel; your job is to read what it produced, decide whether the block structure makes sense, and ask the next question. The words on the page stop feeling like jargon faster than you'd expect — a `program_id` is just "which tile am I," a `mask` is just "don't read off the end of the array."

## How this turns into your own kernel

Personalization is not a separate step at the end of the course. It happens chapter by chapter, in the conversations you have with your AI partner.

By Ch.01 you will have a working vector-add kernel — one `program_id`, a coalesced load, a masked store. By Ch.07 you will have a tiled matrix multiply that you actually understand block-by-block. By Ch.11 you will have a fused attention kernel that never materializes the full score matrix, built on the online-softmax idea from earlier chapters. By Ch.22 — the final chapter — you sit down with your AI partner, walk through a design canvas, and decide what your real kernel needs: how to tile it, whether it is memory- or compute-bound, what to autotune, where the masking lives.

```python
# The shape of every kernel you will write — not your final code.
import triton
import triton.language as tl

@triton.jit
def add_kernel(x_ptr, y_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(axis=0)              # which tile am I? (block-SPMD)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)  # my slice of the array
    mask = offs < n_elements                 # don't read/write past the end
    x = tl.load(x_ptr + offs, mask=mask)     # coalesced load of my tile
    y = tl.load(y_ptr + offs, mask=mask)
    tl.store(out_ptr + offs, x + y, mask=mask)  # masked store

# launch: one program instance per tile
# grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
# add_kernel[grid](x, y, out, n_elements, BLOCK_SIZE=1024)
```

You can also flip the order. If you already know your target — a fused RMSNorm, a custom attention variant, a quantized matmul, a RoPE kernel for finetuning — pick the chapters that match what it needs first, and treat the rest as background reading. Ch.22 will help you choose.

The goal is not to finish the course. The goal is to ship a fast kernel you wanted anyway, and to understand every line of it.

## The shape of the rest of the course

The chapters build from the smallest mechanism — moving one tile of data — up to the largest concerns of a production kernel library.

- **Ch.01–02** — the block-SPMD model: one program instance, the launch grid, `program_id`, `arange`, masking the tail.
- **Ch.03–04** — memory: coalescing, the memory hierarchy (HBM / L2 / SRAM / registers), and why a memory-bound kernel lives or dies on access patterns.
- **Ch.05–06** — reductions and tiling: `tl.sum` / `tl.max` along an axis, fused softmax, and the tiling discipline.
- **Ch.07–08** — the matmul: `tl.dot`, block tiling, the L2-cache-friendly grouped ordering, and accumulation in registers.
- **Ch.09–10** — autotuning and occupancy: `triton.autotune`, `triton.Config`, `num_warps` / `num_stages`, and the register-pressure-vs-parallelism trade-off.
- **Ch.11** — fused attention: putting tiling and online softmax together so the score matrix never touches HBM.
- **Ch.12–14** — numerics, masking edge cases, and correctness testing against a reference.
- **Ch.15–17** — profiling, the roofline, and reading the generated PTX/IR when you need to.
- **Ch.18–19** — multi-pass kernels, persistent kernels, and operating real kernel libraries.
- **Ch.20–22** — fusing whole subgraphs, quantization and custom dtypes, and finally designing your own kernel.

The chapters are ordered so each one only assumes what came before. If you have a clear target kernel, you can skim chapters that do not apply yet and come back when they do.

## Reference systems used throughout

When a chapter says "real-system note," it is pointing at one of these four bodies of real Triton code. They are open, they are read constantly, and the course was written against them.

- **Triton official tutorials** (`python/tutorials/`) — the canonical worked examples: `01-vector-add.py`, `02-fused-softmax.py`, `03-matrix-multiplication.py`, `05-layer-norm.py`, `06-fused-attention.py`, `08-grouped-gemm.py`, `09-persistent-matmul.py`. This is the strong home reference for the foundational chapters — the block model, coalescing, reductions, tiling, autotuning.
- **FlashAttention** (Dao-AILab) — the production reference for fused attention and online softmax: tiling the score matrix so it never hits HBM. Home reference for Ch.11.
- **Liger Kernel** (LinkedIn) — fused training kernels: RMSNorm, RoPE, SwiGLU, fused cross-entropy. Strong reference for fusion and numerics chapters.
- **Unsloth** — fast finetuning kernels, strongest at squeezing memory and fusing the LLM training hot path on consumer GPUs.

These are not templates to copy. They are sanity checks. If a pattern in this course matches what two or more of them do in production, it is load-bearing. If only one does it, the trade-offs are spelled out. You do not need to clone any of them to start — the chapters carry the concepts on their own, and your AI partner can pull up the relevant file when you want grounded detail.

---

## One last thing before you start

You do not need permission to start. You do not need a top-tier datacenter GPU — a single consumer card, or a free cloud notebook with one GPU attached, is enough to run every kernel in this course. You do not need to know which architecture you will ship on. The first kernel you write will be small enough that none of those decisions matter — and once it is in front of you, running and beating the PyTorch baseline, the next decision becomes obvious.

The people writing the most interesting kernels today are not the ones with the most CUDA experience. They are the ones who got into a tight loop with their AI partner first — write, run, profile, ask why, change one thing — and stayed in it longest. This course exists so that when you are in that loop, you know what to ask.

Turn the page. Ch.01 is one tile of data.
