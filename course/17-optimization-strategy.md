# Chapter 17 — Optimization strategy

## TL;DR

Optimization is triage, not heroics. A mechanic who replaces a perfectly good engine because the *tires* were flat has wasted a day; the discipline is to measure first, find the one component that's actually limiting you, fix *that*, and re-measure. For a Triton kernel the first question is never "what's the fastest block size?" — it's "am I memory-bound or compute-bound?", because the answer decides which entire family of optimizations is even worth trying. This chapter is the strategy that sits on top of Ch.15's execution model and Ch.16's profiling tools: identify the bottleneck against the roofline, then pull the right lever — coalescing and fusion for memory-bound kernels (Ch.03, Ch.09), tiling and `tl.dot` and pipelining for compute-bound ones (Ch.07, Ch.08) — while watching the second-order effects (register spills, occupancy collapse, recompilation) that turn a "bigger is better" instinct into a regression. It is the chapter that tells you *when to stop*: when you're within a few percent of the roofline ceiling, the machine is the limit, and the next hour of tuning buys nothing.

---

## Why this matters

You profile a kernel, see it's slow, and reach for the lever you know best — you bump `BLOCK_SIZE`, because bigger blocks did more work per program last time. It gets *slower*. You add `num_stages=5` because deep pipelining helped the matmul tutorial. It fails to compile, or spills, and runs slower still. You spend an afternoon sweeping autotune configs on a kernel that turns out to be memory-bound, where no config could ever have helped because the bottleneck was HBM traffic the whole time.

None of these moves was wrong in the abstract. They were applied without knowing the bottleneck. That is the failure this chapter removes. The roofline (Ch.16) tells you which half of the world you live in — left of the ridge point you're starved for bandwidth, right of it you're starved for FLOPs — and the optimizations that help in one half are useless or harmful in the other. Optimization without a measured bottleneck is gambling with your afternoon. The skill is a loop: *measure, find the one limiter, fix it, measure again* — and the matching skill is recognizing when the limiter is the hardware itself and the right move is to ship.

---

## The concept

### Measure first — always

There is one rule that dominates every other rule in this chapter: **never optimize a kernel you haven't profiled.** Your intuition about where the time goes is wrong often enough that acting on it is a coin flip. The kernel you're *sure* is compute-bound is moving twice the HBM traffic you expected because an input wasn't contiguous (Ch.03). The reduction you assumed was bandwidth-bound is actually stalling on a serial dependency.

Get a number before you touch a knob. `triton.testing.do_bench` (Ch.16) gives you milliseconds; convert to GB/s or TFLOP/s; place that point on the roofline. *Then* you have earned the right to optimize, because now you know which optimization family is even relevant.

### The bottleneck decision: the roofline is your map

Ch.16 built the roofline; Ch.17 *navigates* by it. Compute arithmetic intensity (FLOPs per byte moved from HBM) and find which side of the ridge point you're on:

```mermaid
flowchart TD
    Start["Profiled kernel<br/>(ms from do_bench)"] --> AI["Compute arithmetic intensity:<br/>FLOPs / HBM bytes"]
    AI --> Ridge{"Left or right<br/>of ridge point?"}
    Ridge -- "low AI (left)" --> Mem["MEMORY-BOUND"]
    Ridge -- "high AI (right)" --> Comp["COMPUTE-BOUND"]
    Mem --> MemFix["Cut HBM traffic:<br/>coalesce (Ch.03),<br/>fuse (Ch.09),<br/>tune block + num_warps"]
    Comp --> CompFix["Feed the tensor cores:<br/>tile + tl.dot (Ch.07),<br/>pipeline num_stages (Ch.08),<br/>L2 swizzle"]
    MemFix --> Remeasure["Re-measure"]
    CompFix --> Remeasure
    Remeasure --> Done{"Near roofline<br/>ceiling?"}
    Done -- yes --> Stop["Stop — machine is the limit"]
    Done -- no --> AI
```

Elementwise, reduction, and normalization kernels (vector-add, softmax, LayerNorm, RMSNorm) are almost always **memory-bound**: the arithmetic per byte is tiny, so wall-clock time is HBM traffic. Large GEMM and attention are **compute-bound**: enough FLOPs per byte to saturate the tensor cores. The two families have almost disjoint optimization playbooks. Misidentify the family and every lever you pull is the wrong one.

### Memory-bound: cut the traffic

If you're memory-bound, the only thing that matters is bytes moved through HBM. Three levers, in order of payoff:

- **Coalescing (Ch.03).** Make consecutive lanes in a program touch consecutive addresses so the hardware merges them into wide transactions. A strided or non-contiguous access pattern can multiply your effective traffic several-fold for the same logical data. This is free bandwidth — check it first.
- **Fusion (Ch.09).** Every kernel boundary is a round-trip to HBM: write the intermediate, read it back. Fuse the chain into one kernel and the intermediate never leaves SRAM/registers. A naive softmax round-trips the tensor five or six times through HBM; the fused kernel reads once and writes once — roughly a 4x win (Ch.05). For a memory-bound op, fusion *is* the optimization.
- **Block size and `num_warps`.** Once traffic is minimal, tune the launch shape so each program reads enough to amortize launch overhead and so `num_warps` gives the scheduler enough warps to hide HBM latency. This is autotuning territory (Ch.08), but it's the *last* lever here, not the first — it can't fix a kernel that's moving twice the bytes it should.

The diagnostic that closes the loop: compute achieved GB/s and divide by your GPU's peak HBM bandwidth (A100 ~1.5–2.0 TB/s, H100 ~3.35 TB/s). If you're at 80–90% of peak, you're done — the data simply has to move and you're moving it as fast as the bus allows.

### Compute-bound: feed the tensor cores

If you're compute-bound, the bottleneck is keeping the tensor cores busy, and the levers invert:

- **Tile and use `tl.dot` (Ch.07).** Block the problem so each program computes a `[BLOCK_M, BLOCK_N]` output tile by accumulating over a K-loop. `tl.dot` maps to the tensor cores; the compiler stages tiles through SRAM automatically. fp32 accumulation is non-negotiable for accuracy (Ch.06).
- **Pipeline the K-loop with `num_stages` (Ch.08).** Overlap async HBM loads of *future* K-tiles with the `tl.dot` on the current one, so memory latency hides behind compute. Three stages is a common matmul sweet spot; the right depth is hardware-specific and version-specific (Hopper's TMA and `wgmma` change the calculus) — sweep it, don't guess.
- **L2 swizzling via `GROUP_SIZE_M` (Ch.07, Ch.08).** Reorder *which program runs when* so neighbors reuse the same input tiles while they're hot in L2. The tutorial's grouped ordering loads 54 input blocks where row-major loads 90 for the same nine outputs — a >10% gain, roughly 220 → 245 TFLOPS on an A100. Pure addressing arithmetic, zero extra traffic.

The diagnostic: compute achieved TFLOP/s (`2*M*N*K * 1e-12 / (ms*1e-3)` for GEMM) and compare against the vendor library — cuBLAS on NVIDIA, rocBLAS on AMD. At 4096³ fp16 a good Triton matmul lands near 99% of cuBLAS. If you're at 50–60%, the culprit is almost always missing group-M reordering, too small an autotune space, or unhelpful `num_stages`/`num_warps` defaults.

### Bigger is not better: the register-pressure cliff

The most seductive wrong instinct is *more work per program = faster*. It has a hard ceiling. Each thread has a finite register file (255 registers max on NVIDIA). A bigger `BLOCK_SIZE`, plus the fp32 accumulators you need for accuracy, raises register usage per thread. Cross the limit and the compiler **spills** registers to local memory — which is HBM-backed — turning fast register accesses into slow global ones. Worse, high register usage *lowers occupancy* (Ch.15): fewer warps fit on the SM, so there's less work to hide latency behind.

```python
import triton
import triton.language as tl

# The shape of the trade-off, not your final kernel.
@triton.jit
def tile_kernel(x_ptr, out_ptr, n_elements,
                BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(axis=0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    # A large BLOCK_SIZE means more live values per thread.
    # Past the register-file limit this SPILLS to (HBM-backed) local
    # memory and DROPS occupancy — "more work per program" goes slower.
    x = tl.load(x_ptr + offs, mask=mask, other=0.0)
    acc = tl.zeros((BLOCK_SIZE,), dtype=tl.float32)  # fp32 acc costs registers
    acc += x * x
    tl.store(out_ptr + offs, acc, mask=mask)
```

So a bigger block can *hurt*, and the only way to find the knee is to benchmark a few sizes and watch for the cliff. `ncu` (Ch.16) reports register count, spill counts, and achieved occupancy directly — when a bigger block regresses, that's where you confirm *why*. This is precisely the interaction that's hopeless to predict and trivial to measure, which is the whole argument for autotuning (Ch.08).

### The optimization loop is a loop

Optimization is not a checklist you run once. It's a cycle, and each turn changes the bottleneck:

```mermaid
stateDiagram-v2
    [*] --> Profile
    Profile --> Identify: ms, GB/s, TFLOP/s
    Identify --> Bottleneck: roofline + ncu
    Bottleneck --> Fix: pull ONE lever
    Fix --> Validate: correctness first (Ch.18)
    Validate --> Profile: re-measure
    Validate --> [*]: near ceiling, stop
```

Fix *one* thing per turn. If you change three knobs at once and the kernel gets faster, you don't know which change mattered — and one of them might be a regression masked by the other two. After every fix, **validate correctness before celebrating speed** (Ch.18): a fast wrong kernel is worthless, and optimizations like dropping a mask or widening a tile are exactly the kind that silently corrupt boundary cases. Then re-measure, because the limiter often *moves* — fix the memory bottleneck and a compute one surfaces behind it.

### Amdahl's law: optimize the dominant cost

A kernel that's 5% of your wall-clock time can be made infinitely fast and you'll never notice. This is Amdahl's law, and it's the reason "measure first" includes measuring the *whole pipeline*, not just the kernel you find interesting. If a model spends 70% of its time in attention and 5% in a LayerNorm, a 2x LayerNorm speedup buys 2.5% end-to-end; a 20% attention speedup buys 14%. Profile the pipeline (Ch.16's `perf_report` sweep, or a framework profiler) to find the dominant cost, then aim there. The most elegant kernel optimization in the world is wasted on code that isn't on the critical path.

### Don't write the kernel at all

The cheapest optimization is the kernel you never write. Before hand-rolling Triton, ask whether the win is already available:

- **The vendor library.** cuBLAS/rocBLAS for plain GEMM, cuDNN for standard convs — these are at or near peak and you will rarely beat them on the shapes they target. Triton wins when you need *fusion* the library can't do (a GEMM with a custom epilogue, an attention variant), an unusual shape, or a dtype the library doesn't serve well.
- **`torch.compile` (Ch.13).** For many elementwise and fusion-shaped wins, Inductor generates a competitive Triton kernel for free. Reach for a hand-written kernel when the generated one leaves measurable performance on the table or you need control Inductor doesn't expose.
- **An existing library kernel (Ch.14).** FlashAttention, liger-kernel, and unsloth ship hand-tuned kernels for the exact shapes LLM training and inference hit. Importing one beats reinventing it.

Write the kernel when you've confirmed nothing off the shelf does the job *and* the op is on the critical path. Otherwise you're spending engineering time to match what a library already gives you.

### Trade-offs are real: every lever has a cost

There is no free optimization. Naming the cost of each lever keeps you honest:

| Lever | Buys you | Costs you |
|---|---|---|
| Larger `BLOCK_SIZE` | More work per program, fewer launches | Register pressure → spills, lower occupancy |
| More `num_warps` | More parallelism, latency hiding | Shared register file → spills if too many |
| Deeper `num_stages` | Hides HBM latency behind compute | SRAM + register per stage; can fail to compile |
| Fusion (Ch.09) | Fewer HBM round-trips | Bigger kernel, more register pressure, less reuse across calls |
| Aggressive autotune (Ch.08) | Best config per shape | First-call latency (the full sweep); stale config if `key` is wrong |
| fp8 / low precision (Ch.06, Ch.20) | More FLOP/s, less traffic | Precision loss; scaling machinery |

The pattern: most levers trade *one resource for another*. Bigger blocks trade registers for launch overhead; pipelining trades SRAM for latency hiding; fusion trades cross-call reuse for fewer round-trips. The right choice depends on which resource you have to spare, which is exactly what the profiler tells you.

### Numerical correctness is a constraint, not a step

Speed is bounded by correctness, not the other way around. The fp32 accumulator in a matmul (Ch.06, Ch.07) is a deliberate refusal to optimize precision away — you keep the accumulator in fp32 *even when inputs and outputs are fp16/bf16* and cast down only at the end. The boundary mask (Ch.03) is the same discipline: drop the `mask=`/`other=0.0` on a ragged load and you get a faster kernel that returns garbage on non-multiple shapes. Autotuning will happily benchmark that fast-and-wrong kernel and report a great number. Treat correctness as the constraint the optimization runs *inside* — validate against a reference (`torch.allclose`, `assert_close`) across ragged shapes before you trust any speed number (Ch.18).

### When to stop

The hardest discipline is knowing the machine is the limit. Three signals that the next hour buys nothing:

- **You're within a few percent of the roofline ceiling** for your kernel's arithmetic intensity. The ceiling *is* the budget; you can't beat physics.
- **A memory-bound kernel is at 80–90% of peak HBM bandwidth**, or a compute-bound kernel is at ~95%+ of the vendor library. The remaining gap is launch overhead and irreducible inefficiency.
- **`ncu` shows the dominant stall reason is the resource you're already saturating** — memory throughput pinned at 90%+, or tensor-core utilization near peak.

Past those signals, optimization shifts from *this kernel* to *the algorithm* (a lower-traffic formulation, like online softmax in Ch.11) or *the pipeline* (fuse adjacent kernels, Ch.09; or accept the number and move on). Knowing when to stop is what separates a strategy from a compulsion.

---

## Real-system notes

- **Triton tutorial `03-matrix-multiplication.py` is the strongest home reference for the compute-bound playbook.** The tiling, fp32 accumulation, `GROUP_SIZE_M` L2 swizzle, `num_stages`/`num_warps` autotune sweep, and the TFLOP/s-vs-cuBLAS `perf_report` are the entire "feed the tensor cores, then measure against the vendor" loop in one file. Tutorials `01-vector-add.py` and `02-fused-softmax.py` ground the memory-bound playbook — they report **GB/s**, not TFLOP/s, precisely because the bottleneck is bandwidth.
- **flash-attention (Dao-AILab)** is the reference for "when to stop optimizing the kernel and change the algorithm." Online softmax (Ch.11) cuts attention's HBM traffic from O(N²) to O(N) — an *algorithmic* win no amount of block-size tuning could reach. It also shows per-head-dim tuning of `num_stages`/`num_warps`, the compute-bound trade-offs in production.
- **liger-kernel (LinkedIn)** is the home reference for memory-bound elementwise/normalization optimization: RMSNorm, RoPE, SwiGLU, and fused linear+cross-entropy are all bandwidth-bound, and the win in each is fusion + careful block-size choice, validated with disciplined benchmarking. It also exemplifies the *don't-write-it-yourself* path — a drop-in kernel that already pulled these levers.
- **unsloth** grounds the end-to-end, Amdahl-aware view: it fuses across the training step and ships curated autotune configs for the specific QLoRA/finetuning shapes, optimizing the dominant cost rather than the most interesting kernel — and warming the autotune cache instead of paying the sweep on the hot path.
- **`ncu` (NVIDIA Nsight Compute)** is where the *why* lives once `do_bench` flags a slow kernel: register/spill counts, achieved occupancy, memory-throughput percentage, warp-stall reasons, and the roofline chart per kernel. `do_bench` says *how fast*; `ncu` says *what's limiting it*.

---

## Common failure cases

*These failures are durable; their fixes evolve fastest — each names the pattern and leaves current specifics to you and your AI partner.*

- **Optimizing before profiling.** You tune the kernel you *assume* is the bottleneck and the wall-clock time barely moves, because the real limiter was a non-contiguous input or a different kernel entirely. *Fix: measure with `do_bench` and the roofline before touching a knob; profile the whole pipeline for Amdahl's law.*
- **Pulling the wrong family's lever.** You sweep autotune configs on a memory-bound kernel (no config can fix HBM traffic), or you obsess over fusion on a compute-bound GEMM. *Fix: identify memory-bound vs compute-bound from arithmetic intensity *first*, then pull only that family's levers.*
- **Bigger block, slower kernel.** You raise `BLOCK_SIZE` expecting "more work per program" and it regresses from register spills and collapsed occupancy. *Fix: benchmark a range of block sizes, watch the register/spill/occupancy counters in `ncu`, and let the autotuner find the knee (Ch.08).*
- **Changing many knobs at once.** Three simultaneous changes net a speedup, so you keep all three — including the one that was actually a regression. *Fix: change one lever per turn of the loop and re-measure, so each effect is attributable.*
- **Celebrating speed before correctness.** A dropped boundary mask or an fp16 accumulator makes the kernel faster *and* wrong, and the benchmark reports the great number anyway. *Fix: validate against a reference across ragged shapes before trusting any timing (Ch.06, Ch.18).*
- **Optimizing past the ceiling.** You spend a day squeezing a kernel that was already at 90% of peak bandwidth or 99% of cuBLAS. *Fix: compute the roofline ceiling and stop when you're within a few percent; move to the algorithm or the pipeline instead.*

---

## Pair with your agent

- *"Profile my kernel with `do_bench`, compute its arithmetic intensity, and place it on the roofline for my GPU. Tell me definitively whether it's memory-bound or compute-bound, and which optimization family I should be in."*
- *"Walk my whole pipeline and find the dominant cost (Amdahl's law). Show me where the time actually goes, and tell me whether the kernel I want to optimize is even on the critical path."*
- *"Sweep `BLOCK_SIZE` for my kernel and use `ncu` to show register count, spill count, and occupancy at each size. Find the knee where bigger starts to hurt, and explain the resource I'm running out of."*
- *"My kernel is at X% of cuBLAS / peak HBM bandwidth. Tell me honestly whether it's worth optimizing further, and if so, which single lever to pull next — or whether I should change the algorithm instead."*
- *"Before I hand-write this kernel, check whether `torch.compile`, the vendor library, or an existing kernel from flash-attention/liger-kernel/unsloth already does the job competitively on my shape."*

---

## What's next

You now have a strategy: measure first, place the kernel on the roofline, identify the *one* limiter, pull only that family's lever, watch the second-order costs, validate correctness, re-measure, and stop when you hit the ceiling. Every lever in this chapter assumed the kernel was *correct* — that the masks were right, the strides matched, the accumulation precise. Ch.18 is the whole discipline of earning that assumption: correctness and debugging — `TRITON_INTERPRET=1` for CPU-side logic checks, `torch.allclose` against a reference, the failure signatures of illegal memory accesses and races, and how to tell a real bug from ordinary floating-point drift. A fast kernel that's wrong is the most expensive thing you can ship; Ch.18 is how you make sure yours isn't.
