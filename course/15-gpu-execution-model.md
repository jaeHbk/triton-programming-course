# Chapter 15 — The GPU execution model

## TL;DR

A GPU is not one fast core; it is a warehouse of hundreds of small parallel workstations (Streaming Multiprocessors) that hide latency by keeping thousands of threads in flight at once. Triton hands you the warehouse one shipping pallet at a time: you write a *program* (one pallet of work), the runtime launches a *grid* of thousands of them, and the hardware schedules those programs onto SMs as space frees up. This chapter is the bridge between the block-SPMD model you learned in Ch.01–Ch.03 and the physical machine: SMs, warps of 32 threads, `num_warps` and `num_stages`, the register file, the SRAM→L2→HBM memory hierarchy, occupancy, and the roofline that tells you whether you are *memory-bound* or *compute-bound*. Get this model in your head and the autotuning knobs (Ch.16) stop being magic — you can predict which way to turn them.

---

## Why this matters

In Ch.01 you wrote a kernel that ran. It produced correct numbers and you moved on. That works right up until the day your kernel is *correct but slow* — half the speed of the PyTorch op it was supposed to beat — and the compiler gives you no error to fix. There is nothing to debug. The numbers are right.

Three failures hide behind "correct but slow," and all three are invisible until you understand the machine:

- **You made the block bigger to "do more work per program" and it got slower.** The block overflowed the register file, spilled to HBM-backed local memory, and dropped occupancy. More work per program, fewer programs in flight, net loss.
- **You optimized the wrong thing.** You spent a day fusing arithmetic into a kernel that was memory-bound — it was waiting on HBM the whole time, so your extra FLOPs were free anyway and changed nothing.
- **You can't explain your own autotune results.** The tuner picked `num_warps=8, num_stages=4` and you have no idea why, so you can't transfer the win to your next kernel.

The fix is not a trick. The fix is a mental model of where the work runs and where the bytes live. This chapter gives you that model. Every later optimization (Ch.16's autotuning, Ch.17's matmul swizzling) is just *applied execution model*.

---

## The concept

### The warehouse, not the sports car

The wrong intuition is that a GPU is a CPU with more gigahertz. It is not. A single GPU thread is *slower* than a CPU thread. The GPU wins by quantity and by latency hiding: it keeps so many threads resident that whenever one stalls waiting on memory, the scheduler instantly swaps in another that is ready to compute. The memory latency never disappears — it gets *hidden* behind other work.

A real GPU (NVIDIA A100) has 108 Streaming Multiprocessors; an H100 has 132. Each SM is an independent worker that executes threads in lockstep groups of 32 called **warps** (the SIMT model — Single Instruction, Multiple Threads). All 32 threads in a warp run the same instruction at the same time on different data. This is why divergent branches inside a warp cost you: the warp executes both sides serially with half the lanes masked off.

You almost never reason at the thread level in Triton — that is the whole point of Ch.01's block model. But you must know the threads are there, because they are what consume the registers and what the scheduler juggles for latency hiding.

### Grid, program, SM: the mapping

Triton's unit of work is the **program** (the docs also say *block* or *instance*). You launch a **grid** of them. Each program is identified by `tl.program_id(axis=0)` (up to 3 axes), and you compute the grid size with `triton.cdiv(n, BLOCK_SIZE)` — ceiling division so the last partial tile still gets a program (this is exactly why you need the masks from Ch.03).

```mermaid
flowchart TD
    K["Kernel launch: grid = (cdiv(N, BLOCK_SIZE),)"] --> G["Grid of programs<br/>pid = 0, 1, 2, ... thousands"]
    G --> S["GPU scheduler"]
    S --> SM0["SM 0: runs a few programs<br/>num_warps x 32 threads each"]
    S --> SM1["SM 1"]
    S --> SMn["SM ... up to 108 (A100) / 132 (H100)"]
    SM0 --> HW["Programs map to CUDA thread blocks (CTAs),<br/>scheduled onto SMs as capacity frees up"]
    SM1 --> HW
    SMn --> HW
```

The key insight: **you launch more programs than there are SMs, on purpose.** A 9×9 output grid of matmul tiles is 81 programs; an A100 has 108 SMs but limited resident slots per SM. The scheduler streams programs onto SMs as earlier ones retire. You do not control the order or the placement — you only control how much work each program does and how many resources it asks for. Everything in this chapter is about that trade.

### num_warps: how wide each program runs

A program is *not* a single thread. `num_warps` (a compile-time value set in `triton.Config`) decides how many warps execute one program, so the thread count is `num_warps * 32`. The Triton compiler takes your block-level tile work — the `tl.arange`, the `tl.load`, the `tl.dot` — and distributes it across those threads for you. You write block math; the compiler emits the thread-level parallelism.

Typical values you will see in the matmul tutorial are `num_warps` of 2, 4, or 8. More warps per program means more parallelism *within* a tile (good for big tiles with lots of independent work) but more threads competing for that SM's registers and scheduler slots. There is no universally right value — it interacts with `BLOCK_SIZE`, so it is a classic autotune knob (Ch.16). Ask your AI partner for the current default heuristics, but understand *why* it is tuned: it sets how the tile's work is sliced across lockstep lanes.

### The memory hierarchy is the whole game

Every performance question on a GPU eventually becomes "where do the bytes live and how far do they travel." The hierarchy, fastest to slowest:

```mermaid
flowchart TD
    R["Registers — per thread, fastest<br/>up to 255 / thread on NVIDIA"] --> SRAM["Shared memory / SRAM — per SM<br/>~192 KB/SM, ~19 TB/s aggregate (A100)"]
    SRAM --> L2["L2 cache — shared across SMs<br/>~40 MB (A100)"]
    L2 --> HBM["HBM / DRAM / global memory<br/>A100 ~1.5-2.0 TB/s, H100 ~3.35 TB/s"]
```

`tl.load` moves data HBM→registers; `tl.store` moves registers→HBM. That HBM round trip is the expensive part — orders of magnitude slower than a register access. The win in almost every fast kernel is *load each byte from HBM as few times as possible and do as much arithmetic on it as you can while it is close to the SM*.

For `tl.dot`, Triton's compiler automatically stages your tiles through SRAM — you don't allocate shared memory by hand the way you would in raw CUDA. That automatic staging is one of the biggest reasons Triton kernels stay readable while still hitting tensor cores. But "automatic" is not "free": the staging consumes SRAM, which competes with everything else on the SM, which is exactly the tension `num_stages` controls (below).

### Registers and the spill cliff

Each thread has a finite register file — at most 255 registers per thread on NVIDIA hardware. Your tile values, your loop indices, and especially your **fp32 accumulator** all live in registers. Push the block size up and the accumulator grows: a `[BLOCK_SIZE_M, BLOCK_SIZE_N]` fp32 accumulator at 128×128 is a lot of registers per thread.

When you exceed the register budget, the compiler does not error. It **spills** the excess to "local memory" — which despite the name is backed by HBM. Now your innermost loop is silently round-tripping to global memory, and you have built the slowest possible version of a fast kernel. This is the single most common reason a *bigger* block is *slower*.

The second cost of register pressure is occupancy, which is its own subsection.

### Occupancy and latency hiding

**Occupancy** is the ratio of active warps resident on an SM to the maximum the SM can hold. It matters because resident warps are the scheduler's pool for latency hiding: when one warp stalls on an HBM load, a high-occupancy SM has another ready-to-run warp to swap in; a low-occupancy SM stalls.

Here is the trap that catches everyone:

```mermaid
stateDiagram-v2
    [*] --> SmallBlock
    SmallBlock: Small block, low registers/thread
    SmallBlock --> HighOccupancy: many warps fit per SM
    HighOccupancy --> GoodHiding: latency well hidden

    [*] --> BigBlock
    BigBlock: Big block, high registers/thread
    BigBlock --> LowOccupancy: few warps fit per SM
    LowOccupancy --> SpillRisk: register spills to HBM
    SpillRisk --> Slow: stalls not hidden, net slower
```

A bigger block does more arithmetic per program (good for reuse and arithmetic intensity) but raises registers-per-thread, which lowers how many warps fit, which lowers occupancy, which weakens latency hiding — and past the cliff, spills. The optimum is a balance, and the balance is hardware-specific and kernel-specific. That is *why* `BLOCK_SIZE`, `num_warps`, and `num_stages` are autotuned together rather than guessed. Maximum occupancy is not even always the goal — sometimes a lower-occupancy, higher-reuse tile wins. The model tells you which trade you're making; the tuner finds the point.

### num_stages: software pipelining

`num_stages` is the depth of *software pipelining* in a loop (the K-loop of a matmul is the canonical case). With more stages, the compiler issues the asynchronous HBM loads for *future* loop iterations while the current iteration's `tl.dot` is still computing. The load latency of iteration `k+2` is hidden behind the compute of iteration `k`.

More stages hide more latency — but each in-flight stage needs its own SRAM buffer and registers, which costs occupancy. So `num_stages` is the same kind of trade as everything else: latency hiding vs. resource pressure. And it is version-specific: the optimal depth differs between Ampere and Hopper, because Hopper has TMA and `wgmma` async instructions that change the math. Don't memorize a number — understand that the knob trades pipeline depth against on-chip resources, and let the tuner (Ch.16) pick.

### The roofline: find the bottleneck before you optimize

The most important habit in this whole chapter: **identify whether your kernel is memory-bound or compute-bound before you change a single line.** Optimizing the wrong axis is wasted effort.

The tool is **arithmetic intensity (AI)** = FLOPs performed / bytes moved from HBM. The **roofline** says your achievable performance is `min(peak_compute_TFLOPs, AI × peak_bandwidth_GBs)`.

```mermaid
flowchart LR
    A["Low arithmetic intensity<br/>(few FLOPs per byte)"] --> MB["MEMORY-BOUND<br/>limited by HBM bandwidth<br/>measure GB/s"]
    B["High arithmetic intensity<br/>(many FLOPs per byte)"] --> CB["COMPUTE-BOUND<br/>limited by tensor-core TFLOP/s<br/>measure TFLOP/s"]
    MB --> R["Ridge point: where the two ceilings meet"]
    CB --> R
```

- **Elementwise and reduction kernels** — vector add (tutorial 01), softmax (02), layernorm (05), RMSNorm, RoPE — are **memory-bound**. They touch each element once or twice and do little math. Your ceiling is HBM bandwidth; you report **GB/s** and you win by reading/writing fewer bytes (fusion, Ch.16) and by coalescing (Ch.02).
- **Large GEMM and attention** — matmul (03), flash-attention (06) — are **compute-bound** once the tiles are big enough. Your ceiling is tensor-core throughput; you report **TFLOP/s** and you win by feeding the tensor cores without stalling (tiling, SRAM reuse, `num_stages`).

The throughput numbers (GB/s, TFLOP/s) are the *achieved* rate; the roofline ceiling is the *budget*. The gap between them is your remaining headroom. If you are at 90% of the memory-bandwidth ceiling on a memory-bound kernel, fusing more arithmetic is pointless — you are already done. Ask your AI partner to compute your kernel's AI before you start; it routinely redirects the whole optimization session.

### A worked sketch: the shape, not your final kernel

This is the matmul inner structure from Ch.17, annotated for *execution model* rather than for matmul correctness — read it for where the resources go:

```python
import triton
import triton.language as tl

# Autotune: the tuner sweeps these configs and caches the winner per (M, N, K).
# Each knob in this chapter shows up here — BLOCK_SIZE_*, num_warps, num_stages.
@triton.autotune(
    configs=[
        triton.Config({'BLOCK_SIZE_M': 128, 'BLOCK_SIZE_N': 256, 'BLOCK_SIZE_K': 64, 'GROUP_SIZE_M': 8},
                      num_stages=3, num_warps=8),
        triton.Config({'BLOCK_SIZE_M': 64,  'BLOCK_SIZE_N': 256, 'BLOCK_SIZE_K': 32, 'GROUP_SIZE_M': 8},
                      num_stages=4, num_warps=4),
        triton.Config({'BLOCK_SIZE_M': 64,  'BLOCK_SIZE_N': 32,  'BLOCK_SIZE_K': 32, 'GROUP_SIZE_M': 8},
                      num_stages=5, num_warps=2),
    ],
    key=['M', 'N', 'K'],          # re-tune only when these change
)
@triton.jit
def matmul_kernel(a_ptr, b_ptr, c_ptr, M, N, K,
                  stride_am, stride_ak, stride_bk, stride_bn, stride_cm, stride_cn,
                  BLOCK_SIZE_M: tl.constexpr, BLOCK_SIZE_N: tl.constexpr,
                  BLOCK_SIZE_K: tl.constexpr, GROUP_SIZE_M: tl.constexpr):
    pid = tl.program_id(axis=0)             # which program am I (1 of thousands)

    # ... swizzled (pid_m, pid_n) mapping for L2 reuse lives here — see Ch.17 ...

    # The accumulator MUST be fp32 even for fp16/bf16 inputs — this is the
    # biggest consumer of registers, and the source of the spill cliff.
    accumulator = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32)

    for k in range(0, tl.cdiv(K, BLOCK_SIZE_K)):
        # Masked boundary load: the partial last tile gets other=0.0 (Ch.03).
        a = tl.load(a_ptrs, mask=offs_k[None, :] < K - k * BLOCK_SIZE_K, other=0.0)
        b = tl.load(b_ptrs, mask=offs_k[:, None] < K - k * BLOCK_SIZE_K, other=0.0)
        # num_stages decides how many future iterations' loads are already
        # in flight (staged through SRAM) while this tl.dot runs on tensor cores.
        accumulator = tl.dot(a, b, accumulator)
        a_ptrs += BLOCK_SIZE_K * stride_ak
        b_ptrs += BLOCK_SIZE_K * stride_bk

    c = accumulator.to(tl.float16)          # downcast once, after the loop, for accuracy
    tl.store(c_ptrs, c, mask=c_mask)        # masked store on the boundary tile
```

Everything you just read about resources is visible here: the fp32 accumulator is the register pressure, `num_warps` is how wide each program runs, `num_stages` is how deep the load/compute pipeline goes, and `@triton.autotune` is the machine that searches the trade-off space for you because you cannot eyeball the optimum.

### Why you launch thousands of tiny programs

It is worth stating directly, because it inverts CPU instincts: you *want* far more programs than SMs. Over-subscription is how the scheduler hides latency at the grid level — when a program finishes or stalls, there is always another waiting to take the slot. A grid with only as many programs as SMs leaves the machine idle whenever any program stalls. This is the same latency-hiding principle as warp-level occupancy, one level up. The corollary: extremely large blocks (which shrink the grid) can starve the scheduler of programs to interleave, *independent* of the register-spill issue. Two reasons a big block can lose, not one.

### Atomics and the cost of contention

When two programs need to write the *same* output element — split-K matmul, grouped reductions, scatter-style updates — a plain `tl.store` from both is a race: the writes clobber each other nondeterministically. The fix is `tl.atomic_add` (and friends), which serializes the read-modify-write so every contribution lands. The model cost: atomics to the same address serialize, so heavy contention on a hot address throttles you. This is why split-K is a tuned choice, not a free lunch — you trade more parallelism across the K dimension for atomic contention on the output. Ch.17 covers when that trade pays.

---

## Real-system notes

- **Triton tutorial 03 (matrix-multiplication)** is the strong home reference for this chapter. It is where `num_warps`, `num_stages`, `triton.Config`, `@triton.autotune`, the fp32 accumulator, and the grid/program mapping all appear together in real code. Read it as "the execution model, applied." The grouped/swizzled L2 ordering it introduces (Ch.17) is the clearest example of a *memory-hierarchy* optimization — reorganizing program order so tiles already in L2 get reused (the tutorial cites a ~220→245 TFLOPS gain on A100).
- **Tutorials 01 (vector-add) and 02 (fused-softmax)** ground the *memory-bound* half of the roofline. They are bandwidth-limited; the tutorials report and reason in GB/s, and `num_warps` shows up in softmax as the knob for how wide each row's program runs. Start here to feel "memory-bound" in your hands before touching matmul.
- **flash-attention (Dao-AILab)** is the canonical *compute-bound, SRAM-reuse* system. Its whole design is keeping the attention tiles resident in SRAM and never materializing the full attention matrix in HBM — the execution model taken to its logical end. It also tunes `num_warps`/`num_stages` per head dimension, a concrete example of "the optimum is hardware- and shape-specific."
- **liger-kernel (LinkedIn)** is production grounding for memory-bound elementwise/reduction kernels — RMSNorm, RoPE, SwiGLU, fused cross-entropy. Read it for real block-size choices and benchmarking discipline on bandwidth-limited ops.
- **unsloth** grounds the end-to-end picture: fused finetuning kernels where occupancy and autotune trade-offs are made against real QLoRA training workloads, not microbenchmarks.

---

## Common failure cases

*These failures are durable; their fixes evolve fastest — each names the pattern and leaves current specifics to you and your AI partner.*

- **The bigger block was slower.** You raised `BLOCK_SIZE` expecting more throughput and lost it, because the fp32 accumulator overflowed the register file and spilled to HBM-backed local memory (and/or shrank the grid below the scheduler's appetite). *Fix: treat block size as a tuned variable, not a "bigger is better" dial — sweep it with the register/occupancy trade in mind, and check for spills before trusting any single size.*
- **You optimized a memory-bound kernel for compute.** You fused arithmetic or chased tensor-core tricks on a kernel that spends its life waiting on HBM, and nothing got faster. *Fix: compute arithmetic intensity and place the kernel on the roofline first; optimize the axis you are actually bound on.*
- **Register spills you never saw.** The kernel is correct and quietly half-speed because the compiler spilled silently — no error, no warning in normal output. *Fix: inspect register usage and spill counts with a hardware profiler (Ch.16's `ncu`) the moment a kernel underperforms its roofline.*
- **Forgot the fp32 accumulator.** You accumulated a fp16/bf16 matmul in the input dtype to "save registers" and the numbers drifted. *Fix: accumulate in fp32, downcast once after the loop — the named pattern from the matmul tutorial.*
- **Missing or wrong boundary mask.** The grid's last partial tile reads out of bounds, producing NaNs or garbage, because a `tl.load`/`tl.store` lacked a `mask=` (and `other=0.0`). *Fix: the masking discipline from Ch.03 — mask every boundary load and store, default unloaded lanes to a neutral value.*
- **A race on a shared output.** Split-K or a grouped reduction has multiple programs writing the same address with plain stores, so results are nondeterministic. *Fix: `tl.atomic_add` for the accumulation, and treat atomic contention as a tuned cost, not a free correctness patch.*

---

## Pair with your agent

- *"Take my kernel and place it on the roofline: estimate its arithmetic intensity from the FLOPs and HBM bytes it moves, tell me whether it's memory-bound or compute-bound on my specific GPU, and say which metric (GB/s or TFLOP/s) I should be reporting."*
- *"Walk through my kernel's register budget. Estimate registers-per-thread for my current `BLOCK_SIZE` and `num_warps`, and predict at which block size I'd hit the spill cliff on my GPU. Then suggest an autotune sweep around that point."*
- *"Explain the autotune config the tuner picked for my kernel. For the winning `BLOCK_SIZE`, `num_warps`, and `num_stages`, tell me the occupancy/latency-hiding trade each one represents — so I can transfer the intuition to my next kernel."*
- *"My kernel is correct but slower than the PyTorch op it replaces. Before changing code, help me figure out the bottleneck: is it bandwidth, occupancy, spills, or launch over-subscription? Name the one thing to fix first."*
- *"I have a split-K reduction with `tl.atomic_add` into a shared output. Show me how to estimate whether atomic contention on the hot addresses is costing me more than the extra K-dimension parallelism buys."*

---

## What's next

You now have the machine in your head: programs over SMs, warps in lockstep, registers and SRAM and HBM, occupancy and the spill cliff, and the roofline that tells you which way to push. Ch.16 makes this measurable and turns the knobs for you — `triton.testing.do_bench` for honest timing (with L2 flushing and warmup so you don't lie to yourself), `@triton.autotune` for searching the trade-off space this chapter mapped out, and Nsight Compute (`ncu`) for the hardware counters that reveal *why* a kernel is slow when the roofline says it shouldn't be.
