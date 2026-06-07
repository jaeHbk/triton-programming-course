# Chapter 16 — Profiling and benchmarking

## TL;DR

A kernel that runs is not a kernel that's fast, and *"it feels faster"* is not a number. This chapter is the measurement discipline: identify the bottleneck before you touch anything (the roofline split between memory-bound and compute-bound, Ch.05), measure honestly with `triton.testing.do_bench` (which flushes the L2 cache and warms up so you don't lie to yourself), convert milliseconds into the throughput number that matters (GB/s for memory-bound kernels, TFLOP/s for compute-bound), sweep the design space with `perf_report` against a real baseline (cuBLAS / rocBLAS), and only then drop into NVIDIA Nsight Compute (`ncu`) to learn *why* — occupancy, register spills, warp stalls, memory throughput percent. The loop is: bottleneck → measure → attribute → change one thing → re-measure. Everything in Ch.12 through Ch.15 (block size, swizzling, autotuning, pipelining) only earns its place if this loop says it did.

---

## Why this matters

Without measurement, *"the kernel is slow"* is not actionable. With measurement, you can say: this softmax moves 40 GB at 1.1 TB/s on a card that can do 2.0, so it's memory-bound and leaving 45% on the table; this GEMM hits 220 TFLOP/s where cuBLAS hits 245, so the gap is L2 reuse, not compute. Profiling does not make kernels fast. It makes the slowness *legible* enough to fix — and, just as important, tells you when to **stop**, because you've hit the roofline ceiling and the next hour of tuning buys nothing.

The other reason it matters: every optimization chapter planted a knob whose value can only be settled empirically. Block size (Ch.13). L2 swizzling and `GROUP_SIZE_M` (Ch.14). `num_warps`, `num_stages`, the whole autotune config grid (Ch.15). None of those has a *correct* value you can reason out from first principles — bigger blocks can spill registers and *lose*, more pipeline stages can drop occupancy and *lose*. The only arbiter is a benchmark you trust. This chapter is where you build the instrument that decides.

---

## The concept

### Bottleneck first — never optimize blind

The single most expensive mistake in kernel work is optimizing the wrong thing: spending a day shaving compute off a kernel that spends 90% of its time waiting on HBM. Before you change a line, classify the kernel. The tool is the **roofline** from Ch.05: achievable performance = min(peak compute, arithmetic-intensity × peak bandwidth). Compute arithmetic intensity — FLOPs divided by bytes moved from HBM — and see which side of the ridge point you're on.

- **Memory-bound** (low AI, left of the ridge): elementwise add, softmax, layernorm, RMSNorm, dropout. The bottleneck is bytes. Optimize by moving fewer of them and moving them coalesced (Ch.06). The number you report is **GB/s**.
- **Compute-bound** (high AI, right of the ridge): large GEMM, attention. The bottleneck is FLOPs. Optimize by feeding the tensor cores — tiling, SRAM reuse, pipelining (Ch.15). The number you report is **TFLOP/s**.

The roofline ceiling is the *budget*; your measured GB/s or TFLOP/s is the *achieved throughput*. The gap between them is your remaining headroom. When the gap closes, you stop.

```mermaid
flowchart TD
    Start["Kernel works, now make it fast"] --> AI["Compute arithmetic intensity<br/>FLOPs / HBM bytes"]
    AI --> Ridge{"Left or right<br/>of ridge point?"}
    Ridge -- "low AI" --> Mem["Memory-bound<br/>report GB/s<br/>optimize: fewer + coalesced bytes"]
    Ridge -- "high AI" --> Comp["Compute-bound<br/>report TFLOP/s<br/>optimize: tiling + pipelining"]
    Mem --> Bench["do_bench → throughput"]
    Comp --> Bench
    Bench --> Gap{"Gap to roofline<br/>ceiling?"}
    Gap -- "large" --> Tune["Change ONE knob, re-measure"]
    Gap -- "small" --> Stop["Stop — at the ceiling"]
    Tune --> Bench
```

### `do_bench` — the honest stopwatch

`triton.testing.do_bench` is the workhorse. The important thing about it is everything it does that a naive `time.time()` loop does not:

```python
import triton
import triton.testing

# warmup and rep are TIME BUDGETS in milliseconds, not iteration counts —
# do_bench estimates how many iterations fit and runs that many.
ms = triton.testing.do_bench(
    lambda: my_kernel_launch(x, y, out),
    warmup=25,        # 25 ms of warmup before timing (JIT, clocks settle)
    rep=100,          # 100 ms of timed repetitions
    return_mode="median",   # 'min' | 'max' | 'mean' | 'median' | 'all'
)
# ms is the per-call runtime in MILLISECONDS.
```

Three things it does for you, all of which you would get wrong by hand:

- **Warmup.** The first launch pays JIT compilation and the GPU hasn't ramped its clocks. Timing it pollutes your number. `warmup=25` ms burns that off first.
- **L2 flush between reps.** This is the one people miss. If the same input sits warm in the 40 MB L2 across iterations, your second run reads from cache, not HBM, and your GB/s number is fiction. `do_bench` clears L2 between reps so every measurement starts cold — the realistic case.
- **Statistical honesty.** `return_mode='median'` resists outliers; `quantiles=[0.5, 0.2, 0.8]` returns median plus the 20th/80th percentiles so you can see the spread, not just a point estimate.

If you're benchmarking a backward pass, pass `grad_to_none=[x, w]` so the `.grad` tensors get reset to `None` each iteration — otherwise gradient *accumulation* across reps does extra work and inflates your timing.

### From milliseconds to the number that matters

`do_bench` gives you milliseconds. Nobody compares kernels in milliseconds across shapes — you convert to a throughput that's comparable. Which one depends on the bottleneck you classified above.

```python
# Compute-bound: a GEMM does 2*M*N*K floating-point ops (multiply + add).
def gemm_tflops(ms, M, N, K):
    return 2 * M * N * K * 1e-12 / (ms * 1e-3)

# Memory-bound: count every byte that crosses HBM (reads + writes).
# e.g. vector add reads 2 inputs, writes 1 output, all fp32:
def add_gbps(ms, n_elems, dtype_bytes=4):
    total_bytes = 3 * n_elems * dtype_bytes
    return total_bytes * 1e-9 / (ms * 1e-3)
```

The 2·MNK for GEMM is the standard FLOP count (one multiply, one add per inner-product term). For memory-bound kernels you count *bytes that actually cross HBM* — inputs read plus outputs written, not intermediate SRAM traffic. Then compare against the card's roofline: a 4096³ FP16 GEMM near 245 TFLOP/s on an A100 is excellent; a softmax at 1.9 of a 2.0 TB/s ceiling is done. The throughput number is what makes *"is this fast?"* answerable.

### Benchmark against a real baseline

A throughput number in isolation tells you less than a *ratio* to the best known implementation. For GEMM that baseline is **cuBLAS** (CUDA) or **rocBLAS** (HIP); for attention it's the reference flash-attention kernel; for elementwise it's the eager PyTorch op or `torch.compile`. The matmul tutorial plots Triton directly against cuBLAS — that comparison is the whole point, because it tells you whether your 220 TFLOP/s is good (cuBLAS does 230) or a problem (cuBLAS does 290).

The mechanism is `perf_report`, which sweeps a parameter and plots one line per provider:

```python
@triton.testing.perf_report(
    triton.testing.Benchmark(
        x_names=["M", "N", "K"],          # the swept dimensions
        x_vals=[128 * i for i in range(2, 33)],
        line_arg="provider",              # which arg distinguishes the plotted lines
        line_vals=["cublas", "triton"],
        line_names=["cuBLAS", "Triton"],
        ylabel="TFLOP/s",
        plot_name="matmul-performance",
        args={},                          # held fixed across the sweep
    )
)
def benchmark(M, N, K, provider):
    a = torch.randn((M, K), device="cuda", dtype=torch.float16)
    b = torch.randn((K, N), device="cuda", dtype=torch.float16)
    quantiles = [0.5, 0.2, 0.8]
    if provider == "cublas":
        ms, min_ms, max_ms = triton.testing.do_bench(
            lambda: torch.matmul(a, b), quantiles=quantiles)
    else:  # triton
        ms, min_ms, max_ms = triton.testing.do_bench(
            lambda: triton_matmul(a, b), quantiles=quantiles)
    perf = lambda ms: 2 * M * N * K * 1e-12 / (ms * 1e-3)
    return perf(ms), perf(max_ms), perf(min_ms)   # median, then the band
```

`line_arg` is the axis of comparison (here `provider`); `x_names`/`x_vals` is what you sweep. The output is a table and a plot showing exactly where your kernel matches the baseline and where it falls off — usually it's the small shapes (launch-overhead-bound) or the awkward non-power-of-two shapes (masking-heavy) where the gap opens.

### Validate before you trust the speed

A fast kernel that computes the wrong answer is worthless, and benchmarking it is worse than useless because it looks like a win. Validate numerics *before* you report throughput, every time:

```python
torch_out = torch.matmul(a, b)
triton_out = triton_matmul(a, b)
# fp16/bf16 GEMM accumulates error — use a tolerance, not exact equality.
triton.testing.assert_close(triton_out, torch_out, atol=1e-2, rtol=0)
```

Tolerances are dtype-dependent and you should ask your AI partner for the current sane defaults: fp16/bf16 GEMM needs a loose `atol` because of accumulation order; FP8 needs looser still (the matmul tutorial uses `atol=0.125` for FP8). The rule that doesn't change: **correctness gate first, throughput second.** A kernel that's 3× faster and 1% wrong is a bug with good PR.

### `do_bench` variants — graphs and Proton

Plain `do_bench` includes per-launch CPU overhead (the cost of dispatching the kernel). For tiny kernels launched in a tight loop — common in LLM inference — that overhead can dominate and obscure the GPU time you actually care about. Two variants address this:

- **`do_bench_cudagraph`** captures the launch into a CUDA graph and replays it, amortizing launch overhead to near zero. Use it when you suspect launch cost is contaminating the measurement, or when you'll deploy behind CUDA graphs anyway (Ch.18).
- **`do_bench_proton`** / **`do_bench_cudagraph_proton`** route the timing through **Proton**, Triton's built-in lightweight profiler. Proton attributes per-kernel GPU time and can fold in FLOP/byte counts, giving you the throughput number without you computing it by hand from milliseconds.

Match the variant to the question. Steady-state throughput on a big kernel: plain `do_bench`. Launch-bound inference loop: `do_bench_cudagraph`. Want attribution across several kernels in one call: Proton.

### When `do_bench` flags it, `ncu` tells you why

`do_bench` tells you a kernel is slow. It does not tell you *why* — for that you need the hardware counters, and the tool is **NVIDIA Nsight Compute (`ncu`)**. Think of `do_bench` as the smoke alarm and `ncu` as the inspection: you don't run the full inspection on every kernel, only on the one the alarm flagged.

```mermaid
sequenceDiagram
    participant You
    participant do_bench
    participant ncu as Nsight Compute
    You->>do_bench: time the kernel
    do_bench-->>You: 0.9 ms, 180 TFLOP/s (roofline says 250)
    Note over You: gap is large — why?
    You->>ncu: profile this one kernel
    ncu-->>You: occupancy 31%, registers/thread 168,<br/>spills detected, memory 88% busy
    Note over You: register pressure → low occupancy.<br/>Shrink BLOCK_SIZE or num_stages.
    You->>do_bench: re-measure after one change
    do_bench-->>You: 0.7 ms, 230 TFLOP/s
```

What `ncu` surfaces that `do_bench` cannot:

- **Achieved occupancy** — active warps per SM vs. the maximum. Low occupancy means the SM can't hide memory latency behind other warps' compute.
- **Register count and spills** — registers per thread, and whether the compiler spilled to local memory (HBM-backed — a major slowdown). This is the smoking gun for *"my bigger block got slower."*
- **Memory throughput percent** — how close to peak HBM bandwidth you actually hit. For a memory-bound kernel this *is* the score.
- **Warp stall reasons** — what the warps are waiting on (memory dependency, pipe busy, barrier). Tells you whether to attack memory or compute.

### The bigger-block-is-slower trap, made visible

This deserves its own beat because it's the most counterintuitive result in kernel tuning and the clearest demonstration of why you measure. Intuition says a bigger `BLOCK_SIZE` does more work per program, amortizes launch overhead, and should be faster. Often it's slower. Here's the chain:

Each thread has a finite register file (255 registers/thread max on NVIDIA). A larger block, plus fp32 accumulators (which you need for GEMM precision, Ch.13), raises registers-per-thread. Past the limit, the compiler **spills** registers to local memory — which is HBM-backed, so a "register" access becomes a global-memory round trip. Even before spilling, high register use lowers **occupancy** (fewer warps fit on an SM simultaneously), which kills the GPU's ability to hide latency by switching to another ready warp. So the bigger block does more work *per program* but each program runs slower and fewer overlap. Net loss.

You cannot reason your way to the crossover point — it depends on the kernel, the dtype, the architecture. You find it by sweeping block sizes through `perf_report` and reading the curve, then confirming the *mechanism* with `ncu` (it'll show the spill count and the occupancy drop). This is exactly why autotuning (Ch.15) exists: the machine tries the grid because you can't predict the winner.

### Let autotuning do the search — but verify the search space

`@triton.autotune` (Ch.15) turns the manual sweep above into an automatic one: it benchmarks every `triton.Config` in your list and caches the winner per `key`. Profiling and autotuning are the same activity at different scales — autotune *is* `do_bench` run over a config grid. Two profiling-flavored cautions:

```python
import triton

@triton.autotune(
    configs=[
        triton.Config({"BLOCK_SIZE_M": 128, "BLOCK_SIZE_N": 256, "BLOCK_SIZE_K": 64,
                        "GROUP_SIZE_M": 8}, num_stages=3, num_warps=8),
        triton.Config({"BLOCK_SIZE_M": 64,  "BLOCK_SIZE_N": 256, "BLOCK_SIZE_K": 32,
                        "GROUP_SIZE_M": 8}, num_stages=4, num_warps=4),
        triton.Config({"BLOCK_SIZE_M": 64,  "BLOCK_SIZE_N": 32,  "BLOCK_SIZE_K": 32,
                        "GROUP_SIZE_M": 8}, num_stages=5, num_warps=2),
    ],
    key=["M", "N", "K"],   # re-tune when these change; cache otherwise
)
@triton.jit
def matmul_kernel(...):
    ...
```

- **The autotuner only finds the best of what you give it.** If every config in the list has the same `num_stages`, autotune will never discover that pipelining helps — the search space is your responsibility. Profile to set the *bounds* of the grid; autotune searches *within* them.
- **`key` controls re-tuning cost.** Autotuning re-runs the benchmark whenever a `key` value changes. Too coarse a key and you ship a config tuned for the wrong shape; too fine and you pay tuning latency on every new shape. The first benchmarked call after a key change is slow on purpose — that's the search.

### Profile the realistic shape, not the friendly one

A kernel that's fast at 4096×4096×4096 (powers of two, perfectly divisible by every block size) can be mediocre at 4097×768×255 — the shape your model actually uses. Non-aligned shapes are masking-heavy (Ch.07): every boundary tile does a masked load with `other=0.0`, and the masked lanes are wasted work. Benchmark the shapes your workload runs, including the ugly ones. The `perf_report` sweep should cover the real distribution, not just the round numbers that make the plot look good. If you only ever measure friendly shapes, you'll ship a kernel that's "fast" everywhere except production.

### Report the whole picture, not the best number

The cheapest way to lie with a benchmark is to report `return_mode='min'` — the single fastest run, achieved once, never reproducible in steady state. Report the **median** as your headline and carry the spread (the 20th/80th percentile band from `quantiles`) so the variance is visible. A kernel with a 0.5 ms median and a 0.4–1.2 ms band is *not* the same as one with a 0.5 ms median and a 0.48–0.52 band, even though the medians match — the first will feel janky in production. Honest benchmarking shows the distribution; dishonest benchmarking shows the minimum and calls it the number.

---

## Real-system notes

- **Triton tutorials (`03-matrix-multiplication.py`)** is the strong home reference for this chapter. It contains the canonical `perf_report` + `do_bench` against cuBLAS, the TFLOP/s conversion (`2*M*N*K`), the `assert_close` validation gate, the autotune config grid, and the grouped/swizzled ordering whose >10% gain (220→245 TFLOP/s on A100) is *only* visible because the benchmark measures it. Read it as the reference benchmarking harness.
- **`01-vector-add.py` and `02-fused-softmax.py`** ground the memory-bound half: GB/s as the score, `perf_report` plotting Triton vs. eager PyTorch, and the L2-flush concern (a softmax that fits in cache benchmarks far too well without it).
- **flash-attention (Dao-AILab)** is the reference for benchmarking a compute-bound, tiled kernel where the win comes from SRAM reuse and online-softmax (Ch.10) rather than raw FLOPs — and where `num_stages`/`num_warps` are tuned *per head dimension*, a sweep you run exactly the way this chapter describes.
- **liger-kernel (LinkedIn)** ships production benchmarking methodology for memory-bound elementwise/normalization kernels (RMSNorm, RoPE, SwiGLU, fused cross-entropy) — a clean reference for how to measure block-size choices and report speedup-over-baseline for kernels you'll actually deploy in training.
- **unsloth** grounds the end-to-end view: profiling fused training kernels under real QLoRA/finetuning workloads, where the autotune/occupancy trade-off is decided by the whole-step throughput, not any single kernel's microbenchmark.

---

## Common failure cases

*These failures are durable; their fixes evolve fastest — each names the pattern and leaves current specifics to you and your AI partner.*

- **Benchmarking warm cache.** The input fits in L2, every rep reads from cache instead of HBM, and the memory-bound kernel reports double its real bandwidth. *Fix: the cold-measurement rule — use `do_bench` (it flushes L2 and warms up), and sanity-check the GB/s against the card's HBM ceiling; a number above the roofline means you measured cache.*
- **Optimizing the wrong side of the roofline.** Days spent shaving FLOPs off a kernel that spends its life waiting on memory, or vice versa. *Fix: classify before you touch — compute arithmetic intensity, place the kernel on the roofline (Ch.05), and attack only the binding resource.*
- **Reporting the minimum.** Headlining `return_mode='min'` produces a number achieved once and never again in steady state. *Fix: median-plus-band reporting — median as the headline, `quantiles` for the spread, so variance is part of the result.*
- **Validating after benchmarking, or not at all.** A fast kernel that's subtly wrong looks like a win until it corrupts a training run. *Fix: correctness gate first — `assert_close` with a dtype-appropriate tolerance before any throughput number is allowed to exist.*
- **Bigger block, slower kernel, no idea why.** A larger `BLOCK_SIZE` spilled registers to local memory and dropped occupancy, but the microbenchmark only shows "slower." *Fix: attribute with `ncu` — read registers/thread, spill count, and achieved occupancy; let autotune (Ch.15) search the size grid rather than guessing.*
- **Launch overhead masquerading as kernel time.** A tiny kernel benchmarked in a hot loop reports mostly CPU dispatch cost, not GPU work. *Fix: graph-replay timing — `do_bench_cudagraph` to amortize launch overhead, or Proton to attribute pure GPU time.*

---

## Pair with your agent

- *"For my kernel, help me compute arithmetic intensity and place it on the roofline for my GPU — am I memory-bound or compute-bound, and what's the ceiling I should be chasing in GB/s or TFLOP/s?"*
- *"Write a `do_bench` harness for my kernel that validates with `assert_close` first, then reports median and the 20th/80th-percentile band. Confirm it flushes L2 and warms up so I'm not benchmarking cache."*
- *"Build a `perf_report` sweep that plots my Triton kernel against the right baseline (cuBLAS / eager PyTorch / reference flash-attention) across the shapes my model actually uses — including the non-power-of-two ones."*
- *"My kernel hit a throughput plateau below the roofline. Walk me through profiling it with `ncu`: what counters to read (occupancy, registers/thread, spills, memory %, warp stalls) and how to translate each into a knob to turn."*
- *"I think my bigger block got slower from register spilling. Help me confirm it with `ncu`, then set up an autotune config grid that searches block size, `num_warps`, and `num_stages` so I stop guessing the winner."*

---

## What's next

You can now measure what your kernel is doing and prove whether a change helped. The next chapters spend that measurement budget on harder targets — the kernels where the win isn't a single knob but a structural rewrite. Ch.17 takes the profiling discipline you just built into fused and multi-pass kernels, where the benchmark has to weigh launch count against memory traffic across an entire operation, not one launch at a time.
