# Chapter 08 — Autotuning and pipelining

## TL;DR

The same kernel runs at half the speed it could because you guessed the block sizes. Triton's answer is not a cost model — it is empirical search: `@triton.autotune` benchmarks a list of `triton.Config` objects *on the actual device* for the actual shape and keeps the fastest. This chapter is about that search and the two knobs that dominate it: `num_warps` (how much parallelism each program gets) and `num_stages` (how deep the compiler pipelines the K-loop so async `tl.load`s for future tiles overlap the `tl.dot` on the current one). It is also about the cache that makes autotuning bearable, the `key` that decides when to re-tune, the L2-swizzling trick that reorders programs to reuse cache, and the honest trade-offs — first-call latency, register pressure, stale configs — that show up the moment you ship.

---

## Why this matters

You write a matmul kernel. It's correct. It hits 130 TFLOPS on an A100 and you ship it, satisfied. A week later someone benchmarks the same matmul against a tuned reference and it's pulling 245 TFLOPS — nearly double. Your kernel is not slower because the math is wrong. It's slower because `BLOCK_SIZE_M=64, BLOCK_SIZE_N=64, num_warps=4` was a reasonable guess and the hardware wanted `128, 256, num_warps=8, num_stages=3` for that shape. There was no error, no warning, no NaN. The kernel just quietly left half the machine on the floor.

This is the failure autotuning removes. Block sizes, warp counts, and pipeline depth interact with shared-memory capacity, register files, and memory latency in ways no human reliably predicts across shapes and GPUs. The right answer for a 4096×4096 matmul on an A100 is the wrong answer for a 512×512 one on an H100. Guessing leaves performance on the table silently. The cost is paid either in throughput you never notice missing, or in the search this chapter is about.

---

## The concept

### Meta-parameters are the search space, not the algorithm

A Triton kernel has two kinds of parameters. The *data* parameters (pointers, sizes, strides) define what the kernel computes. The *meta-parameters* — `BLOCK_SIZE_M`, `BLOCK_SIZE_N`, `BLOCK_SIZE_K`, `GROUP_SIZE_M`, `num_warps`, `num_stages` — define *how* it's laid out on the hardware. The first set is fixed by the problem. The second set is a search space.

Meta-parameters are declared `tl.constexpr` so the compiler specializes the kernel for each concrete value — they're baked in at compile time, not passed at runtime. That's exactly why a sweep over them produces genuinely different machine code, not just different arguments. Each `triton.Config` in your autotune list is one point in that space, and the compiler builds a distinct kernel for it.

### Autotuning is empirical, not analytical

Here is the thing to internalize first: Triton does not *reason* about which config is fastest. It *runs* them. `@triton.autotune` takes a list of configs, executes each one on the device with your actual inputs, times them, and keeps the winner. It is a benchmark loop, not a heuristic.

```python
import triton
import triton.language as tl

@triton.autotune(
    configs=[
        # block dims live in the dict; num_warps/num_stages are kwargs.
        triton.Config({'BLOCK_SIZE_M': 128, 'BLOCK_SIZE_N': 256,
                       'BLOCK_SIZE_K': 64, 'GROUP_SIZE_M': 8},
                      num_stages=3, num_warps=8),
        triton.Config({'BLOCK_SIZE_M': 64,  'BLOCK_SIZE_N': 64,
                       'BLOCK_SIZE_K': 32,  'GROUP_SIZE_M': 8},
                      num_stages=4, num_warps=4),
        # ... a dozen more points in the space
    ],
    key=['M', 'N', 'K'],   # re-tune when any of these change
)
@triton.jit
def matmul_kernel(a_ptr, b_ptr, c_ptr, M, N, K, ...,
                  BLOCK_SIZE_M: tl.constexpr, BLOCK_SIZE_N: tl.constexpr,
                  BLOCK_SIZE_K: tl.constexpr, GROUP_SIZE_M: tl.constexpr):
    # the shape, not your final kernel — body omitted
    ...
```

The decorator sits *above* `@triton.jit`. The consequence is honest: the official matmul tutorial takes roughly two minutes to run, almost entirely because it is benchmarking the config sweep across a range of M/N/K shapes. Empirical search costs wall-clock time. You buy correctness about *your* hardware with it.

### The key decides when to re-tune

The `key` argument is the contract for caching. Per the docs, it is "an auto-tuning key whose change in values will trigger evaluation of all the provided configs." Concretely: Triton remembers the winning config keyed by the tuple of `key` argument values. Call the kernel again with the *same* key values and it reuses the cached winner instantly. Call it with a *new* shape — a different `M`, `N`, or `K` — and the full sweep fires again for that new key.

```mermaid
flowchart TD
    Call["Kernel call with shape (M,N,K)"] --> Lookup{"key tuple<br/>in cache?"}
    Lookup -- hit --> Reuse["Launch cached<br/>winning config"]
    Lookup -- miss --> Sweep["Benchmark every<br/>Config on device"]
    Sweep --> Store["Cache winner<br/>under this key"]
    Store --> Reuse
```

This is the single most important thing to get right about autotuning, and the most common way to get it wrong. If a parameter affects performance but is *not* in the `key`, a config tuned for one value gets silently reused for another. Forget to key on a dtype or a stride that changes the memory pattern, and you serve a stale, wrong config with no error. Get the `key` complete or pay for it in mystery slowdowns.

### num_warps: parallelism per program

`num_warps` is how many warps (groups of 32 threads on NVIDIA hardware) execute a single program instance. More warps means more parallelism inside one block and more pressure on occupancy — the ratio of active warps to the maximum the SM can hold. The matmul tutorial's large configs use `num_warps=8`; smaller tiles use `num_warps=4`.

There is no universal best. More warps can hide latency by giving the scheduler more independent work, but they share a fixed register file, so too many warps for a register-heavy kernel forces spills to local memory and *slows* you down. This is exactly the kind of interaction that's hopeless to predict and trivial to benchmark — which is the whole argument for autotuning. LayerNorm (Ch.10) even derives it heuristically: `num_warps = min(max(BLOCK_SIZE // 256, 1), 8)`, scaling warps with the row width.

### num_stages: software pipelining the K-loop

`num_stages` is the depth of *software pipelining* on the reduction loop. In a matmul, the inner loop walks over K-tiles: load an A-tile and a B-tile, `tl.dot` them into the accumulator, advance, repeat. Naively, each iteration stalls on the load before it can compute.

With `num_stages > 1`, the compiler restructures the loop so it issues *asynchronous* loads for future K-tiles while the `tl.dot` chews on the current tile. Memory latency hides behind compute. Picture a prefetch pipeline:

```mermaid
sequenceDiagram
    participant L as Async load unit
    participant C as Tensor cores (tl.dot)
    L->>C: tile k=0 loaded
    L->>L: prefetch tile k=1
    C->>C: dot(k=0)
    L->>L: prefetch tile k=2
    C->>C: dot(k=1) while k=2 loads
    C->>C: dot(k=2) while k=3 loads
    Note over L,C: loads of future tiles overlap dots of current ones
```

The trade-off is capacity. Each in-flight stage needs its own shared-memory buffers for the prefetched tiles, plus registers. Set `num_stages` too high and you overflow shared memory or the register file — the kernel fails to compile, or spills and runs slower. Three stages is a common sweet spot for matmul; the only way to know for your kernel and GPU is to put a few values in the config list and let the benchmark decide. (Triton's tutorial lists `num_stages` as a numeric option; the async-overlap mechanism is general Triton knowledge — ask your AI partner for the current scheduling details on your target architecture.)

### L2-cache swizzling: order the programs to reuse cache

Block size isn't the only lever. The *order* in which program instances run changes how much they reuse L2 cache. A matmul computes output tile `(pid_m, pid_n)`. The naive row-major ordering of `pid` marches across an entire output row before dropping to the next, so consecutive programs share very few input tiles in L2.

The fix is grouped (swizzled) ordering, controlled by `GROUP_SIZE_M`: process programs in column-major order *within* a group of rows, so neighboring programs reuse the same A and B tiles while they're still hot in L2.

```python
# Grouped program ordering for L2 reuse — the shape, not your final kernel.
pid = tl.program_id(axis=0)
num_pid_m = tl.cdiv(M, BLOCK_SIZE_M)
num_pid_n = tl.cdiv(N, BLOCK_SIZE_N)
num_pid_in_group = GROUP_SIZE_M * num_pid_n
group_id = pid // num_pid_in_group
first_pid_m = group_id * GROUP_SIZE_M
group_size_m = min(num_pid_m - first_pid_m, GROUP_SIZE_M)
# column-major within the group
pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
pid_n = (pid % num_pid_in_group) // group_size_m
```

The tutorial's own numbers: grouped ordering loads 54 input blocks where row-major loads 90 for the same output, a ">10%" speedup — 220 → 245 TFLOPS on an A100. `GROUP_SIZE_M` is itself a meta-parameter, so it goes in the config dict and gets swept like the rest. This is the coalescing-and-reuse intuition from Ch.03, applied at the granularity of *which program runs when* rather than which thread touches which byte.

### The masked, fp32-accumulated K-loop

Autotuning only matters if the kernel underneath is correct across the boundaries the configs create. Two disciplines carry over from earlier chapters. First, mask the loads at the K boundary so a tile that overhangs the matrix reads zeros, not garbage (Ch.04). Second, accumulate in fp32 even when inputs and outputs are fp16, for accuracy.

```python
accumulator = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32)
for k in range(0, tl.cdiv(K, BLOCK_SIZE_K)):
    # mask the ragged last K-tile; out-of-range lanes read 0.0
    a = tl.load(a_ptrs, mask=offs_k[None, :] < K - k * BLOCK_SIZE_K, other=0.0)
    b = tl.load(b_ptrs, mask=offs_k[:, None] < K - k * BLOCK_SIZE_K, other=0.0)
    accumulator = tl.dot(a, b, accumulator)   # fp32 accumulate
    a_ptrs += BLOCK_SIZE_K * stride_ak
    b_ptrs += BLOCK_SIZE_K * stride_bk
# apply a fused activation WHILE still in fp32, then cast down (Ch.09)
c = accumulator.to(tl.float16)
```

The accumulator stays fp32 "for higher accuracy" and any fused epilogue activation is applied before the cast, while precision is still high. The masked load is non-negotiable: drop the `mask=`/`other=` and a non-multiple K silently corrupts the result. Autotuning will happily benchmark a fast, wrong kernel.

### Activation as a constexpr knob

The same `tl.constexpr` mechanism that specializes block sizes also lets you select behavior at compile time. An `ACTIVATION: tl.constexpr` parameter lets one kernel source compile into a plain matmul or a matmul+ReLU, with no runtime branch and no separate file. This is the seam where autotuning meets fusion (Ch.09): the epilogue folds into the same kernel, the intermediate never touches HBM, and the config sweep tunes the fused whole.

### Pruning the config space

A large config list multiplies first-call latency — every config is a real on-device benchmark. The real API offers `prune_configs_by` with `early_config_prune`, `perf_model`, and `top_k` to cut the space before benchmarking: a cheap model or hand-written filter discards obviously-bad configs so only the survivors get timed.

This is API-level and version-stable, but it is *not* shown in the matmul tutorial — treat it as a tool you reach for when your sweep gets expensive, and ask your AI partner for the current signature. The default posture is simpler: keep the config list to a curated handful that you know spans the useful region, rather than a combinatorial explosion you then have to prune.

### The cache is per-process, and it's a liability too

The autotune cache lives in the process. It makes the second call cheap, but it has two sharp edges. First, the first call to each new shape pays the full sweep — in a latency-sensitive serving path, that one-time cost lands on a real request unless you warm it up. Second, the cache is only as correct as your `key`. A cache hit on an incomplete key is a *wrong* config served confidently. Warm the cache deliberately for the shapes you expect, and treat the `key` as a correctness invariant, not a performance hint.

### How the pieces compose

```mermaid
flowchart TD
    Configs["Config list:<br/>BLOCK sizes, GROUP_SIZE_M,<br/>num_warps, num_stages"] --> Tune["@triton.autotune<br/>benchmark on device"]
    Key["key=['M','N','K']"] --> Tune
    Tune --> Winner["Cached winner<br/>per key tuple"]
    Winner --> Kernel["Specialized kernel:<br/>swizzled pids +<br/>pipelined masked K-loop"]
    Kernel --> Perf["Throughput at<br/>the hardware's limit"]
```

Autotuning is the search; swizzling and pipelining are *what's being searched over*; the key and cache decide when the search re-runs. Get all four right and the kernel runs at the machine's limit on every shape you feed it — not just the one you happened to tune by hand.

---

## Real-system notes

- **Triton tutorial 03 (matrix-multiplication) is the home reference for this chapter.** It is where `@triton.autotune` over `triton.Config` with `key=['M','N','K']`, the `num_warps`/`num_stages` kwargs, the `GROUP_SIZE_M` L2-swizzle, and the masked fp32-accumulated K-loop all live together. The ~2-minute runtime *is* the autotuning sweep across shapes — that's the empirical search made visible.
- **Tutorial 06 (fused-attention)** shows autotuning on a harder kernel: it sweeps `BLOCK_M ∈ {64,128}`, `BLOCK_N ∈ {32,64,128}`, and `num_warps ∈ {4,8}` keyed on `["N_CTX", "HEAD_DIM", ...]`, with a `tl.static_assert(BLOCK_N <= HEAD_DIM)` guarding the config space. The forward pass is autotuned; the backward fixes `num_warps, num_stages = 4, 5` and fixed tiles — a reminder that not every kernel is worth tuning (Ch.11).
- **HIP/AMD configs** add `'matrix_instr_nonkdim': 16` to the dict. The portable lesson: the *space* of meta-parameters is architecture-specific, so a config list tuned on NVIDIA is a starting point, not a final answer, on AMD.
- **FlashAttention (Dao-AILab) and the matmul tutorial share DNA** — the K-loop pipelining and tile-reuse intuition are the same; attention adds the online-softmax state (Ch.11). Production kernels in **liger-kernel** and **unsloth** ship curated, hand-pruned config lists for the specific shapes LLM training hits, rather than tuning the whole space at runtime — exactly the warm-cache discipline this chapter argues for.
- **`prune_configs_by`** exists in the real API but is absent from tutorial 03; reach for it only when a large sweep's first-call latency hurts, and confirm the current signature against the docs.

---

## Common failure cases

*These failures are durable; their fixes evolve fastest — each names the pattern and leaves current specifics to you and your AI partner.*

- **Stale config from an incomplete key.** A perf-relevant argument — a dtype, a stride, a flag that changes the memory pattern — is missing from `key`, so a config tuned for one case is silently reused for another. No error, just a wrong-and-slow kernel. *Fix: make the autotune `key` a complete enumeration of every argument that changes the optimal layout, and treat it as a correctness invariant.*
- **num_stages too high.** Deep pipelining demands shared-memory buffers and registers per stage; overshoot and the kernel fails to compile or spills and slows down. *Fix: sweep a small range of `num_stages` (2–4 for matmul) and let the benchmark, not intuition, pick the depth your kernel and GPU can afford.*
- **First-call latency in the serving path.** The first request for a new shape eats the full config sweep, spiking p99. *Fix: warm the autotune cache offline for every shape you expect, or prune the config list to a curated handful.*
- **Benchmarking a fast, wrong kernel.** Drop the `mask=`/`other=` on a boundary load and autotuning cheerfully reports throughput for a kernel that returns garbage on non-multiple shapes. *Fix: verify correctness against a reference across ragged shapes *before* trusting any autotune numbers.*
- **Tuning a kernel that isn't compute-bound.** Sweeping configs on a tiny or memory-bound kernel buys nothing but wall-clock time. *Fix: profile first; reserve autotuning for kernels where the meta-parameters actually move the bottleneck, and hard-code sane defaults elsewhere.*
- **A combinatorial config explosion.** Throwing the full Cartesian product of block sizes × warps × stages at the tuner makes every cold start crawl. *Fix: hand-curate the list to points you know span the useful region, or apply `prune_configs_by`.*

---

## Pair with your agent

A few prompts that work well on this chapter:

- *"Take my hand-tuned kernel and wrap it in `@triton.autotune` with a config list spanning block sizes, `num_warps`, and `num_stages`. Benchmark guess-vs-tuned on my real shapes and tell me how much I was leaving on the floor."*
- *"Audit my autotune `key` against every argument my kernel takes. List anything that affects the optimal layout but is missing from the key, and explain the stale-config bug each omission would cause."*
- *"Sweep `num_stages` from 1 to 5 on my K-loop kernel for my GPU. Show me where it stops compiling or starts spilling, and explain the shared-memory/register pressure at the failure point."*
- *"Implement `GROUP_SIZE_M` L2-swizzling in my matmul and measure the input-blocks-loaded and TFLOPS before and after on my hardware. Make `GROUP_SIZE_M` a swept meta-parameter."*
- *"My first request to each new sequence length spikes latency. Write a cache-warming routine that pre-runs the autotuner for every shape my serving path will see, and prove the cold path disappears."*

---

## What's next

You can now make a *single* kernel run at the hardware's limit on any shape. The next lever is doing *more* per kernel launch. Ch.09 covers fusion — folding elementwise ops, normalizations, and activations into one kernel so intermediates stay in SRAM and registers instead of round-tripping through HBM. Autotuning tunes the fused whole; fusion decides what that whole contains.
