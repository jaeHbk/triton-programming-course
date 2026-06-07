# Chapter 07 — Matrix multiplication

## TL;DR

Matmul is the kernel the whole field is judged on, and it's where every idea from the earlier chapters stops being optional. You tile the output into `[BLOCK_SIZE_M, BLOCK_SIZE_N]` blocks (Ch.05), each program loops over K in chunks of `BLOCK_SIZE_K` and accumulates partial products with `tl.dot` into an fp32 accumulator, masks the K-tail and the ragged output edges (Ch.04), reorders program ids into "groups" so neighbors share operands in L2, and lets `triton.autotune` pick block sizes per problem shape (Ch.06). Done right, a few hundred lines of Triton lands within ~1% of cuBLAS. This chapter is about *why* each of those moves is mandatory, not just what they are — the fp32 accumulator that defends precision, the group-M reordering that buys >10% from cache locality, and the K-loop that turns an O(N³) problem into a stream of tensor-core dot products.

---

## Why this matters

A first matmul kernel that "works" — passes a tiny `torch.allclose` on 64×64 inputs — will do three things in production that the small test never surfaced. It will return `nan` or visibly wrong numbers on real fp16 weights, because it accumulated thousands of K-products in fp16 and the partial sums drifted. It will read garbage and corrupt random output rows when K or M or N isn't a clean multiple of the block size, because nothing masked the tail. And it will run at maybe half of cuBLAS's throughput, because programs trampled each other's cache lines instead of sharing them.

None of these are exotic. They are the *default* behavior of the obvious kernel. Matmul is dense, it's bandwidth-and-compute-bound at the same time, and it is the workload your GPU was literally designed around — so the gap between "works on a toy" and "competitive with the vendor library" is wider here than anywhere else. The good news: the moves that close the gap are a small, fixed set. Learn them once on matmul and they transfer to every fused kernel you write afterward (Ch.08, Ch.09).

---

## The concept

### Matmul is a reduction you can't fit in SRAM

C = A·B where A is `[M, K]` and B is `[K, N]`. Each output element `C[m, n]` is a dot product over the full K dimension. The reduction skills from fused softmax (Ch.06) apply — but with a twist: K is large (thousands), and you cannot load a whole row of A and a whole column of B into SRAM at once for a useful tile. So you *stream* K. The output tile stays resident in registers as an accumulator; A and B are pulled in K-sized strips and consumed.

```mermaid
flowchart TD
    Start["program computes one output tile [BM, BN]"] --> Init["acc = zeros(BM, BN), dtype=fp32"]
    Init --> Loop{"more K strips?"}
    Loop -- yes --> LoadA["load A strip [BM, BK] (mask K-tail)"]
    LoadA --> LoadB["load B strip [BK, BN] (mask K-tail)"]
    LoadB --> Dot["acc = tl.dot(a, b, acc)  // fp32 accumulate"]
    Dot --> Adv["advance A/B pointers by BK"]
    Adv --> Loop
    Loop -- no --> Cast["c = acc.to(fp16)"]
    Cast --> Store["tl.store(c_ptrs, c, mask=c_mask)"]
```

The accumulator is the whole game: it's the one thing that survives every K iteration, and it's why the loop body is so cheap — load, multiply-accumulate, advance, repeat.

### Tiling: one program, one output tile

You decide the work split before launch. The grid is 1D — `pid = tl.program_id(axis=0)` — and you map that flat id onto a 2D grid of output tiles. `BLOCK_SIZE_M`, `BLOCK_SIZE_N`, and `BLOCK_SIZE_K` are all `tl.constexpr`, so the compiler specializes the kernel for each shape and can unroll and schedule aggressively. This is the block-SPMD model from Ch.02 at full strength: thousands of programs, each owning a rectangle of C, none of them aware of the others.

The number of tiles is `cdiv(M, BLOCK_SIZE_M) * cdiv(N, BLOCK_SIZE_N)`. `cdiv` (ceiling division) is why edges go ragged — the last tile in each direction usually overhangs the matrix, which is what the masks below are for.

### The K-loop and fp32 accumulation

Here is the load-bearing inner loop. Read the comments — this is the shape, not your final kernel.

```python
import triton
import triton.language as tl

@triton.jit
def matmul_kernel(
    a_ptr, b_ptr, c_ptr,
    M, N, K,
    stride_am, stride_ak,   # how to step one row / one col in A
    stride_bk, stride_bn,
    stride_cm, stride_cn,
    BLOCK_SIZE_M: tl.constexpr, BLOCK_SIZE_N: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr, GROUP_SIZE_M: tl.constexpr,
):
    pid = tl.program_id(axis=0)
    # --- group-M reordering happens here (see next section) ---
    pid_m, pid_n = grouped_pid(pid, M, N, BLOCK_SIZE_M, BLOCK_SIZE_N, GROUP_SIZE_M)

    # offsets into A's rows and B's cols; %M / %N keeps loads in-bounds
    offs_am = (pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)) % M
    offs_bn = (pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)) % N
    offs_k = tl.arange(0, BLOCK_SIZE_K)

    a_ptrs = a_ptr + (offs_am[:, None] * stride_am + offs_k[None, :] * stride_ak)
    b_ptrs = b_ptr + (offs_k[:, None] * stride_bk + offs_bn[None, :] * stride_bn)

    # the accumulator is fp32 even though A, B are fp16/bf16 — this is the precision fix
    accumulator = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32)

    for k in range(0, tl.cdiv(K, BLOCK_SIZE_K)):
        # mask the K tail: lanes past the real K read 0.0, which adds nothing to the dot
        a = tl.load(a_ptrs, mask=offs_k[None, :] < K - k * BLOCK_SIZE_K, other=0.0)
        b = tl.load(b_ptrs, mask=offs_k[:, None] < K - k * BLOCK_SIZE_K, other=0.0)
        # 3-arg form: multiply a@b and add into the running fp32 accumulator
        accumulator = tl.dot(a, b, accumulator)
        a_ptrs += BLOCK_SIZE_K * stride_ak
        b_ptrs += BLOCK_SIZE_K * stride_bk

    c = accumulator.to(tl.float16)   # cast back to storage dtype at the very end
    # ... output pointer math + masked store (see masking section)
```

Why fp32 accumulation is not negotiable: fp16 carries ~10 mantissa bits. Summing hundreds-to-thousands of products in fp16 loses low-order bits on every add — swamping (a large running sum eats a small new term) and cancellation compound until your relative error blows past any reasonable `torch.allclose` tolerance. Accumulating in fp32 keeps the partial sums accurate; the cast back to fp16 happens once, at the end. This isn't a Triton quirk — it's how the hardware works. Tensor cores natively multiply fp16/bf16 operands and accumulate into fp32. `tl.dot`'s accumulator is fp32 by design. Initialize the accumulator with `dtype=tl.float32` and never with the input dtype.

Note the loop form: current docs use `accumulator = tl.dot(a, b, accumulator)` — the 3-arg form that fuses the multiply with the accumulate. Older tutorials wrote `acc += tl.dot(a, b)`; it's semantically the same, just a version difference. Ask your AI partner which form your installed Triton prefers.

### Masking the K-tail (other=0.0, not -inf)

When `K % BLOCK_SIZE_K != 0`, the final K strip overhangs. The mask `offs_k[None, :] < K - k * BLOCK_SIZE_K` zeros the overhanging lanes, and `other=0.0` is *exactly right* here: a zero multiplied into the dot product contributes nothing, so the result is unchanged. This is the precise inverse of the softmax case from Ch.06, where you padded with `-inf` so the padding could never win the max. The rule that ties them together: **pick the masking fill value that is the identity for the reduction you're doing** — additive identity (0.0) for a sum/dot, the reduction's annihilator (-inf) for a max. Forget the K-tail mask and your dot reads uninitialized memory into the accumulator and silently corrupts the result.

### Masking the output edges

Symmetric problem at the store. The output tile for the last row/column block overhangs C, so guard the write:

```python
offs_cm = pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)
offs_cn = pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)
c_ptrs = c_ptr + stride_cm * offs_cm[:, None] + stride_cn * offs_cn[None, :]
c_mask = (offs_cm[:, None] < M) & (offs_cn[None, :] < N)
tl.store(c_ptrs, c, mask=c_mask)
```

Drop `c_mask` and a kernel that's correct on aligned shapes will write out-of-bounds the moment M or N isn't a clean multiple of the block size — sometimes a crash, sometimes a silent stomp on adjacent memory that surfaces as a bug three kernels later.

### Strides make the kernel layout-agnostic

You pass the strides of A, B, and C explicitly rather than assuming row-major. `a_ptrs = a_ptr + (offs_am[:, None] * stride_am + offs_k[None, :] * stride_ak)` builds a 2D block of pointers from a base pointer plus per-axis strides. Passing strides is what lets the same kernel handle a transposed B, a non-contiguous view, or a batched slice without a copy. Some kernels add `tl.assume(stride_am > 0)` and similar hints so the compiler can prove address expressions are well-behaved and optimize the arithmetic. Ask your AI partner whether your Triton version benefits from `tl.assume` here.

### Group-M reordering for L2 reuse

This is the single highest-leverage move in the chapter, and the least obvious. The naive row-major program ordering — finish all of row 0's tiles, then row 1, and so on — means that to produce the first row of output blocks you load every column block of B but reuse almost nothing across consecutive programs. Reordering the program ids so that a *group* of M-tiles runs together makes neighboring programs share the same B columns (and A rows), and those operands stay hot in L2.

```mermaid
flowchart LR
    subgraph RM["Row-major: poor reuse"]
      A0["pid 0..8 sweep all of B's columns,<br/>each B block touched once then evicted"]
    end
    subgraph GM["Group-M: shared operands stay hot"]
      A1["a GROUP_SIZE_M x N_tiles super-tile runs together,<br/>B columns reused across the group in L2"]
    end
    RM --> Slow["~90 block loads for first 9 outputs"]
    GM --> Fast["~54 block loads for the same 9 outputs"]
```

The id math, which lives at the top of the kernel:

```python
@triton.jit
def grouped_pid(pid, M, N, BLOCK_SIZE_M, BLOCK_SIZE_N, GROUP_SIZE_M):
    num_pid_m = tl.cdiv(M, BLOCK_SIZE_M)
    num_pid_n = tl.cdiv(N, BLOCK_SIZE_N)
    num_pid_in_group = GROUP_SIZE_M * num_pid_n
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP_SIZE_M
    # the last group may be smaller than GROUP_SIZE_M — clamp it
    group_size_m = min(num_pid_m - first_pid_m, GROUP_SIZE_M)
    pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
    pid_n = (pid % num_pid_in_group) // group_size_m
    return pid_m, pid_n
```

The `min(...)` clamp is the detail people get wrong — it handles the last group when `num_pid_m` isn't divisible by `GROUP_SIZE_M`. The payoff is real: in the tutorial's 9×9 example, the first nine outputs need ~90 block loads row-major versus ~54 grouped, and the measured gain on an A100 is >10% (roughly 220 → 245 TFLOPS). `GROUP_SIZE_M` is typically 8. This is pure addressing arithmetic — no extra memory, no extra compute, just a smarter traversal order that respects the cache.

### Autotuning over block shapes

There is no single best `(BLOCK_SIZE_M, BLOCK_SIZE_N, BLOCK_SIZE_K)` — the right tile depends on the problem dimensions, the dtype, and the GPU. So you don't guess; you let Triton sweep.

```python
@triton.autotune(
    configs=[
        triton.Config({'BLOCK_SIZE_M': 128, 'BLOCK_SIZE_N': 256, 'BLOCK_SIZE_K': 64,
                       'GROUP_SIZE_M': 8}, num_stages=3, num_warps=8),
        triton.Config({'BLOCK_SIZE_M': 64, 'BLOCK_SIZE_N': 64, 'BLOCK_SIZE_K': 32,
                       'GROUP_SIZE_M': 8}, num_stages=4, num_warps=4),
        # ... more configs ...
    ],
    key=['M', 'N', 'K'],   # re-benchmark when the problem shape changes
)
@triton.jit
def matmul_kernel(...):
    ...
```

`key=['M', 'N', 'K']` is the load-bearing part: it tells the autotuner to cache the winning config per shape and re-tune only when the shape changes. This is the autotuning trade-off from Ch.06 made concrete — `num_stages` controls software pipelining depth (how many K-strips are in flight to hide load latency), `num_warps` controls how many warps cooperate on a tile. HIP/AMD configs add knobs like `'matrix_instr_nonkdim': 16`. The first warm call on a new shape pays the sweep cost; every call after is free. Launch with a grid sized to the tiling: `grid = (triton.cdiv(M, META['BLOCK_SIZE_M']) * triton.cdiv(N, META['BLOCK_SIZE_N']),)`.

### tf32: the precision knob you should know exists

For fp32 *inputs*, Ampere+ tensor cores offer tf32 — 19-bit operands (10 mantissa bits) that run far faster than full IEEE fp32 at reduced precision. This is version-specific and is *not* shown in the published matmul tutorial. Older Triton exposed `tl.dot(a, b, acc, allow_tf32=True)`; current Triton uses `tl.dot(..., input_precision=...)` with `"tf32"` (default on Ampere+ for fp32 inputs), `"tf32x3"` (three passes for more accuracy), or `"ieee"` (full fp32, slower). If you feed fp32 inputs and care about the last few bits, this is the dial. Treat the exact spelling as version-dependent — confirm the current signature with your AI partner or the docs before you wire it in.

### Fused epilogue: do the next op for free

The accumulator is already sitting in registers in fp32 when the K-loop finishes — the perfect moment to apply an activation before the cast and store, so you never round-trip C through HBM just to read it back. Gate it on a `tl.constexpr` so it compiles away when unused:

```python
@triton.jit
def leaky_relu(x):
    return tl.where(x >= 0, x, 0.01 * x)

# inside the kernel, applied while still fp32:
if ACTIVATION == "leaky_relu":   # ACTIVATION: tl.constexpr
    accumulator = leaky_relu(accumulator)
c = accumulator.to(tl.float16)
```

This is the fusion thesis from Ch.06 again: the cheapest op is the one whose inputs are already in registers. Bias-add, GELU, the residual add — all candidates for the epilogue. The same principle scales all the way up to fused attention (Ch.08), where the entire softmax-and-second-matmul lives in the epilogue of the first.

### Measuring against cuBLAS

The honest scoreboard is TFLOPS: `2 * M * N * K * 1e-12 / (ms * 1e-3)` — the factor of 2 because each output element is a multiply *and* an add. Benchmark with `triton.testing.perf_report` across a sweep of square sizes. The bar is the vendor library: at 4096³ in fp16 a good Triton kernel lands around 216 TFLOPS against cuBLAS's ~218 (about 99% of peak), and at some sizes (e.g. M=N=K=1792) Triton edges ahead. If you're at 50–60% of cuBLAS, the culprit is almost always one of: missing group-M reordering, an autotune config space that's too small, or `num_stages`/`num_warps` left at unhelpful defaults. Profile before you guess.

---

## Real-system notes

- **Triton tutorial `03-matrix-multiplication.py` is the home reference for this entire chapter.** Tiling, the K-loop with 3-arg `tl.dot`, fp32 accumulation, the group-M id math, the K-tail and output masks, the autotune config list, the fused leaky-relu epilogue, and the `perf_report` TFLOPS benchmark all live there in one file. Read it top to bottom — it's the densest payoff in the tutorials.
- **`08-grouped-gemm.py`** generalizes the tiling to many small independent matmuls in one launch (the MoE / batched-expert pattern), where per-problem tiling and a single grid that fans across all problems matter more than peak single-GEMM throughput.
- **`09-persistent-matmul.py`** is the next evolution: instead of one program per output tile, launch ~`NUM_SM * occupancy` long-lived programs that loop over many tiles, amortizing launch overhead and keeping operands hotter — the same persistent-kernel shape the fused-softmax tutorial uses (Ch.06), applied to GEMM.
- **flash-attention (Dao-AILab)** is where the matmul-plus-fp32-accumulate pattern meets streaming softmax: QK^T and the attention·V product are both tiled matmuls with fp32 accumulators, fused so the N×N scores never touch HBM. If you understand this chapter's K-loop and Ch.06's online softmax, attention (Ch.08) is the composition of the two.
- **liger-kernel and unsloth** ship production fused-linear kernels (fused-linear-cross-entropy, projection layers) where the matmul epilogue does real work — and they are the best place to study bf16-vs-fp32 accumulation trade-offs and autotune configs tuned for actual LLM training shapes rather than benchmark squares.

---

## Common failure cases

*These failures are durable; their fixes evolve fastest — each names the pattern and leaves current specifics to you and your AI partner.*

- **fp16/bf16 accumulation drifts.** The accumulator was initialized in the input dtype, so summing thousands of K-products loses low bits and the kernel fails `torch.allclose` with a large relative error. *Fix: always `tl.zeros((BM, BN), dtype=tl.float32)`; cast to storage dtype once at the end.*
- **Forgotten K-tail mask.** When `K % BLOCK_SIZE_K != 0`, the last strip reads uninitialized memory into the dot product. *Fix: mask with `offs_k < K - k*BLOCK_SIZE_K` and fill `other=0.0` — zero is the additive identity for a dot.*
- **Missing output `c_mask` on ragged M/N.** The overhanging last tile writes out of bounds — a crash or a silent stomp on neighboring memory. *Fix: guard the store with `(offs_cm[:,None] < M) & (offs_cn[None,:] < N)`.*
- **Far below cuBLAS throughput.** The kernel is correct but slow because programs don't share operands in L2 or the autotune space is too thin. *Fix: add group-M reordering and widen the autotune config list (block sizes, `num_stages`, `num_warps`).*
- **Wrong masking fill value, copied from softmax.** Padding the K-tail with `-inf` instead of `0.0` poisons the dot product. *Fix: match the fill to the reduction — `0.0` for sum/dot, `-inf` for max (Ch.06).*
- **Stale autotune after a shape change.** A kernel tuned for one shape runs a bad config on a new one, or re-tunes on every call because the key is too broad. *Fix: set `key=['M','N','K']` so configs cache per shape and re-tune only when the shape actually changes.*

---

## Pair with your agent

A few prompts that work well on this chapter, tied to your own kernel:

- *"Here's my matmul kernel. Audit it against the six failure cases in Ch.07 — fp32 accumulator, K-tail mask, output mask, group-M, autotune key, masking fill values — and tell me which ones I'm missing before I benchmark."*
- *"Add group-M program-id reordering to my kernel and benchmark it against my current row-major version with `triton.testing.perf_report` at several square sizes. Show me the TFLOPS delta and confirm the `min()` clamp handles a non-divisible last group."*
- *"Build me an autotune config list for my GPU and my actual problem shapes (not benchmark squares). Sweep BLOCK_SIZE_M/N/K, num_stages, and num_warps, set `key=['M','N','K']`, and report the winning config per shape."*
- *"My fp16 matmul fails `torch.allclose` on real weights but passes on tiny inputs. Walk me through where precision is being lost and prove the fix is the fp32 accumulator by toggling just that one line."*
- *"Fuse a bias-add and GELU into my matmul epilogue while the accumulator is still fp32, gate it on a `tl.constexpr`, and show me the HBM traffic saved versus running the activation as a separate kernel."*

---

## What's next

You now have the full tiling-plus-streaming-reduction toolkit: tile the output, loop over K into an fp32 accumulator, mask both the tail and the edges, reorder for L2, and autotune the shape. Ch.08 takes the hardest possible application of it — fused attention — where two tiled matmuls and an online softmax (Ch.06) collapse into a single kernel that never materializes the N×N score matrix in HBM. Everything you just learned about accumulators, masking, and epilogues is the vocabulary that chapter is written in.
