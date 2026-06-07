# Chapter 02 — The program model

## TL;DR

Ch.01 ran one kernel and got a number back. This chapter explains what that kernel *is*. Triton's defining choice — the one everything else hangs off — is that you write code for a *block* of data, not for a thread. The compiler launches many copies of your kernel (a grid of "programs"), hands each one an integer ID, and you turn that ID into a slice of memory the program owns. Inside the kernel you reason in tiles — load a block, compute on the block, store the block — and the compiler invents the threads, the coalescing, the shared-memory shuffling underneath. CUDA calls this "Scalar Program, Blocked Threads"; Triton flips it to "Blocked Program, Scalar Threads." Get the program-id-to-offset mapping and the mask right and the rest of the language is detail. Get them wrong and you corrupt memory silently.

---

## Why this matters

You write your first kernel by copying the vector-add tutorial. It works on a tensor of 1024 elements. You ship it, someone passes a tensor of 1000 elements, and your program reads 24 elements past the end of the buffer. No crash — just garbage that occasionally becomes a NaN three layers downstream, in a different kernel, an hour into training. You spend a day with `cuda-memcheck` before you find it.

The bug was never in the math. It was in the *boundary*. You launched `ceil(1000 / 1024) = 1` program, that program tried to touch 1024 elements, and 24 of them did not exist. The fix is one line — a `mask` — but you cannot write that line until you understand that a Triton kernel is one program among many, each responsible for a fixed-size block that may run off the end of real data. That mental model is the whole chapter. Everything later — coalescing (Ch.03), tiling matmul (Ch.06), online-softmax (Ch.07) — assumes you already think in blocks and masks.

---

## The concept

### One thread is the wrong unit

Think of painting a long fence. The CUDA way: hire one painter per plank, give every painter the *same* one-plank instruction sheet, and spend your management energy choosing how many painters share a ladder and how they hand off buckets. The painters are scalar — each does a trivially small job — and *you*, the manager, do all the blocking. The Triton way: hire a handful of crews, give each crew an instruction sheet that says "paint planks 0 through 63," and let the crew foreman figure out internally how to split the work, share the bucket, and not bump elbows. You manage *crews and their stretches of fence*, never individual brushstrokes.

That is the entire pivot. In CUDA you write the brushstroke and orchestrate the painters. In Triton you write the stretch-of-fence and the compiler orchestrates the crew.

### Blocked program, scalar threads

The official framing is worth memorizing because it is the cleanest one-line summary of why Triton exists:

- **CUDA (SIMT) is "Scalar Program, Blocked Threads."** You write scalar code that runs once per thread — `float acc = 0; acc += A[m,k] * B[k,n];` — and you express parallelism by *blocking the threads*: choosing block dimensions, managing shared memory, syncing by hand.
- **Triton is "Blocked Program, Scalar Threads."** You write block- or tile-level operations — `acc[MB, NB] += A[m:m+MB, k:k+KB] @ B[...]` — and the *program* is blocked. The threads are scalar and hidden. You never name a thread.

You reason about tiles, not threads. This is not a convenience layer over CUDA; it is a different unit of thought.

### What the compiler does so you do not

When you hand the compiler a block-level program, it takes over the entire intra-SM bookkeeping that CUDA makes you do by hand. The verbatim list of what `@triton.jit` handles for you: automatic coalescing, thread swizzling, pre-fetching, automatic vectorization, tensor-core-aware instruction selection, shared-memory allocation and synchronization, and asynchronous-copy scheduling. It decides how to partition the block's work across threads using block-level data-flow analysis.

```mermaid
flowchart TD
    A["You write: block-level program<br/>(load tile, compute tile, store tile)"] --> B["@triton.jit compiler"]
    B --> C["Coalescing &amp; vectorization"]
    B --> D["Shared-memory alloc &amp; sync"]
    B --> E["Thread swizzling &amp; scheduling"]
    B --> F["Tensor-core instruction selection"]
    C --> G["GPU threads<br/>(scalar, hidden from you)"]
    D --> G
    E --> G
    F --> G
```

Everything in the middle row is manual in CUDA. In Triton it is the compiler's job. That is the trade: you give up fine thread control, you get back the ability to write a fast kernel in twenty lines.

### The grid: many copies of one kernel

When you launch a kernel you do not call it once. You launch a **grid** — a 1-, 2-, or 3-dimensional set of *program instances*, each an independent copy of your kernel running in parallel. The grid is just a tuple of integers (or a callable that returns one). The official definition: the grid "denotes the number of kernel instances that run in parallel."

Each instance gets a coordinate. Inside the kernel you read your own coordinate with `tl.program_id(axis)` — Triton's analog of CUDA's `blockIdx`, but at *program* granularity, not thread granularity. `tl.num_programs(axis)` tells you the total along that axis. Axis is 0, 1, or 2.

```mermaid
flowchart LR
    G["grid = (4,)"] --> P0["pid=0"]
    G --> P1["pid=1"]
    G --> P2["pid=2"]
    G --> P3["pid=3"]
    P0 --> B0["elements 0..1023"]
    P1 --> B1["elements 1024..2047"]
    P2 --> B2["elements 2048..3071"]
    P3 --> B3["elements 3072..4095"]
```

The grid is the *only* parallelism you declare explicitly. Everything below the program — the warps, the threads — the compiler chooses.

### From program id to a block of elements

The canonical move, the one you will write in nearly every kernel, is turning your scalar `pid` into the *range of elements your program owns*. Three steps: find where your block starts, build the per-element offsets, then guard the tail.

```python
import triton
import triton.language as tl

@triton.jit
def add_kernel(x_ptr, y_ptr, output_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    # This is the shape of nearly every elementwise kernel — not your final code.
    pid = tl.program_id(axis=0)              # which program am I? (a scalar int)
    block_start = pid * BLOCK_SIZE           # first element this program owns
    offsets = block_start + tl.arange(0, BLOCK_SIZE)  # the BLOCK_SIZE indices, as a tensor
    mask = offsets < n_elements              # guard the tail when n_elements % BLOCK_SIZE != 0
    x = tl.load(x_ptr + offsets, mask=mask)  # tensor-of-pointers + mask → block load
    y = tl.load(y_ptr + offsets, mask=mask)
    output = x + y                           # block-level math; no thread in sight
    tl.store(output_ptr + offsets, output, mask=mask)
```

Two things deserve attention. The tensor args (`x_ptr`, `y_ptr`, `output_ptr`) arrive as **pointers to the first element** — a `torch.Tensor` is passed as a pointer, and `x_ptr + offsets` is *pointer arithmetic that produces a tensor of pointers*. And `tl.arange(0, BLOCK_SIZE)` requires its length to be a power of two; that is a hard compiler rule, not a suggestion.

### `tl.constexpr`: compile-time, not run-time

`BLOCK_SIZE` is annotated `tl.constexpr` for a reason. A constexpr argument is a *compile-time constant* — its value is baked into the compiled kernel. You need it because anything used as a tensor *shape* (the length inside `tl.arange(0, BLOCK_SIZE)`, the tile dimensions in a matmul) must be known at compile time. Forget the annotation and the compiler errors out.

The consequence to internalize: each distinct constexpr value compiles a *separate* kernel. Launch with `BLOCK_SIZE=512` and then `BLOCK_SIZE=1024` and you have compiled two kernels. This is the mechanism autotuning exploits (below) — and the reason a poorly chosen `key` can recompile far more than you meant to.

### Launching: subscript with the grid, call with the args

From Python the launch has a distinctive two-part syntax: subscript the kernel with the grid, then call it with the arguments. Constexpr arguments are passed by keyword.

```python
def add(x, y):
    output = torch.empty_like(x)
    assert x.device == y.device == output.device
    n_elements = output.numel()
    # grid is a Tuple[int] OR a callable(meta) -> Tuple[int]. The meta-lambda reads
    # metaparameters (like an autotuned BLOCK_SIZE) at launch time.
    grid = lambda meta: (triton.cdiv(n_elements, meta['BLOCK_SIZE']),)
    add_kernel[grid](x, y, output, n_elements, BLOCK_SIZE=1024)  # kernel[grid](args, CONSTEXPR=...)
    return output  # NOTE: launch is async — no implicit synchronize happened here
```

`triton.cdiv(n, b)` is ceiling division — the number of blocks needed to cover `n` elements with blocks of size `b`. It is also available device-side as `tl.cdiv`. The grid-as-callable ("meta-lambda") is what lets the grid *depend on* an autotuned block size you do not know until launch: the lambda receives the chosen `meta` dict and computes the grid from it.

The wrapper pattern is worth keeping as a template: allocate the output with `torch.empty_like`, assert matching devices, compute `n_elements`, define the grid, launch, return. That is the boundary between PyTorch-land and kernel-land.

### The kernel launch is asynchronous

The launch above *returns immediately*. The kernel may not have finished — or even started — when `add` returns. There is no implicit `torch.cuda.synchronize()`. For correctness this rarely matters (PyTorch's stream ordering handles dependencies), but for *timing* it matters enormously: wrap a launch in a naive `time.time()` and you will measure the launch overhead, not the kernel. Ch.10 covers benchmarking properly; for now, just hold the fact that "the function returned" and "the GPU is done" are two different events.

### Masking is not optional

The `mask` argument is the load-bearing safety mechanism of the block model. The contract: "if `mask[idx]` is false, do not load the data at `pointer[idx]`." That is what stops your last program from reading off the end of the buffer when `n_elements` is not a multiple of `BLOCK_SIZE`. Without it, an out-of-bounds program corrupts memory — and because GPUs do not always fault on OOB reads, it corrupts *silently*.

There is a companion you cannot skip in reductions: `other=`. "If `mask[idx]` is false, return `other[idx]`." If `other` is `None`, the masked-out value is **undefined**. For a plain elementwise copy you may get away with it. For a reduction — a `tl.sum`, a `tl.max` — an undefined value will poison the result. You *must* supply a neutral element: `0` for a sum, `float('-inf')` for a max. This is exactly the trap the softmax kernel in Ch.07 lives or dies on.

```mermaid
flowchart TD
    A["offsets = block_start + arange(0, BLOCK_SIZE)"] --> B{"mask = offsets &lt; n_elements?"}
    B -->|true| C["load real data at pointer[idx]"]
    B -->|false| D{"other supplied?"}
    D -->|yes| E["use other[idx]<br/>(0 for sum, -inf for max)"]
    D -->|no| F["UNDEFINED value<br/>→ silent NaN/garbage"]
```

There is a second masking world you will meet later: **block pointers**, built with `tl.make_block_ptr`. Those do not take `mask`/`other` at all — they use `boundary_check` (a tuple of dims) plus `padding_option` (`''`, `'zero'`, or `'nan'`, where `''` is again undefined). The two modes are mutually exclusive: tensor-of-pointers uses `mask`/`other`; block-pointers use `boundary_check`/`padding_option`. Ch.06 uses block pointers for matmul; for now, know they exist and that the *same* boundary discipline applies under a different spelling.

### The block size is a tuning knob, and so is the warp count

`BLOCK_SIZE` is not just a correctness parameter; it is the single biggest performance lever in an elementwise kernel. Too small and you launch a huge grid with poor per-program work; too large and you blow out registers or shared memory and the compiler spills. You do not have to guess. `triton.autotune` benchmarks a set of `triton.Config`s and picks the fastest for a given input shape:

```python
@triton.autotune(
    configs=[
        triton.Config({'BLOCK_SIZE': 1024}, num_warps=4),
        triton.Config({'BLOCK_SIZE': 2048}, num_warps=8),
        triton.Config({'BLOCK_SIZE': 4096}, num_warps=8, num_stages=3),
    ],
    key=['n_elements'],  # re-benchmark only when n_elements changes
)
@triton.jit
def add_kernel(x_ptr, y_ptr, output_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    ...  # same body as before
```

`@triton.autotune` goes *above* `@triton.jit`. The `key` lists the argument names whose change re-triggers benchmarking — pick it carefully, because too broad a key means re-benchmarking on every new shape. Two `Config` knobs matter from day one: `num_warps` (default 4) sets the threads per program instance — `num_warps=8` means 8×32 = 256 threads — and `num_stages` (default 3) controls software pipelining of loops, which mostly matters for matmul on newer hardware (SM80+). The deep treatment of *why* one config beats another — occupancy, register pressure, the trade-offs — is Ch.08. This is just the shape of the tool.

(One version note worth carrying: some `triton.Config` fields are newer and not stable across releases, and `warmup`/`rep` on `autotune` are deprecated. Ask your AI partner for the current signature rather than trusting any single example's exact keyword set.)

### The restricted Python inside a kernel

Inside `@triton.jit` you are not writing ordinary Python. You are writing a restricted subset — a chunk of plain Python control flow plus `tl.*` operations — that the compiler can lower to GPU code. You cannot call arbitrary libraries, allocate Python objects, or print freely. When you reach for something and the compiler rejects it, that is usually the boundary of the subset, not a bug in your logic. The practical instinct: express everything as operations on whole tensors/tiles (`tl.load`, `tl.dot`, `tl.sum`, `tl.where`), not as Python loops over individual elements. Element-by-element Python is exactly what the block model is built to let you stop writing.

---

## Real-system notes

- **Triton's `01-vector-add.py` tutorial is the home reference for this entire chapter.** The `pid → block_start → offsets → mask` pattern, the `triton.cdiv` grid lambda, the `kernel[grid](...)` launch syntax, and the `torch.empty_like` wrapper all come straight from it. If one file grounds the program model, it is this one.
- **`02-fused-softmax.py`** is where the `other=` neutral-element rule stops being theoretical: its masked loads use `-inf` so the row max is not corrupted by padding. Read it alongside this chapter to see why masking and reductions are the same concern.
- **`03-matrix-multiplication.py`** generalizes `tl.program_id` to a 2D grid and introduces the program-id *swizzling* (grouped ordering) that improves L2 reuse — the first place you see the grid layout itself become a performance decision (expanded in Ch.06).
- **flash-attention (Dao-AILab)** is the canonical production example of 2D/3D grids, hand-tuned `num_warps`/`num_stages`, and block pointers at scale. When you want to see the program model pushed hard, it is the reference.
- **liger-kernel (LinkedIn)** shows the same primitives — `program_id`, masking, `autotune` — in shipped fused kernels (RMSNorm, RoPE, CrossEntropy). It is the strongest reference for what the program model looks like once it has to survive production rather than a tutorial.

---

## Common failure cases

*These failures are durable; their fixes evolve fastest — each names the pattern and leaves current specifics to you and your AI partner.*

- **Out-of-bounds on non-multiple sizes.** The input length is not a multiple of `BLOCK_SIZE`, the last program runs off the end of the buffer, and the GPU silently returns garbage instead of faulting. *Fix: always compute `mask = offsets < n_elements` and pass `mask=` to every `tl.load`/`tl.store`.*
- **Masked reduction with no neutral element.** A masked `tl.sum` or `tl.max` reads undefined values for the padded tail because `other` was left as `None`, and the reduction result is NaN or wrong. *Fix: supply `other=0` for sums and `other=float('-inf')` for max — the neutral-element rule.*
- **Shape parameter not marked `tl.constexpr`.** A value used inside `tl.arange` or as a tile dimension is a plain runtime argument, so the compiler cannot fix the tensor shape and rejects the kernel. *Fix: annotate every shape/tile parameter `: tl.constexpr`.*
- **`BLOCK_SIZE` (or any `arange` length) not a power of two.** `tl.arange(0, BLOCK_SIZE)` requires a power-of-two length; an odd or arbitrary size is a compile error, not a slow path. *Fix: keep block dimensions powers of two and mask the remainder.*
- **Timing a launch as if it were synchronous.** A naive timer around `kernel[grid](...)` measures launch overhead, not kernel runtime, because the launch is asynchronous and returns before the GPU finishes. *Fix: synchronize or use a proper GPU timer / `triton.testing` benchmark (Ch.10).*
- **An autotune `key` that is too broad or too narrow.** Too broad and you re-benchmark on every new shape, paying tuning cost constantly; too narrow and a genuinely different shape reuses a config tuned for the wrong size. *Fix: set `key` to exactly the args that change the optimal config — usually the size dimensions that drive the work.*

---

## Pair with your agent

A few prompts that work well on this chapter, pointed at your own kernel:

- *"Take my elementwise kernel and walk me through the exact `pid → block_start → offsets → mask` mapping for an input whose length is not a multiple of `BLOCK_SIZE`. Show me which elements the last program touches with and without the mask."*
- *"My reduction kernel returns NaN on some inputs but not others. Check whether every masked `tl.load` that feeds a `tl.sum` or `tl.max` supplies the right `other` neutral element, and fix it."*
- *"Write the PyTorch wrapper for my kernel using the `torch.empty_like` + device-assert + `triton.cdiv` grid-lambda pattern, and explain why the launch being asynchronous means my current timing code is lying to me."*
- *"Add a `triton.autotune` block to my kernel with three or four `triton.Config`s and a `key` that matches my input shapes. Explain your `num_warps` choices and tell me which fields might not be stable across Triton versions so I can check the current docs."*
- *"Convert this elementwise kernel from the `mask`/`other` style to `tl.make_block_ptr` with `boundary_check`/`padding_option`, and explain when each masking mode is the right one for my access pattern."*

---

## What's next

You can now write a correct block-level kernel and launch a grid of them. The next question is whether it is *fast*. Ch.03 is about memory coalescing — why the *order* in which your program's threads touch memory decides whether you saturate bandwidth or waste 90% of it, how `offsets` layout controls that order, and why a kernel that is arithmetically perfect can still be ten times too slow because it reads memory the wrong way.
