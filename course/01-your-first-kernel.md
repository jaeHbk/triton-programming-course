# Chapter 01 — Your first kernel

## TL;DR

A Triton kernel is the atomic unit of every GPU program you will write in this course. You write a single Python function decorated with `@triton.jit` that describes what *one program instance* does to *one block of data*; you launch a grid of those instances from the host; the compiler turns your block-level code into a real GPU kernel. No tiling strategy yet, no `tl.dot`, no autotuning — one grid, one block, one elementwise pass. This chapter is about getting that round-trip exactly right: pointer in, offsets computed, masked load, compute, masked store. Everything else in the course is variations and stacks on this same mechanism.

---

## Why this matters

Write a vector add in pure PyTorch — `z = x + y` — and it is already fast, because someone hand-wrote a CUDA kernel for it. Now fuse three of those operations together to save memory bandwidth, and you discover PyTorch launches three separate kernels with two round-trips to HBM in between. The arithmetic was never the bottleneck; the memory traffic was. That is the wall Triton exists to break.

Triton does not make the GPU faster. It gives you a way to write the kernel yourself — to decide exactly which bytes get read, what happens to them while they are in fast memory, and which bytes get written back — without dropping into CUDA C++ and managing threads, shared memory, and synchronization by hand. The model is *block-level*: you reason about tiles of data, the compiler reasons about threads. Once that split is in your head, you will write faster kernels and far fewer broken ones.

---

## The concept

### You write what one program does; the grid runs many

Imagine a print shop with a single job sheet and a stack of identical workers. The job sheet says: "take *your* page number, fetch that page from the warehouse, stamp it, file it back." You do not write a different sheet per worker. You write *one* sheet that reads "your page number" as a variable, then you tell the shop how many workers to hire. Each worker reads the same sheet, looks up its own number, and works on its own page. They never coordinate.

A Triton kernel is that job sheet. The `@triton.jit` function is written once and describes what a single *program instance* does. `tl.program_id(axis=0)` is "your page number." The **grid** is how many workers you hire. They all run the same code over different slices of the data, in parallel, with no communication. This is SPMD — Single Program, Multiple Data — and it is the only execution model Triton has.

When something is wrong, the diagnostic question becomes: is the job sheet wrong (your kernel logic), or did you hire the wrong number of workers (your grid)? Two different failures, two different fixes. Once you can separate them, debugging stops feeling like magic.

### Blocked program, scalar threads

Here is the mental flip that makes Triton click, and it is worth stating precisely because it is the opposite of CUDA.

- **CUDA (SIMT) is "scalar program, blocked threads."** You write scalar code for one thread — `float acc = 0; acc += A[m,k] * B[k,n];` — and express parallelism by *blocking the threads*: launching thousands of them and manually managing which element each one touches. You think in threads.
- **Triton is "blocked program, scalar threads."** You write *block-level* operations on whole tiles — `acc[BLOCK_M, BLOCK_N] += ...` — and the threads are scalar, hidden, and the compiler's problem. You think in tiles.

You never write a thread index in Triton. You write tile math, and the compiler handles, in its own words, "automatic coalescing, thread swizzling, pre-fetching, automatic vectorization, tensor-core-aware instruction selection, shared-memory allocation and synchronization, asynchronous copy scheduling." In CUDA every one of those is your job. That list is the deal Triton offers: you give up fine thread control, you get those optimizations for free. Coalescing in particular (Ch.03) is the big one — Triton arranges your loads so the hardware reads contiguous memory efficiently, which in CUDA you must engineer by hand.

### Tensors arrive as pointers

Inside a `@triton.jit` function you are not in normal Python. Only a restricted subset of Python plus the `tl.*` operations is legal, and a `torch.Tensor` argument does not arrive as a tensor — it arrives as a **pointer to its first element**. Pointer arithmetic is the whole game: `x_ptr + offsets`, where `offsets` is itself a tensor of integers, produces a *tensor of pointers*, one per element you intend to touch. You then `tl.load` that tensor of pointers to pull a block of values into registers.

This is why the kernel reads like address math, not array indexing. You are computing *where* your block lives in memory and dereferencing it, not slicing a high-level array.

### From program id to a block of elements

Every elementwise kernel follows the same four-line opening: get your id, compute where your block starts, build the per-element offsets, mask the tail. Here is the canonical vector-add kernel — the shape, not your final code.

```python
import triton
import triton.language as tl

@triton.jit
def add_kernel(
    x_ptr, y_ptr, output_ptr,   # pointers to the first element of each tensor
    n_elements,                 # total number of elements (a runtime int)
    BLOCK_SIZE: tl.constexpr,   # compile-time tile size; MUST be set at launch
):
    pid = tl.program_id(axis=0)            # which worker am I, on axis 0
    block_start = pid * BLOCK_SIZE         # where my block begins
    offsets = block_start + tl.arange(0, BLOCK_SIZE)  # the indices I own
    mask = offsets < n_elements            # guard the tail when n % BLOCK_SIZE != 0
    x = tl.load(x_ptr + offsets, mask=mask)  # load my block (masked-off lanes skipped)
    y = tl.load(y_ptr + offsets, mask=mask)
    output = x + y                         # block-level add: a whole tile at once
    tl.store(output_ptr + offsets, output, mask=mask)  # write my block back
```

Read it as one worker's job: I am worker `pid`, my block of `BLOCK_SIZE` elements starts at `pid * BLOCK_SIZE`, here are my indices, here is the mask that zeroes out indices past the end of the array, load, add, store. Multiply that by a grid of workers and the whole array is covered.

### `tl.arange` and `BLOCK_SIZE` must be powers of two

`tl.arange(start, end)` builds a contiguous integer range `[start, end)`, and `end - start` **must be a power of two**. That constraint flows straight into `BLOCK_SIZE`: tile sizes are 128, 256, 512, 1024 — never 100 or 768. This is not arbitrary; it is what lets the compiler vectorize and lay out registers cleanly. A non-power-of-two `tl.arange` is a compile error, not a runtime surprise.

`BLOCK_SIZE` is annotated `tl.constexpr` — a compile-time constant. Any value used to shape a tensor (anything feeding `tl.arange`) must be `constexpr`, because the compiler bakes the shape into the generated code. Forget the annotation and you get a compile error. A consequence worth filing away now: each distinct `constexpr` value compiles a *separate* kernel (Ch.07). Two block sizes, two compilations.

### Masking is how you handle ragged edges

Your array length is rarely a clean multiple of `BLOCK_SIZE`. The last worker's block runs off the end of the data. Without protection, those out-of-bounds addresses are a memory-corruption bug — sometimes a crash, sometimes silent garbage that pollutes a neighboring tensor.

The `mask=` argument is the fix. `mask = offsets < n_elements` is a boolean tensor; where it is false, `tl.load` simply does not touch that address and `tl.store` does not write. The masked lanes are inert. This single line is the difference between a kernel that works on arrays of any length and one that corrupts memory on most of them. You will write some form of this mask in nearly every kernel in this course.

### The `other` argument, and why reductions need it

`tl.load` has a second masking argument that is invisible until it bites you: `other=`. When a lane is masked off, what value does it *return*? With `other=None` (the default), the masked-out value is **undefined**. For a plain elementwise add that is harmless — you mask the store too, so the garbage never lands.

But the moment you reduce — `tl.sum`, `tl.max`, the softmax of Ch.05 — undefined masked values poison the result. A masked lane feeding a `tl.max` might contribute garbage larger than your real maximum. The rule: **in any masked reduction, set `other` to the neutral element.** Zero for a sum, `float('-inf')` for a max. Skip it and you get NaNs and silently wrong numbers that survive long enough to ruin a training run.

```python
# Loading a row for a reduction — note the neutral 'other'.
row = tl.load(row_ptr + offsets, mask=mask, other=float('-inf'))  # -inf is neutral for max
m = tl.max(row, axis=0)                                           # masked lanes can't win
```

### Launching from the host: the grid

The kernel is half the picture. The other half is the host-side launch that decides how many program instances run and feeds in the runtime arguments. The shape:

```python
def add(x, y):
    output = torch.empty_like(x)            # allocate the output
    assert x.device == y.device == output.device
    n_elements = output.numel()
    # grid = how many program instances run in parallel.
    # cdiv = ceil division = enough blocks to cover every element.
    grid = lambda meta: (triton.cdiv(n_elements, meta['BLOCK_SIZE']), )
    add_kernel[grid](x, y, output, n_elements, BLOCK_SIZE=1024)  # launch
    return output                            # NOTE: launch is async; see below
```

Three things to internalize. **The launch syntax is `kernel[grid](args...)`** — you subscript the kernel with the grid, then call it with the runtime arguments; `constexpr` arguments go by keyword. **The grid is a tuple of ints or a callable** that receives the metaparameters and returns that tuple — the "meta-lambda" form lets the grid read an autotuned `BLOCK_SIZE` (Ch.07) at launch time. **`triton.cdiv(n, b)` is ceil division**, the number of blocks needed to cover `n` elements with blocks of size `b`; it is also available device-side as `tl.cdiv`.

### The launch is asynchronous

`add_kernel[grid](...)` returns immediately. The kernel has been *queued* on the GPU, not finished. For correctness this is usually fine — PyTorch serializes work on the same stream, so a later read sees the result. For *timing* it is a trap: wrap a launch in `time.time()` and you will measure the queue, not the compute. You need an explicit `torch.cuda.synchronize()` (or a CUDA-event timer, or `triton.testing.do_bench`, which handles this for you) before you trust a number. Remembering the launch is async is the single most common reason a "blazing fast" kernel turns out to be a stopwatch on an empty queue.

### The whole round-trip

```mermaid
flowchart TD
    A["Host: allocate output, assert devices"] --> B["Compute n_elements, define grid = cdiv(n, BLOCK_SIZE)"]
    B --> C["Launch: add_kernel[grid](x, y, out, n, BLOCK_SIZE=1024)"]
    C --> D["GPU runs grid of program instances in parallel"]
    D --> E["Each instance: pid -> offsets -> mask -> load -> add -> store"]
    E --> F["Host: synchronize before reading or timing"]
    F --> G["Return output"]
```

The host sets up data and decides the grid; the GPU runs many copies of your one function; each copy owns one block; you synchronize before you trust the result. Same skeleton whether the kernel adds two vectors, normalizes a row, or runs attention — the body of the function changes, this scaffolding does not.

### A first taste of tuning: `num_warps`

You can launch the kernel above and it works. But you have already met two of the knobs you will turn for performance later. `BLOCK_SIZE` is the obvious one — how much data each instance chews through. The other is `num_warps`, passed at launch or set by autotuning (Ch.07): the number of warps (groups of 32 threads) the compiler uses *per program instance*. `num_warps=4` is the default, giving 128 threads per instance; `num_warps=8` gives 256. More warps can hide memory latency on bandwidth-bound kernels and is one of the first things autotuning sweeps. You do not need it today — just know the dial exists, and that it controls the *hidden* thread count you otherwise never touch.

### What you have actually built

This kernel is memory-bound: it reads `2N` floats, writes `N`, and does almost no arithmetic. Its speed is set entirely by HBM bandwidth, which is exactly why fusing operations into one kernel — doing more work per byte loaded — is the recurring theme of everything ahead (Ch.04 on tiling, Ch.05 on fused softmax, Ch.06 on attention). You have not written a fast kernel yet. You have written the *first correct one*, and you now own the four primitives — `program_id`, `arange`, `mask`, `load`/`store` — that every other kernel in this course is built from.

---

## Real-system notes

- **Official Triton tutorial `01-vector-add.py`** is the strong home reference for this chapter. It is the exact pattern above: `program_id` → `arange` → `mask` → `load`/`add`/`store`, with the `triton.cdiv` grid lambda and a `triton.testing` benchmark harness that correctly handles the async launch. Read it first; it is the cleanest version of everything here.
- The **Triton programming guide, chapter 1**, is where the "blocked program, scalar threads" framing and the verbatim list of compiler-handled optimizations (coalescing, swizzling, shared-memory management, async copy scheduling) come from. Worth reading once for the *why* behind the model, not the API.
- **`02-fused-softmax.py`** is your next stop and the canonical home for the `other=`-neutral-value rule: it masks loads with `other=-inf` so the row max is never corrupted by padding lanes. The numerical-stability discipline you met here in miniature is load-bearing there.
- **flash-attention** (Dao-AILab), **liger-kernel** (LinkedIn), and **unsloth** all open their kernels with this same skeleton — `program_id`, offsets, masks — before layering on `tl.dot`, multi-dimensional grids, and tuned `num_warps`/`num_stages`. liger-kernel's RMSNorm and CrossEntropy kernels are a good, readable production example of the masked-load pattern surviving into real code.

---

## Common failure cases

*These failures are durable; their fixes evolve fastest — each names the pattern and leaves current specifics to you and your AI partner.*

- **A non-power-of-two `BLOCK_SIZE`.** You pick 1000 or 768 to "match the data" and the kernel refuses to compile, because `tl.arange` demands a power of two. *Fix: always size tiles as powers of two (128/256/512/1024) and let the mask handle the ragged remainder, not the block size.*
- **A missing mask on a ragged array.** The kernel works on lengths that happen to divide `BLOCK_SIZE` and corrupts memory on the rest — a crash on a good day, silent neighbor-tensor pollution on a bad one. *Fix: the `offsets < n_elements` mask on every `load` and `store`, every time, even when "it'll always be a multiple."*
- **A masked reduction with no `other`.** Sum or max over a masked block returns NaN or garbage because masked lanes carried undefined values into the reduction. *Fix: the neutral-element rule — `other=0` for sums, `other=float('-inf')` for max — set at the load, not patched afterward.*
- **A shape parameter that isn't `constexpr`.** Anything feeding `tl.arange` must be `tl.constexpr`; forget the annotation and the compiler cannot bake the shape and errors out. *Fix: annotate every tile-dimension argument `tl.constexpr` and pass it by keyword at launch.*
- **Timing the queue, not the kernel.** A launch returns instantly, so a naive `time.time()` around it measures nothing and reports an impossibly fast kernel. *Fix: synchronize before reading the clock, or hand timing to `triton.testing.do_bench`, which does it correctly.*
- **A grid that doesn't cover the data.** Integer-dividing instead of `cdiv`, or an off-by-one in the grid lambda, leaves the tail block unlaunched and the last elements untouched. *Fix: `triton.cdiv(n, BLOCK_SIZE)` for the grid, and verify output length, not just that it ran.*

---

## Pair with your agent

A few prompts that work well on this chapter:

- *"Write a vector-add kernel for my tensor shapes, then deliberately drop the mask and show me — with a real run on a non-multiple length — exactly how the corruption surfaces and where I'd catch it."*
- *"Take my elementwise op and write both the `@triton.jit` kernel and the host launcher, including the device asserts and the `cdiv` grid lambda. Explain each line of the launch as you go."*
- *"Show me a correct benchmark of my kernel using `triton.testing.do_bench`, then show me the naive `time.time()` version and quantify how badly the async launch fools me."*
- *"Convert a kernel of mine that uses `tl.sum` to add proper `other=` neutral values, and construct a masked input that produces a NaN without it so I can see the failure firsthand."*
- *"Walk me through `01-vector-add.py` from the official Triton tutorials line by line, then have me rewrite it from scratch for a fused `x*2 + y` so I prove I own the four primitives."*

---

## What's next

One kernel over one block is the atom. Ch.02 takes the same SPMD model into two dimensions — a grid over rows *and* columns — and introduces the idea that *how* you map program ids to data (the access pattern) decides whether the hardware reads memory efficiently or wastes most of its bandwidth. That is the boundary where "it works" turns into "it's fast."
