# Chapter 20 — Advanced hardware features

## TL;DR

Up to here you wrote portable kernels: tiles, masks, fp32 accumulation, autotuned block sizes. The hardware ran them well because the compiler scheduled them well. This chapter is about the levers you only reach for when the auto-scheduling is no longer enough — the ones gated behind a specific GPU generation. **Persistent kernels** launch a fixed grid capped at the SM count and loop over output tiles, amortizing launch and epilogue overhead and overlapping prologue with epilogue. **TMA** (the Tensor Memory Accelerator on Hopper and newer) does bulk async HBM↔SMEM copies through hardware tensor descriptors instead of pointer arithmetic. **Warp specialization** splits a program's warps into producer and consumer groups for explicit load/compute overlap — real only on Blackwell, software-pipelined elsewhere. Every one of these is *capability-gated, experimental, and version-volatile*: you query `supports_tma()` / `supports_ws()` before you use it, you keep a portable fallback path, and you pin a Triton version because the API surface moves under you. The discipline is the same one Ch.19 made about portability — these features buy you the last 20–40% of peak on the newest silicon, and they cost you a branch in your dispatch logic forever.

---

## Why this matters

You have a tuned matmul (Ch.07, Ch.08) that hits 85% of cuBLAS on an A100. You move it to an H100, expecting it to scale with the bigger machine, and it lands at 60% of the H100's cuBLAS. The math didn't change. What changed is that the H100's peak depends on hardware your portable kernel never touches: the Tensor Memory Accelerator that feeds the tensor cores without burning address-generation instructions, and a wider async pipeline that a fixed-grid persistent kernel keeps fuller than a one-tile-per-program launch ever can. cuBLAS uses them. Your kernel left them on the table — silently, with no error, exactly the way a wrong block size leaves throughput on the floor in Ch.08.

This is the failure this chapter removes, and it is a failure of *the newest hardware specifically*. On the GPU you tuned for, your portable kernel was excellent. The moment you target the generation the vendor is actively pushing — Hopper, Blackwell, CDNA4 — the gap between "good portable kernel" and "kernel that uses the silicon's headline features" widens. The catch, and the reason this is a frontier chapter and not a foundations one: these features are experimental, they require feature-gating so the same source still runs on older cards, and the exact API changes between Triton releases often enough that any signature here is a snapshot, not a contract. You learn the *shape* of each lever and you ask your AI partner for this week's spelling.

---

## The concept

### The premise: when auto-scheduling stops being enough

Everything before this chapter trusted the compiler to schedule memory and compute. `num_stages` (Ch.08) told it how deep to pipeline; it figured out the async loads, the buffering, the overlap. For the vast majority of kernels that is the right altitude — you express tiles and reductions, the compiler maps them onto the machine, and you autotune the knobs.

The features here are what you reach for when that abstraction is leaving measurable peak on the table on a *specific* new GPU. They trade the compiler's automatic scheduling for more explicit control over the machine: which programs persist, how data is bulk-moved, which warps produce and which consume. That control is power and liability in equal measure — you are now writing code that assumes a hardware generation, so you gate it and you keep the portable path alive.

```mermaid
flowchart TD
    Kernel["Your tiled kernel"] --> Gate{"Capability<br/>gate"}
    Gate -- "cc >= 9 (Hopper+)" --> TMA["TMA tensor<br/>descriptors"]
    Gate -- "cc >= 10 (Blackwell)" --> WS["Warp<br/>specialization"]
    Gate -- "any GPU" --> Portable["Portable path:<br/>pointer loads +<br/>software pipeline"]
    TMA --> Persist["Persistent grid<br/>(min SM_count, num_tiles)"]
    WS --> Persist
    Portable --> Persist
    Persist --> Peak["Closer to the<br/>generation's peak"]
```

### Persistent kernels: a fixed grid that loops over tiles

In the standard matmul of Ch.07 you launch one program per output tile: `grid = (cdiv(M, BM) * cdiv(N, BN),)`. For a big problem that is thousands of programs, and the hardware schedules them in waves across the SMs. Each program pays a launch cost, runs its prologue (pointer setup, accumulator init), does its work, runs its epilogue (cast, store), and exits. Across thousands of programs that prologue/epilogue overhead recurs thousands of times, and the tail of the last wave can leave SMs idle.

A *persistent* kernel inverts this. You launch a *fixed* number of programs — capped at the number of SMs the device actually has — and each one loops over many output tiles, staying alive for the whole computation. The prologue runs once per long-lived program instead of once per tile; the epilogue of one tile overlaps the prologue of the next; the grid is sized so every SM gets exactly one resident program and stays busy.

```python
import triton
import triton.language as tl

# Persistent matmul skeleton — the shape, not your final kernel.
# Query the real SM count from the device; do not hardcode it.
NUM_SMS = torch.cuda.get_device_properties("cuda").multi_processor_count

@triton.jit
def persistent_matmul(a_ptr, b_ptr, c_ptr, M, N, K, ...,
                      BLOCK_SIZE_M: tl.constexpr, BLOCK_SIZE_N: tl.constexpr,
                      BLOCK_SIZE_K: tl.constexpr, GROUP_SIZE_M: tl.constexpr,
                      NUM_SMS: tl.constexpr):
    start_pid = tl.program_id(axis=0)
    num_pid_m = tl.cdiv(M, BLOCK_SIZE_M)
    num_pid_n = tl.cdiv(N, BLOCK_SIZE_N)
    num_tiles = num_pid_m * num_pid_n

    # Each persistent program strides through tiles NUM_SMS apart, so the
    # NUM_SMS resident programs together cover every tile exactly once.
    # flatten=True lets the compiler pipeline across the whole tile loop.
    for tile_id in tl.range(start_pid, num_tiles, NUM_SMS, flatten=True):
        # recover (pid_m, pid_n) with the GROUP_SIZE_M swizzle from Ch.08
        # for L2 reuse, then run the masked fp32-accumulated K-loop (Ch.07).
        ...

# Grid is capped at the SM count — never more programs than SMs.
grid = (min(NUM_SMS, triton.cdiv(M, 128) * triton.cdiv(N, 256)),)
persistent_matmul[grid](a, b, c, M, N, K, ..., NUM_SMS=NUM_SMS)
```

The win is occupancy and amortization, which is the SM-utilization story from Ch.15 made concrete: keep one program per SM resident, do all the work inside, and the launch/epilogue tax you paid per tile collapses to per-program. The tile loop still uses the `GROUP_SIZE_M` swizzle from Ch.08 so neighboring tiles reuse L2-hot operands.

### The persistent-kernel sharp edges

Two things bite. First, the grid cap is a *correctness* constraint, not just a tuning one: launch more programs than SMs and you either oversubscribe (defeating the purpose) or, depending on the loop bounds, miscover the tile space. Size the grid `min(NUM_SMS, num_tiles)` so a small problem doesn't launch idle programs and a large one doesn't exceed the SM count.

Second — and this is the kind of thing you only learn by hitting it — there is a known **Blackwell pipelining bug** where a single value used in *both* the prologue and the epilogue breaks the pipeline. The upstream tutorial works around it by duplicating the tile counter (a second `tile_id_c = start_pid - NUM_SMS` advanced in parallel) so the prologue and epilogue read different SSA values. You do not need to memorize the workaround; you need to know that persistent kernels on the newest hardware have pipelining gotchas that are version- and architecture-specific, and that "ask your AI partner what the current workaround is" is the honest move when your persistent kernel produces wrong results only on Blackwell.

### TMA: bulk async copies through tensor descriptors

On Hopper and newer, the Tensor Memory Accelerator is dedicated hardware that copies a tile of a tensor from HBM to shared memory (or back) given a *descriptor* — a small structure that knows the tensor's shape, strides, and the block shape to move. Instead of every thread computing addresses and issuing loads (the pointer arithmetic of Ch.03), you hand the descriptor a tile offset and the TMA engine streams the whole block asynchronously while the tensor cores work.

The first thing to get right is what TMA is *not*. `tl.make_block_ptr` predates TMA and is **not** the TMA path — the current persistent, TMA, and block-scaled tutorials do not use it. The TMA path is tensor descriptors, built one of two ways:

```python
import triton
import triton.language as tl
from triton.tools.tensor_descriptor import TensorDescriptor

# Host-side: build a descriptor from a tensor and a block shape.
a_desc = TensorDescriptor.from_tensor(a, block_shape=[BLOCK_M, BLOCK_K])

# Device-side: build inside the kernel. This REQUIRES a global allocator —
# omitting it is the single most common TMA failure.
@triton.jit
def tma_matmul(a_ptr, b_ptr, c_ptr, M, N, K, ...,
               BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr):
    a_desc = tl.make_tensor_descriptor(a_ptr, shape=[M, K], strides=[K, 1],
                                       block_shape=[BLOCK_M, BLOCK_K])
    # load a tile by giving the descriptor row/col offsets, not pointers:
    a_tile = a_desc.load([offs_m, offs_k])      # bulk async HBM -> SMEM
    ...
    # desc.store([offs], val) is the symmetric write path.

# The allocator the device-side path needs — returns scratch the runtime owns.
def alloc_fn(size, align, stream):
    return torch.empty(size, device="cuda", dtype=torch.int8)
triton.set_allocator(alloc_fn)
```

Descriptor block shapes can even be set lazily — an autotune pre-hook can mutate `nargs["a_desc"].block_shape` so the descriptor matches whichever block size the tuner (Ch.08) picked for this run. The payoff is that the address-generation work moves off the threads and onto dedicated hardware, and the copies are genuinely asynchronous, so the load of the next tile overlaps the `tl.dot` on the current one without you hand-rolling the double-buffer.

### Feature-gating: the non-negotiable wrapper

None of this runs on a pre-Hopper card. So every TMA path is gated:

```python
# Gate before you specialize. cc 9 == Hopper, cc 10 == Blackwell.
def supports_tma():
    return torch.cuda.get_device_capability()[0] >= 9 and hasattr(tl, "make_tensor_descriptor")

if supports_tma():
    out = tma_matmul[grid](...)          # the fast Hopper+ path
else:
    out = portable_matmul[grid](...)     # the Ch.07 pointer-based path
```

This is the same discipline Ch.19 made about portability, sharpened: the advanced feature is the *fast path*, never the *only path*. `hasattr(tl, "make_tensor_descriptor")` matters as much as the capability check, because the intrinsic itself may not exist in the Triton version you are running — these APIs are explicitly experimental and move between releases. Pin a version when you ship, and treat the gate as load-bearing, not decorative.

### Warp specialization: producer and consumer warps

A standard Triton program's warps all do the same thing — they cooperatively load a tile, then cooperatively compute on it, then load the next. Warp specialization splits them into roles: some warps are *producers* that do nothing but issue loads (increasingly, TMA loads), and others are *consumers* that do nothing but compute. The producer races ahead filling shared-memory buffers while the consumer drains them, and the load/compute overlap becomes explicit roles rather than an implicit pipeline.

```mermaid
sequenceDiagram
    participant P as Producer warps (load)
    participant SMEM as Shared-memory buffers
    participant C as Consumer warps (tl.dot)
    P->>SMEM: load tile k=0
    P->>SMEM: load tile k=1
    C->>SMEM: read k=0, dot
    P->>SMEM: load tile k=2
    C->>SMEM: read k=1, dot
    Note over P,C: producers stay ahead; consumers never wait on HBM
```

You enable it through `tl.range`, gated on a constexpr:

```python
@triton.jit
def ws_matmul(..., WARP_SPECIALIZE: tl.constexpr):
    # warp_specialize toggles the producer/consumer split on the tile loop.
    for tile_id in tl.range(start_pid, num_tiles, NUM_SMS,
                            warp_specialize=WARP_SPECIALIZE):
        ...
```

### Warp specialization is mostly a Blackwell story

Here is the honesty this feature demands. *Real* warp specialization — true producer/consumer warp groups — exists only on **Blackwell**. Gate it with `supports_ws()`. On older GPUs the same flag falls back to ordinary software pipelining, so it is not wrong to leave it on, but it does not buy you the headline behavior.

The Hopper caveats are specific and the kind of thing that produces a wrong-looking result or a compile failure rather than a clean error: warp specialization does **not** work with `flatten=True` on Hopper (you set `flatten=False if ws and is_hopper()`), and the host-side TMA descriptor path is disabled under Hopper-plus-warp-spec. You will also see `num_consumer_groups` in the API surface — it exists, but the current tutorials don't use it, so treat it as advanced and version-specific rather than a knob you reach for by default. Blackwell-plus-warp-spec may even need a register cap (`maxnreg`, e.g. 168 for FP16 head-dim-128) to fit. The portable summary: warp specialization is the most experimental lever in this chapter, its behavior depends heavily on the exact GPU, and you confirm the current rules with your AI partner against the Triton version you have pinned.

### These features compose — and that is the point

Persistent grids, TMA, and warp specialization are not three separate kernels; they stack. The upstream persistent-matmul and fused-attention tutorials are *all three at once*: a fixed SM-capped grid of long-lived programs, each looping over tiles, each tile bulk-loaded by TMA descriptors, with the loads optionally split onto producer warps. Persistence keeps the SMs full; TMA feeds them without address-generation overhead; warp specialization overlaps the feeding with the computing. Each lever closes part of the gap to peak, and the gaps are different — so on Blackwell you want all three, on Hopper you want persistence and TMA but soften warp-spec, on an A100 you want none of them and the portable kernel from Ch.07 is your best move.

### The cost: a branch in your dispatch logic forever

The thing nobody tells you up front: adopting these features is a permanent tax on your code's shape. Every advanced path needs a gated fallback, which means your `forward` (Ch.12's `autograd.Function`) now has a capability branch — Blackwell path, Hopper path, portable path — and each is a distinct kernel you compile, autotune (Ch.08), and *test* (Ch.18) separately. The TMA path needs an allocator the portable path doesn't. The warp-spec path needs `flatten` toggled by architecture. You are maintaining N kernels where you used to maintain one.

That is the real reason these are frontier features and not foundations. The judgment call is whether the last 20–40% of peak on the newest silicon is worth the branch — and the honest answer is *only if you are shipping on that silicon at scale and have measured the gap*. For most kernels, the portable autotuned version is the right engineering. Reach for this chapter's levers when profiling (Ch.16) on the target GPU shows a real gap to the vendor library and you have ruled out the simpler explanations first.

### Profiling and the frontier of the tooling

You verify these features paid off the same way you verify everything (Ch.16): measure against the baseline you are trying to beat, on the actual target GPU, with `do_bench`. Triton also ships a profiler — `triton.profiler as proton` — for going deeper than wall-clock when you need to see whether the TMA copies are actually overlapping the dots. As with the kernels themselves, these tools move fast; the principle (measure on the target, attribute the gain to the specific feature) is durable, the exact invocation is not. Ch.21 picks up the broader frontier — the MLIR foundation that makes multi-backend possible, and Gluon, the lower-level frontend that exposes even more explicit memory/layout/async control than the levers here.

---

## Real-system notes

- **The official Triton tutorials are the strong home reference for this chapter's mechanics.** `09-persistent-matmul.py` is the canonical persistent-kernel: SM-capped grid, the `tl.range(start_pid, num_tiles, NUM_SMS, flatten=True)` tile loop, TMA tensor descriptors (host-side `TensorDescriptor.from_tensor` and device-side `tl.make_tensor_descriptor` with `triton.set_allocator`), and the `WARP_SPECIALIZE` toggle with its Hopper `flatten=False` caveat and the Blackwell prologue/epilogue duplication workaround. If you want to read one file to understand all three levers stacked, this is it.
- **`06-fused-attention.py`** applies the same stack to attention: persistent-style structure, TMA-fed Q/K/V tiles, warp specialization on supporting hardware, and the FP8 path with V loaded transposed (`desc_v.load(...).T`). It is the bridge between this chapter's hardware levers and Ch.11's online-softmax algorithm.
- **flash-attention (Tri Dao)** is the production realization of attention on advanced hardware — it tracks new GPU generations closely and is the reference for what these features look like when they have to be correct and fast across the whole shape space, not just a tutorial's. Read it for how a real library structures the capability gating this chapter argues for.
- **liger-kernel and unsloth** are the contrast: production training kernels that mostly stay on the *portable* path with curated configs, reaching for advanced hardware features selectively (unsloth's fp8/low-precision paths in particular). They demonstrate the judgment in the last few subsections — adopt the frontier feature only where the gap justifies the branch, and keep the portable kernel as the default.
- **The 5D TMA descriptor for scales** in the block-scaled tutorial is a worked example of TMA solving a specific problem — coalescing tiny 16-byte scale messages into a layout that uses L2 well. It is the kind of detail that ages fast; treat it as evidence the feature is real, not as an API to copy verbatim.

---

## Common failure cases

*These failures are durable; their fixes evolve fastest — each names the pattern and leaves current specifics to you and your AI partner.*

- **The device-side TMA path crashes with no allocator.** `tl.make_tensor_descriptor` inside a kernel needs a global scratch allocator, and forgetting `triton.set_allocator(alloc_fn)` is the single most common TMA failure — it fails at launch, not at compile. *Fix: register-the-allocator — set a `triton.set_allocator` returning device `int8` scratch before any device-side descriptor kernel runs.*
- **You reached for `tl.make_block_ptr` thinking it was TMA.** Block pointers predate TMA and are not the TMA path; you get pointer-style behavior, not the bulk async copy, and none of the Hopper+ speedup. *Fix: use-tensor-descriptors — host-side `TensorDescriptor.from_tensor` or device-side `tl.make_tensor_descriptor`, not block pointers, for the TMA path.*
- **The advanced kernel runs everywhere and silently produces garbage on old GPUs.** The fast path was not gated, so it compiled into something the older architecture cannot run correctly. *Fix: capability-gate-with-fallback — branch on `supports_tma()` / `supports_ws()` plus `hasattr(tl, ...)`, and keep the Ch.07 portable kernel as the default path (Ch.19).*
- **The persistent matmul is correct on Hopper, wrong on Blackwell.** A value reused across prologue and epilogue trips the known Blackwell pipelining bug. *Fix: duplicate-the-counter — give the prologue and epilogue distinct SSA values (the `tile_id_c = start_pid - NUM_SMS` trick) and confirm the current workaround for your Triton version.*
- **Warp specialization compiles but the overlap never materializes.** You enabled `warp_specialize` on Hopper with `flatten=True`, or on a pre-Blackwell card where it falls back to plain software pipelining. *Fix: match-ws-to-architecture — set `flatten=False if ws and is_hopper()`, gate the real behavior on Blackwell, and verify with the profiler that producers are actually running ahead.*
- **An API signature from a blog post no longer exists.** These intrinsics are experimental and the surface moves between Triton releases, so copied code fails to import. *Fix: pin-and-confirm — pin a Triton version, check `hasattr` for each intrinsic, and ask your AI partner for the current spelling against that version (Ch.19).*

---

## Pair with your agent

A few prompts that work well on this chapter:

- *"Check `torch.cuda.get_device_capability()` on my GPU and tell me which of TMA, warp specialization, and persistent kernels actually apply. For each one that doesn't, explain what my portable kernel should keep doing instead."*
- *"Take my autotuned matmul (Ch.08) and turn it into a persistent kernel with an SM-capped grid and the `GROUP_SIZE_M` swizzle. Benchmark per-tile-launch vs. persistent on my real shapes and attribute the difference to launch/epilogue amortization."*
- *"Convert my pointer-based tile loads to TMA tensor descriptors for my Hopper GPU. Set up the `triton.set_allocator` scratch, gate the whole path behind `supports_tma()`, and prove the portable fallback still runs under `TRITON_INTERPRET=1` (Ch.18)."*
- *"My matmul is 85% of cuBLAS on A100 but only 60% on H100. Profile both with `proton`, find which advanced feature closes the H100 gap, and tell me whether the speedup is worth the extra gated code path."*
- *"Audit my kernel's dispatch logic. List every capability branch I'd need to add for Blackwell, Hopper, and pre-Hopper, and tell me honestly whether the maintenance cost is justified by the measured gap to the vendor library."*

---

## What's next

You now know the levers that close the gap to peak on the newest silicon — persistent grids for occupancy and amortization, TMA for bulk async feeding, warp specialization for explicit producer/consumer overlap — and the gating discipline that keeps the same source running on older cards. Ch.21 widens the lens from individual features to the whole evolving frontier: the MLIR foundation that lets Triton target NVIDIA, AMD (CDNA4 matrix cores), Intel XPU, and experimental CPU backends from one language; Gluon, the lower-level frontend that exposes the memory/layout/async control below Triton's auto-scheduling; and the rapid release cadence — tracking PyTorch, with research kernels landing upstream as tutorials — that makes "pin a version and ask your AI partner for this week's API" the only sane way to ride the frontier. The fp8 and block-scaled matmul paths this chapter only gestured at are where Ch.21 starts.
