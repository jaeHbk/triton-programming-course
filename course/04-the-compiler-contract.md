# Chapter 04 — The compiler contract

## TL;DR

A Triton kernel is not a function you call — it is a *template the compiler specializes*. The contract has two halves: a stable signature (pointers, scalar args) and a set of `tl.constexpr` knobs (`BLOCK_SIZE`, tile dims, `num_warps`, `num_stages`) that are baked into machine code at launch time. Every distinct combination of constexpr values produces a *separately compiled kernel*. Get the contract right and the compiler emits coalesced, vectorized, pipelined code that runs once per shape and caches forever; get it wrong — a constexpr that changes every call, an alignment hint the data violates, a mask you forgot — and you either recompile on every launch, read garbage from out-of-bounds lanes, or silently lose half your memory bandwidth. This chapter is about reading the contract the compiler thinks it has with you, and making sure the two of you agree.

---

## Why this matters

You write a matmul kernel. It passes on your test shapes. You ship it into a training loop, and throughput is a third of what `torch.matmul` gives you. You profile and find two things. First, your kernel is recompiling — your batch dimension flows into a `tl.constexpr` arg, so every new batch size is a fresh compile, and the JIT cost dominates short steps. Second, even when it doesn't recompile, the inner-loop loads are uncoalesced: you're walking down columns of a row-major tensor, so each warp's 32 threads touch 32 cache lines instead of one, and you're leaving 90% of HBM bandwidth on the floor.

Neither bug is in your math. Both are in the *contract* — the implicit agreement between your kernel signature and what the compiler is allowed to assume. The compiler will believe whatever the contract tells it. If you tell it `BLOCK_SIZE` is a runtime integer, it can't use it as a shape and won't unroll. If you don't tell it your pointers are 16-byte aligned, it emits scalar loads. If you do tell it and they aren't, you get a misaligned-address fault in production. This chapter is about designing kernels so the contract is explicit, stable, and *true*.

---

## The concept

### A kernel is a template, not a function

The mental model that unlocks everything else: `@triton.jit` does not compile your kernel when you define it. It compiles when you *launch* it, and it compiles a version specialized to the exact arguments of that launch. The signature splits into layers, ordered from "the compiler treats this as runtime data" to "the compiler bakes this into the emitted code."

```mermaid
flowchart TD
    A["constexpr meta-params<br/>BLOCK_SIZE, tile dims<br/>(baked into machine code)"] --> B["compilation knobs<br/>num_warps, num_stages, num_ctas<br/>(shape the emitted code)"]
    B --> C["scalar args<br/>n_elements, M, N, K, strides<br/>(specialized on divisibility)"]
    C --> D["pointer args<br/>tensors → .data_ptr()<br/>(specialized on alignment)"]
    D --> E["the actual bytes in HBM<br/>(pure runtime data)"]

    style A fill:#d8f0d8
    style B fill:#d8f0d8
    style C fill:#ffe5cc
    style D fill:#ffe5cc
    style E fill:#ffcccc
```

The line between green and orange is roughly the line between "changing this triggers a recompile" and "changing this is free." Designing a kernel is largely about getting things on the right side of that line and keeping them there — the same discipline Ch.03 applied to the grid is the discipline you apply to the signature here.

### The signature *is* the contract

A Triton kernel's contract is its parameter list plus its `tl.constexpr` set. Consider the canonical vector-add shape:

```python
import triton
import triton.language as tl

@triton.jit
def add_kernel(x_ptr, y_ptr, out_ptr,      # tensors → pointers to first element
               n_elements,                  # scalar, specialized on divisibility
               BLOCK_SIZE: tl.constexpr):   # compile-time constant, usable as a shape
    pid = tl.program_id(axis=0)             # which block am I? (Ch.03's SPMD index)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)   # BLOCK_SIZE must be constexpr here
    mask = offsets < n_elements             # guard the ragged last block
    x = tl.load(x_ptr + offsets, mask=mask)
    y = tl.load(y_ptr + offsets, mask=mask)
    tl.store(out_ptr + offsets, x + y, mask=mask)      # masked store: no OOB writes

# launch: constexpr passed as a KEYWORD arg, grid sized with cdiv
grid = lambda meta: (triton.cdiv(n_elements, meta['BLOCK_SIZE']),)
add_kernel[grid](x, y, output, n_elements, BLOCK_SIZE=1024)  # the shape, not your final code
```

Three things are load-bearing and worth internalizing. `tl.arange(0, BLOCK_SIZE)` *requires* `BLOCK_SIZE` to be `constexpr` — you cannot range over a runtime value, because the compiler needs the shape to allocate registers. Each `torch.Tensor` is "implicitly converted to a pointer if it has a `.data_ptr()` method and a `.dtype` attribute" — what your kernel receives is a pointer to the tensor's first element, nothing more. And the constexpr is passed as a *keyword argument* at launch. That asymmetry — pointers and scalars positional, constexprs by keyword — is the contract written in syntax.

### Specialization and the recompile tax

Here is the rule that bit you in "Why this matters": **each distinct value of a constexpr argument produces a separately compiled kernel.** Triton caches compiled kernels keyed by the specialization — signature plus constexpr values plus specialization attributes. The first launch at a given specialization pays the JIT compile cost; subsequent launches at the *same* specialization hit the cache and are nearly free to dispatch.

This is a double-edged contract:

- **A stable constexpr set keeps you cache-warm.** If `BLOCK_SIZE` is always 1024, you compile once per process and never again.
- **A constexpr that tracks your data shape is a recompile generator.** If you (or an autotuner key) let the batch size, sequence length, or any per-call dimension flow into a constexpr, every new value is a fresh compile. For short kernels in a tight training loop, that JIT cost can dwarf the kernel's own runtime.

The fix is almost always to *bucket*. Don't specialize on the exact `M`; specialize on the tile size and let `M` ride in as a scalar with a mask. Reserve constexpr for things that genuinely must be a shape. (The exact per-key cache mechanics are behavioral and move between versions — ask your AI partner for the current detail, but the bucketing principle is stable.)

### Scalars and pointers get specialized too — quietly

Even your non-constexpr args carry an implicit contract. Triton specializes scalar integer arguments on *divisibility* — the classic "divisible-by-16" hint — and pointer arguments on *alignment*, so it can emit vectorized, aligned loads instead of scalar ones. This is why a kernel that's fast on aligned, nicely-sized tensors can quietly slow down on an oddly-shaped or offset slice: the compiler couldn't prove the divisibility it relied on, and fell back to a conservative codegen path.

You can opt out of this when it causes spurious recompiles or when your data genuinely violates the assumption: `do_not_specialize` disables value specialization for named args, and `do_not_specialize_on_alignment` disables the alignment specialization. (The docs list these parameter names without prose; the divisible-by-16 detail is a Triton internal and is version-specific — confirm the current behavior with your AI partner before you tune around it.)

### Masking is the contract with the boundary

The compiler will happily let you read past the end of a tensor. The hardware will fault, or worse, return garbage that corrupts a reduction. *You* own the boundary, and you own it with masks.

The pattern is mechanical: build your `offsets`, compare against the real extent, and pass the boolean block as `mask=`:

```python
mask = offsets < n_elements          # tl.int1 block: True where the lane is valid
x = tl.load(x_ptr + offsets, mask=mask, other=0.0)   # masked-out lanes return 0.0
```

`tl.load(ptr + offsets, mask=mask, other=...)` reads: "if `mask[idx]` is false, do not load the data at `pointer[idx]`; return `other[idx]` instead." The trap is in the default: **if `other` is `None`, the masked-out value is undefined.** That is fine in vector-add, where the result is stored back masked and the garbage never feeds arithmetic. It is *not* fine in matmul, where zero-padded K-tiles flow into `tl.dot` — there `other=0.0` is mandatory, because undefined values times real values poison the accumulator. The durable rule: **whenever a masked-out lane feeds arithmetic or a reduction, set `other=` explicitly.** And the same `mask` on `tl.store` prevents out-of-bounds writes.

### Two masking modes, and you cannot mix them

There are two mutually exclusive ways to express bounds in Triton, and confusing them is a common, confusing failure:

- **Pointer + mask (tensor-of-pointers).** You build a block of pointers with arithmetic and pass `mask`/`other`. In this mode `boundary_check` and `padding_option` *must* be empty. This is what vector-add and the matmul K-loop use.
- **Block pointers.** You construct a structured view with `tl.make_block_ptr` and step it with `tl.advance`. Here `mask`/`other` must be `None`, and bounds are expressed via `boundary_check=(...)` plus `padding_option` (one of `""`, `"zero"`, `"nan"`). Flash-attention uses this mode for its tiled Q/K/V access.

The full load signature exposes both worlds: `load(pointer, mask=None, other=None, boundary_check=(), padding_option='', cache_modifier='', eviction_policy='', volatile=False)`. Pick one mode per access and stay in it. If you see a compiler complaint about `boundary_check` being set alongside a `mask`, you've mixed modes.

### Pointer arithmetic and strides: never assume contiguity

For anything 2D or higher, the contract extends to *strides*. The row-major addressing rule is exact: `&X[i, j] = X + i * stride_xi + j * stride_xj`. You build 2D pointer blocks by broadcasting 1D offset ranges:

```python
# matmul tile pointers — the shape, not your final code
offs_am = (pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)) % M   # modulo pads OOB rows
offs_bn = (pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)) % N
offs_k  = tl.arange(0, BLOCK_SIZE_K)

a_ptrs = a_ptr + (offs_am[:, None] * stride_am + offs_k[None, :] * stride_ak)
b_ptrs = b_ptr + (offs_k[:, None]  * stride_bk + offs_bn[None, :] * stride_bn)

acc = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32)   # accumulate in fp32
for k in range(0, tl.cdiv(K, BLOCK_SIZE_K)):
    a = tl.load(a_ptrs, mask=offs_k[None, :] < K - k * BLOCK_SIZE_K, other=0.0)
    b = tl.load(b_ptrs, mask=offs_k[:, None] < K - k * BLOCK_SIZE_K, other=0.0)
    acc = tl.dot(a, b, acc)            # accumulate into fp32, not fp16/bf16
    a_ptrs += BLOCK_SIZE_K * stride_ak
    b_ptrs += BLOCK_SIZE_K * stride_bk
```

The critical discipline: **pass strides in from PyTorch's `.stride()` per dimension** (`a.stride(0), a.stride(1), ...`) rather than assuming the tensor is contiguous. A transposed or sliced tensor has non-unit strides; a kernel that hard-codes contiguity reads the wrong elements and produces silently wrong results — no fault, just bad numbers. The modulo trick (`% M`, `% N`) pads out-of-range rows and columns with "useless values" that the mask or the final store discards.

### fp32 accumulation is not optional

One line in that sketch is a numerical-stability contract, not a style choice: `acc = tl.zeros(..., dtype=tl.float32)`. Accumulating a long dot product in fp16 or bf16 loses precision catastrophically — the small partial products vanish under the running sum's rounding. The rule, enforced across the matmul tutorial, flash-attention, and liger-kernel: **accumulate in fp32, downcast to the output dtype only at the store.** `tl.dot(a, b, acc)` takes the fp32 accumulator and returns fp32; you cast back to bf16 when you write. This is the same family of discipline as Ch.06's online-softmax — keep the running state in the wide type, narrow only at the boundary.

### Coalescing is a contract you assert and the data must honor

When a warp's threads access *contiguous* addresses along the unit-stride dimension, the hardware coalesces them into wide memory transactions — one transaction feeds 32 lanes. When the innermost stride isn't 1 (you're reading down columns of a row-major tensor), each lane touches a different cache line and you fall off a bandwidth cliff. `tl.arange(0, BLOCK)` along the fastest dimension gives you coalescing for free; you lose it the moment your offset stride along that axis isn't unit.

You can *assert* properties the compiler can't infer, but the assertion is a promise you must keep:

- `tl.multiple_of(values, d)` — "the largest power of two that divides the first element of every contiguous group along dim `d`," letting the compiler emit aligned vector loads.
- `tl.max_contiguous(input, values)` — promises the elements form contiguous groups of a given length.
- `tl.assume(cond)` — lets the compiler assume a condition is true.

If you assert `multiple_of(offsets, 16)` and then feed offsets that aren't, you get a misaligned-address fault, not a warning. These hints are how you recover lost bandwidth — but only after you've confirmed (via the profiler, Ch.07's territory) that the access is actually the bottleneck.

### num_warps and num_stages: knobs, not arguments

Two more parts of the contract shape the emitted code without being kernel arguments at all:

- **`num_warps`** (default 4) — warps per program instance. `num_warps=8` means 8 × 32 = 256 cooperating threads working on one block. More warps can hide latency but pressure registers (Ch.05's occupancy trade-off).
- **`num_stages`** (default 3) — software-pipelining depth for loops, "mostly useful for matmul on SM80+ GPUs." It overlaps the next iteration's loads with this iteration's compute.
- **`num_ctas`** (default 1) — blocks per cluster, SM90+ only.

These are *compilation knobs*: you set them at launch (or via `triton.Config`), and they change the machine code, but they don't appear inside the kernel body. They belong with the constexprs on the "baked in" side of the contract, which is exactly why they live in `triton.Config` alongside the meta-params.

### Autotuning makes the compiler search the contract for you

You rarely know the best `BLOCK_SIZE`, `num_warps`, and `num_stages` for a given GPU and shape by hand. `triton.autotune` searches a set of `triton.Config` objects and caches the winner:

```python
@triton.autotune(
    configs=[
        triton.Config({'BLOCK_SIZE_M': 128, 'BLOCK_SIZE_N': 256, 'BLOCK_SIZE_K': 64},
                      num_warps=8, num_stages=3),
        triton.Config({'BLOCK_SIZE_M': 64,  'BLOCK_SIZE_N': 64,  'BLOCK_SIZE_K': 32},
                      num_warps=4, num_stages=4),
    ],
    key=['M', 'N', 'K'],   # re-benchmark configs when any of these change
)
@triton.jit
def matmul_kernel(a_ptr, b_ptr, c_ptr, M, N, K, ...,
                  BLOCK_SIZE_M: tl.constexpr, BLOCK_SIZE_N: tl.constexpr,
                  BLOCK_SIZE_K: tl.constexpr):
    ...
```

The `key` is the contract for *when* to re-search: it's "a list of argument names whose change in value will trigger the evaluation of all provided configs." The best config is cached per key-tuple. Set `TRITON_PRINT_AUTOTUNING=1` to see the timings and the chosen config. The trade-off mirrors the recompile tax: a `key` with too many distinct values re-benchmarks constantly (slow first launch per shape); a `key` that's too coarse picks a config tuned for the wrong shape. Unsloth's kernels are a good study in choosing `key` for the handful of LLM shapes that actually occur, rather than every possible one.

### Cross-program accumulation closes the contract

When more than one program needs to write the same output location — split-K matmul, gradient reduction in a backward pass — the contract needs atomics. `tl.atomic_add(pointer, val)` lets independent programs accumulate into shared memory without races. This is how flash-attention's backward pass and liger-kernel's fused gradients combine partial results across the grid. It's the escape hatch from the "each program owns disjoint output" model Ch.03 set up — use it deliberately, because atomics serialize and cost throughput.

---

## Real-system notes

- **triton official tutorials** are the home reference for this entire chapter. `01-vector-add.py` is the canonical mask pattern and the cleanest illustration of constexpr-as-shape. `03-matrix-multiplication.py` is the reference for stride arithmetic, the `other=0.0` K-loop, fp32 accumulation, and the `triton.autotune` + `triton.Config` + `key` shape. The grid-lambda + `triton.cdiv` idiom appears in nearly every tutorial.
- **flash-attention** (Dao-AILab) is the strong reference for the *block-pointer* masking mode (`tl.make_block_ptr` / `tl.advance` with `boundary_check`), for `num_stages` tuning on matmul-heavy inner loops, and for keeping accumulators in fp32 alongside the online-softmax running state (Ch.06). It uses both masking modes in different places — a good place to see why they don't mix.
- **liger-kernel** (LinkedIn) grounds the fp32-accumulation and `tl.atomic_add` gradient patterns in fused training kernels (RMSNorm, RoPE, SwiGLU, fused cross-entropy), and shows constexpr-driven specialization where the fused op's block shape is the contract.
- **unsloth** is the practical reference for *managing the recompile tax*: choosing autotune `key` lists that match the small set of LLM shapes that actually occur, so you get tuned configs without re-benchmarking on every novel dimension.

---

## Common failure cases

*These failures are durable; their fixes evolve fastest — each names the pattern and leaves current specifics to you and your AI partner.*

- **A data dimension flows into a constexpr and the kernel recompiles every call.** Batch size or sequence length wired into `tl.constexpr` (or into an autotune `key`) makes every new shape a fresh JIT compile, and for short kernels the compile cost swamps the runtime. *Fix: bucket — specialize on tile size, pass the real dimension as a masked scalar, and reserve constexpr for things that must be a shape.*
- **A masked-out lane with no `other=` poisons a reduction.** Omitting `other=` leaves masked lanes undefined; harmless when the result is stored back masked, catastrophic when those lanes feed `tl.dot`, `tl.sum`, or `tl.max`. *Fix: set `other=0.0` (or the reduction's identity) whenever a masked load feeds arithmetic.*
- **An uncoalesced inner loop quietly loses most of the bandwidth.** Walking down columns of a row-major tensor makes each warp touch 32 cache lines; the kernel is correct but a fraction of peak. *Fix: arrange `tl.arange` along the unit-stride dimension, read strides from `.stride()`, and confirm the access pattern in the profiler before adding `multiple_of`/`max_contiguous` hints.*
- **An alignment hint the data violates faults in production.** Asserting `tl.multiple_of(offsets, 16)` or relying on divisible-by-16 specialization, then feeding an offset slice that isn't aligned, produces a misaligned-address fault rather than a warning. *Fix: only assert what you can prove, and reach for `do_not_specialize_on_alignment` when the input genuinely isn't aligned.*
- **Mixing pointer-mask and block-pointer modes.** Setting `boundary_check` alongside a `mask`, or passing `mask`/`other` to a `make_block_ptr` access, is a contract violation the compiler rejects. *Fix: pick one bounds mode per access and stay in it — pointer+mask for arithmetic-built pointers, block-pointer for structured tiles.*
- **fp16/bf16 accumulation silently loses precision.** A long dot product accumulated in the narrow type produces numbers that are off by enough to break training, with no error. *Fix: accumulate in fp32, downcast only at the store.*

---

## Pair with your agent

A few prompts that work well on this chapter:

- *"Look at my kernel's argument list. Tell me which args are `tl.constexpr`, which scalars get divisibility-specialized, and which inputs would trigger a recompile if their value changed. Then propose a bucketing strategy so I compile once per tile size, not once per shape."*
- *"Set `TRITON_PRINT_AUTOTUNING=1` and run my autotuned kernel across the real shapes my model produces. Show me the chosen config per shape, and tell me whether my `key` is too fine (re-benchmarking constantly) or too coarse (wrong config picked)."*
- *"Audit every `tl.load` in my kernel for the `other=` argument. For each masked load, decide whether the masked-out value feeds arithmetic or a reduction, and add `other=0.0` where it does. Explain which ones were actually dangerous."*
- *"My kernel takes a possibly-transposed tensor. Rewrite it to read strides from `.stride()` per dimension instead of assuming contiguity, then test it on both a contiguous and a transposed input and prove the results match."*
- *"Profile my matmul's inner loop and tell me whether the loads are coalesced. If they aren't, show me the stride that's wrong and whether `tl.multiple_of` or a reshaped access pattern is the right fix — and warn me if my data can't honor the alignment hint."*

---

## What's next

You now have a kernel whose contract with the compiler is explicit and true — stable constexprs, honest masks, real strides, fp32 accumulation, asserted-only-what-you-can-prove alignment. The next question is what the compiler *does* with that contract on the hardware: how many of your blocks run at once, how registers and shared memory become the ceiling, and why a kernel that's correct can still leave the GPU mostly idle. Ch.05 takes up occupancy and the resource budget — where `num_warps` and `BLOCK_SIZE` stop being free parameters and start trading against each other.
