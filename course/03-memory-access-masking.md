# Chapter 03 — Memory access and masking

## TL;DR

A Triton kernel never touches a scalar — it computes on *blocks*, and a block is a set of memory addresses. So the real work of most kernels is address arithmetic: turn a `program_id` into a set of offsets, turn offsets into pointers using the tensor's strides, and load or store the block at those pointers. Two facts dominate everything in this chapter. First, your data rarely divides evenly into blocks, so the last block runs off the end of the tensor — and an out-of-bounds GPU memory access is not a slow path, it is a crash or silent corruption. The fix is a **mask**: a boolean block that tells `tl.load`/`tl.store` which lanes are real. Second, *how* your offsets are laid out across the fastest-moving dimension decides whether the hardware fuses your loads into a few wide transactions (coalesced) or scatters them into many narrow ones (uncoalesced) — and that single property can swing your bandwidth by an order of magnitude. This chapter is the small, durable invariants of memory access: offsets, strides, masks, `other=`, and contiguity.

---

## Why this matters

Three short scenarios.

You write a vector-add over a tensor of 1,000,000 elements with `BLOCK_SIZE=1024`. That is `977` blocks covering `1,000,448` elements — `448` past the end. The last block reads and writes addresses that belong to some other allocation, or to nothing at all. On a good day you get `CUDA error: an illegal memory access was encountered` and the whole process dies. On a bad day the read succeeds, returns garbage, and your output is subtly wrong in its last few hundred elements — and you ship it. The fix is one line: `mask = offsets < n_elements`.

You write a matmul. It runs, it is correct on a `512×512` problem, and then someone hands you a `K` that is not a multiple of your `BLOCK_SIZE_K`. You added a mask on the K loop — good — but you forgot `other=`. The masked-out lanes load *undefined* values, those values flow into `tl.dot`, and your accumulator is now poisoned by whatever was in GPU memory. The kernel does not crash. It just returns wrong numbers on exactly the shapes your unit test did not cover.

You write a kernel that reads a tensor column-by-column — the innermost stride is not 1. It is correct. It is also four to ten times slower than it should be, because every "block" of loads is actually a scatter across distant addresses and the memory subsystem cannot coalesce them. You profile (Ch.16), see you are nowhere near peak bandwidth, and have no idea why until you look at the stride of your innermost offset.

None of these are compiler bugs. They are memory-contract bugs — and the contract is offsets, strides, masks, and contiguity. Get those four right and most of your kernels are correct *and* fast on the first profiled run.

---

## The concept

### A block is a set of addresses, not a tensor

In Ch.02 you learned the program model: the GPU launches a grid of program instances, each identified by `tl.program_id`, and each instance owns one tile of the problem. This chapter is what an instance *does* with that ownership. It does not receive a slice of a tensor — Triton has no concept of a tensor slice at the kernel boundary. It receives a raw **pointer** to the first element of each input (every `torch.Tensor` argument is converted to a pointer to its first element, see Ch.04), plus the metadata it needs to reconstruct addresses: the tensor's shape and its strides.

So the kernel's first job, every time, is the same shape:

1. Read `pid = tl.program_id(axis=0)`.
2. Compute a block of integer **offsets** from `pid` — usually `pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)`.
3. Turn offsets into **pointers** by multiplying by strides and adding to the base pointer.
4. Load, compute, store — each guarded by a **mask** if the block can run off the end.

Everything else in the chapter is detail on those four steps.

### Offsets and the one-dimensional case

The cleanest version is the 1-D elementwise kernel (vector-add is the canonical one). Each program owns a contiguous run of `BLOCK_SIZE` elements:

```python
import triton
import triton.language as tl

@triton.jit
def add_kernel(x_ptr, y_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(axis=0)                       # which block am I?
    block_start = pid * BLOCK_SIZE                     # first element this block owns
    offsets = block_start + tl.arange(0, BLOCK_SIZE)   # a *block* of BLOCK_SIZE indices

    mask = offsets < n_elements                        # which lanes are real?

    x = tl.load(x_ptr + offsets, mask=mask)            # gather the block (masked)
    y = tl.load(y_ptr + offsets, mask=mask)
    tl.store(out_ptr + offsets, x + y, mask=mask)      # scatter it back (masked)
```

`tl.arange(0, BLOCK_SIZE)` is the engine of the block model: it produces a *vector* of indices in one expression, and from there `x_ptr + offsets` is pointerized arithmetic over the whole block at once. There is no loop over lanes — the block *is* the unit. (This is the shape, not your production kernel; the launch grid that drives `pid` is Ch.02, and `BLOCK_SIZE` as a `constexpr` is Ch.04.)

### The mask: boundary conditions without branches

`mask = offsets < n_elements` is a block of `tl.int1` (booleans), one per lane. The contract on `tl.load(ptr, mask=mask)` is exact: *if `mask[i]` is false, do not load the address at `ptr[i]`.* That is the entire safety mechanism for out-of-bounds reads. On the store side, `tl.store(ptr, val, mask=mask)` *if `mask[i]` is false, do not write `ptr[i]`* — which is why the vector-add above is safe even though the last block's offsets run past `n_elements`: the masked-out lanes are simply never written.

Why a mask and not an `if`? Because the GPU executes a block in lockstep (warps of 32 threads, Ch.15). A per-lane branch would serialize divergent lanes; a mask lets every lane issue the same instruction and the hardware predicates off the dead ones. Masking is the SPMD-native way to say "these lanes don't count" without breaking the lockstep that makes the GPU fast.

```mermaid
flowchart TD
    P["pid = program_id(0)"] --> O["offsets = pid*BLOCK + arange(0,BLOCK)"]
    O --> M{"offsets < n_elements ?"}
    M -- "true lanes" --> L["tl.load reads real address"]
    M -- "false lanes" --> Z["return other (or undefined!)"]
    L --> C["compute on block"]
    Z --> C
    C --> S{"store: mask gates write"}
    S -- "true" --> W["write address"]
    S -- "false" --> N["skip — no OOB write"]
```

### `other=` is a numerical-stability rule, not an optional argument

Here is the trap that costs people a debugging afternoon. When a lane is masked out on a load, what value does it get? The contract: *if `other` is None, the masked-out value is undefined.* Undefined means whatever bytes were sitting in that register — garbage.

In the vector-add above, omitting `other` is fine, because the masked lanes are *also* masked on the store: their garbage values never leave the kernel. But the moment a masked load feeds **arithmetic or a reduction**, undefined values poison the result. A masked-out lane that should contribute zero to a `tl.sum` instead contributes a random float. A masked-out element fed into `tl.dot` corrupts an entire row of the accumulator.

The rule: **whenever a masked-out lane flows into computation, set `other=` to the identity for that computation.** For a sum or a matmul accumulation, that is `other=0.0`. For a `max` reduction (softmax, Ch.05), it is `other=-float('inf')`. Choose the value that makes the dead lane a no-op for whatever you do next.

```python
# Matmul K-loop fragment: other=0.0 is MANDATORY here.
# Zero-padded K must contribute nothing to the dot product.
a = tl.load(a_ptrs, mask=offs_k[None, :] < K - k, other=0.0)
b = tl.load(b_ptrs, mask=offs_k[:, None] < K - k, other=0.0)
accumulator = tl.dot(a, b, accumulator)   # 0 * anything = 0, accumulator stays clean
```

### Pointer arithmetic in 2-D: strides, not shapes

One dimension is easy because the offset *is* the address delta. In 2-D and beyond, you need the row-major addressing rule, which Triton states plainly:

```
&X[i, j] = X + i * stride_xi + j * stride_xj
```

A stride is the number of elements you step in memory to advance one index along that dimension. You do **not** compute strides yourself and you do **not** assume contiguity — you read them off the tensor at launch (`a.stride(0)`, `a.stride(1)`, …) and pass them in as kernel arguments. This is the single most important habit in multi-dimensional kernels: *read the strides.* A tensor that has been transposed, sliced, or `.permute()`d in PyTorch is not contiguous, and its strides are the only thing that tells the truth about where its elements actually live. A kernel that hard-codes `row * N + col` works on contiguous inputs and silently reads the wrong memory on a transposed view.

To build a 2-D block of pointers, you broadcast a column vector of row offsets against a row vector of column offsets using `[:, None]` and `[None, :]`:

```python
# offs_am: BLOCK_M row indices; offs_bn: BLOCK_N col indices; offs_k: BLOCK_K
offs_am = (pid_m * BLOCK_M + tl.arange(0, BLOCK_M)) % M   # %M pads OOB rows harmlessly
offs_bn = (pid_n * BLOCK_N + tl.arange(0, BLOCK_N)) % N
offs_k  = tl.arange(0, BLOCK_K)

# A block of pointers, shape (BLOCK_M, BLOCK_K), via broadcasting.
a_ptrs = a_ptr + (offs_am[:, None] * stride_am + offs_k[None, :] * stride_ak)
b_ptrs = b_ptr + (offs_k[:, None] * stride_bk + offs_bn[None, :] * stride_bn)
```

That broadcast — `[:, None]` times one stride plus `[None, :]` times another — is the 2-D analogue of `pid * BLOCK + arange`. It is worth staring at until it is automatic, because every matmul (Ch.07), layer-norm, and attention (Ch.11) kernel is built from it.

### Modulo padding: the other way to stay in bounds

Notice the `% M` and `% N` above. That is a second boundary technique, distinct from masking. Instead of masking the row/column offsets, you wrap out-of-range indices back into valid range with modulo, so the *addresses* are always legal — they just point at "useless values" that you overwrite or ignore on store. The matmul tutorial uses modulo on the M and N dimensions (you mask or modulo-pad the store) and a `mask`+`other=0.0` on the K dimension (because K feeds the dot and must contribute zero). The two techniques coexist in one kernel. The rule of thumb: **modulo-pad when the padded values are harmless and will be masked on store; mask with `other=` when the values flow into a reduction.**

### Walking pointers through a loop

When a tile is too big to load at once — the K dimension of a matmul, the sequence dimension of attention — you load it in chunks and advance the pointers each iteration. The advance is just adding `chunk_size * stride` to the pointer block:

```python
accumulator = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)  # fp32 — see next section
for k in range(0, tl.cdiv(K, BLOCK_K)):
    a = tl.load(a_ptrs, mask=offs_k[None, :] < K - k * BLOCK_K, other=0.0)
    b = tl.load(b_ptrs, mask=offs_k[:, None] < K - k * BLOCK_K, other=0.0)
    accumulator = tl.dot(a, b, accumulator)
    a_ptrs += BLOCK_K * stride_ak    # step the pointer block forward along K
    b_ptrs += BLOCK_K * stride_bk
```

`tl.cdiv(K, BLOCK_K)` is ceiling division — it gives you enough iterations to cover a K that does not divide evenly, and the mask on the final iteration handles the ragged tail. (`triton.cdiv` is also how you size the launch grid, Ch.02.) Software pipelining of this loop — overlapping the loads of iteration `k+1` with the compute of iteration `k` — is what `num_stages` controls, and it is covered in Ch.08.

### Accumulate in fp32, always

The accumulator above is `tl.float32` even when the inputs are fp16 or bf16. This is a hard numerical rule, not a tuning choice. A `tl.dot` over a long K dimension sums thousands of products; if you accumulate that running sum in fp16, you lose low-order bits on every add and the error compounds into a visibly wrong result. The pattern is universal — the matmul tutorial, FlashAttention, and Liger-Kernel all accumulate in fp32 and cast back to the output dtype only at the very end (Ch.06 is the home chapter for dtype and numerics). When you read a kernel and see `dtype=tl.float32` on the accumulator feeding low-precision inputs, that is not an accident — it is the contract.

### Coalescing: why the innermost stride decides your bandwidth

Two kernels can be equally correct and differ 10× in speed because of one property: whether consecutive lanes in a block touch consecutive addresses in memory. When `tl.arange(0, BLOCK)` indexes the *fastest-moving* dimension — the one whose stride is 1 — lane 0 reads address `p`, lane 1 reads `p+1`, lane 2 reads `p+2`, and the hardware fuses all 32 lanes of a warp into a few wide memory transactions. That is **coalesced** access, and it is how you reach peak bandwidth.

When the innermost offset has a stride ≠ 1 — for example, reading down a column of a row-major matrix — lane 0 reads `p`, lane 1 reads `p + N`, lane 2 reads `p + 2N`. The hardware cannot fuse those; it issues many narrow transactions and you waste most of your bandwidth moving cache lines you only partly use. Same logic, same mask, wildly different performance.

```mermaid
flowchart TD
    subgraph Coalesced["stride == 1 (coalesced)"]
        C0["lane 0 → p"] --- C1["lane 1 → p+1"] --- C2["lane 2 → p+2"]
        C2 --> CW["1 wide transaction → peak BW"]
    end
    subgraph Strided["stride == N (uncoalesced)"]
        S0["lane 0 → p"] --- S1["lane 1 → p+N"] --- S2["lane 2 → p+2N"]
        S2 --> SW["many narrow transactions → wasted BW"]
    end
```

The practical move: lay out your offsets so the `tl.arange` runs along the unit-stride dimension. If the natural math wants the other layout, consider whether the *input* should be made contiguous in PyTorch first, or whether a different tile shape restores coalescing. This is the first thing to check when a kernel is correct but bandwidth-bound (Ch.16 shows you how to measure it).

### Telling the compiler what you know

Triton's compiler emits better load instructions when it can prove your offsets are contiguous and aligned. You can assert what you know with hints:

- `tl.multiple_of(values, d)` — asserts the values are a multiple of `d` (lets the compiler assume alignment for vectorized loads).
- `tl.max_contiguous(input, values)` — asserts the elements form contiguous groups of a given length (lets the compiler emit wide coalesced loads).
- `tl.assume(cond)` — lets the compiler assume an arbitrary condition is true.

These are promises, not requests — if you assert contiguity that does not hold, you get wrong results, not a compile error. Use them when you *know* the layout (e.g., you required a contiguous input at the PyTorch boundary, Ch.12) and the compiler is being conservative. Ask your AI partner for the current signatures and the cases where each one actually moves the needle on your GPU; the set evolves.

### Two pointer modes — do not mix them

There are two distinct ways to address memory in Triton, and they are mutually exclusive on a given load:

1. **Pointer + mask** (tensor-of-pointers): you build `ptr + offsets` yourself and pass `mask=` / `other=`. The `boundary_check` and `padding_option` arguments must be empty. This is what every example above uses.
2. **Block pointer** (`tl.make_block_ptr` + `tl.advance`): you describe the block's shape, strides, and offsets once, and the load uses `boundary_check=` and `padding_option=` instead. Here `mask` and `other` must be `None`.

```mermaid
stateDiagram-v2
    [*] --> Choose
    Choose --> PtrMask: build ptr plus offsets
    Choose --> BlockPtr: make_block_ptr
    PtrMask --> PM: use mask and other
    BlockPtr --> BP: use boundary_check and padding_option
    PM --> Bug: mixing mask with boundary_check
    BP --> Bug: mixing other with padding_option
    Bug --> [*]: common failure
```

Mixing them — passing both a `mask` and a `boundary_check` on the same load — is a common and confusing failure. Pick one mode per load. The pointer+mask mode is the one to learn first (it is what vector-add and the matmul K-loop use); block pointers show up in FlashAttention and are worth learning when you hit a kernel that wants them. The full `tl.load` signature has more knobs (`cache_modifier`, `eviction_policy`, `padding_option ∈ {"", "zero", "nan"}`, `volatile`) — most kernels never touch them; ask your AI partner when a profiler points you at a caching problem.

### Stores, atomics, and who writes where

Stores mirror loads: `tl.store(out_ptr + offsets, val, mask=mask)`, same offset math, same mask discipline. The one structural difference is *write conflicts*. In every kernel above, each output element is owned by exactly one program — no two programs write the same address, so plain `tl.store` is safe. The moment multiple programs need to accumulate into the *same* output location — split-K matmul, a gradient reduction in a backward pass — you cannot use `tl.store`, because two programs racing on one address lose writes. You use `tl.atomic_add(pointer, val)` instead, which serializes the read-modify-write. This is the seam between this chapter and Ch.10 (backward passes and atomics); for now, just know that ordinary stores assume single-owner outputs, and the moment that assumption breaks you reach for atomics.

---

## Real-system notes

- **triton tutorials** are the home reference for this chapter. `01-vector-add.py` is the canonical mask pattern (`mask = offsets < n_elements`, store-masked so no `other=` needed). `03-matrix-multiplication.py` is the canonical 2-D stride arithmetic, modulo padding on M/N, `mask`+`other=0.0` on the K loop, and the fp32 accumulator. If you internalize those two files you have the whole chapter in your hands.
- **flash-attention** (Dao-AILab) uses *both* pointer modes: block pointers for the Q/K/V tiles and mask-based loads where the sequence length is ragged. It is the reference for memory access under a tiled K/V loop and for keeping the accumulator in fp32 across the online-softmax rescale (Ch.05, Ch.11).
- **liger-kernel** (LinkedIn) shows the same invariants inside fused LLM kernels — fp32 accumulation in RMSNorm and cross-entropy, atomic gradient adds in backward kernels, and careful masking on the ragged vocabulary/sequence dimensions. Good study for how the masking rules survive in production fused kernels.
- **unsloth** is the practical reference for how these patterns hold up across the many odd shapes LLM finetuning throws at a kernel — non-power-of-two sequence lengths, padded batches — where a missing mask or a wrong `other=` shows up as a training-loss bug rather than a crash.

---

## Common failure cases

*These failures are durable; their fixes evolve fastest — each names the pattern and leaves current specifics to you and your AI partner.*

- **No mask on a non-multiple size.** The kernel is correct on shapes divisible by `BLOCK_SIZE` and crashes (or silently corrupts) on everything else. *Fix: `mask = offsets < n_elements` on every load and store that can run off the end, and test a deliberately ragged size, not just powers of two.*
- **Mask present, `other=` missing, value feeds a reduction.** Masked-out lanes load undefined garbage that poisons a `tl.sum`, `tl.max`, or `tl.dot`. *Fix: set `other=` to the identity for the downstream op — `0.0` for sum/matmul, `-inf` for max — whenever a masked load flows into computation rather than just back into a masked store.*
- **Assuming contiguity instead of reading strides.** A kernel hard-codes `row * N + col`; it works on contiguous tensors and reads the wrong memory on a transposed or sliced view. *Fix: pass `tensor.stride(d)` for every dimension and address with `&X[i,j] = X + i*stride_i + j*stride_j`; never assume the innermost stride is 1.*
- **Uncoalesced inner loop.** Correct but bandwidth-bound because `tl.arange` indexes a non-unit-stride dimension. *Fix: lay offsets along the unit-stride dimension, or make the input contiguous at the PyTorch boundary; confirm with a bandwidth measurement (Ch.16) before and after.*
- **Accumulating in low precision.** A long-K matmul or reduction sums in fp16/bf16 and the rounding error compounds into a visibly wrong result. *Fix: declare the accumulator `tl.float32`, accumulate there, cast to the output dtype only at the end (Ch.06).*
- **Mixing pointer modes.** Passing both `mask=` and `boundary_check=` on one load, or `other=` alongside `padding_option=`. *Fix: choose one mode per load — pointer+mask or block-pointer — and keep the other mode's arguments empty/`None`.*

---

## Pair with your agent

A few prompts that work well on this chapter:

- *"Here is my kernel. Find every `tl.load`/`tl.store` that can run off the end of a tensor, and add the correct mask. Then write a test that runs it on a size that is NOT a multiple of `BLOCK_SIZE` and compares against a torch reference."*
- *"Walk through my offset arithmetic line by line and tell me, for each load, whether consecutive lanes hit consecutive addresses. Flag anything uncoalesced and propose a layout that fixes it."*
- *"My inputs might be transposed or sliced views. Rewrite my kernel to read `.stride()` for every dimension instead of assuming contiguity, and show me a failing case the old version got wrong."*
- *"For each masked load in my kernel, tell me what the masked-out lanes feed into next, and whether I need `other=0.0`, `other=-inf`, or no `other=` at all. Explain each choice."*
- *"Show me the same load written two ways — pointer+mask and `tl.make_block_ptr` — for my tile, and tell me which one FlashAttention would use here and why."*

---

## What's next

You can now turn a `program_id` into correct, fast memory access — offsets, strides, masks, `other=`, and coalescing. But notice how much of this chapter quietly depended on things the compiler decides at *compile time*: `BLOCK_SIZE` was a `tl.constexpr`, the kernel recompiled for each block size, and `num_stages` pipelined the K loop. Ch.04 makes that explicit: the **compiler contract** — what `tl.constexpr` really means, when changing an argument forces a recompile, how Triton specializes on alignment and divisibility, and what `num_warps` / `num_stages` actually buy you. The memory access you just learned is the *what*; the compiler contract is the *when and how fast*.
