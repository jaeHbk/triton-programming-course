# Chapter 13 — torch.compile and the ecosystem

## TL;DR

A kernel that lives in a notebook and gets called by hand is a benchmark. A kernel that earns its place in a real model has to live inside PyTorch — survive autograd, compose with `torch.compile`, return the right gradients in the right order, and match the reference op to tolerance. This chapter covers four boundaries. First, the autograd boundary: wrapping a `@triton.jit` kernel in `torch.autograd.Function` so forward and backward both run on the GPU and the optimizer never knows the difference. Second, the compile boundary: `torch.compile`'s default backend (TorchInductor) *generates Triton* for you, so most pointwise and reduction kernels you would have written by hand already exist — and a hand-written kernel that is merely `apply`-wrapped becomes an opaque graph break unless you register it as a custom op. Third, the ecosystem boundary: liger-kernel, unsloth, FlashAttention, xformers — battle-tested Triton you should adopt before you write. Fourth, the correctness boundary: the PyTorch tensor interface is where you verify a kernel against eager with `assert_close` and `gradcheck` before you trust it anywhere.

---

## Why this matters

The kernel is the easy part. You write `_layer_norm_fwd_fused`, it matches the reference to 1e-3, you celebrate — and then it does nothing useful, because the model is trained through autograd and your kernel has no backward. You bolt on a backward pass, get the gradient order wrong by one argument, and the loss silently diverges three epochs later with no error message. You finally fix that, wrap the whole thing in `torch.autograd.Function`, point `torch.compile` at the model, and discover your carefully-fused kernel is a *graph break*: Inductor can't see inside it, so it can't fuse the surrounding pointwise ops, and your "optimized" path is slower than the eager baseline that Inductor would have generated on its own.

Every one of those failures lives at the boundary, not in the kernel. The kernel computes the right numbers in isolation; the integration is where the numbers get lost, the gradients get scrambled, or the fusion that was supposed to pay for your effort never happens. This chapter is about making the boundary load-bearing — so a kernel that works in a microbenchmark also works inside a training loop, inside `torch.compile`, and against a reference you can actually trust.

---

## The concept

### The four boundaries

```mermaid
flowchart TD
    K["@triton.jit kernel<br/>(Ch.01–Ch.12)"]
    AG["autograd.Function<br/>forward + backward"]
    CO["torch.compile / Inductor<br/>(generates Triton too)"]
    LIB["ecosystem libraries<br/>liger / unsloth / flash-attn"]
    VER["correctness boundary<br/>assert_close · gradcheck"]
    MODEL["your model / training loop"]

    K --> AG --> MODEL
    K -.->|register as<br/>custom op| CO --> MODEL
    LIB -->|drop-in| MODEL
    AG --> VER
    CO --> VER
    LIB --> VER
    VER -->|verified| MODEL
```

Four boundaries, one rule each:

- **autograd** — a kernel that trains needs a backward; the wrapper marshals tensors and stride, stashes state, and returns one gradient per forward input.
- **compile** — Inductor already emits Triton for the common cases; your hand-written kernel either *competes* with that or *composes* with it (via a registered custom op), and the wrong choice is a graph break.
- **ecosystem** — for standard ops (norms, RoPE, attention, cross-entropy) someone already wrote the kernel, tuned it, and validated it; adopt before you write.
- **correctness** — the PyTorch tensor interface is where you compare against eager and decide whether to trust the kernel at all.

Everything in this chapter is a variation on *the kernel is correct in isolation; make the boundary correct too.*

### Wrapping a kernel for autograd

The canonical shape — grounded directly by the Triton LayerNorm tutorial (`05-layer-norm.py`) — is a `torch.autograd.Function` subclass with two `@staticmethod`s, exposed via `.apply`:

```python
import torch
import triton
import triton.language as tl

class LayerNorm(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, normalized_shape, weight, bias, eps):
        # reshape to 2D: one normalized row per program. The shape, not your final code.
        x_arg = x.reshape(-1, x.shape[-1])
        M, N = x_arg.shape
        y = torch.empty_like(x)                       # output: same device/dtype as x
        mean = torch.empty((M,), dtype=torch.float32, device=x.device)
        rstd = torch.empty((M,), dtype=torch.float32, device=x.device)

        # one program per row; pass the ROW STRIDE so non-contiguous rows still work
        _layer_norm_fwd_fused[(M,)](
            x_arg, y, weight, bias, mean, rstd,
            x_arg.stride(0), N, eps,
            BLOCK_SIZE=ctx.BLOCK_SIZE, num_warps=ctx.num_warps, num_ctas=1,
        )

        # stash tensors for backward; recomputable fp32 stats avoid recompute
        ctx.save_for_backward(x, weight, bias, mean, rstd)
        ctx.eps = eps                                 # non-tensors as plain attributes
        return y

    @staticmethod
    def backward(ctx, dy):
        x, w, b, mean, rstd = ctx.saved_tensors
        # ... launch _layer_norm_bwd_dx_fused then _layer_norm_bwd_dwdb ...
        # ONE grad per forward input, in order; None for non-differentiable args:
        return dx, None, dw, db, None     # x, normalized_shape, weight, bias, eps

layer_norm = LayerNorm.apply
```

Three rules that bite if you skip them:

- **One gradient per forward input, in order.** `forward` took `(x, normalized_shape, weight, bias, eps)`, so `backward` returns five things: `dx, None, dw, db, None`. Non-tensor or non-differentiable args get `None`. Get the count or order wrong and PyTorch either errors or — worse — silently misattributes a gradient.
- **Stash tensors with `save_for_backward`, non-tensors as attributes.** `ctx.save_for_backward(x, weight, bias, mean, rstd)` for tensors; `ctx.eps`, `ctx.BLOCK_SIZE`, `ctx.num_warps` as plain attributes. Saving the recomputable stats (`mean`, `rstd` in fp32) means backward doesn't recompute them.
- **Pass the row stride, not just the pointer.** The tutorial does *not* call `.contiguous()` — it reshapes and passes `x_arg.stride(0)` so the kernel handles non-contiguous rows. If your kernel instead *assumes* contiguity, you must `x = x.contiguous()` or assert the strides; passing a wrong stride silently corrupts (Ch.04's coalescing chapter owns why stride is load-bearing).

### Forward, with numerical stability

The forward kernel reads the row, casts to fp32 for accumulation, and stores the stats backward will need. The fp32 cast is not optional for fp16/bf16 inputs — it's the difference between a stable norm and a NaN.

```python
@triton.jit
def _layer_norm_fwd_fused(X, Y, W, B, Mean, Rstd, stride, N, eps,
                          BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    X += row * stride                                 # advance to this row
    Y += row * stride
    cols = tl.arange(0, BLOCK_SIZE)
    mask = cols < N                                   # tail elements masked off
    x = tl.load(X + cols, mask=mask, other=0.).to(tl.float32)   # cast UP to fp32

    mean = tl.sum(x, axis=0) / N
    var = tl.sum((x - mean) * (x - mean), axis=0) / N
    rstd = 1 / tl.sqrt(var + eps)                     # eps INSIDE sqrt: no div-by-zero
    tl.store(Mean + row, mean)                        # save for backward
    tl.store(Rstd + row, rstd)

    x_hat = (x - mean) * rstd
    w = tl.load(W + cols, mask=mask)
    b = tl.load(B + cols, mask=mask)
    y = x_hat * w + b
    tl.store(Y + cols, y, mask=mask)
```

Two stability rules that generalize past LayerNorm (and connect to Ch.07's online-softmax discipline): accumulate reductions in fp32 even when the I/O dtype is fp16/bf16, and keep the epsilon *inside* the `sqrt` (`1 / sqrt(var + eps)`) so a zero-variance row can't divide by zero.

### Backward, and why gradient reductions are a two-pass problem

`dx` is per-row and parallel — one program per row, same grid as forward. But `dw` and `db` are reductions *across all rows*: every row contributes to the same weight gradient. The naive move is `tl.atomic_add` into the gradient buffer; the tutorial deliberately does not, because atomic float adds are non-deterministic in order and contend hard. Instead it uses the canonical two-pass pattern:

```mermaid
flowchart TD
    subgraph S1["Stage 1: grid (M,) — one program per row"]
        R1["row 0..M compute dx"] --> P["accumulate partial dw/db<br/>into GROUP_SIZE_M buffers<br/>(locked, not atomic_add)"]
    end
    subgraph S2["Stage 2: grid over N columns"]
        P --> RED["tl.sum partial buffers<br/>axis=0 → final dw, db"]
    end
```

Stage 1 (`_layer_norm_bwd_dx_fused`) computes `dx` and accumulates *partial* `dw`/`db` into a small `(GROUP_SIZE_M, N)` buffer, mapping each row to `lock_id = row % GROUP_SIZE_M`. Concurrent rows that hit the same slot serialize through a spinlock (`tl.atomic_cas(Lock, 0, 1)`, release with `tl.atomic_xchg(Lock, 0)`, `tl.debug_barrier()` between) — deterministic accumulation without atomic-float contention. Stage 2 (`_layer_norm_bwd_dwdb`) reduces the `GROUP_SIZE_M` partial buffers down to the final `dw`, `db` with `tl.sum(..., axis=0)`. Partial-accumulate-then-reduce is the standard way to reduce gradients across rows; remember it whenever a backward has a parameter shared by every row.

### Launch heuristics live in Python, not the kernel

The wrapper picks block size and warp count from the feature dimension before launching — this is host-side glue, and it's where you encode the hardware limits the kernel can't express:

```python
# host side, inside forward(): pick BLOCK_SIZE / num_warps from N
MAX_FUSED_SIZE = 65536 // x.element_size()            # ~64KB of SRAM budget per row
BLOCK_SIZE = min(MAX_FUSED_SIZE, triton.next_power_of_2(N))
if N > BLOCK_SIZE:
    raise RuntimeError("This layer norm doesn't support feature dim >= 64KB.")
num_warps = min(max(BLOCK_SIZE // 256, 1), 8)         # 1..8 warps
```

`GROUP_SIZE_M` (the partial-buffer count from the backward) is also chosen by `N`: 64 by default, larger for smaller `N` (96 if `N ≤ 8192`, 128 if `N ≤ 4096`, 256 if `N ≤ 1024`) — more rows can accumulate in parallel when each row is small. These are the same occupancy and SRAM trade-offs from Ch.08 and Ch.10, just expressed in the launcher.

### What `torch.compile` actually does

`torch.compile(model)` with its default backend (`"inductor"`) traces your model into a graph and hands it to **TorchInductor**, which — on GPU — *generates Triton kernels*. It fuses chains of pointwise and reduction ops into single Triton kernels, autotunes them, and (in `max-autotune` mode) even picks among Triton matmul templates. You can read the generated code: set `TORCH_LOGS="output_code"` (or `TORCH_COMPILE_DEBUG=1`) and watch Inductor emit `.py` files full of `@triton.jit`.

The consequence is the most important fact in this chapter: **Triton is the de-facto Inductor GPU backend.** Most of the pointwise-and-reduction kernels you might write by hand — a fused bias+GELU, an elementwise residual add, a simple normalization — Inductor will generate for free the moment you `torch.compile` the model. Before you write a kernel, ask whether `torch.compile` already produces it.

```mermaid
sequenceDiagram
    participant M as model (eager)
    participant D as Dynamo (trace)
    participant I as Inductor
    participant T as Triton codegen

    M->>D: torch.compile(model) traces forward
    D->>I: FX graph of ops
    I->>I: fuse pointwise + reduction
    I->>T: emit @triton.jit kernels
    T-->>M: compiled, autotuned GPU kernels
    Note over M,T: TORCH_LOGS="output_code" shows the generated Triton
```

### Compete or compose: don't graph-break by accident

So when *should* you still hand-write a kernel? When Inductor's fusion misses a pattern it can't see — a novel fusion (fused linear + cross-entropy), an unusual data layout, an algorithm with cross-row structure Inductor won't discover (FlashAttention's online softmax). For those, your kernel either **competes** (replaces a region Inductor would have generated, and you've benchmarked that it's faster) or **composes** (slots into a larger compiled graph so the surrounding ops still fuse around it).

The trap: a kernel wrapped *only* in `torch.autograd.Function` is **opaque** to `torch.compile`. Dynamo can't trace into it, so it inserts a **graph break** — the graph splits in two, the ops on either side can't fuse across your kernel, and you may have made the model slower even though your kernel in isolation is fast. A graph break isn't an error; it's a silent performance cliff (Ch.16 owns the profiling that surfaces it).

### Making a kernel composable with `torch.library`

To let Inductor *see* your kernel and fuse around it, register it as a **custom op** rather than just `apply`-wrapping it. Three pieces:

```python
import torch

# 1. the implementation, declared as a custom op (mutates_args=() = pure)
@torch.library.custom_op("mylib::fused_thing", mutates_args=())
def fused_thing(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    # launch your @triton.jit kernel here, grid=(triton.cdiv(x.numel(), BLOCK),)
    return out

# 2. the "fake"/meta impl: shape + dtype propagation so Inductor can trace
#    WITHOUT running the kernel (no real compute, just metadata)
@fused_thing.register_fake
def _(x, w):
    return torch.empty_like(x)

# 3. attach backward so the custom op participates in autograd
def _backward(ctx, grad):
    ...
torch.library.register_autograd("mylib::fused_thing", _backward, setup_context=...)
```

The `register_fake` (the "meta" or abstract impl) is what lets Inductor reason about shapes and dtypes without executing the kernel — it's how the graph stays traceable. Triton also ships `torch.library.triton_op` plus `wrap_triton`, which let Inductor see *into* the Triton kernel itself rather than treating it as a black box, so it can keep fusing and capture the kernel into CUDA graphs. The rule: `autograd.Function` is fine for an eager-only kernel; the moment `torch.compile` is in the picture, register a custom op so you don't pay a graph break.

### Adopt before you write: the ecosystem

For standard ops, the kernel already exists, is autotuned, and is numerically validated. Reaching for a library is the senior move, not the lazy one:

- **liger-kernel (LinkedIn)** — drop-in Triton modules: `LigerRMSNorm`, `LigerRoPE`, `LigerSwiGLU`/GeGLU, `LigerLayerNorm`, and the headline **fused linear + cross-entropy**, which computes logits in chunks and never materializes the full `[B*T, vocab]` logits or their gradient — cutting memory by roughly 60% and enabling longer context. It patches Hugging Face models in place.
- **unsloth** — hand-written Triton kernels (RMSNorm, RoPE, MLP, cross-entropy) for roughly 2x faster, lower-VRAM LLM finetuning, especially QLoRA. The reference for *Triton in production finetuning*.
- **FlashAttention (Dao-AILab) / xformers** — fused, IO-aware attention with online softmax and no N×N materialization. The Triton tutorial `06-fused-attention.py` is the home reference for tiling and online softmax in Triton (Ch.07); xformers' `memory_efficient_attention` is the library form.

The decision rule: **adopt** a library kernel for standard ops (norms, RoPE, attention, CE). **Write** your own only for a novel fusion or shape no library covers — and then benchmark it against both the eager and the `torch.compile` baselines before you keep it. A hand-written kernel that loses to `torch.compile` is a maintenance liability, not a win.

### `triton.autotune` at the integration boundary

When you do write and keep a kernel, autotuning (Ch.09) is how you stop hand-picking `BLOCK_SIZE`. Two arguments matter most at this boundary:

```python
import triton

@triton.autotune(
    configs=[
        triton.Config({'BLOCK_SIZE_M': 128, 'BLOCK_SIZE_N': 128}, num_warps=4, num_stages=3),
        triton.Config({'BLOCK_SIZE_M': 64,  'BLOCK_SIZE_N': 64},  num_warps=8, num_stages=4),
    ],
    key=['M', 'N', 'K'],          # re-benchmark ALL configs when a shape changes
    reset_to_zero=['c_ptr'],      # zero accumulator outputs before each trial
)
@triton.jit
def matmul_kernel(a_ptr, b_ptr, c_ptr, M, N, K, ...):
    ...
```

`key=['M', 'N', 'K']` means a change in those argument *values* re-triggers benchmarking — so a model that runs many shapes re-tunes per shape (and caches per shape). `reset_to_zero` is the one that bites: if your kernel *accumulates* into an output (e.g. via `tl.atomic_add`), you must list those output args so autotune zeroes them before every trial — otherwise repeated benchmarking trials double-count and you tune on garbage. `triton.Config` carries the meta-params plus `num_warps` (default 4 — 8 warps is 256 threads), `num_stages` (default 3, software-pipelining depth that mostly helps matmul on newer GPUs), and `num_ctas` (SM90+ only). Newer Triton may add warp-spec knobs; ask your AI partner for the current `Config` signature before relying on them.

### The correctness boundary: verify against eager

The PyTorch tensor interface is the human-in-the-loop checkpoint — it's where you decide whether to trust the kernel. Two tools, non-negotiable:

```python
# forward: match the reference op to tolerance
y_triton = layer_norm(x, (N,), weight, bias, eps)
y_torch = torch.nn.functional.layer_norm(x, (N,), weight, bias, eps)
torch.testing.assert_close(y_triton, y_torch, atol=1e-2, rtol=0)   # loosen for fp16/bf16

# backward: gradient check in fp64
torch.autograd.gradcheck(layer_norm, (x.double().requires_grad_(), ...))
```

`assert_close` / `allclose` against the reference op verifies forward; `gradcheck` (run in fp64) verifies backward. fp16/bf16 need *looser* tolerances because reduced precision genuinely loses bits — which is exactly why you compute reductions in fp32 *inside* the kernel and only cast the result back. If a kernel passes `assert_close` in fp32 but fails in bf16, the tolerance is the bug, not the kernel.

### A mental model for where to spend effort

```mermaid
stateDiagram-v2
    [*] --> StandardOp
    StandardOp --> AdoptLibrary: norm / RoPE / attention / CE
    StandardOp --> CheckCompile: pointwise / reduction
    CheckCompile --> LetInductor: torch.compile already fuses it
    CheckCompile --> WriteKernel: novel fusion or layout
    WriteKernel --> Verify: assert_close + gradcheck
    Verify --> RegisterOp: torch.compile in the loop?
    RegisterOp --> Ship
    AdoptLibrary --> Ship
    LetInductor --> Ship
```

The course's whole arc lands here: you learned to write kernels (Ch.01–Ch.12) so that when you *do* write one, it's correct and fast — but the mature judgment is knowing the cases where you shouldn't write one at all.

---

## Real-system notes

- **Triton tutorials** — `05-layer-norm.py` is the strong home reference for this chapter: it is the canonical `torch.autograd.Function` wrap, the fp32-accumulation forward, and the locked two-pass `dw`/`db` backward reduction. `03-matrix-multiplication.py` and `09-persistent-matmul.py` ground the `triton.autotune` + `triton.Config` patterns; `06-fused-attention.py` grounds the novel-fusion case where hand-writing beats Inductor.
- **liger-kernel (LinkedIn)** is the home reference for *drop-in fused kernels and memory reduction* — the fused linear + cross-entropy that never materializes the full logits is the canonical "novel fusion a library already solved," and its in-place Hugging Face patching is the model for adopting kernels without rewriting your model.
- **unsloth** is the home reference for *Triton in production finetuning* — its hand-written RMSNorm/RoPE/MLP/CE kernels are the proof that the patterns in this course ship in real low-VRAM QLoRA training, not just tutorials.
- **TorchInductor (PyTorch)** is the reference for the compile boundary: it *is* a Triton code generator. Reading its `output_code` is the fastest way to see idiomatic generated Triton and to learn which kernels you'd be wasting your time hand-writing.
- **FlashAttention / xformers** ground the *compose-don't-graph-break* lesson — they ship both as standalone kernels and as ops that integrate with compiled graphs, exactly the `torch.library` registration this chapter describes.

---

## Common failure cases

*These failures are durable; their fixes evolve fastest — each names the pattern and leaves current specifics to you and your AI partner.*

- **Wrong gradient count or order from `backward`.** `forward` took five args; `backward` returned three, or returned them in a different order, so a gradient lands on the wrong tensor (or none) and the loss diverges with no error. *Fix: one return per forward input, in order, `None` for non-differentiable args; verify with `gradcheck`.*
- **Silent corruption from a wrong stride or missing `.contiguous()`.** The kernel assumes contiguous rows but the input is a transposed or sliced view, so it reads the wrong memory and produces plausible-but-wrong numbers. *Fix: pass `stride(0)` and honor it in the kernel, or `x = x.contiguous()` / assert strides at the boundary.*
- **A graph break makes the "optimized" path slower.** A kernel wrapped only in `autograd.Function` is opaque to `torch.compile`; the graph splits and the surrounding ops can't fuse. *Fix: register a `torch.library.custom_op` with a `register_fake` meta impl (or `triton_op` + `wrap_triton`) so Inductor traces through it.*
- **Inflated results during autotune from missing `reset_to_zero`.** A kernel that accumulates into its output via `tl.atomic_add` is benchmarked repeatedly without zeroing, so each trial adds to the last and you tune on double-counted garbage. *Fix: list the accumulator outputs in `reset_to_zero`.*
- **Tail elements read out of bounds or produce NaNs.** A reduction over a non-power-of-two `N` without `mask=`/`other=` reads past the row and poisons the sum. *Fix: mask every load and store on `cols < N`, with `other=0.` for sums.*
- **A bf16 kernel that's "wrong" but really just under-tolerance, or NaNs from fp16 accumulation.** Comparing bf16 output to a reference at fp32 tolerance fails; or accumulating in fp16 overflows. *Fix: accumulate reductions in fp32 inside the kernel; loosen `atol`/`rtol` for reduced precision and validate the algorithm in fp32/fp64.*

---

## Pair with your agent

A few prompts that work well on this chapter:

- *"Wrap my Triton kernel in `torch.autograd.Function`. Walk me through what `forward` returns, what `backward` must return for each input, and which state goes in `save_for_backward` vs a `ctx` attribute. Then write a `gradcheck` that proves the backward is right."*
- *"`torch.compile` my model and dump the generated Triton with `TORCH_LOGS=\"output_code\"`. Show me which of my by-hand kernels Inductor already generates for free, and which it misses — so I know what's actually worth hand-writing."*
- *"My hand-written kernel causes a graph break under `torch.compile`. Register it as a `torch.library.custom_op` with a `register_fake` meta impl and `register_autograd`, and confirm the break is gone and the surrounding ops fuse."*
- *"For my model's norm / RoPE / attention / cross-entropy, compare liger-kernel (or unsloth) against my eager and `torch.compile` baselines on speed and peak memory. Tell me where adopting the library wins and where I'd actually need to write my own."*
- *"My kernel accumulates into its output. Add `triton.autotune` with a `key` on my real shapes and the right `reset_to_zero`, and prove the tuning isn't being corrupted by repeated trials double-counting."*

---

## What's next

Chapter 14 turns from integrating one kernel to *composing many*: the unit-of-extension question — when a capability should be a single fused kernel, a sequence of launches, a `torch.compile` region, or a library you adopt — and the design decisions that pick between them.
