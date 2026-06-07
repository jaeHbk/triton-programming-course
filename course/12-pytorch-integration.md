# Chapter 12 — Integrating with PyTorch

## TL;DR

A Triton kernel is a fast engine bolted to a free-floating data pointer. PyTorch is the car around it — the autograd tape, the dtype/device bookkeeping, the contiguity assumptions, the testing harness that tells you whether your engine actually works. This chapter is about the boundary between them: how to launch a kernel from a `torch.Tensor` (pass the tensor and its `stride`, let Triton read `.data_ptr()` internally), how to wrap forward *and* backward in a `torch.autograd.Function` so your kernel is a differentiable op, how `ctx.save_for_backward` stashes the recomputable statistics that make the backward cheap, and — the part everyone skips — how to *verify* the thing with `torch.testing.assert_close` and `gradcheck` before you trust it. The PyTorch tensor boundary is the correctness boundary. Cross it carelessly — wrong stride, missing `.contiguous()`, grads returned in the wrong order — and the failure is silent corruption, not a crash. This chapter is about crossing it on purpose.

---

## Why this matters

You wrote a fused LayerNorm kernel (Ch.09). It's correct — you printed the output next to PyTorch's and the numbers matched. You drop it into your model, swap out `torch.nn.functional.layer_norm`, and training runs. Loss goes down. You ship.

Two days later the model won't converge past a plateau that the eager-mode version sailed through. Nothing crashed. No NaN, no shape error, no stack trace. The forward pass was perfect — that's what you tested. The *backward* pass returned a gradient that was subtly wrong: `forward` took `(x, weight, bias, eps)`, so `backward` must return four values, and you did — `return dx, dw, db, None`. But you wired them in the wrong order: `dw` landed in the `weight` slot and `db` in the `bias` slot only by luck, and the day you reorder the forward signature to `(x, bias, weight, eps)`, the grads silently flow to the wrong parameters. Return the *wrong count* and PyTorch throws a loud `RuntimeError` (it expected four gradients, got three); return the *right count in the wrong order* and it says nothing — autograd matches grads to inputs *positionally* and has no way to know your intent. A kernel that is right in isolation can be wrong the instant it joins the tape.

This is the failure the chapter removes. A Triton kernel that lives only as a raw launch is a science experiment. A Triton kernel that lives inside a correctly-wired `autograd.Function`, verified against the reference op and `gradcheck`, is a component you can build a model on. The tensor boundary is where you stop trusting your kernel and start *proving* it.

---

## The concept

### The tensor boundary, in one picture

```mermaid
flowchart TD
    A["torch.Tensor x<br/>(device, dtype, shape, strides)"] --> B["Python launch wrapper"]
    B -->|"x.reshape(-1, N), M,N = shape"| C["grid = (M,)"]
    B -->|"pass tensor + x.stride(0) + N + eps + BLOCK_SIZE"| D["@triton.jit kernel"]
    D -->|"reads x.data_ptr() internally"| E["HBM"]
    D -->|"tl.store into out"| F["torch.empty_like(x)"]
    F --> G["back to PyTorch as a Tensor"]
```

A Triton kernel does not know about `torch.Tensor`. It knows about a base pointer, offsets, and strides. The launch wrapper is the adapter: it takes a PyTorch tensor, decides the grid, allocates outputs with `torch.empty_like`, and passes the tensor *plus the metadata the kernel needs to compute addresses*. When you write `kernel[grid](x, y, ...)`, Triton reads `x.data_ptr()` for you — you pass the tensor object, not the pointer. Everything else about the boundary is making sure the addresses the kernel computes actually point at the data you think they do.

### Pass the stride, not just the pointer

The single most important habit at this boundary: **pass the row stride, and use it inside the kernel.** The LayerNorm tutorial does not call `.contiguous()`. Instead it reshapes to 2D and passes `x_arg.stride(0)`:

```python
import torch
import triton
import triton.language as tl

# The shape, not your final wrapper — launching a row-wise kernel from a tensor.
def layer_norm_fwd(x, weight, bias, eps):
    x_arg = x.reshape(-1, x.shape[-1])      # collapse leading dims to 2D
    M, N = x_arg.shape
    y = torch.empty_like(x)                  # output: same device, dtype, shape
    mean = torch.empty((M,), dtype=torch.float32, device=x.device)
    rstd = torch.empty((M,), dtype=torch.float32, device=x.device)

    BLOCK_SIZE = triton.next_power_of_2(N)   # one row per program, padded
    grid = (M,)                              # 1D grid: one program per row
    _layer_norm_fwd_fused[grid](
        x_arg, y, weight, bias, mean, rstd,
        x_arg.stride(0),                     # row stride — handles non-contiguous rows
        N, eps,
        BLOCK_SIZE=BLOCK_SIZE,
        num_warps=min(max(BLOCK_SIZE // 256, 1), 8),
    )
    return y, mean, rstd
```

Inside the kernel, `row = tl.program_id(0)` and `X += row * stride` advances to this program's row using the stride you passed — not a hard-coded `row * N`. That one substitution is what lets the kernel handle a tensor whose rows aren't tightly packed (a slice, a transpose, a view). If you instead assume contiguity and the caller hands you a non-contiguous tensor, the kernel reads the wrong addresses and *silently corrupts* — no error, just wrong numbers. The two safe disciplines: either pass `stride(0)` and honor it, or call `x = x.contiguous()` at the boundary and assert it. Pick one explicitly. The dangerous middle ground is assuming contiguity you never enforced.

### Allocate outputs from the input's device and dtype

Outputs come from `torch.empty_like(x)` — same device, same dtype, same shape — so you never accidentally allocate on the wrong GPU or in the wrong precision. Statistics you'll reuse in the backward (`mean`, `rstd`) are allocated in `torch.float32` regardless of the input dtype, because you computed them in fp32 inside the kernel for stability (Ch.06) and you want to keep that precision on the way out. Locks for atomic-free accumulation (Ch.10) are `torch.int32`. The rule: take `device` from the input tensor, take `dtype` from what the math needs, never from a default.

### `autograd.Function` — the differentiable wrapper

A raw launch wrapper gives you a forward op. To make it *differentiable* — usable inside a model that calls `.backward()` — you subclass `torch.autograd.Function` with two static methods and expose it via `.apply`:

```python
import torch

class LayerNorm(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, normalized_shape, weight, bias, eps):
        y, mean, rstd = layer_norm_fwd(x, weight, bias, eps)
        ctx.save_for_backward(x, weight, bias, mean, rstd)  # tensors
        ctx.eps = eps                                        # non-tensor state
        return y

    @staticmethod
    def backward(ctx, dy):
        x, weight, bias, mean, rstd = ctx.saved_tensors
        dx, dw, db = layer_norm_bwd(dy, x, weight, bias, mean, rstd, ctx.eps)
        # ONE grad per forward input, IN ORDER, None for non-differentiable:
        #   x -> dx, normalized_shape -> None, weight -> dw, bias -> db, eps -> None
        return dx, None, dw, db, None

layer_norm = LayerNorm.apply   # this is what your model calls
```

Three load-bearing rules live in those two methods, and getting any of them wrong is the silent-failure scenario from "Why this matters."

### `backward` returns one grad per input, in order

`backward` receives the upstream gradient `dy` (one per output) and must return **one gradient per `forward` input, in the same positional order**, with `None` for anything non-differentiable or non-tensor. `forward(ctx, x, normalized_shape, weight, bias, eps)` has five inputs after `ctx`, so `backward` returns a 5-tuple: `dx, None, dw, db, None`. The `None`s for `normalized_shape` and `eps` are not optional padding — they are how you tell autograd "this input has no gradient." Drop them, or get the order wrong, and PyTorch matches your `dw` to the wrong parameter. There is no error; the model just learns the wrong thing. When you write a `backward`, count the inputs and count the return values out loud.

### `save_for_backward` vs. plain attributes

The backward pass needs state from the forward pass. There are two channels, and they are not interchangeable:

- **`ctx.save_for_backward(x, weight, bias, mean, rstd)`** — for *tensors*. This hooks them into autograd's lifetime management so they survive until backward and participate correctly in double-backward and graph cleanup. Read them back as `ctx.saved_tensors`.
- **`ctx.eps = eps`, `ctx.BLOCK_SIZE = ...`** — plain attribute assignment for *non-tensors* (scalars, the block size, `num_warps`). These are just Python attributes on the context object.

The choice of *what* to save is itself an optimization. The tutorial saves `mean` and `rstd` — the per-row statistics — as fp32. It could have recomputed them in the backward from `x`, but storing two small `(M,)` vectors is cheaper than recomputing a reduction over the whole row, and keeping them in fp32 preserves the precision the forward pass earned. This is the recompute-vs-store decision from Ch.09, made at the autograd boundary: store the cheap, recompute the expensive.

### Forward, backward, and the autograd tape

```mermaid
sequenceDiagram
    participant M as Model code
    participant F as LayerNorm.apply
    participant K as Triton kernels
    participant T as Autograd tape
    M->>F: y = layer_norm(x, shape, w, b, eps)
    F->>K: launch _layer_norm_fwd_fused (grid = (M,))
    K-->>F: y, mean, rstd
    F->>T: save_for_backward(x, w, b, mean, rstd)
    F-->>M: y
    Note over M: ... loss computed, loss.backward() ...
    T->>F: backward(ctx, dy)
    F->>K: launch _bwd_dx (grid=(M,)) then _bwd_dwdb (grid over N)
    K-->>F: dx, dw, db
    F-->>T: (dx, None, dw, db, None)
```

The tape records that `LayerNorm.apply` ran and stashes the saved tensors. When `loss.backward()` walks the tape backward to this node, it calls your `backward` with the upstream `dy` and hands your returned grads to the next nodes up. Your kernel is now a first-class citizen of the autograd graph — indistinguishable, from PyTorch's view, from a built-in op.

### The backward is often two kernels, not one

The backward for a normalization is where Ch.10's cross-row reduction shows up at the autograd boundary. `dx` is independent per row — one kernel, grid `(M,)`, computes it with the per-row stats. But `dw` and `db` are gradients for *shared* parameters: they sum over every row in the batch. That is a reduction across all programs, which has no global barrier inside a single grid, so it splits in two:

```python
import triton
import triton.language as tl

# The shape, not your final kernel — backward dx, with partial dw/db accumulation.
@triton.jit
def _layer_norm_bwd_dx_fused(DX, DY, X, W, Mean, Rstd,
                             DW, DB, Lock, stride, N,
                             GROUP_SIZE_M: tl.constexpr,
                             BLOCK_SIZE_N: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_SIZE_N)
    mask = cols < N
    x   = tl.load(X  + row * stride + cols, mask=mask, other=0.).to(tl.float32)
    dy  = tl.load(DY + row * stride + cols, mask=mask, other=0.).to(tl.float32)
    w   = tl.load(W + cols, mask=mask).to(tl.float32)
    mean = tl.load(Mean + row)
    rstd = tl.load(Rstd + row)

    xhat = (x - mean) * rstd
    wdy  = w * dy
    c1 = tl.sum(xhat * wdy, axis=0) / N
    c2 = tl.sum(wdy, axis=0) / N
    dx = (wdy - (xhat * c1 + c2)) * rstd
    tl.store(DX + row * stride + cols, dx, mask=mask)

    # Partial dw/db accumulate into GROUP_SIZE_M buffers via a LOCK,
    # NOT tl.atomic_add — locks avoid fp non-determinism and contention (Ch.10).
    lock_id = row % GROUP_SIZE_M
    # ... spin on tl.atomic_cas(Lock, 0, 1), accumulate, tl.atomic_xchg release ...
```

Stage two (`_layer_norm_bwd_dwdb`) reduces the `GROUP_SIZE_M` partial buffers into the final `dw` and `db` — a separate kernel with a grid over `N`. This partial-accumulate-then-reduce shape is the canonical way to compute a gradient that sums across rows, and it is why the LayerNorm *backward* is the home reference for Ch.10's atomics-vs-locks discussion. The autograd boundary is just where it surfaces: your `backward` launches two kernels, returns three grads, and the tape never knows the difference.

### Heuristics live in the wrapper, not the kernel

The launch wrapper is where shape-dependent decisions belong. The tutorial computes them with plain Python before launch:

```python
MAX_FUSED_SIZE = 65536 // x.element_size()          # SRAM budget in elements
BLOCK_SIZE = min(MAX_FUSED_SIZE, triton.next_power_of_2(N))
if N > BLOCK_SIZE:
    raise RuntimeError("feature dim >= 64KB not supported")  # honest failure
num_warps = min(max(BLOCK_SIZE // 256, 1), 8)
GROUP_SIZE_M = 64
if N <= 8192:  GROUP_SIZE_M = 96
if N <= 4096:  GROUP_SIZE_M = 128
if N <= 1024:  GROUP_SIZE_M = 256
```

This is the unglamorous, load-bearing part of integration: the kernel assumes the whole feature row fits in one block (`N <= BLOCK_SIZE`), so the wrapper *checks* that and raises a clear error if it doesn't, rather than launching a kernel that silently truncates. The `num_warps` and `GROUP_SIZE_M` heuristics are hand-tuned shape rules — the precursor to `@triton.autotune` (Ch.08), which automates this search. When the shapes are predictable, a heuristic wrapper is simpler than a full autotune; when they vary, autotune earns its keep. Either way, the decision lives in the Python wrapper, where it can see the tensor.

### Verify before you trust: `assert_close` and `gradcheck`

The kernel exists. Now prove it. Two tools, in order:

```python
import torch

x = torch.randn(2048, 4096, device="cuda", requires_grad=True)
w = torch.randn(4096, device="cuda", requires_grad=True)
b = torch.randn(4096, device="cuda", requires_grad=True)

# 1) Forward correctness against the reference op.
y_triton = layer_norm(x, (4096,), w, b, 1e-5)
y_torch  = torch.nn.functional.layer_norm(x, (4096,), w, b, 1e-5)
torch.testing.assert_close(y_triton, y_torch, atol=1e-2, rtol=0)  # loosen for fp16/bf16

# 2) Backward correctness: gradcheck compares analytic vs numerical grads in fp64.
x64 = torch.randn(8, 16, device="cuda", dtype=torch.float64, requires_grad=True)
w64 = torch.randn(16, device="cuda", dtype=torch.float64, requires_grad=True)
b64 = torch.randn(16, device="cuda", dtype=torch.float64, requires_grad=True)
assert torch.autograd.gradcheck(layer_norm, (x64, (16,), w64, b64, 1e-5))
```

`assert_close` checks the forward against the battle-tested reference; loosen `atol`/`rtol` for fp16/bf16 because your kernel accumulates in fp32 internally and the reference may round differently. `gradcheck` perturbs each input numerically and compares against the gradient your `backward` returns — *in fp64*, because finite differences need the precision. `gradcheck` is the test that would have caught the wrong-order-of-grads bug from "Why this matters" instantly. Run both the moment a kernel exists (Ch.18). A fast kernel that fails `gradcheck` is not fast — it's broken.

### The graph-break trap with `torch.compile`

Here is the catch that surprises everyone the first time. Wrapping your kernel in `autograd.Function` makes it differentiable — but it makes it **opaque to `torch.compile`**. Inductor (Ch.13) cannot trace *through* a raw `autograd.Function`; it hits one and inserts a *graph break*, splitting the compiled region in two and forfeiting fusion across your kernel. Your hand-written kernel runs, but it has become a wall the compiler can't see past.

The fix is to register the kernel as a proper custom op so the compiler can reason about it:

- `@torch.library.custom_op("mylib::layer_norm", mutates_args=())` registers the implementation as a real operator.
- `@torch.library.register_fake` (the "fake"/"meta" impl) tells Inductor the output shape and dtype *without running the kernel*, so it can trace.
- `torch.library.register_autograd` attaches your backward.
- Triton additionally offers `torch.library.triton_op` + `wrap_triton`, which let Inductor see *into* the Triton kernel so it can participate in fusion and CUDA graphs.

This is the bridge between hand-written kernels and the compiled world of Ch.13. If you only ever call your kernel eagerly, `autograd.Function` is enough. The moment your kernel needs to live inside a `torch.compile`'d model without breaking the graph, register it as a custom op. Ask your AI partner for the exact current decorators — this API is version-sensitive and moves faster than the concept does.

### Adopt before you write

The honest framing on this whole boundary: for standard ops, *you probably shouldn't be writing the wrapper at all*. The ecosystem already ships correctly-wired, autotuned, `gradcheck`-validated `autograd.Function`s for the common cases. liger-kernel (Ch.14) gives you drop-in `LigerLayerNorm`, `LigerRMSNorm`, `LigerRoPE`, `LigerSwiGLU`, and a fused linear+cross-entropy that never materializes the full logits tensor. unsloth ships the finetuning-tuned versions. The decision rule: **adopt** a library kernel for standard ops (norms, RoPE, attention, cross-entropy) — they've already paid the integration tax this chapter describes. **Write** your own only for a novel fusion or shape nobody has covered, and when you do, benchmark it against the eager and `torch.compile` baselines (Ch.16) before you believe it's worth the maintenance.

---

## Real-system notes

- **triton tutorials** are the home reference for this chapter: `05-layer-norm.py` is the canonical `autograd.Function` wrapper — `forward`/`backward` static methods, `save_for_backward` for the fp32 stats, the heuristic block-size/`num_warps`/`GROUP_SIZE_M` selection in the wrapper, the two-kernel backward with locked partial accumulation, and `stride(0)` passed instead of forcing contiguity. If you read one file before writing your own wrapper, read this one.
- **liger-kernel** (LinkedIn) is the reference for *productionized* autograd wrappers: every kernel is an `autograd.Function` you can import and drop into a Hugging Face model, complete with the backward. Its fused linear+cross-entropy is the best study of how a custom backward chunks work to avoid materializing a huge intermediate (the `[B*T, vocab]` logits) — a backward-pass design decision expressed entirely at the autograd boundary.
- **unsloth** is the reference for "Triton wrappers in a real finetuning loop": hand-written `autograd.Function`s for RMSNorm, RoPE, MLP, and cross-entropy, wired into the training step for lower-VRAM QLoRA. It shows the adopt-vs-write line in practice — they wrote their own because the finetuning regime had constraints the generic libraries didn't hit.
- **flash-attention** (Dao-AILab) and the `06-fused-attention.py` tutorial show the most demanding wrapper: a forward that saves the per-row softmax statistics (the log-sum-exp) and a backward that *recomputes* tiles rather than storing the N×N matrix — the recompute-vs-store decision (Ch.09) made inside `backward`. That is Ch.11's subject; treat this chapter as the wiring that makes it usable from PyTorch.
- **torch.compile / TorchInductor** is the other side of the boundary: Inductor's GPU backend *generates Triton kernels* for fused pointwise and reduction ops, so the framework is already speaking Triton under the hood. Ch.13 is about cooperating with it instead of working around it — `TORCH_LOGS="output_code"` shows you the Triton it emits.

---

## Common failure cases

*These failures are durable; their fixes evolve fastest — each names the pattern and leaves current specifics to you and your AI partner.*

- **`backward` returns grads in the wrong order or wrong count.** PyTorch matches grads to `forward` inputs positionally; a misordered or short return silently attaches your gradient to the wrong parameter, and the model converges wrong with no error. *Fix: the one-grad-per-input rule — return exactly one value per `forward` arg, in order, `None` for non-differentiable, and prove it with `gradcheck`.*
- **Wrong stride or a missing `.contiguous()`.** The caller hands you a non-contiguous tensor (a slice, a transpose), your kernel assumes packed rows, and it reads garbage addresses — silent corruption, no crash. *Fix: pass `stride(0)` and honor it inside the kernel, or call `.contiguous()` at the boundary and assert the strides — pick one explicitly.*
- **You tested the forward but not the backward.** `assert_close` on the output passes, you ship, and the gradient is subtly wrong. The forward being right tells you nothing about the backward. *Fix: `gradcheck` in fp64 on every `autograd.Function`, every time (Ch.18).*
- **A raw `autograd.Function` meets `torch.compile` and causes a graph break.** Inductor can't trace through the opaque op, splits the compiled region, and loses fusion across your kernel — correct, but slower than you expected. *Fix: register a custom op (`custom_op` + `register_fake` + `register_autograd`, or `triton_op`/`wrap_triton`) so the compiler can see it (Ch.13).*
- **Missing `reset_to_zero` when the backward accumulates.** If the backward uses `tl.atomic_add` into a gradient buffer and you autotune it, repeated benchmark trials accumulate into the same buffer and inflate the result — the tuner picks a config based on garbage. *Fix: pass `reset_to_zero` to `@triton.autotune` naming the accumulated outputs so each trial starts from zero (Ch.08, Ch.10).*
- **Stats saved in the wrong dtype.** You save `mean`/`rstd` in the input's fp16 instead of fp32, throwing away the precision the forward computed them in, and the backward is needlessly lossy. *Fix: allocate and save recomputable statistics in fp32 regardless of input dtype (Ch.06).*

---

## Pair with your agent

A few prompts that work well on this chapter, pointed at your own kernel:

- *"Here's my raw Triton kernel and its launch wrapper. Wrap it in a `torch.autograd.Function` with a correct `backward`, and walk me through exactly which grad maps to which `forward` input — then write the `gradcheck` test that would catch a misordering."*
- *"My wrapped kernel trains but the model won't converge as well as the eager version. Help me suspect the backward: run `gradcheck` in fp64, and if it fails, find which returned gradient is wrong."*
- *"I pass my tensor straight to the kernel and it works on contiguous inputs but corrupts on a transposed view. Show me the stride bug, and fix it both ways — passing `stride(0)` vs. forcing `.contiguous()` — and tell me which you'd ship."*
- *"My custom op causes a graph break under `torch.compile`. Register it as a proper custom op with a fake/meta impl and `register_autograd` (or `triton_op`/`wrap_triton`) for my current Triton/PyTorch version, and confirm with `TORCH_LOGS=\"output_code\"` that the break is gone."*
- *"Before I hand-write a wrapper for this norm, check whether liger-kernel or unsloth already ships it as an `autograd.Function`, and benchmark their version against my eager baseline so I know if writing my own is even worth it."*

---

## What's next

You can now make a Triton kernel a differentiable PyTorch op, wire its forward and backward, and prove it correct at the tensor boundary. But you just hit the wall where a raw `autograd.Function` goes opaque to the compiler. Ch.13 is the other side of that wall: `torch.compile` and TorchInductor, which generate Triton kernels themselves, fuse pointwise chains automatically, and — once you register your kernel as a custom op — will let your hand-written kernel participate in their fusion and CUDA graphs instead of standing outside as a graph break.
