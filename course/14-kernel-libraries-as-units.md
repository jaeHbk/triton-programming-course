# Chapter 14 — Kernel libraries as units

## TL;DR

A kernel that your model needs but does not yet have can take one of three shapes: an **adopted library kernel** — a battle-tested, autotuned, numerically validated drop-in from Liger-Kernel, unsloth, FlashAttention, or the Triton tutorials; a **wrapped custom kernel** — your own `@triton.jit` kernel behind a `torch.autograd.Function` so it has a forward, a backward, and a PyTorch-shaped boundary (Ch.12); or a **registered custom op** — that same kernel exposed through `torch.library` so `torch.compile` (Ch.13) can see *into* it and fuse it. They are not interchangeable. Adopting is cheap and gives you correctness for free; wrapping is moderate cost and gives you a kernel that trains; registering is more cost and gives you a kernel that *composes*. This chapter is the decision rubric — adopt vs. write — the design rules for each shape, the failure modes per shape, and how a kernel moves from one shape to the next as your stack matures.

---

## Why this matters

The first instinct of every engineer who has just learned to write a Triton kernel is *"I'll write my own RMSNorm."* Most of the time, the right answer is *"import `LigerRMSNorm`."* The norms, the RoPE, the SwiGLU, the cross-entropy — these are *solved*. Someone has already written the fused kernel, autotuned it across head dims, validated it against the eager op in fp16 and bf16, and shipped it into a training loop that runs on thousands of GPUs a day. Rewriting it is not a flex; it is a way to reintroduce a numerical bug that a library fixed eighteen months ago.

The pain this removes is real and expensive. A hand-written norm that accumulates in fp16 instead of fp32 (Ch.06) produces a loss curve that looks *almost* right and diverges at step 40k. A custom cross-entropy that materializes the full `[B*T, vocab]` logits tensor OOMs at the context length you actually want to train at. A kernel you wrapped in `autograd.Function` and never registered as a custom op silently forces a graph break every step under `torch.compile`, and your "optimized" model runs slower than eager. Knowing the rubric — when to adopt, when to wrap, when to register — is the difference between a kernel that ships and a kernel that quietly costs you a week of debugging a loss curve.

---

## The concept

### The three shapes in one sentence each

- **Adopted library kernel** — a drop-in from Liger-Kernel / unsloth / FlashAttention / the Triton tutorials; you import it, swap it for the eager op, and inherit its correctness and autotuning.
- **Wrapped custom kernel** — your own `@triton.jit` forward and backward behind a `torch.autograd.Function`, so the kernel has gradients and a clean tensor boundary (Ch.12).
- **Registered custom op** — the same wrapped kernel exposed via `torch.library` so TorchInductor (Ch.13) can trace it, fuse around it, and put it in a CUDA graph without breaking.

The same capability — *"normalize this activation"* — can take all three shapes. Pick the lightest one that fits, and adopt before you write.

### The default is to adopt, not to write

Start from the assumption that the kernel already exists. The standard transformer ops are covered:

- **Norms** — `LigerRMSNorm`, `LigerLayerNorm`; the Triton `05-layer-norm.py` tutorial is the reference implementation everyone learned from.
- **Positional** — `LigerRoPE`, unsloth's RoPE kernel.
- **Activations** — `LigerSwiGLU`, `LigerGeGLU`.
- **Cross-entropy** — Liger's **fused linear + cross-entropy**, which computes logits in chunks and never materializes the full `[B*T, vocab]` logits or gradient, cutting memory roughly 60% and letting you push context length up.
- **Attention** — FlashAttention (Dao-AILab) and xformers' `memory_efficient_attention`; the Triton `06-fused-attention.py` tutorial is the readable version (Ch.11).

You write your own kernel only for a novel fusion or an odd shape that no library covers — then you benchmark it against the eager and `torch.compile` baselines (Ch.16) before you trust it. The decision rule, stated plainly:

```mermaid
flowchart TD
    Q1{"Is it a standard op?<br/>norm / RoPE / activation /<br/>cross-entropy / attention"}
    Q1 -- yes --> Adopt["Adopt a library kernel<br/>(Liger / unsloth / FlashAttn)"]
    Q1 -- no --> Q2{"Does it need a<br/>backward pass<br/>(it's in the training loop)?"}
    Q2 -- no --> Inf["Wrap for inference only<br/>— forward + correctness check"]
    Q2 -- yes --> Q3{"Will it run under<br/>torch.compile?"}
    Q3 -- no --> Wrap["Wrap in autograd.Function<br/>(Ch.12)"]
    Q3 -- yes --> Reg["Register a torch.library<br/>custom op + fake + autograd"]
```

If you find yourself hand-writing a norm, stop and ask your AI partner whether a library already ships it. The honest answer is *almost always yes.*

### Why adopting wins: the three things a library already did

A shipped library kernel is not just "code you didn't have to type." It carries three pieces of work that are tedious to redo and easy to get subtly wrong:

- **Numerical validation.** The library has tested its kernel against the eager op with `torch.testing.assert_close` at loosened fp16/bf16 tolerances, and run `gradcheck` on the backward. It already does its reductions in fp32 internally (Ch.06). You inherit that.
- **Autotuning.** The kernel ships with a `triton.autotune` config sweep (Ch.08) tuned across the shapes that actually occur in transformers — head dims, hidden sizes, vocab sizes. Your hand-rolled `BLOCK_SIZE` guess is unlikely to beat it.
- **Memory engineering.** The headline example is Liger's fused linear + cross-entropy, which *never materializes* the full logits tensor. That is not a one-line change; it is a chunked algorithm. Reimplementing it correctly is a project.

The cost of adopting is a dependency and a version you have to track. The cost of writing is all three of the above, plus the maintenance, plus the bug you haven't found yet.

### Wrapping a custom kernel — the autograd.Function unit

When no library covers your op and it lives in the training loop, the unit of extension is a `torch.autograd.Function` (Ch.12 owns the mechanics; here it is the *shape* that matters). Two static methods, exposed via `.apply`:

```python
import torch
import triton
import triton.language as tl

# The shape, not your final kernel — a custom op wrapped for autograd.
class LayerNorm(torch.autograd.Function):

    @staticmethod
    def forward(ctx, x, normalized_shape, weight, bias, eps):
        x_arg = x.reshape(-1, x.shape[-1])      # collapse to 2D: (M, N)
        M, N = x_arg.shape
        y = torch.empty_like(x)
        mean = torch.empty((M,), dtype=torch.float32, device=x.device)
        rstd = torch.empty((M,), dtype=torch.float32, device=x.device)
        # 1D grid, one program per row; pass stride(0) so non-contiguous rows work
        _layer_norm_fwd_fused[(M,)](
            x_arg, y, weight, bias, mean, rstd,
            x_arg.stride(0), N, eps,
            BLOCK_SIZE=ctx.BLOCK_SIZE, num_warps=ctx.num_warps, num_ctas=1,
        )
        ctx.save_for_backward(x, weight, bias, mean, rstd)   # tensors
        ctx.eps = eps                                        # non-tensors as attrs
        return y

    @staticmethod
    def backward(ctx, dy):
        # ... recompute xhat from saved (x, mean, rstd); two-pass dw/db (Ch.10) ...
        # MUST return one grad per forward input, in order, None where non-diff:
        return dx, None, dw, db, None       # (x, normalized_shape, w, b, eps)

layer_norm = LayerNorm.apply
```

The load-bearing rules, the ones that bite if you skip them: `backward` returns **one gradient per `forward` input, in order**, with `None` for non-differentiable args (the tutorial's `dx, None, dw, db, None`). Tensors you need in backward go through `ctx.save_for_backward`; plain Python values (`BLOCK_SIZE`, `eps`, `num_warps`) go on `ctx` as attributes. Saving the recomputable stats `mean` and `rstd` as fp32 is a deliberate trade — you spend a little memory to skip recomputing them in backward. This is the unit you reach for when adopting isn't an option.

### The autograd boundary is opaque to the compiler

Here is the trap that surprises people. Wrapping a Triton kernel *only* in `autograd.Function` makes it a black box to `torch.compile`. Inductor (Ch.13) cannot trace through `.apply`; it hits your custom function and inserts a **graph break** — it compiles the graph up to that point, drops to eager to run your kernel, then starts a new graph after it. Every graph break is lost fusion, lost CUDA-graph capture, and per-step Python overhead.

So a kernel that is *only* wrapped is fine in an eager training loop and a liability the moment that loop is compiled. If your kernel will run under `torch.compile`, it needs the next shape.

### Registering a custom op — letting Inductor see in

To compose with `torch.compile`, you register the kernel as a custom op through `torch.library`. Three pieces:

```python
import torch
from torch.library import custom_op, register_fake, register_autograd

# The shape, not your final kernel — a Triton kernel registered as a custom op.

@custom_op("mylib::rms_norm", mutates_args=())     # the real impl
def rms_norm(x: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
    y = torch.empty_like(x)
    M, N = x.reshape(-1, x.shape[-1]).shape
    _rms_norm_fwd[(M,)](x, w, y, N, eps, BLOCK_SIZE=triton.next_power_of_2(N))
    return y

@register_fake("mylib::rms_norm")                  # "meta"/abstract impl
def _(x, w, eps):
    return torch.empty_like(x)                     # shape/dtype only — never runs the kernel

# attach the backward so autograd + compile both see it
register_autograd("mylib::rms_norm", _rms_norm_backward, setup_context=_setup)
```

The `@register_fake` impl (also called the meta or abstract impl) returns only the *shape and dtype* of the output without running the kernel — that is what lets Inductor trace the graph without a GPU in the loop. `register_autograd` attaches the backward. Triton additionally ships `torch.library.triton_op` and `wrap_triton` helpers that let Inductor see *into* the Triton kernel itself, so it can fuse around it and capture it in a CUDA graph. The reward for this extra ceremony: no graph break, and your custom kernel participates in fusion and CUDA-graphs like a native op.

### torch.compile is itself a Triton library

A fact that reframes this whole chapter: `torch.compile`'s default backend is `"inductor"`, and **TorchInductor generates Triton kernels** for the GPU. The fused pointwise and reduction kernels Inductor produces are codegen'd `@triton.jit` functions — you can read them with `TORCH_LOGS="output_code"` or `TORCH_COMPILE_DEBUG=1`. In `max-autotune` mode it even autotunes Triton matmul templates against cuBLAS.

So Triton is not just the tool you reach for by hand; it is the *de-facto Inductor GPU backend*. The practical consequence for the rubric: before you write any pointwise or fusion kernel by hand, check whether `torch.compile` already generated an equivalent Triton kernel for free (Ch.13). You write by hand only when the compiler *can't* — a custom reduction, a backward it won't fuse, a novel op.

### The PyTorch boundary is where you verify

The tensor boundary — the moment your kernel's output becomes a `torch.Tensor` the rest of the model consumes — is the "human in the loop" of kernel work. It is where you *verify before you trust*. Two tools, non-negotiable:

```python
import torch

# Forward: match the reference op, with loosened tolerances for fp16/bf16.
y_triton = layer_norm(x, w, b)
y_torch  = torch.nn.functional.layer_norm(x, (N,), w, b)
torch.testing.assert_close(y_triton, y_torch, atol=1e-2, rtol=0)

# Backward: gradcheck in fp64 catches a wrong gradient the loss curve would hide.
torch.autograd.gradcheck(layer_norm, (x.double().requires_grad_(), ...))
```

A fast kernel that is wrong is worthless (Ch.18). fp16/bf16 needs loosened `atol`/`rtol` *because* you compute reductions in fp32 inside the kernel and the reference does not — the small disagreement is expected. `gradcheck` in fp64 is the cheapest insurance you will ever buy against a backward that is subtly wrong. Run both the moment the kernel exists, before you benchmark.

### The decision rubric

| Dimension | Adopt a library | Wrap in autograd.Function | Register a custom op |
|---|---|---|---|
| What it gives you | A validated, autotuned drop-in | A kernel that trains | A kernel that composes |
| Cost to you | A dependency + version pin | Forward + backward + verify | All of wrap, plus fake + register |
| Correctness | Already validated upstream | You run `assert_close` + `gradcheck` | Same, plus trace-correctness |
| `torch.compile` | Composes (library handles it) | **Graph break** | No break; fuses + CUDA-graphs |
| Best for | Standard ops (norm, RoPE, CE, attn) | Novel op, eager training loop | Novel op under `torch.compile` |
| Failure mode | Version drift, wrong assumptions | Wrong grad order; silent break | Wrong fake shape; trace mismatch |

Add your own measured numbers when you can (Ch.16): a library kernel costs you nothing per step beyond its own runtime; a graph break costs you the fusion you lost around it; a registered op costs you the trace-time ceremony once and nothing per step.

### The same capability three ways

Make the rubric tangible with one op — *RMSNorm*.

**Adopt** — the default, when it's the standard op in a standard model:

```python
from liger_kernel.transformers import LigerRMSNorm
norm = LigerRMSNorm(hidden_size)      # drop-in for nn.RMSNorm; validated + autotuned
```

**Wrap** — when you need a variant no library ships (say, a fused norm-plus-something), in an eager loop:

```python
class FusedRMSNormPlus(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, w, eps): ...   # your @triton.jit forward
    @staticmethod
    def backward(ctx, dy): ...         # return grads in input order
fused = FusedRMSNormPlus.apply
```

**Register** — when that same variant has to run under `torch.compile` without breaking the graph:

```python
@custom_op("mylib::fused_rms_plus", mutates_args=())
def fused_rms_plus(x, w, eps): ...     # impl calls the Triton kernel
@register_fake("mylib::fused_rms_plus")
def _(x, w, eps): return torch.empty_like(x)
register_autograd("mylib::fused_rms_plus", _bwd, setup_context=_setup)
```

Same op, three cost profiles, three failure modes. The choice depends on whether the op is standard, whether it trains, and whether the loop is compiled.

### Migration between shapes

Kernels move between shapes as a stack matures:

- **Hand-written prototype → adopted library.** You wrote a quick RMSNorm to learn; a library ships a better one. Delete yours, import theirs. This is the most common and the most overlooked migration.
- **Adopted library → wrapped custom.** The library's kernel doesn't cover your fusion or your odd shape. You lift it to your own `autograd.Function`, keeping the library as the correctness oracle you `assert_close` against.
- **Wrapped → registered.** Your kernel started in an eager loop; now the team turned on `torch.compile` and you're paying graph breaks every step. Register it through `torch.library` to close the break.
- **Hand-written pointwise → let the compiler do it.** You hand-fused a pointwise chain (Ch.09); `torch.compile` would have generated an equivalent Triton kernel for free. Delete the hand kernel, lean on Inductor.

Migration is normal, not a sign of a bad first call. The shape that fit when you were learning is rarely the shape that fits in the training loop at scale.

### Composition: how the shapes combine

```mermaid
flowchart LR
    M["Model forward"]
    M -->|adopts| L["LigerRMSNorm"]
    M -->|adopts| FA["FlashAttention"]
    M -->|registered op| C["mylib::custom_fusion"]
    C -->|seen by| TC["torch.compile / Inductor"]
    TC -->|codegens| T["Triton kernels"]
```

A real training model mixes all three: adopted library kernels for the norms and attention, a registered custom op for the one novel fusion your architecture needs, and `torch.compile` codegen'ing Triton for the pointwise glue between them. The layers are not a hierarchy — you pick the shape per op, by the rubric.

---

## Real-system notes

- **liger-kernel** (LinkedIn) is the strong home reference for this chapter. It is the cleanest example of *adopt, don't write*: drop-in `LigerRMSNorm`, `LigerLayerNorm`, `LigerRoPE`, `LigerSwiGLU`/`GeGLU`, plus the headline fused linear + cross-entropy that chunks logits to never materialize `[B*T, vocab]`, cutting memory ~60%. It also patches Hugging Face model classes in place — the operational form of "swap the eager op for the kernel."
- **unsloth** is the reference for *Triton kernels in production finetuning*: hand-written RMSNorm, RoPE, MLP, and cross-entropy kernels tuned for ~2× faster, lower-VRAM finetuning (especially QLoRA). It shows what a focused, opinionated kernel set looks like when memory is the binding constraint.
- **The Triton tutorials** are the reference implementations you learned from and the ones libraries descend from: `05-layer-norm.py` is the canonical autograd-wrapped norm (forward kernel, two-pass backward with locks, `MAX_FUSED_SIZE` heuristics); `06-fused-attention.py` is the readable FlashAttention; `03-matrix-multiplication.py` shows the epilogue-fusion pattern Inductor's matmul templates echo.
- **flash-attention** (Dao-AILab) and xformers' `memory_efficient_attention` are the library form of attention — adopt these rather than hand-rolling online softmax (Ch.11) unless you are doing genuine research on the attention kernel itself.
- **torch.compile / TorchInductor** is itself a Triton library: its GPU backend *generates* `@triton.jit` kernels, autotunes them (`max-autotune`), and is viewable via `TORCH_LOGS="output_code"`. Treat it as the zeroth thing to try for pointwise and fusion work before hand-writing (Ch.13).

---

## Common failure cases

*These failures are durable; their fixes evolve fastest — each names the pattern and leaves current specifics to you and your AI partner.*

- **You hand-wrote a standard op a library already ships.** Your RMSNorm reintroduces a numerical bug Liger fixed long ago, accumulating in fp16 instead of fp32, and the loss diverges at step 40k. *Fix: adopt-first — search Liger/unsloth/FlashAttention before writing any standard transformer op, and only write for genuinely novel fusions (Ch.06).*
- **Your wrapped kernel forces a graph break under `torch.compile`.** It's only behind `autograd.Function`, so Inductor can't trace it, drops to eager around it, and your "optimized" model runs slower than baseline. *Fix: register-the-op — expose it via `torch.library.custom_op` + `register_fake` + `register_autograd` so Inductor sees in (Ch.13).*
- **`backward` returns gradients in the wrong order or wrong count.** PyTorch silently mis-routes them — a gradient lands on the wrong parameter and training quietly degrades. *Fix: one-grad-per-forward-input-in-order, `None` for non-tensors; verify with `gradcheck` before you trust it (Ch.12).*
- **You passed wrong strides or skipped `.contiguous()`.** The kernel reads the tensor with a stride the input doesn't actually have, and you get silent corruption — no crash, just wrong numbers. *Fix: pass `stride(0)` explicitly like the LayerNorm tutorial, or `x = x.contiguous()` and assert it; verify with `assert_close` (Ch.03).*
- **Your `register_fake` returns the wrong shape or dtype.** Inductor traces against a fake that disagrees with the real kernel, and the compiled graph is subtly wrong while the eager path is fine. *Fix: keep-the-fake-honest — the abstract impl must return exactly the real output's shape and dtype, nothing else.*
- **You skipped verification and shipped a fast wrong kernel.** It benchmarked great and produced garbage gradients; you found out from a bad loss curve a week later. *Fix: verify-before-bench — `torch.testing.assert_close` (loosened for fp16/bf16) and fp64 `gradcheck` the moment the kernel exists (Ch.18).*

---

## Pair with your agent

A few prompts that work well on this chapter, pointed at your own kernel:

- *"Here's my model's forward pass. List every op that's a standard transformer primitive (norm, RoPE, activation, cross-entropy, attention) and tell me which Liger-Kernel or FlashAttention drop-in replaces it — and what each swap should buy me in memory and speed."*
- *"I wrote this Triton kernel. Wrap it in a `torch.autograd.Function` with a correct backward, then write the `assert_close` (loosened for bf16) and fp64 `gradcheck` that prove it matches the eager op before I benchmark it."*
- *"My compiled model is slower than eager. Check whether my custom kernel is causing a graph break, and if it is, register it as a `torch.library` custom op with a `register_fake` and `register_autograd` so Inductor stops breaking the graph."*
- *"Turn on `TORCH_LOGS=\"output_code\"` for my model and show me the Triton kernels Inductor generated. Tell me which ones I was about to hand-write anyway so I don't duplicate work the compiler already did."*
- *"Audit my repo: classify every kernel as adopted-library, wrapped-autograd, or registered-op. Flag anything in the wrong shape — a hand-written standard op that should be adopted, or a wrapped kernel that should be registered because we run `torch.compile`."*

---

## What's next

You now know the unit of extension — when to adopt a kernel, when to wrap your own, when to register it so it composes. Everything from here is about making the kernels you keep go *fast*, and that starts with understanding the machine they run on. Ch.15 opens the GPU execution model: streaming multiprocessors, warps, the memory hierarchy you've been loading from and storing to since Ch.03, and the occupancy math that decides how many of your programs (Ch.02) actually run at once. It is the hardware substrate that every performance decision in the rest of the course reasons against.
