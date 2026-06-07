# Chapter 18 — Correctness and debugging

## TL;DR

A GPU kernel that crashes is the kind one you debug; the kernel that *lies* is the one that costs you a week. Triton gives you a small, sharp debugging kit — `tl.static_print`/`tl.static_assert` at compile time, `tl.device_print`/`tl.device_assert` at runtime, and an interpreter (`TRITON_INTERPRET=1`) that runs your kernel on the CPU with numpy so you can drop a `pdb` breakpoint *inside* a `@triton.jit` body. But the kit only helps if you point it at the right failure. This chapter is the discipline of correctness: the four classes of bug that dominate Triton — out-of-bounds from a missing or wrong `mask`, races from using `tl.store` where you needed `tl.atomic_add`, numerical drift from a non-fp32 accumulator (Ch.06), and the *adversarial inputs* (non-power-of-2, non-contiguous, zero-size, dtype-mismatched) that hide every one of them — and the verification habit that catches them before they ship: `torch.allclose` against a reference, on a real device, across ragged shapes, *before* you ever look at a benchmark number.

---

## Why this matters

You write a kernel. It passes on a `4096 × 4096` input. You ship it. Two weeks later it gets called on a `4097 × 768` tensor and the process dies with `CUDA error: an illegal memory access was encountered` — a message that points at no line of your code, kills every subsequent CUDA call in the process, and reproduces only on that one shape. The bug was a `tl.load` without a `mask=`, which read past the end of the tensor. On power-of-2 sizes the block divided evenly and nothing overran; on `4097` the last block walked off the array. The kernel was never correct. It was correct *on the inputs you happened to test*.

That is the shape of almost every Triton correctness bug. The compiler will not warn you. There is no type error, no bounds check, no segfault with a stack trace into your kernel. You get one of two outcomes: a hard `illegal memory access` that's hostile to debug, or — worse — a kernel that returns numbers that are quietly wrong and fails no assertion at all. This chapter is the set of habits that make those bugs *findable*: the inputs you must test against, the operators that surface the bug, the interpreter that lets you step through one program instance, and the `torch.allclose` gate that stands between "it ran" and "it's right."

---

## The concept

### The two failure modes: it crashes, or it lies

Sort every Triton bug into one of two buckets, because the tools you reach for differ:

- **It crashes.** An illegal memory access, a compile error, a kernel that hangs. Loud, but the message is usually unhelpful — `illegal memory access` doesn't name your bad load. The win is *narrowing*: which shape, which load, which program instance.
- **It lies.** The kernel runs, returns a tensor of the right shape, and the numbers are wrong — sometimes by a few percent (a non-fp32 accumulator, Ch.06), sometimes `nan` (an un-shifted softmax), sometimes only on certain inputs (a masked-out lane that fed a reduction with garbage). Silent. The only thing that catches it is comparison against a reference.

The deepest habit in this chapter: **never trust "it ran."** A kernel that produced output has passed the lowest possible bar. Correctness is `torch.allclose` against a known-good reference, across the inputs in the next section — not the absence of a crash.

### The masking discipline is the single biggest source of correctness bugs

Triton blocks are fixed-size. The tensor rarely divides evenly into them. Every load and store on the ragged edge needs a `mask`, and the canonical pattern from `01-vector-add` is the one to burn in:

```python
import triton
import triton.language as tl

@triton.jit
def add_kernel(x_ptr, y_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(axis=0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements          # the guard against reading/writing past the end
    # other=0.0 is NOT optional: a masked-out lane with other=None is UNDEFINED,
    # and undefined values poison any arithmetic or reduction they feed.
    x = tl.load(x_ptr + offsets, mask=mask, other=0.0)
    y = tl.load(y_ptr + offsets, mask=mask, other=0.0)
    tl.store(out_ptr + offsets, x + y, mask=mask)   # mask the store too
```

Two rules hide inside that snippet, and both bite:

1. **Drop the `mask=` and a non-multiple-of-`BLOCK_SIZE` size reads or writes past the tensor.** This is the `illegal memory access` from "Why this matters." It passes on power-of-2 sizes and fails on the first ragged one — the classic adversarial input.
2. **A masked-out lane with `other=None` is *undefined*, not zero.** If you mask the load but forget `other=`, the masked lanes hold garbage, and the instant that garbage flows into a `tl.sum`, a `tl.dot`, or a `tl.max`, your result is wrong with no crash. Pass `other=0.0` for anything feeding a sum/dot, `other=-float('inf')` for anything feeding a max (Ch.06's identity-element rule).

`BLOCK_SIZE` must be `tl.constexpr` "so it can be used as a shape value" — `tl.arange(0, BLOCK_SIZE)` needs a compile-time bound (Ch.04). Launch with a grid sized by `cdiv`:

```python
grid = lambda meta: (triton.cdiv(n_elements, meta['BLOCK_SIZE']),)
add_kernel[grid](x, y, out, n_elements, BLOCK_SIZE=1024)
```

If you use block pointers from `tl.make_block_ptr` instead of raw pointer arithmetic, the masking story flips: `mask`/`other` must be `None`, and you guard out-of-bounds with `boundary_check=(dims...)` plus a `padding_option` (`"zero"`, `"nan"`, or `""` — and `""` is *undefined*, same trap as `other=None`). The two mechanisms are mutually exclusive; ask your AI partner which one your kernel uses and never mix them.

### Adversarial inputs: the test set that finds the bug

Your kernel will be called on inputs you didn't imagine. The shapes that surface the durable bugs, every one worth a test case:

- **Non-power-of-2 sizes** — `4097`, `513`, `1000`. Exposes missing or wrong masks at the ragged edge. The single most valuable adversarial input.
- **Non-contiguous tensors** — a transposed view, a slice, a strided tensor. Exposes a kernel that assumed contiguous layout and ignored the actual strides. Pass strides as arguments and use them; never hard-code `stride = 1`.
- **Zero-size and size-1** — an empty tensor, a single row. Exposes grids that launch zero programs or off-by-one block math.
- **Huge sizes** — large enough that `pid * BLOCK_SIZE` could overflow a 32-bit index, or that the grid exceeds a dimension limit. Exposes integer-width and grid-shape assumptions.
- **dtype mismatches** — an `fp16` input where you assumed `fp32`, a `bf16` tensor through an interpreter that can't run `bf16` (see below). Exposes silent casts and accumulator-dtype bugs (Ch.06).

The mental model from web-security threat modeling applies cleanly: *the input you didn't test is the input the bug lives in.* Generate these shapes in a parametrized test and run `torch.allclose` on every one before you trust the kernel on anything.

### The four debug operators, split by phase

Triton's debug kit is four operators, and the split between compile time and runtime is the thing to internalize:

| Operator | Phase | What it does |
|---|---|---|
| `tl.static_print` | Compile time | Prints values (shapes, constexprs) while the kernel is being compiled |
| `tl.static_assert` | Compile time | Asserts a condition the compiler can check — e.g. `BLOCK_N <= HEAD_DIM` |
| `tl.device_print` | Runtime | Prints values from the device as the kernel executes |
| `tl.device_assert` | Runtime | Asserts a condition on the device at runtime |

Two gating facts that decide whether your assert actually fires:

- **`tl.device_assert` only runs when the environment variable `TRITON_DEBUG=1` is set.** Forget the env var and your runtime assertions are silently no-ops — they protect nothing. The other three run regardless of `TRITON_DEBUG`.
- **Compile-time operators print/check once per compilation**, not per program instance. `tl.static_assert(BLOCK_N <= HEAD_DIM)` is how the fused-attention tutorial fences its config space (Ch.08) — it fails the *build*, before any GPU work, when a config is invalid.

```python
@triton.jit
def kernel(..., BLOCK_N: tl.constexpr, HEAD_DIM: tl.constexpr):
    tl.static_assert(BLOCK_N <= HEAD_DIM)   # fails at compile time on a bad config
    pid = tl.program_id(0)
    tl.device_print("pid, value:", pid, some_value)   # prints at runtime (per lane!)
    # device_assert below is a no-op unless TRITON_DEBUG=1 is set in the environment
    tl.device_assert(some_value >= 0, "negative value leaked into the accumulator")
```

`tl.device_print` prints *per lane*, so on a 1024-element block you get up to 1024 lines per program — narrow it with a `mask` or a `pid` guard before you drown in output.

### The interpreter: step through your kernel on the CPU

`TRITON_INTERPRET=1` is the most powerful debugging tool Triton ships, and the one people forget exists. Set the env var and your kernels "bypass compilation and [are] simulated by the interpreter using numpy equivalents of Triton operations." The payoff: you can use ordinary Python debugging *inside* a `@triton.jit` body.

```mermaid
flowchart TD
    K["@triton.jit kernel"] --> Q{"TRITON_INTERPRET=1?"}
    Q -- "no (default)" --> GPU["Compile to PTX/GCN,<br/>run on device,<br/>all programs in parallel"]
    Q -- "yes" --> CPU["Simulate with numpy,<br/>programs run ONE AT A TIME,<br/>sequentially"]
    CPU --> Dbg["print(tensor),<br/>pdb.set_trace(),<br/>inspect any value"]
    GPU --> Race["races + parallel hazards<br/>are REAL here"]
    CPU --> NoRace["races HIDDEN<br/>(sequential execution)"]
```

Three ways to use it:

- **Print a tensor.** Inside the kernel, `print(tensor)` dumps the whole block; `print(tensor.handle.data[idx])` reads a single element.
- **CLI pdb.** `TRITON_INTERPRET=1 pdb main.py`, then `b main.py:<line>` and `r` — breakpoints land inside the kernel body.
- **Inline breakpoint.** Drop `import pdb; pdb.set_trace()` directly in the `@triton.jit` function and step through Triton ops as numpy.

The critical caveat is in the diagram: **the interpreter runs program instances one at a time, sequentially.** That makes it perfect for logic bugs (wrong index math, wrong mask, a transposed stride) and *useless* for concurrency bugs (races in atomics) — a race that corrupts data when 4096 programs run in parallel simply never happens when they run one by one. Two more limits: the interpreter has **no `bfloat16` ops** (cast to fp32 first with `x.to(tl.float32)`, i.e. `tl.cast(x, tl.float32)`), and **no indirect memory access** (pointer-of-pointer loads). For floating-point instrumentation specifically, Triton also references a separate Floating-Point Sanitizer (FpSan) — ask your AI partner whether it's available in your version.

### Races: when you needed an atomic and used a store

The interpreter hides the second-biggest class of bug, so you have to reason about it. The pattern: multiple program instances write to the *same* output location. A split-K matmul where several programs accumulate into one C-tile; a scatter or histogram where many inputs map to one bin. Use a plain `tl.store` and the writes clobber each other — last writer wins, every other update lost. The fix is an atomic:

```python
# Split-K / scatter accumulation: many programs hit the same address.
# tl.store here would LOSE updates. tl.atomic_add serializes the read-modify-write.
tl.atomic_add(out_ptr + offsets, partial, mask=mask)   # returns the PRIOR stored value
```

`tl.atomic_add(pointer, val, mask=None, sem=None, scope=None)` does the read-modify-write atomically. The memory-ordering knob `sem` is one of `"acquire"`, `"release"`, `"acq_rel"`, `"relaxed"` (default `acq_rel`); `scope` is `"gpu"` (default), `"cta"`, or `"sys"`. The atomic family also includes `tl.atomic_max/min/and/or/xor/cas/xchg`. This is the backward-pass / gradient-accumulation pattern from Ch.10 — gradients fan in from many programs to one weight-gradient buffer, and that fan-in is exactly where a store silently loses data.

Because the interpreter won't surface a race (sequential execution), detecting one needs a real tool on real hardware: NVIDIA's `compute-sanitizer` (the `racecheck` tool) on CUDA, or LLVM AddressSanitizer on ROCm. If a kernel passes the interpreter and `torch.allclose` on a single program but drifts when the grid grows, suspect a missing atomic first.

### Numerical correctness is correctness too

Ch.06 is the deep treatment; here is the debugging-time checklist, because numerical bugs masquerade as "the kernel is wrong" and waste days:

- **Accumulator not fp32.** A `tl.dot` or `tl.sum` accumulating in fp16/bf16 drifts a few percent and fails `torch.allclose` with no crash. `tl.dot` accumulates in fp32 by default — don't fight it; keep the accumulator `tl.float32` and cast on store.
- **Softmax without the max-subtract.** `tl.exp` of a large logit overflows to `inf`, then `inf/inf = nan`. Subtract `tl.max(x, axis=...)` before `tl.exp(x - m)`. A `nan` in the output is almost always this or a div-by-zero.
- **Wrong masked fill into a reduction.** `other=0.0` feeding a max, or `other=-inf` feeding a sum, corrupts the result (Ch.06's identity-element rule).
- **Expecting bit-exact equality with PyTorch.** Floating-point accumulation order differs between your kernel and the reference, so the results will *never* be bit-identical. Compare with a tolerance, never `==`.

### Verification: torch.allclose against a reference, with the right tolerance

The verification gate is `torch.allclose(out, ref, rtol=, atol=)` against a PyTorch (or numpy) implementation of the same math. Two things people get wrong:

```python
ref = torch.softmax(x, axis=-1)          # the known-good reference
out = triton_softmax(x)                   # your kernel
# fp16/bf16 kernels: loose atol, rtol=0 is common. fp32: tight atol.
assert torch.allclose(out, ref, atol=1e-2, rtol=0)   # fp16/bf16 tolerance
# for fp32: atol=1e-5
```

- **Tolerance tracks dtype.** Half-precision kernels need a loose `atol` (around `1e-2` for fp16/bf16); fp32 kernels hold to `~1e-5`. Using fp32 tolerances on an fp16 kernel produces false failures and trains you to ignore the test.
- **The tutorial's own caveat.** `01-vector-add` does *not* call `torch.allclose` — it prints `torch.max(torch.abs(output_torch - output_triton))` and reports `0.0`. That's fine for an exact elementwise add, but for any kernel with a reduction or a matmul, use `torch.allclose` with a real tolerance, and run it across the adversarial shapes above. Verifying on one happy-path shape proves almost nothing.

For timing once correctness holds, `@triton.testing.perf_report` + `triton.testing.Benchmark` + `triton.testing.do_bench(quantiles=[0.5, 0.2, 0.8])` is the standard harness — but that's Ch.16's territory, and you do not look at a single number from it until `allclose` is green on every shape.

### The debugging workflow as a decision tree

```mermaid
flowchart TD
    Start["Kernel is wrong"] --> Crash{"Crashes or<br/>wrong numbers?"}
    Crash -- "crashes (illegal mem)" --> Mask["Suspect missing mask;<br/>test non-power-of-2 shape"]
    Crash -- "wrong numbers" --> Nan{"nan / inf?"}
    Nan -- "yes" --> Stab["max-subtract before exp;<br/>eps inside rsqrt (Ch.06)"]
    Nan -- "no, just off" --> Acc["Check accumulator is fp32;<br/>check masked fill identity"]
    Mask --> Interp["TRITON_INTERPRET=1<br/>+ pdb in kernel body"]
    Acc --> Interp
    Stab --> Interp
    Interp --> Drift{"Passes interp +<br/>1 program, fails<br/>at scale?"}
    Drift -- "yes" --> Race["Suspect race;<br/>compute-sanitizer racecheck;<br/>use tl.atomic_add"]
    Drift -- "no" --> Fix["Reproduce in interp,<br/>fix, re-run allclose<br/>across all shapes"]
```

Read it top to bottom: classify the failure first, reach for the interpreter to reproduce logic bugs cheaply on CPU, and only suspect a race when the bug *appears with parallelism* and vanishes in the sequential interpreter.

### Building correctness in, not bolting it on

The cheapest bug is the one the structure prevents. Three habits:

- **Mask by default.** Treat a `tl.load`/`tl.store` without a `mask=` as suspicious until you've proven the size always divides evenly — and even then, the mask costs nothing.
- **`other=` always, never `None` into arithmetic.** Make passing the identity-element fill a reflex, not an afterthought.
- **A `static_assert` at the top of the kernel.** Encode the invariants the kernel assumes — `BLOCK_N <= HEAD_DIM`, a head dim that's a power of two — so a bad config fails the build, not a silent run.

These three turn a whole category of runtime mysteries into compile-time errors or no-ops, which is exactly where you want a bug to surface.

---

## Real-system notes

- **The Triton programming guide's debugging page is the home reference for this chapter.** It is where the four operators (`tl.static_print`/`tl.static_assert`/`tl.device_print`/`tl.device_assert`), the `TRITON_DEBUG=1` gating of `device_assert`, and the three `TRITON_INTERPRET=1` workflows (whole-tensor `print`, CLI `pdb`, inline `pdb.set_trace()`) all live, along with the interpreter's bf16 / indirect-memory limits and the FpSan pointer. Read it before you debug anything.
- **Triton tutorial `01-vector-add.py`** is the canonical masking + `cdiv` grid + `BLOCK_SIZE: tl.constexpr` pattern, and the source of the honest verification caveat — it reports `torch.max(torch.abs(diff))` rather than `torch.allclose`, which is fine only for an exact elementwise op. `02-fused-softmax.py` grounds the max-subtract numerical-stability fix.
- **liger-kernel** (LinkedIn) is the strongest reference for production-grade verification: its kernels ship `torch.allclose` test suites with dtype-appropriate tolerances, parametrized across shapes and dtypes, and gate correctness across NVIDIA and AMD before any kernel is trusted. The clearest catalog of "verify against a reference, on a real device, across adversarial shapes."
- **flash-attention** (Dao-AILab) is the reference for the harder verification problem: an online-softmax attention kernel has no simple closed-form intermediate to check, so it validates the full attention output against a reference and uses `tl.static_assert` to fence its config space (Ch.08). Its accumulators are fp32 throughout — the numerical-correctness discipline made structural.
- **unsloth** (fast finetuning) grounds the race-and-atomics side: its backward kernels accumulate gradients with atomics where the fan-in demands it, and it carries practical patterns for catching kernels that drift only at scale — the bugs the interpreter cannot see.

---

## Common failure cases

*These failures are durable; their fixes evolve fastest — each names the pattern and leaves current specifics to you and your AI partner.*

- **Missing mask reads past the tensor.** A `tl.load`/`tl.store` without `mask=` passes on power-of-2 sizes and dies with `illegal memory access` on the first ragged shape — a crash whose message points at no line of your code. *Fix: mask every boundary load and store, and test against a non-power-of-2 size before trusting the kernel.*
- **Masked lane is undefined, not zero.** You add the `mask=` but forget `other=`, so masked-out lanes hold garbage that silently poisons a `tl.sum`, `tl.dot`, or `tl.max`. *Fix: always pass the identity-element fill — `other=0.0` for sum/dot, `other=-float('inf')` for max (Ch.06).*
- **A race the interpreter can't see.** Multiple programs `tl.store` to one address; updates clobber each other. Passes the sequential interpreter and a single-program `allclose`, fails at scale. *Fix: use `tl.atomic_add` for any many-to-one accumulation, and detect with `compute-sanitizer racecheck` on a real device (Ch.10).*
- **Non-fp32 accumulator drifts.** A reduction accumulating in fp16/bf16 returns numbers a few percent off with no crash and no `nan`. *Fix: keep every accumulator `tl.float32`, cast down once on store (Ch.06).*
- **Verifying only the happy path.** `torch.allclose` is green on a `4096×4096` contiguous fp32 input, so the kernel "passes" — then breaks on a transposed, non-power-of-2, or `bf16` tensor in production. *Fix: parametrize the correctness test across the adversarial input set and run it on every shape and dtype the kernel will see.*
- **`device_assert` that never fires.** A `tl.device_assert` guards an invariant but `TRITON_DEBUG=1` was never set, so it's a no-op and protects nothing. *Fix: set `TRITON_DEBUG=1` in the test environment, or move build-checkable invariants to `tl.static_assert` so they fail the compile instead.*

---

## Pair with your agent

A few prompts that work well on this chapter:

- *"Take my kernel and write a parametrized `torch.allclose` test that runs it across non-power-of-2, non-contiguous, zero-size, and `bf16` inputs against a PyTorch reference, with dtype-appropriate tolerances. Show me which shapes fail."*
- *"Reproduce my kernel's bug under `TRITON_INTERPRET=1` with a `pdb.set_trace()` inside the `@triton.jit` body. Walk me through the index math one program instance at a time and find where my mask or strides are wrong."*
- *"Audit every `tl.load` and `tl.store` in my kernel. Flag any without a `mask=`, any with `mask=` but no `other=`, and tell me the identity-element fill each masked load should use given the reduction it feeds."*
- *"My kernel passes the interpreter and a single-program `allclose` but drifts when the grid grows. Help me determine whether it's a race, point me at the `compute-sanitizer racecheck` invocation, and show where a `tl.store` should become `tl.atomic_add`."*
- *"Add `tl.static_assert` invariants at the top of my kernel for every assumption it makes about block sizes and dims, and a `TRITON_DEBUG`-gated `tl.device_assert` for the runtime values that should never go negative. Show me both firing."*

---

## What's next

You can now make a kernel that is *correct* — masked at every boundary, fp32 where it accumulates, race-free where programs collide, and verified against a reference across the inputs that hide bugs. The remaining question is whether it stays correct *somewhere else*. Ch.19 turns to portability and operations: why a config tuned on an NVIDIA H100 can regress or fail outright on AMD ROCm or a different NVIDIA generation, why `num_stages` is especially architecture-sensitive, why you pin `triton` and `torch` together, and how to run a numerical-parity test in CI on real GPUs per target arch — so the correctness you just earned survives the trip to production hardware you don't own.
