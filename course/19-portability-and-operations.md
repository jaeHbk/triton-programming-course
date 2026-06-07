# Chapter 19 — Portability and operations

## TL;DR

A kernel that hits peak on the A100 you wrote it on is not a kernel that works — it is a kernel that works *here, today, at this Triton version*. The config you autotuned (Ch.08) is silently arch-specific: `num_stages` that pipelines beautifully on Hopper overflows shared memory on an older card; a `num_warps` tuned for NVIDIA can regress or fail outright on AMD ROCm. The interpreter that proved your logic (Ch.18) ran one program instance at a time and never touched the device, so it can't tell you the kernel even *compiles* on the target. This chapter is the operational discipline that makes a Triton kernel survivable in production: pinning `triton` and `torch` together so the JIT doesn't drift, re-autotuning per architecture rather than trusting a portable config, treating the on-disk autotune cache as machine-specific, gating every kernel swap behind a `torch.allclose` parity test on *real* GPUs, and versioning kernels behind a registry so a bad swap rolls back in one line. By the end you should know what every kernel author wishes they'd wired before someone ran their kernel on hardware they'd never tested.

---

## Why this matters

You ship a fused RMSNorm. It's correct — you proved it with `TRITON_INTERPRET=1` and `torch.allclose` on your dev box, an A100. It's fast — you autotuned a tidy `triton.Config` list and `do_bench` says you're at bandwidth. You merge it. Two weeks later the training run that adopted your kernel is on an H100 fleet *and* a handful of MI300X boxes, and you get two different pages: the H100s are slower than the PyTorch baseline you replaced, and the AMD boxes throw a compile error your CI never saw because CI ran on the interpreter.

Nothing about your kernel was wrong. The *math* was right on every box. What broke is everything around the math. The autotuned `num_stages` that overlapped loads on the A100 doesn't map to the H100's shared-memory budget or its TMA path, so the winning config on the new card was never in your list. The AMD backend needs different meta-parameters entirely — an NVIDIA config list is a starting point there, not an answer. And the parity test that would have caught the regression never ran on the target hardware because the interpreter is a numpy simulation, not a device.

This is the failure portability discipline removes. A Triton kernel is *generated* code — the same source compiles to different machine code per architecture, per Triton version, per config. That generality is the whole appeal, and it's exactly why "works on my GPU" is a weaker statement than it is for ordinary code. The cost of skipping this chapter is paid in slowdowns nobody profiles and compile errors nobody's GPU reproduced until a customer's did.

---

## The concept

### A Triton kernel is generated code, not a binary

Start here, because it reframes everything. When you call a `@triton.jit` kernel, Triton compiles your Python source — *for the specific argument types, the specific `tl.constexpr` values, and the specific target architecture* — down to PTX (NVIDIA) or GCN/AMDGPU (AMD ROCm) and caches the result. There is no single artifact you "ship." What you ship is *source plus a config list plus a version pin*, and the actual machine code is born at runtime on whatever device is present.

```mermaid
flowchart TD
    Src["@triton.jit source<br/>+ constexpr values"] --> JIT["Triton JIT<br/>(version-coupled to torch)"]
    Arch["Target arch:<br/>Ampere / Hopper / Blackwell / ROCm"] --> JIT
    Cfg["Autotuned config:<br/>BLOCK_*, num_warps, num_stages"] --> JIT
    JIT --> Code["Machine code:<br/>PTX or AMDGPU"]
    Code --> Run["Runs on this device only"]
```

Read it as: the same three inputs on the left produce *different* code on the right for every distinct target. Change the GPU arch and you've changed the compilation target. Change the Triton version and you've changed the compiler. Change the config and you've changed the layout. Two of those three you don't control casually — which is why portability is an operational concern, not a coding one.

### Pin triton and torch together

Triton ships *bundled with PyTorch*. The version of Triton that backs `torch.compile` and the one your hand-written `@triton.jit` kernels run against come from the same install, and they evolve together — the JIT, the IR, the intrinsics, the ABI. Upgrade `torch` casually and you can pick up a Triton whose compiler emits different code or whose `tl.*` surface shifted under you.

The discipline is one line in your lockfile: pin `triton` *and* `torch` together, bump them together, and treat the pair as a single dependency. A floating `torch` is a floating compiler for every kernel you wrote — the same class of bug as `latest` on a base image. When you bump the pair, the parity tests later in this chapter are what tell you the bump was safe.

### The autotune cache is machine-specific, full stop

Ch.08 covered the in-process autotune cache: the winning `triton.Config` keyed by your `key` tuple, reused on the next call with the same shape. Real `triton.autotune` adds `cache_results=True` (default `False`), which persists those timings to disk so a *new process* on the same box skips the sweep.

Here is the operational sharp edge the docs leave to you: the on-disk cache is timed on the hardware that produced it, and the documentation does not define cross-hardware cache keying. Treat the disk cache as **machine-specific** — a `num_stages` that won the benchmark on an A100 is a *measurement*, not a portable fact, and a cache directory copied (or shared over NFS) to a box with a different GPU arch is serving you a config that was never timed on that silicon.

```mermaid
flowchart TD
    P1["Process on A100"] --> Sweep1["Benchmark configs<br/>on A100"]
    Sweep1 --> Disk["On-disk cache<br/>(cache_results=True)"]
    Disk -. copied / NFS-shared .-> P2["Process on H100"]
    P2 --> Risk{"Same key, different arch:<br/>is the cached winner valid?"}
    Risk -- "no" --> Wrong["Stale config:<br/>slow or won't fit"]
    Risk -- "invalidate per arch" --> Resweep["Re-sweep on H100"]
```

The rule: invalidate (or namespace) the autotune cache when the GPU arch changes. Key it by device name, or simply don't share cache directories across heterogeneous fleets. `TRITON_PRINT_AUTOTUNING=1` prints the winning config so you can *see* what got chosen on each box — wire it into CI logs so a wrong-arch cache hit is visible, not silent.

### Re-autotune per architecture

The deepest portability fact: meta-parameters are not transferable across architectures. An NVIDIA-tuned `num_warps` / `num_stages` / `BLOCK_*` triple often *regresses or fails outright* on AMD ROCm, and even within NVIDIA, Hopper vs. Ampere vs. Blackwell differ in the features that matter — TMA, `wgmma`, shared-memory capacity. `num_stages` (the software-pipelining depth from Ch.08) is the single most arch-sensitive knob, because the shared-memory buffers each in-flight stage needs are sized against a budget that changes per card.

The consequence is not "tune harder." It's "re-tune per target." Your autotune config list should either span every arch you deploy to, or — better — be *generated per arch*. AMD HIP configs add keys NVIDIA never sees (the `'matrix_instr_nonkdim'` entry from Ch.08 is one). Treat a config list as scoped to the hardware it was measured on:

```python
import torch
import triton

def configs_for_device():
    # The shape, not your final tuning table — pick the list per arch.
    cap = torch.cuda.get_device_capability()        # (major, minor) on NVIDIA
    if torch.version.hip is not None:                # AMD ROCm build
        return AMD_CONFIGS                           # different keys, e.g. matrix_instr_nonkdim
    if cap >= (9, 0):                                # Hopper / Blackwell: TMA, wgmma, more SMEM
        return HOPPER_CONFIGS                         # deeper num_stages can pay off here
    return AMPERE_CONFIGS                            # conservative num_stages / SMEM budget

# Build the @triton.autotune config list from the device, not from a constant.
```

The portable part of a Triton kernel is the *source*. The config is a per-arch measurement, and pretending otherwise is how a kernel that's fast on your box is slow on the fleet.

### The interpreter is not the device

Ch.18 leaned on `TRITON_INTERPRET=1` to debug logic: kernels bypass compilation and run on a numpy simulation of Triton ops, one program instance at a time, sequentially. That property — sequential, on CPU, no compilation — is exactly why it cannot speak to portability or concurrency. It never compiled for the target arch, so it can't tell you the kernel even *builds* there. It ran instances one at a time, so it hides the race conditions and parallel hazards that only appear when thousands of programs run at once (the `tl.atomic_add` vs. plain `tl.store` accumulation bug from Ch.10 is invisible to it). And it has hard gaps: no `bfloat16` ops (you cast to fp32 first via `tl.cast`), no indirect/pointer-of-pointer loads.

So the interpreter is a logic check, not a release gate. The release gate runs on real silicon, per target arch. Use the interpreter to find the `mask` bug fast and cheaply; use a device to find the compile failure and the regression.

### Parity tests gate every swap

The non-negotiable before any Triton kernel replaces a reference (a PyTorch op, an older kernel) in production: a numerical-parity test, run on a *real GPU*, per target arch. The tutorial-accurate caveat from Ch.18 stands — `01-vector-add` reports `torch.max(torch.abs(ref - out))` rather than a boolean — but for a real gate you want `torch.allclose` with tolerances matched to the dtype, because fp accumulation order in your kernel will never bit-match PyTorch.

```python
import torch

def assert_parity(out, ref, dtype):
    # Tolerances track the dtype's headroom; never expect bit-exactness.
    if dtype in (torch.float16, torch.bfloat16):
        atol, rtol = 1e-2, 0.0          # fp16/bf16: generous absolute tol
    else:
        atol, rtol = 1e-5, 0.0          # fp32: tight
    torch.testing.assert_close(out, ref, atol=atol, rtol=rtol)

# Run this ON the target GPU — interpreter results do not count as a gate.
# Feed adversarial shapes (Ch.18): non-power-of-2, non-contiguous, zero-size, huge.
```

Two disciplines compound here. First, the parity test must run the *adversarial inputs* from Ch.18 — non-power-of-2 sizes that expose a missing `mask`, non-contiguous tensors that expose a bad stride, dtype mismatches — because those are the shapes that pass on your dev box and fail on a customer's. Second, the test runs per arch: a kernel that's correct on Ampere can be wrong on Hopper if a config change altered the accumulation path. CI that runs `torch.allclose` only on the interpreter is CI that has tested nothing about the device.

### Benchmarking as an operational signal, not a vanity number

`@triton.testing.perf_report` + `triton.testing.Benchmark` + `triton.testing.do_bench(quantiles=[0.5, 0.2, 0.8])` (Ch.16) is not just for the README plot. In an operational setting it's the regression detector: run the same benchmark on every target arch and on every `triton`/`torch` bump, and compare against a stored baseline. A kernel that quietly drops 30% after a version bump is the same silent failure as the wrong-arch cache hit — invisible unless something measures it. The `0.2/0.8` quantiles matter operationally because they catch variance: a kernel whose p80 latency blows up under contention is a different production risk than one whose median moved.

### Version and roll back behind a registry

The operational payoff of all this: a kernel swap must be reversible without a code rewrite. Put your kernels behind a registry — a thin layer that maps a logical op to a concrete kernel version — so swapping in a new kernel, or rolling back a bad one, is a config change, not a deploy.

```python
# The shape of a kernel registry, not your final code.
KERNELS = {
    "rmsnorm": {
        "v1_torch":  rmsnorm_torch,      # the reference / fallback path
        "v2_triton": rmsnorm_triton_v2,  # current Triton kernel
    },
}

def get_kernel(name, version):
    return KERNELS[name][version]

# Production selects a version from config. A bad swap rolls back in one line:
#   rmsnorm.version: v2_triton  ->  v1_torch
# New versions only graduate after assert_parity() passes on every target arch.
```

The discipline: a new kernel version graduates from `fallback` to `default` *only* after the parity gate passes on every target arch, and the PyTorch reference stays in the registry as the always-correct fallback. When a kernel fails to compile on an arch you didn't test — and eventually one will — the fallback is what keeps the fleet running while you re-tune. This is the hardware-fallback pattern that production finetuning kernels rely on, and it's cheap to wire before you need it and expensive to retrofit at 3 a.m.

### The portability checklist, composed

```mermaid
flowchart TD
    Pin["Pin triton+torch together"] --> Build["Compiles per target arch?"]
    Build --> Tune["Re-autotune per arch<br/>(cache is machine-specific)"]
    Tune --> Parity["torch.allclose parity<br/>on real GPU, adversarial shapes"]
    Parity --> Bench["do_bench vs. baseline<br/>per arch & per version bump"]
    Bench --> Reg["Register version;<br/>keep torch fallback"]
    Reg --> Ship["Graduate to default"]
    Ship -. regression / compile fail .-> Roll["Roll back to fallback<br/>(one-line config)"]
    Roll --> Tune
```

Pin, build, re-tune, prove correct, prove fast, register, ship, roll back if needed. Each box is a gate, and the loop back from `Roll` to `Tune` is the part most teams skip until a kernel that compiled everywhere they tested fails on hardware they didn't. The registry and the fallback are what make that loop survivable instead of an outage.

---

## Real-system notes

- **liger-kernel (LinkedIn) is the home reference for this chapter.** Its kernels (RMSNorm, RoPE, SwiGLU, fused linear+cross-entropy) ship explicit `torch.allclose`-style test suites with dtype-matched tolerances, deliberate cross-arch (NVIDIA and AMD) correctness gating, and careful dtype handling — the exact "prove it on the device, per arch, before you trust it" discipline this chapter argues for. Read it for *what a production parity-and-portability harness looks like*.
- **unsloth** is the reference for the practical end: kernel versioning, roll-back, and hardware-fallback patterns in a real finetuning stack. It's where the "keep a fallback path and select the kernel from config" registry pattern shows up under production pressure.
- **flash-attention (Dao-AILab)** is the reference for arch-divergence done seriously: its `num_stages` pipelining and tile choices differ across Hopper vs. Ampere, and its CI runs real `torch.allclose` on actual GPUs rather than trusting a simulation. It's also the clearest example of an atomics-free, online-softmax-stable design (Ch.11) that avoids the race-condition portability traps entirely.
- **The official triton tutorials** ground the primitives: `03-matrix-multiplication.py` shows the `@triton.autotune` config list and `key` (the thing you must re-scope per arch), and its HIP path adds `'matrix_instr_nonkdim'` — the concrete proof that an NVIDIA config list is not an AMD config list. `01-vector-add.py` shows the `torch.max(torch.abs(...))` verification you graduate into a real `torch.allclose` gate.
- **`TRITON_PRINT_AUTOTUNING=1`** is the cheapest operational instrument here: it prints the winning config per shape, so a wrong-arch cache hit or an unexpected re-tune becomes visible in your CI logs instead of a silent slowdown.

---

## Common failure cases

*These failures are durable; their fixes evolve fastest — each names the pattern and leaves current specifics to you and your AI partner.*

- **The autotuned config doesn't transfer to the new GPU.** A `num_stages` / `num_warps` / `BLOCK_*` triple that won on Ampere regresses or won't fit shared memory on Hopper, or fails to compile on AMD ROCm. No error on your box; a page on the fleet. *Fix: re-autotune per architecture, generate the config list from the device, and never treat a tuned triple as a portable constant.*
- **A copied or NFS-shared autotune cache serves a wrong-arch config.** The on-disk cache from `cache_results=True` was timed on different silicon and the docs don't define cross-hardware keying, so a cache hit returns a config that was never measured on this card. *Fix: namespace or invalidate the disk cache by GPU arch; don't share cache directories across a heterogeneous fleet; surface choices with `TRITON_PRINT_AUTOTUNING=1`.*
- **A torch bump silently changed the compiler.** Triton ships with PyTorch; a floating `torch` floats the JIT, and a kernel emits different code or hits a shifted `tl.*` surface after an upgrade nobody flagged as risky. *Fix: pin `triton`+`torch` as one dependency, bump them together, and run the full parity-and-benchmark gate on every bump.*
- **CI passed on the interpreter and the device failed.** `TRITON_INTERPRET=1` never compiled for the target arch and ran instances sequentially, so it missed the compile error and the race condition that only appear on real, parallel hardware. *Fix: treat the interpreter as a logic check only; gate releases with `torch.allclose` on real GPUs per target arch.*
- **The kernel passed on power-of-2 shapes and broke on the customer's.** A missing `mask` (Ch.03) or a stride bug is invisible until a non-power-of-2, non-contiguous, or zero-size tensor hits it — and your dev shapes were all clean. *Fix: run the adversarial-input matrix from Ch.18 inside the parity test, on every target arch, before graduating the kernel.*
- **A bad kernel swap has no way back.** A regression or compile failure on untested hardware takes down the path because the kernel was wired in directly with no fallback. *Fix: put kernels behind a version registry with the PyTorch reference as an always-present fallback, so roll-back is a one-line config change, not a deploy.*

---

## Pair with your agent

- *"Inventory the portability surface of my kernel: is `triton` pinned with `torch`? Is my autotune config list scoped per arch or a single constant? Does my CI run `torch.allclose` on a real GPU or only the interpreter? Mark what I have, what I'm missing, and the smallest first step for each gap."*
- *"Generate per-architecture autotune config lists for the GPUs I actually deploy to — name the arch from the device at runtime, and explain why `num_stages` and `BLOCK_*` differ between them on my kernel."*
- *"Write me a parity gate for my kernel: `torch.allclose` against the PyTorch reference with dtype-matched tolerances, run across the adversarial-shape matrix from Ch.18 (non-power-of-2, non-contiguous, zero-size, huge). Make it fail loudly and tell me which shape broke."*
- *"Set up the kernel registry and fallback pattern for my project: a logical op maps to a kernel version, production picks the version from config, the PyTorch reference is the always-present fallback, and a new Triton version only graduates after the parity gate passes. Show me the one-line roll-back."*
- *"My kernel is fast on my dev GPU. Build the cross-arch benchmark harness with `do_bench(quantiles=[0.5,0.2,0.8])`, run it per target arch and after a `torch` bump, and flag any regression against a stored baseline."*

---

## What's next

You can now ship a Triton kernel that survives a heterogeneous fleet, a version bump, and the customer GPU you never tested — pinned, re-tuned per arch, gated on real-device parity, and rolled back behind a registry when an arch surprises you. That closes the quality-and-ops arc (Ch.18 correctness, Ch.19 portability). Ch.20 turns toward the frontier: the advanced hardware features — TMA descriptors, fp8, persistent kernels, warp specialization — that the newest architectures expose and that this chapter's "re-tune per arch" rule exists to accommodate. The portability discipline you just learned is exactly what lets you adopt those features on the cards that have them without breaking the cards that don't.
