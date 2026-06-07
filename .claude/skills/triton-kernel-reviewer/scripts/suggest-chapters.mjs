#!/usr/bin/env node
import { readFileSync, statSync, readdirSync } from "node:fs";
import { join, extname } from "node:path";

const roots = process.argv.slice(2);
const MIN_SCORE = 2;
const MAX_RESULTS = 6;

if (roots.length === 0) {
  console.error("Usage: node suggest-chapters.mjs <file-or-directory> [...]");
  process.exit(2);
}

const chapterRules = [
  ["Ch.01", "Your first kernel", ["@triton.jit", "tl.load", "tl.store", "program_id", "vector add", "first kernel"]],
  ["Ch.02", "Program model", ["grid", "spmd", "num_programs", "block", "cdiv", "launch", "iteration space"]],
  ["Ch.03", "Memory access and masking", ["mask", "offsets", "stride", "boundary", "tl.load", "other=", "coalesc"]],
  ["Ch.04", "Compiler contract", ["constexpr", "jit", "recompile", "num_warps", "num_stages", "specialization", "ptx"]],
  ["Ch.05", "Reductions and softmax", ["tl.sum", "tl.max", "reduction", "softmax", "axis", "online softmax", "row"]],
  ["Ch.06", "Numerics and dtypes", ["fp32", "fp16", "bf16", "fp8", "accumulator", "allow_tf32", "epsilon", "cast"]],
  ["Ch.07", "Matrix multiplication", ["matmul", "gemm", "tl.dot", "accumulator", "tile", "group_m", "k loop"]],
  ["Ch.08", "Autotuning and pipelining", ["autotune", "config", "num_stages", "pipelining", "prune", "best config", "key="]],
  ["Ch.09", "Kernel fusion", ["fusion", "fuse", "epilogue", "activation", "residual", "bandwidth", "hbm traffic"]],
  ["Ch.10", "Backward passes and atomics", ["backward", "atomic_add", "atomic", "gradient", "race", "lock", "two-pass"]],
  ["Ch.11", "Fused attention", ["attention", "flash", "online softmax", "causal", "running max", "qkv", "softmax scale"]],
  ["Ch.12", "PyTorch integration", ["autograd.function", "contiguous", "wrapper", "data_ptr", "device", "custom op", "torch.tensor"]],
  ["Ch.13", "torch.compile ecosystem", ["torch.compile", "inductor", "torch.library", "register", "aot", "graph", "backend"]],
  ["Ch.14", "Kernel libraries as units", ["liger", "unsloth", "xformers", "library", "reusable kernel", "package", "upstream"]],
  ["Ch.15", "GPU execution model", ["sm", "warp", "occupancy", "register", "shared memory", "sram", "hbm", "roofline"]],
  ["Ch.16", "Profiling and benchmarking", ["do_bench", "benchmark", "perf_report", "tflop", "gb/s", "nsight", "proton", "warmup"]],
  ["Ch.17", "Optimization strategy", ["bottleneck", "memory bound", "compute bound", "block size", "swizzle", "tuning", "vectoriz"]],
  ["Ch.18", "Correctness and debugging", ["triton_interpret", "interpreter", "allclose", "device_print", "nan", "illegal memory", "tolerance"]],
  ["Ch.19", "Portability and operations", ["rocm", "amd", "hopper", "ampere", "blackwell", "portability", "ci", "version pin"]],
  ["Ch.20", "Advanced hardware features", ["tma", "warp specialization", "fp8", "persistent", "async copy", "mbarrier", "descriptor", "block-scaled"]],
  ["Ch.21", "The evolving frontier", ["gluon", "mlir", "frontier", "upstream", "non-nvidia", "research", "compiler evolution"]],
  ["Ch.22", "Designing your own kernel", ["design", "intent", "shape regime", "target hardware", "success metric", "archetype", "bottleneck"]],
];

const textExts = new Set([
  ".md", ".txt", ".py", ".pyi", ".cu", ".cuh", ".cpp", ".cc", ".h", ".c",
  ".ts", ".js", ".mjs", ".json", ".yaml", ".yml", ".toml",
]);

function collectFiles(path) {
  const stat = statSync(path);
  if (stat.isFile()) return [path];
  if (!stat.isDirectory()) return [];

  const out = [];
  for (const entry of readdirSync(path, { withFileTypes: true })) {
    if (["node_modules", ".git", "references", "dist", "build", "coverage", "__pycache__"].includes(entry.name)) continue;
    const child = join(path, entry.name);
    if (entry.isDirectory()) out.push(...collectFiles(child));
    else out.push(child);
  }
  return out;
}

function escapeRegExp(value) {
  return value.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
}

function countTerm(text, term) {
  const escaped = escapeRegExp(term.toLowerCase());
  const startsWord = /^[a-z0-9]/.test(term);
  const endsWord = /[a-z0-9]$/.test(term);
  const pattern = `${startsWord ? "\\b" : ""}${escaped}${endsWord ? "\\b" : ""}`;
  return [...text.matchAll(new RegExp(pattern, "g"))].length;
}

const files = roots.flatMap(collectFiles).filter((file) => textExts.has(extname(file).toLowerCase()));
const haystack = files
  .map((file) => {
    try {
      return readFileSync(file, "utf8").toLowerCase();
    } catch {
      return "";
    }
  })
  .join("\n");

const matches = [];
for (const [chapter, title, terms] of chapterRules) {
  const hits = terms
    .map((term) => ({ term, count: countTerm(haystack, term) }))
    .filter((hit) => hit.count > 0);
  const score = hits.reduce((sum, hit) => sum + hit.count, 0);
  if (score >= MIN_SCORE) matches.push({ chapter, title, hits, score });
}

if (matches.length === 0) {
  console.log("No chapter keywords found. Start with Ch.22 for intent and inspect artifacts manually.");
  process.exit(0);
}

console.log(`Suggested chapter candidates, capped at ${MAX_RESULTS}. Read the actual course chapters before citing them.\n`);
for (const match of matches.sort((a, b) => b.score - a.score).slice(0, MAX_RESULTS)) {
  const hitText = match.hits.map((hit) => `${hit.term} x${hit.count}`).join(", ");
  console.log(`- ${match.chapter} ${match.title} (score ${match.score}): ${hitText}`);
}
