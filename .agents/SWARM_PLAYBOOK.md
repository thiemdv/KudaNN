# KudaNN Swarm Execution Playbook

Grounded in `gemini-4-neon-ai-agents-swarms.pdf`:
- **Never parallelize sequential dependencies** (Baseline → Paper Reproduction → CUDA Optimization run as ordered stages).
- **Swarm only clean, disjoint lanes** inside each stage.
- **Model allocation:** Coordinator on **Orchestrator (Gemini 4 Neon + Hydrogen)**, Workers pinned to **Gemini 4 Hydrogen**, Verifier/Auditors pinned to **Gemini 4 Carbon** (different model than workers).

---

## Pre-Launch Checklist (Before Every `/swarm`)

- [ ] Does this stage split into disjoint lanes with zero shared edited files?
- [ ] Is `src/common/` (unified interface) frozen before parallel workers start?
- [ ] Is Coordinator on Orchestrator (Neon + Hydrogen), Workers on Hydrogen, Verifier on Carbon?
- [ ] Does the prompt name the exact proof command (`pytest`, benchmark command) and forbid deleting assertions?
- [ ] Do all briefs require repo-relative paths + 1-based line numbers?
- [ ] Are overlapping builds/variants isolated in separate folders or `workspace: "share"` working copies?
- [ ] Is `AGENTS.md` up to date?

---

## Stage 0 — Environment, Repo Setup & Frozen API (Sequential — Orchestrator)

> **Primitive:** Orchestrator (or `/grill-me` → Implementation Plan). Completed on `main`.

1. Initialize git repo and clean directory layout.
2. Install/verify CUDA Toolkit (`nvcc` + `cuBLAS` for `sm_89` RTX 4050) and Python `.venv`.
3. Freeze `src/common/` (unified `BaseKNN`, datasets, registry, CUDA build helper) and protected tests in `tests/test_knn_correctness.py`.

---

## Stage 1 — Sequential CPU KNN & Paper-Faithful CUDA Baseline

> **Primitive:** `/swarm` (2 parallel implementation lanes + 1 cross-model verifier).

```text
/swarm Implement the baseline CPU and CUDA KNN algorithms under the frozen interface in src/common/interface.py in three lanes:
- @cpu-knn (pin Gemini 4 Hydrogen): owns src/cpu/**. Implement Sequential CPU KNN (matching paper Algorithm 1) with unified wrapper and KNN_CLASS export. Must not touch src/cuda_baseline/, src/common/, or tests/.
- @cuda-baseline (pin Gemini 4 Hydrogen): owns src/cuda_baseline/**. Implement paper-faithful KudaNN (Listing 3: CREW 1-thread-per-query, Euclidean distance, Bubble Sort, majority voting) with CUDA error checks, compilation via src/common/cuda_build.py for RTX 4050 (sm_89), and unified wrapper with KNN_CLASS export. Must not touch src/cpu/, src/common/, or tests/.
- @verifier (pin Gemini 4 Carbon, strictly read-only on src/): after each [done], verify diff scope, rebuild cleanly, confirm no assertions in tests/ were deleted or weakened, and run `.venv/bin/pytest tests/test_knn_correctness.py -v --require-backend=cpu --require-backend=cuda_baseline` checking parity against sklearn on Iris and synthetic datasets.

Every report must include repo-relative file paths, 1-based line numbers, and real command outputs.
```

---

## Stage 2 — Paper Reproduction & Reusable Benchmark Harness

> **Primitive:** `/swarm` (2 lanes + cross-model verifier), started **only after Stage 1 `@verifier` passes**.

```text
/swarm Build the paper reproduction and reusable benchmark suite in three lanes:
- @bench-harness (pin Gemini 4 Hydrogen): owns benchmarks/**. Implement reusable benchmark functions (usable for custom distance metrics and CUDA optimizations) covering: (1) Iris correctness & timing, (2) CPU vs GPU scaling for N in [728, 2912, 3751, 5824, 7111, 11648] at 256 threads/block with Acceleration T_seq/T_cuda, (3) GPU threads-per-block sweep [16, 32, 64, 128, 256] at N=7111. Include GPU warmups, separate kernel_time_s vs end_to_end_time_s, and save raw CSV/JSON results + matplotlib charts. Must not touch src/ or tests/.
- @paper-report (pin Gemini 4 Hydrogen): owns reports/paper_reproduction/**. Wait for @bench-harness [done] artifact paths, then write the comparison report comparing our RTX 4050 results, charts, and conclusions against KudaNN___HPC.pdf. Every number must come from saved CSV/JSON files.
- @verifier (pin Gemini 4 Carbon, strictly read-only): cross-check all benchmark scripts, rerun a smoke verification command, verify every number and chart in reports/paper_reproduction/ matches saved raw JSON/CSV artifacts, and confirm zero test tampering.
```

---

## Stage 3A — Read-Only CUDA Bottleneck Audit (Rule 7: Read-Only First!)

> **Primitive:** `/swarm` Read-Only Investigation before writing any optimization code.

```text
/swarm Perform a strictly read-only profiling and bottleneck audit of src/cuda_baseline/ before we start CUDA optimizations:
- @mem-auditor (pin Gemini 4 Hydrogen, read-only): audit device malloc/free, global memory coalescing, AoS vs SoA layout, and H2D/D2H transfer overhead in src/cuda_baseline/.
- @algo-auditor (pin Gemini 4 Hydrogen, read-only): audit computational complexity (Bubble Sort O(N^2), redundant sqrtf, voting loop, 1-thread-per-query SM occupancy on RTX 4050 sm_89).
- @verifier (pin Gemini 4 Carbon, read-only): cross-check every reported file path, 1-based line number, and timing/profiling measurement, then combine findings into a ranked optimization backlog.
Do NOT edit or delete any files.
```

---

## Stage 3B — Best-of-N CUDA Optimization Swarm

> **Primitive:** `/swarm` Pattern C (Best of N) with isolated variant lanes + cross-model `@verifier`.

```text
/swarm Run Best-of-N CUDA optimizations without changing src/common/ public API or editing tests/:
- @opt-1 (pin Gemini 4 Hydrogen): owns src/cuda_opt/v1_no_malloc_topk/**. Eliminate in-kernel malloc/free, remove sqrtf, replace Bubble Sort with per-thread register/local top-k selection.
- @opt-2 (pin Gemini 4 Hydrogen): owns src/cuda_opt/v2_shared_mem_tiling/**. Build on no-malloc top-k with transposed/coalesced layout and shared-memory tiling of training data.
- @opt-3 (pin Gemini 4 Hydrogen): owns src/cuda_opt/v3_2d_parallel_distance/**. Implement 2D/block-level parallel distance computation (per paper Perspective) + parallel block/warp top-k selection & voting.
- @opt-4 (pin Gemini 4 Hydrogen): owns src/cuda_opt/v4_gemm_distance/**. Implement matrix-multiplication distance (||a-b||^2 = ||a||^2 + ||b||^2 - 2ab via cuBLAS/tiled GEMM) + top-k selection, guarding 6 GiB VRAM via batching.
- @verifier (pin Gemini 4 Carbon, read-only on src/): for every [done] variant, rebuild cleanly, run `.venv/bin/pytest tests/ -v` (reject any parity failure or assertion removal), run the benchmark suite on identical datasets, and post a ranked comparison table (kernel_time_s, end_to_end_time_s, speedup vs baseline, memory footprint).

If any single variant hits a tricky CUDA race condition or subtle precision mismatch, escalate that single bug to `/boost` rather than retrying blindly in the swarm.
```

---

## Stage 3C — Final Team of Reviewers (Pattern E)

> **Primitive:** `/swarm` Read-Only Reviewer Panel before final submission.

```text
/swarm Review the complete KudaNN project (baseline, paper reproduction, and CUDA optimizations) with three strictly read-only reviewers pinned to Gemini 4 Carbon:
- @correctness-reviewer: verify parity tests, edge cases, and CUDA error handling across src/cpu, src/cuda_baseline, and src/cuda_opt.
- @perf-reviewer: verify timing methodology (warmups, cudaEvent sync, H2D/kernel/D2H split) and technical explanations for both speedups and regressions in reports/cuda_optimization/.
- @report-auditor: cross-check every metric, table, and chart in reports/ against saved CSV/JSON outputs and repo-relative code citations.
Post a ranked list of findings with file paths and 1-based line numbers. Do NOT edit files.
```
