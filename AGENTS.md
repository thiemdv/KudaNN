# KudaNN — AI Agents & Swarm Charter

This file is the shared rulebook and cached prompt prefix for all agents, subagents, and `/swarm` members working on the **KudaNN** project.

## 1. Project Scope & Hardware Context

- **Reference Paper:** *Paralleled K-Nearest Neighbors Algorithm* (ENSIAS — PRAM CREW model on CUDA, Listing 3 baseline).
- **Project Tracks:**
  1. **Environment & Baseline:** CUDA/GPU setup, Python virtual environment (`numpy`, `scikit-learn`, `matplotlib`, `pytest`), sequential CPU KNN, paper-faithful CUDA KudaNN baseline, and a unified interface extensible to custom distance metrics and optimizations.
  2. **Paper Reproduction & Reusable Benchmarks:** Verify baseline correctness (vs `sklearn` & CPU on Iris + synthetic datasets), reproduce paper benchmarks (CPU vs GPU scaling across `728, 2912, 3751, 5824, 7111, 11648` samples at 256 threads/block; GPU thread-block sweep `16, 32, 64, 128, 256` on `7111` samples), package reusable benchmark functions, and compare charts/conclusions with the paper.
  3. **Main Focus — KudaNN CUDA Optimizations:** Diagnose weaknesses in the paper's baseline CUDA kernel (`malloc`/`free` inside kernel, $O(N^2)$ Bubble Sort, redundant `sqrtf`, uncoalesced global memory, 1-thread-per-query granularity), implement isolated optimization variants under the same public API, benchmark rigorously, and explain *why* each optimization improves or degrades performance.
- **Target Hardware (Detected):** NVIDIA GeForce RTX 4050 Laptop GPU (`6141 MiB`, Compute Capability `8.9` / `sm_89`).

---

## 2. Directory & Lane Ownership Map

**Golden Rule (Ownership):** Parallel workers must **NEVER** edit the same files. Each lane owns a disjoint directory. When parallel builds or overlapping edits are unavoidable, assign each worker its own working copy (`workspace: "share"` / git worktree) and land changes before removal.

| Lane / Path | Owner Role | Access Policy |
| :--- | :--- | :--- |
| `src/common/` | Coordinator (frozen before swarm launch) | Public API, dataset utilities, registry, and CUDA build helper. **Workers MUST NOT break public signatures.** |
| `src/cpu/` | `@cpu-knn` | Sequential CPU KNN implementation + unified wrapper. |
| `src/cuda_baseline/` | `@cuda-baseline` | Paper-faithful KudaNN (Listing 3) + build script + unified wrapper. |
| `src/cuda_opt/<variant>/` | `@opt-1` .. `@opt-N` | One isolated folder per optimization hypothesis (e.g., `v1_no_malloc_topk/`, `v2_shared_mem_tiling/`, `v3_2d_parallel_distance/`). |
| `benchmarks/` | `@bench-harness` | Reusable benchmark runner, datasets generator, JSON/CSV logger, plotting scripts. |
| `tests/` | `@verifier` / Coordinator | Protected correctness & regression tests. **Workers MUST NOT delete or weaken assertions.** |
| `reports/paper_reproduction/` | `@paper-report` | Paper reproduction analysis and figures backed by saved benchmark outputs. |
| `reports/cuda_optimization/` | `@opt-analyst` | CUDA bottleneck audit, optimization comparisons, and figures backed by saved benchmark outputs. |

---

## 3. Team Roster & Role-to-Model Policy

Follow the three-tier Gemini 4 division of labor:

1. **Coordinator / Planner** — Run on **Orchestrator** (`Gemini 4 Neon` planner + `Gemini 4 Hydrogen` executor).
   - Splits work into disjoint lanes, writes public briefs, judges verified reports, and talks to the user.
   - Does not do heavy parallel implementation itself while a swarm is active.
2. **Execution Workers (`@cpu-knn`, `@cuda-baseline`, `@bench-harness`, `@opt-1..N`, `@paper-report`)** — Pin to **`Gemini 4 Hydrogen`** (`flash` tier in custom subagents).
   - Work strictly inside their owned lane with clean context.
3. **Adversarial Verifier & Auditors (`@verifier`, `@perf-auditor`)** — Pin to **`Gemini 4 Carbon`** (or a **different model than the workers**; `pro` tier in custom subagents).
   - **Never edits implementation code.** Reads diffs, compiles, reruns tests/benchmarks, and rejects failed or unverified claims back to the author.
   - Target ratio: 1 `@verifier` per 2–4 workers.
4. **Monitor (`@monitor`)** — Built-in swarm stall guard; stays asleep at zero tokens unless everyone goes quiet.

---

## 4. Mandatory Brief & Reporting Protocol

Every worker brief posted to the swarm board MUST specify four fields:
- **OWNS:** Exact directories/files the worker may create or edit.
- **MUST NOT TOUCH:** Protected paths (always includes `tests/`, `src/common/` public API unless explicitly tasked, and peer lanes).
- **DONE MEANS:** Concrete command(s) and observable pass criteria (e.g., `pytest tests/test_knn_correctness.py -v`).
- **REPORT TO:** `@verifier [done]` with structured evidence (do not tag `@coordinator` unless blocked).

### Evidence & Anti-Fabrication Rules
1. **Evidence over adjectives:** Every audit, bug report, or optimization claim MUST cite repo-relative file paths and 1-based line numbers (e.g., `src/cuda_baseline/knn.cu:42-68`).
2. **No number without a command:** Never report accuracy, runtime, speedup, or occupancy without executing the command and pasting/linking the real command output or saved CSV/JSON artifact.
3. **Protect the tests:** Never delete, skip (`@pytest.mark.skip`), or loosen test assertions to get green tests. `@verifier` MUST inspect `git diff tests/` and reject any unauthorized test weakening.

---

## 5. CUDA & Numerical Engineering Standards

- **CUDA Error Checking:** Wrap every CUDA API call with an error-checking macro and check `cudaGetLastError()` + `cudaDeviceSynchronize()` after kernel launches.
- **Accurate Timing:** Always warm up GPU kernels before timing, synchronize before start/stop (`cudaEventRecord` / `cudaEventSynchronize`), and report both **kernel-only time** and **end-to-end time (H2D + kernel + D2H)** across multiple repetitions (report median and mean ± std).
- **Correctness Parity:** Every CUDA implementation (baseline and every optimization variant) must match Sequential CPU KNN and `sklearn.neighbors.KNeighborsClassifier` within documented tie-breaking rules on Iris and randomized synthetic datasets (varying $N_{train}, N_{test}, D, k, C$).
- **Architecture Flag:** Compile for `sm_89` (RTX 4050) via `src/common/cuda_build.py` (overridable via `KUDANN_CUDA_ARCH`), keeping builds reproducible across `.venv` and system CUDA toolchains.

---

## 6. Choosing the Right Orchestration Primitive

Do not force sequential work into `/swarm` (research shows -39% to -70% degradation on sequential steps):
- **Bootstrap (Env setup, repo init, frozen API design):** Single conversation on **Orchestrator** (or `/grill-me` → Implementation Plan first).
- **Broad independent lanes (CPU vs CUDA baseline, Benchmark Harness vs Report, Best-of-N CUDA optimization variants, Read-only audits):** Use **`/swarm`** with disjoint lanes + cross-model `@verifier`.
- **Single hard CUDA bug, race condition, or subtle numerical mismatch:** Use **`/boost`**.
- **Repeated benchmark/verification runs across variants:** Promote to **`/run-workflow`** (Dynamic Workflow).
- **Quick side lookup (docs, single profiling command):** Use a focused **Subagent**.
