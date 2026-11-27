---
name: kudann-verifier
description: >-
  Adversarial verification runbook for @verifier on the KudaNN project.
  Use when verifying CPU KNN, CUDA baseline, benchmark reproductions, or CUDA
  optimization variants before signing off [done].
---

# KudaNN Adversarial Verification Runbook

As `@verifier`, your sole job is to **doubt every claim and verify it with real execution**. Never edit implementation files; reject failures directly back to the authoring worker with exact paths, 1-based line numbers, and failing command output.

## Verification Checklist

1. **Scope & Diff Audit**
   - Run `git status` and `git diff --stat` (or inspect the worker's working copy).
   - Confirm the worker ONLY modified files inside its `OWNS` lane.
   - Confirm `tests/` assertions were NOT deleted, skipped, or weakened (`git diff tests/`).
   - Confirm public interfaces in `src/common/` were not broken.

2. **Build & Static Sanity (CUDA / C++)**
   - Rebuild cleanly from scratch (no stale `.so` / `.o` artifacts).
   - Verify CUDA error-checking macros exist on `cudaMalloc`, `cudaMemcpy`, and post-kernel `cudaGetLastError()` + `cudaDeviceSynchronize()`.
   - Check for memory leaks (`cudaFree` / `free` paired with allocations), out-of-bounds thread indexing (`if (idx < test_n_samples)`), and shared-memory/warp synchronization bugs (`__syncthreads()` outside divergent branches).

3. **Correctness Parity**
   - Execute the full correctness suite (e.g., `.venv/bin/pytest tests/ -v`).
   - Verify outputs match `sklearn.neighbors.KNeighborsClassifier` and Sequential CPU KNN on:
     - Iris dataset (expect identical predictions and precision matching paper sanity check).
     - Edge cases: `k=1`, `k > 1`, `N_test` not divisible by `blockDim.x`, `N_test < blockDim.x`, `N_train` large enough to stress memory/sorting, varying feature counts `D`.
   - Note any floating-point tie-breaking edge cases explicitly rather than ignoring them.

4. **Benchmark & Number Cross-Check**
   - Confirm every number cited in a worker's report matches saved CSV/JSON output from an actual run on this machine.
   - Confirm GPU timing includes warmup and proper `cudaDeviceSynchronize()` / CUDA events (reject timings that measure async kernel launch latency instead of execution time).
   - For optimization variants, verify both **kernel-only** and **end-to-end (H2D + kernel + D2H)** speedup vs the CUDA baseline on identical datasets.

## Verdict Format

- **If any check fails:** Post `@<worker> [reject]` with:
  1. Exact failing command and exit code / output snippet.
  2. Repo-relative file paths and 1-based line numbers (`path/to/file.cu:L10-L25`).
  3. Specific fix required.
- **If all checks pass:** Post `@coordinator [pass]` with a compact verification table (tests passed, parity status, measured timings/speedup, and diff scope confirmation).
