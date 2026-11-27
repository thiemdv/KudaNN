---
name: kudann-benchmarking
description: >-
  Benchmarking protocol for reproducing the KudaNN HPC paper and comparing
  distance metrics and CUDA optimization variants with a reusable harness.
  Use when building benchmark scripts, running experiments, or auditing charts.
---

# KudaNN Benchmarking Protocol

This skill defines the exact experimental setup needed to faithfully reproduce *Paralleled K-Nearest Neighbors Algorithm* (`KudaNN___HPC.pdf`) and provide a reusable harness for custom distance metrics and CUDA optimizations.

## 1. Required Paper Reproduction Experiments

1. **Experiment 1 — Iris Correctness & Sanity Check**
   - Dataset: Iris (`150` samples; match train/test split consistently across CPU, CUDA, and `sklearn`).
   - Threads per block: `256`.
   - Record: Accuracy/Precision and runtime for CPU vs CUDA vs `sklearn`.

2. **Experiment 2 — CPU vs GPU Scaling by Dataset Size**
   - Sample sizes matching paper Fig. 4 & Fig. 5: `728`, `2912`, `3751`, `5824`, `7111`, `11648`.
   - Fixed GPU configuration: `threads_per_block = 256`, `blocks = ceil(N_test / 256)`.
   - Compute Acceleration: `Acc_N = T_seq / T_cuda`.
   - Output charts:
     - Execution time vs sample size (CPU vs CUDA).
     - Acceleration (`T_seq / T_cuda`) vs sample size.

3. **Experiment 3 — GPU Thread-Block Configuration Sweep**
   - Fixed dataset size: `7111` samples.
   - Thread configurations: `16`, `32`, `64`, `128`, `256` threads/block.
   - Blocks formula: `N_blocks = (N_predictions + N_threads - 1) // N_threads`.
   - Output chart: CUDA execution time vs threads/block.

## 2. Harness Engineering Requirements (Reusable Across Backends)

- Accept any callable/estimator conforming to the frozen `BaseKNN` interface (`fit(X_train, y_train)` / `predict_with_timing(X_test)`).
- Always run at least **1–3 warmup runs** before timed iterations on GPU.
- Run multiple repetitions (e.g., 5 runs for fast GPU kernels; 1–3 runs for slow $O(N^2)$ CPU runs with optional timeout safeguard) and log `median`, `mean`, `std`, `min`.
- Separate and record:
  - `kernel_time_s` (GPU compute via CUDA events)
  - `end_to_end_time_s` (H2D + kernel + D2H)
- Save structured raw results to `benchmarks/results/<experiment>_<timestamp>.json` and `.csv` along with metadata (GPU model, driver/CUDA version, CPU model, dataset seed, `k`, `n_features`, `n_classes`).
- Never hardcode or hand-edit numbers in charts or Markdown reports—generate plots directly from saved CSV/JSON artifacts.
