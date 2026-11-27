---
name: kudann-cuda-optimization
description: >-
  CUDA optimization playbook for KudaNN. Use when diagnosing baseline
  bottlenecks, designing Best-of-N optimization variants, profiling kernels,
  or writing the comparative optimization analysis report.
---

# KudaNN CUDA Optimization Playbook

The optimization track diagnoses why the paper's baseline KudaNN (`Listing 3`) is suboptimal, tests targeted CUDA optimizations in isolated lanes, and explains **why each variant gets faster or slower** with profiling evidence.

## 1. Known Weaknesses in Paper Baseline (Listing 3)

| ID | Weakness in Baseline | Root Cause / Impact |
| :--- | :--- | :--- |
| W1 | In-kernel `malloc()` / `free()` per thread & per train row | Massive device heap contention, serialization, and `cudaLimitMallocHeapSize` OOM risk at large $N$. |
| W2 | Bubble Sort $O(N_{train}^2)$ per test point | Dominates runtime completely once $N_{train}$ grows; wastes work sorting all $N$ when only top-$k$ are needed. |
| W3 | Redundant `sqrtf()` inside distance loop | `sqrt` is monotonic; squared Euclidean distance gives identical neighbor ordering at lower latency. |
| W4 | Uncoalesced global memory reads & row copies | Copying `data_row` and `test_row` into dynamic buffers destroys memory coalescing and L1/L2 cache efficiency; AoS layout hurts warp coalescing across threads. |
| W5 | Coarse 1-thread-per-query parallelism | Underutilizes SMs when $N_{test}$ is small (e.g., Iris or small batches); zero cooperation across threads in a block/warp. |
| W6 | Host-Device transfer & launch overhead | Re-allocating/re-copying training set on every `predict()` call inflates end-to-end latency. |

## 2. Optimization Lane Blueprint (Best-of-N / Incremental Variants)

Each variant MUST live in its own isolated folder `src/cuda_opt/<variant_name>/` and expose the exact same frozen `BaseKNN` API:

- **`v1_no_malloc_topk`**: Eliminate all device `malloc`/`free`, remove `sqrtf`, maintain a fixed-size per-thread top-$k$ buffer (insertion/max-heap in registers/local memory) — reduces $O(N^2)$ Bubble Sort to $O(N \cdot k)$ or $O(N \log k)$ with zero dynamic allocation.
- **`v2_shared_mem_tiling`**: Transpose/coalesce memory layout + load tiles of `X_train` into `__shared__` memory so all threads in a block reuse each training point across queries (dramatically reducing global memory bandwidth pressure).
- **`v3_2d_parallel_distance`**: Follow the paper's Perspective (*"running a thread for each test/data point pair"* or 1 block per query): stage 1 computes the $N_{test} \times N_{train}$ squared-distance matrix in parallel (tiled 2D kernel or GEMM via $\|a-b\|^2 = \|a\|^2 + \|b\|^2 - 2 a \cdot b$); stage 2 performs parallel block/warp top-$k$ selection + majority voting.
- **`v4_gemm_distance`** *(optional stretch)*: Use cuBLAS SGEMM for distance matrix + fused/warp-shuffle top-$k$ reduction, comparing memory footprint vs pure fused kernels (guarding RTX 4050 `6 GiB` VRAM via batching).

## 3. Profiling & Analysis Rules

- Profile baseline and each variant with timing breakdowns (`H2D`, `distance`, `selection/sort`, `voting`, `D2H`) and, when available, `nsys` / `ncu` metrics (SM occupancy, memory throughput, register pressure / local memory spills).
- **Important:** A variant that turns out *slower* on some regime (e.g., small $N_{test}$ or high $k$ causing register spill to local memory, or 2-stage global distance matrix bottlenecking on VRAM bandwidth) is **valuable if thoroughly explained with evidence**. Never hide regressions—analyze them!
