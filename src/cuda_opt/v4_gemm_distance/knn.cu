#include <cublas_v2.h>
#include <cuda_runtime.h>
#include <limits.h>
#include <math.h>
#include <stddef.h>
#include <stdio.h>
#include <vector>

namespace {

constexpr int MAX_SMEM_CLASSES = 512;
constexpr int K_CHUNK = 64;
constexpr size_t MAX_TEMP_BYTES = 256ULL * 1024ULL * 1024ULL;

#define CUDA_CHECK(call)                                                       \
    do {                                                                       \
        cudaError_t err__ = (call);                                            \
        if (err__ != cudaSuccess) {                                            \
            ret_code = static_cast<int>(err__);                                \
            if (err_buf != nullptr && err_buf_len > 0) {                       \
                snprintf(err_buf, static_cast<size_t>(err_buf_len),            \
                         "CUDA error at %s:%d (%s): %s", __FILE__, __LINE__,   \
                         #call, cudaGetErrorString(err__));                    \
            }                                                                  \
            goto cleanup;                                                      \
        }                                                                      \
    } while (0)

#define CUBLAS_CHECK(call)                                                     \
    do {                                                                       \
        cublasStatus_t st__ = (call);                                          \
        if (st__ != CUBLAS_STATUS_SUCCESS) {                                   \
            ret_code = -100 - static_cast<int>(st__);                          \
            if (err_buf != nullptr && err_buf_len > 0) {                       \
                snprintf(err_buf, static_cast<size_t>(err_buf_len),            \
                         "cuBLAS error at %s:%d (%s): status=%d", __FILE__,    \
                         __LINE__, #call, static_cast<int>(st__));             \
            }                                                                  \
            goto cleanup;                                                      \
        }                                                                      \
    } while (0)

struct KudaNNOptV4Handle {
    cublasHandle_t cublas_handle = nullptr;
    float* d_x_train = nullptr;
    size_t cap_x_train_bytes = 0;
    int* d_y_train = nullptr;
    size_t cap_y_train_bytes = 0;
    float* d_train_norms = nullptr;
    size_t cap_train_norms_bytes = 0;
    float* d_feature_mean = nullptr;
    size_t cap_feature_mean_bytes = 0;

    // Persistent predict workspace buffers (grown on demand, freed on close)
    float* d_x_test_batch = nullptr;
    size_t cap_x_test_bytes = 0;
    float* d_test_norms = nullptr;
    size_t cap_test_norms_bytes = 0;
    float* d_dist_batch = nullptr;
    size_t cap_dist_bytes = 0;
    int* d_y_pred_batch = nullptr;
    size_t cap_y_pred_bytes = 0;
    int* d_votes_batch = nullptr;
    size_t cap_votes_bytes = 0;

    // Persistent timing events (reused across predict calls)
    cudaEvent_t ev_e2e_start = nullptr;
    cudaEvent_t ev_e2e_stop = nullptr;
    cudaEvent_t ev_phase_start = nullptr;
    cudaEvent_t ev_phase_stop = nullptr;

    int n_train = 0;
    int n_features = 0;
    int n_classes = 0;
};

template <typename T>
cudaError_t ensure_device_buffer(T** ptr, size_t* cap_bytes, size_t needed_bytes) {
    if (needed_bytes <= *cap_bytes && *ptr != nullptr) {
        return cudaSuccess;
    }
    if (*ptr != nullptr) {
        cudaError_t free_err = cudaFree(*ptr);
        *ptr = nullptr;
        *cap_bytes = 0;
        if (free_err != cudaSuccess) {
            return free_err;
        }
    }
    if (needed_bytes == 0) {
        return cudaSuccess;
    }
    cudaError_t alloc_err = cudaMalloc(reinterpret_cast<void**>(ptr), needed_bytes);
    if (alloc_err == cudaSuccess) {
        *cap_bytes = needed_bytes;
    }
    return alloc_err;
}

__device__ __forceinline__ bool is_better(float d_a, int idx_a, float d_b, int idx_b) {
    return (d_a < d_b) || (d_a == d_b && idx_a < idx_b);
}

__device__ __forceinline__ bool is_worse(float d_a, int idx_a, float d_b, int idx_b) {
    return (d_a > d_b) || (d_a == d_b && idx_a > idx_b);
}

__device__ __forceinline__ void warp_reduce_min_pair(
    float& d,
    int& idx,
    int lane,
    int warp_count,
    unsigned int mask) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        float other_d = __shfl_down_sync(mask, d, offset);
        int other_i = __shfl_down_sync(mask, idx, offset);
        if (lane + offset < warp_count && is_better(other_d, other_i, d, idx)) {
            d = other_d;
            idx = other_i;
        }
    }
}

__device__ __forceinline__ float warp_reduce_sum(
    float val,
    int lane,
    int warp_count,
    unsigned int mask) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        float other = __shfl_down_sync(mask, val, offset);
        if (lane + offset < warp_count) {
            val += other;
        }
    }
    return val;
}

__global__ void compute_squared_norms_kernel(
    float* __restrict__ x,
    const float* __restrict__ feature_mean,
    float* __restrict__ norms,
    int n_rows,
    int n_features) {
    const int row = blockIdx.x;
    if (row >= n_rows) return;

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp_id = tid >> 5;
    const int num_warps = (blockDim.x + 31) >> 5;
    const int warp_start = warp_id << 5;
    const int rem = static_cast<int>(blockDim.x) - warp_start;
    const int warp_count = (rem < 32) ? rem : 32;
    const unsigned int mask =
        (warp_count == 32) ? 0xffffffffu : ((1u << warp_count) - 1u);

    float* row_ptr = x + static_cast<size_t>(row) * static_cast<size_t>(n_features);
    float sum = 0.0f;
    for (int d = tid; d < n_features; d += blockDim.x) {
        float v = row_ptr[d] - feature_mean[d];
        row_ptr[d] = v;
        sum += v * v;
    }

    sum = warp_reduce_sum(sum, lane, warp_count, mask);

    __shared__ float smem_sum[32];
    if (lane == 0) {
        smem_sum[warp_id] = sum;
    }
    __syncthreads();

    if (warp_id == 0) {
        if (num_warps > 1) {
            float w = (tid < num_warps) ? smem_sum[tid] : 0.0f;
            w = warp_reduce_sum(w, lane, 32, 0xffffffffu);
            if (tid == 0) {
                norms[row] = w;
            }
        } else if (tid == 0) {
            norms[row] = smem_sum[0];
        }
    }
}

__global__ void topk_vote_k1_kernel(
    const float* __restrict__ dist_batch,
    const float* __restrict__ train_norms,
    const float* __restrict__ test_norms,
    const int* __restrict__ y_train,
    int* __restrict__ y_pred,
    int n_train,
    int batch_size) {
    const int row = blockIdx.x;
    if (row >= batch_size) return;

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp_id = tid >> 5;
    const int num_warps = (blockDim.x + 31) >> 5;
    const int warp_start = warp_id << 5;
    const int rem = static_cast<int>(blockDim.x) - warp_start;
    const int warp_count = (rem < 32) ? rem : 32;
    const unsigned int mask =
        (warp_count == 32) ? 0xffffffffu : ((1u << warp_count) - 1u);

    const float* dist_row = dist_batch + static_cast<size_t>(row) * static_cast<size_t>(n_train);
    const float te_norm = test_norms[row];

    float best_d = INFINITY;
    int best_idx = INT_MAX;
    for (int col = tid; col < n_train; col += blockDim.x) {
        float d = fmaxf(0.0f, te_norm + train_norms[col] + dist_row[col]);
        if (is_better(d, col, best_d, best_idx)) {
            best_d = d;
            best_idx = col;
        }
    }

    warp_reduce_min_pair(best_d, best_idx, lane, warp_count, mask);

    __shared__ float smem_d[32];
    __shared__ int smem_i[32];
    if (lane == 0) {
        smem_d[warp_id] = best_d;
        smem_i[warp_id] = best_idx;
    }
    __syncthreads();

    if (warp_id == 0) {
        if (num_warps > 1) {
            float wd = (tid < num_warps) ? smem_d[tid] : INFINITY;
            int wi = (tid < num_warps) ? smem_i[tid] : INT_MAX;
            warp_reduce_min_pair(wd, wi, lane, 32, 0xffffffffu);
            if (tid == 0) {
                y_pred[row] = y_train[wi];
            }
        } else if (tid == 0) {
            y_pred[row] = y_train[smem_i[0]];
        }
    }
}

template <int K_CAP>
__global__ void topk_vote_small_k_kernel(
    const float* __restrict__ dist_batch,
    const float* __restrict__ train_norms,
    const float* __restrict__ test_norms,
    const int* __restrict__ y_train,
    int* __restrict__ y_pred,
    int n_train,
    int batch_size,
    int n_classes,
    int k) {
    const int row = blockIdx.x;
    if (row >= batch_size) return;

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp_id = tid >> 5;
    const int num_warps = (blockDim.x + 31) >> 5;
    const int warp_start = warp_id << 5;
    const int rem = static_cast<int>(blockDim.x) - warp_start;
    const int warp_count = (rem < 32) ? rem : 32;
    const unsigned int mask =
        (warp_count == 32) ? 0xffffffffu : ((1u << warp_count) - 1u);

    const float* dist_row = dist_batch + static_cast<size_t>(row) * static_cast<size_t>(n_train);
    const float te_norm = test_norms[row];

    float local_d[K_CAP];
    int local_idx[K_CAP];
    int local_cnt = 0;

    // 1. Single coalesced pass over n_train building per-thread max-heap of size <= k
    for (int col = tid; col < n_train; col += blockDim.x) {
        float d = fmaxf(0.0f, te_norm + train_norms[col] + dist_row[col]);
        if (local_cnt < k) {
            int pos = local_cnt++;
            while (pos > 0) {
                int parent = (pos - 1) >> 1;
                if (is_worse(d, col, local_d[parent], local_idx[parent])) {
                    local_d[pos] = local_d[parent];
                    local_idx[pos] = local_idx[parent];
                    pos = parent;
                } else {
                    break;
                }
            }
            local_d[pos] = d;
            local_idx[pos] = col;
        } else if (is_better(d, col, local_d[0], local_idx[0])) {
            int pos = 0;
            while (true) {
                int left = (pos << 1) + 1;
                if (left >= k) break;
                int right = left + 1;
                int worst_child = left;
                if (right < k &&
                    is_worse(local_d[right], local_idx[right], local_d[left], local_idx[left])) {
                    worst_child = right;
                }
                if (is_worse(local_d[worst_child], local_idx[worst_child], d, col)) {
                    local_d[pos] = local_d[worst_child];
                    local_idx[pos] = local_idx[worst_child];
                    pos = worst_child;
                } else {
                    break;
                }
            }
            local_d[pos] = d;
            local_idx[pos] = col;
        }
    }

    // 2. Convert local max-heap into ascending sorted order via heapsort
    for (int end = local_cnt - 1; end > 0; --end) {
        float top_d = local_d[0];
        int top_i = local_idx[0];
        float cur_d = local_d[end];
        int cur_i = local_idx[end];
        local_d[end] = top_d;
        local_idx[end] = top_i;

        int pos = 0;
        while (true) {
            int left = (pos << 1) + 1;
            if (left >= end) break;
            int right = left + 1;
            int worst_child = left;
            if (right < end &&
                is_worse(local_d[right], local_idx[right], local_d[left], local_idx[left])) {
                worst_child = right;
            }
            if (is_worse(local_d[worst_child], local_idx[worst_child], cur_d, cur_i)) {
                local_d[pos] = local_d[worst_child];
                local_idx[pos] = local_idx[worst_child];
                pos = worst_child;
            } else {
                break;
            }
        }
        local_d[pos] = cur_d;
        local_idx[pos] = cur_i;
    }

    __shared__ float smem_d[32];
    __shared__ int smem_i[32];
    __shared__ int smem_best_idx;
    __shared__ int smem_votes[MAX_SMEM_CLASSES];
    __shared__ int smem_win_labels[K_CHUNK];

    if (n_classes <= MAX_SMEM_CLASSES) {
        for (int c = tid; c < n_classes; c += blockDim.x) {
            smem_votes[c] = 0;
        }
        __syncthreads();
    }

    // 3. Extract global Top-k across threads via k block-wide min-reductions
    int ptr = 0;
    for (int step = 0; step < k; ++step) {
        float cand_d = (ptr < local_cnt) ? local_d[ptr] : INFINITY;
        int cand_i = (ptr < local_cnt) ? local_idx[ptr] : INT_MAX;

        warp_reduce_min_pair(cand_d, cand_i, lane, warp_count, mask);

        if (lane == 0) {
            smem_d[warp_id] = cand_d;
            smem_i[warp_id] = cand_i;
        }
        __syncthreads();

        if (warp_id == 0) {
            if (num_warps > 1) {
                float wd = (tid < num_warps) ? smem_d[tid] : INFINITY;
                int wi = (tid < num_warps) ? smem_i[tid] : INT_MAX;
                warp_reduce_min_pair(wd, wi, lane, 32, 0xffffffffu);
                if (tid == 0) {
                    smem_best_idx = wi;
                    int lbl = y_train[wi];
                    if (n_classes <= MAX_SMEM_CLASSES) {
                        if (lbl >= 0 && lbl < n_classes) {
                            smem_votes[lbl] += 1;
                        }
                    } else {
                        smem_win_labels[step] = lbl;
                    }
                }
            } else if (tid == 0) {
                int wi = smem_i[0];
                smem_best_idx = wi;
                int lbl = y_train[wi];
                if (n_classes <= MAX_SMEM_CLASSES) {
                    if (lbl >= 0 && lbl < n_classes) {
                        smem_votes[lbl] += 1;
                    }
                } else {
                    smem_win_labels[step] = lbl;
                }
            }
        }
        __syncthreads();

        if (ptr < local_cnt && local_idx[ptr] == smem_best_idx) {
            ++ptr;
        }
    }

    // 4. Deterministic majority vote (tie -> smallest encoded class index)
    if (tid == 0) {
        if (n_classes <= MAX_SMEM_CLASSES) {
            int best_class = 0;
            int best_count = -1;
            for (int c = 0; c < n_classes; ++c) {
                int cnt = smem_votes[c];
                if (cnt > best_count) {
                    best_count = cnt;
                    best_class = c;
                }
            }
            y_pred[row] = best_class;
        } else {
            int best_class = smem_win_labels[0];
            int best_count = 0;
            for (int i = 0; i < k; ++i) {
                int lbl = smem_win_labels[i];
                int cnt = 0;
                for (int j = 0; j < k; ++j) {
                    if (smem_win_labels[j] == lbl) {
                        ++cnt;
                    }
                }
                if (cnt > best_count || (cnt == best_count && lbl < best_class)) {
                    best_count = cnt;
                    best_class = lbl;
                }
            }
            y_pred[row] = best_class;
        }
    }
}

__global__ void topk_vote_large_k_kernel(
    float* __restrict__ dist_batch,
    const float* __restrict__ train_norms,
    const float* __restrict__ test_norms,
    const int* __restrict__ y_train,
    int* __restrict__ y_pred,
    int* __restrict__ votes_batch,
    int n_train,
    int batch_size,
    int n_classes,
    int k) {
    const int row = blockIdx.x;
    if (row >= batch_size) return;

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp_id = tid >> 5;
    const int num_warps = (blockDim.x + 31) >> 5;
    const int warp_start = warp_id << 5;
    const int rem = static_cast<int>(blockDim.x) - warp_start;
    const int warp_count = (rem < 32) ? rem : 32;
    const unsigned int mask =
        (warp_count == 32) ? 0xffffffffu : ((1u << warp_count) - 1u);

    float* dist_row = dist_batch + static_cast<size_t>(row) * static_cast<size_t>(n_train);
    const float te_norm = test_norms[row];

    __shared__ float smem_d[32];
    __shared__ int smem_i[32];
    __shared__ int smem_best_idx;
    __shared__ int smem_votes[MAX_SMEM_CLASSES];

    int* vote_ptr = (n_classes <= MAX_SMEM_CLASSES)
                        ? smem_votes
                        : (votes_batch + static_cast<size_t>(row) * static_cast<size_t>(n_classes));

    for (int c = tid; c < n_classes; c += blockDim.x) {
        vote_ptr[c] = 0;
    }

    // Pre-materialize non-negative distances in-place for multi-chunk extraction
    for (int col = tid; col < n_train; col += blockDim.x) {
        dist_row[col] = fmaxf(0.0f, te_norm + train_norms[col] + dist_row[col]);
    }
    __syncthreads();

    float local_d[K_CHUNK];
    int local_idx[K_CHUNK];

    for (int selected = 0; selected < k; selected += K_CHUNK) {
        const int remaining = k - selected;
        const int chunk_k = (remaining < K_CHUNK) ? remaining : K_CHUNK;
        int local_cnt = 0;

        for (int col = tid; col < n_train; col += blockDim.x) {
            float d = dist_row[col];
            if (d < 0.0f) continue;

            if (local_cnt < chunk_k) {
                int pos = local_cnt++;
                while (pos > 0) {
                    int parent = (pos - 1) >> 1;
                    if (is_worse(d, col, local_d[parent], local_idx[parent])) {
                        local_d[pos] = local_d[parent];
                        local_idx[pos] = local_idx[parent];
                        pos = parent;
                    } else {
                        break;
                    }
                }
                local_d[pos] = d;
                local_idx[pos] = col;
            } else if (is_better(d, col, local_d[0], local_idx[0])) {
                int pos = 0;
                while (true) {
                    int left = (pos << 1) + 1;
                    if (left >= chunk_k) break;
                    int right = left + 1;
                    int worst_child = left;
                    if (right < chunk_k &&
                        is_worse(local_d[right], local_idx[right], local_d[left], local_idx[left])) {
                        worst_child = right;
                    }
                    if (is_worse(local_d[worst_child], local_idx[worst_child], d, col)) {
                        local_d[pos] = local_d[worst_child];
                        local_idx[pos] = local_idx[worst_child];
                        pos = worst_child;
                    } else {
                        break;
                    }
                }
                local_d[pos] = d;
                local_idx[pos] = col;
            }
        }

        for (int end = local_cnt - 1; end > 0; --end) {
            float top_d = local_d[0];
            int top_i = local_idx[0];
            float cur_d = local_d[end];
            int cur_i = local_idx[end];
            local_d[end] = top_d;
            local_idx[end] = top_i;

            int pos = 0;
            while (true) {
                int left = (pos << 1) + 1;
                if (left >= end) break;
                int right = left + 1;
                int worst_child = left;
                if (right < end &&
                    is_worse(local_d[right], local_idx[right], local_d[left], local_idx[left])) {
                    worst_child = right;
                }
                if (is_worse(local_d[worst_child], local_idx[worst_child], cur_d, cur_i)) {
                    local_d[pos] = local_d[worst_child];
                    local_idx[pos] = local_idx[worst_child];
                    pos = worst_child;
                } else {
                    break;
                }
            }
            local_d[pos] = cur_d;
            local_idx[pos] = cur_i;
        }

        int ptr = 0;
        for (int step = 0; step < chunk_k; ++step) {
            float cand_d = (ptr < local_cnt) ? local_d[ptr] : INFINITY;
            int cand_i = (ptr < local_cnt) ? local_idx[ptr] : INT_MAX;

            warp_reduce_min_pair(cand_d, cand_i, lane, warp_count, mask);

            if (lane == 0) {
                smem_d[warp_id] = cand_d;
                smem_i[warp_id] = cand_i;
            }
            __syncthreads();

            if (warp_id == 0) {
                if (num_warps > 1) {
                    float wd = (tid < num_warps) ? smem_d[tid] : INFINITY;
                    int wi = (tid < num_warps) ? smem_i[tid] : INT_MAX;
                    warp_reduce_min_pair(wd, wi, lane, 32, 0xffffffffu);
                    if (tid == 0) {
                        smem_best_idx = wi;
                        dist_row[wi] = -1.0f;
                        int lbl = y_train[wi];
                        if (lbl >= 0 && lbl < n_classes) {
                            vote_ptr[lbl] += 1;
                        }
                    }
                } else if (tid == 0) {
                    int wi = smem_i[0];
                    smem_best_idx = wi;
                    dist_row[wi] = -1.0f;
                    int lbl = y_train[wi];
                    if (lbl >= 0 && lbl < n_classes) {
                        vote_ptr[lbl] += 1;
                    }
                }
            }
            __syncthreads();

            if (ptr < local_cnt && local_idx[ptr] == smem_best_idx) {
                ++ptr;
            }
        }
        __syncthreads();
    }

    if (tid == 0) {
        int best_class = 0;
        int best_count = -1;
        for (int c = 0; c < n_classes; ++c) {
            int cnt = vote_ptr[c];
            if (cnt > best_count) {
                best_count = cnt;
                best_class = c;
            }
        }
        y_pred[row] = best_class;
    }
}

void free_handle_buffers(KudaNNOptV4Handle* h) {
    if (h == nullptr) return;
    if (h->d_x_train != nullptr) {
        cudaFree(h->d_x_train);
        h->d_x_train = nullptr;
        h->cap_x_train_bytes = 0;
    }
    if (h->d_y_train != nullptr) {
        cudaFree(h->d_y_train);
        h->d_y_train = nullptr;
        h->cap_y_train_bytes = 0;
    }
    if (h->d_train_norms != nullptr) {
        cudaFree(h->d_train_norms);
        h->d_train_norms = nullptr;
        h->cap_train_norms_bytes = 0;
    }
    if (h->d_feature_mean != nullptr) {
        cudaFree(h->d_feature_mean);
        h->d_feature_mean = nullptr;
        h->cap_feature_mean_bytes = 0;
    }
    if (h->d_x_test_batch != nullptr) {
        cudaFree(h->d_x_test_batch);
        h->d_x_test_batch = nullptr;
        h->cap_x_test_bytes = 0;
    }
    if (h->d_test_norms != nullptr) {
        cudaFree(h->d_test_norms);
        h->d_test_norms = nullptr;
        h->cap_test_norms_bytes = 0;
    }
    if (h->d_dist_batch != nullptr) {
        cudaFree(h->d_dist_batch);
        h->d_dist_batch = nullptr;
        h->cap_dist_bytes = 0;
    }
    if (h->d_y_pred_batch != nullptr) {
        cudaFree(h->d_y_pred_batch);
        h->d_y_pred_batch = nullptr;
        h->cap_y_pred_bytes = 0;
    }
    if (h->d_votes_batch != nullptr) {
        cudaFree(h->d_votes_batch);
        h->d_votes_batch = nullptr;
        h->cap_votes_bytes = 0;
    }
    if (h->ev_e2e_start != nullptr) {
        cudaEventDestroy(h->ev_e2e_start);
        h->ev_e2e_start = nullptr;
    }
    if (h->ev_e2e_stop != nullptr) {
        cudaEventDestroy(h->ev_e2e_stop);
        h->ev_e2e_stop = nullptr;
    }
    if (h->ev_phase_start != nullptr) {
        cudaEventDestroy(h->ev_phase_start);
        h->ev_phase_start = nullptr;
    }
    if (h->ev_phase_stop != nullptr) {
        cudaEventDestroy(h->ev_phase_stop);
        h->ev_phase_stop = nullptr;
    }
    h->n_train = 0;
    h->n_features = 0;
    h->n_classes = 0;
}

int choose_norm_tpb(int n_features) {
    if (n_features <= 32) return 32;
    if (n_features <= 64) return 64;
    if (n_features <= 128) return 128;
    return 256;
}

}  // namespace

extern "C" void kudann_opt_v4_close(void* handle) {
    if (handle == nullptr) return;
    KudaNNOptV4Handle* h = static_cast<KudaNNOptV4Handle*>(handle);
    free_handle_buffers(h);
    if (h->cublas_handle != nullptr) {
        cublasDestroy(h->cublas_handle);
        h->cublas_handle = nullptr;
    }
    delete h;
}

extern "C" int kudann_opt_v4_fit(
    void** handle_ptr,
    const float* x_train,
    const int* y_train,
    int n_train,
    int n_features,
    int n_classes,
    char* err_buf,
    int err_buf_len) {
    int ret_code = 0;
    if (err_buf != nullptr && err_buf_len > 0) {
        err_buf[0] = '\0';
    }

    if (handle_ptr == nullptr || x_train == nullptr || y_train == nullptr) {
        if (err_buf != nullptr && err_buf_len > 0) {
            snprintf(err_buf, static_cast<size_t>(err_buf_len),
                     "Null pointer passed to kudann_opt_v4_fit");
        }
        return -1;
    }
    if (n_train <= 0 || n_features <= 0 || n_classes <= 0) {
        if (err_buf != nullptr && err_buf_len > 0) {
            snprintf(err_buf, static_cast<size_t>(err_buf_len),
                     "Invalid dimensions in fit: n_train=%d n_features=%d n_classes=%d",
                     n_train, n_features, n_classes);
        }
        return -1;
    }

    KudaNNOptV4Handle* h = static_cast<KudaNNOptV4Handle*>(*handle_ptr);
    if (h == nullptr) {
        h = new KudaNNOptV4Handle();
        *handle_ptr = h;
        CUBLAS_CHECK(cublasCreate(&h->cublas_handle));
        CUDA_CHECK(cudaEventCreate(&h->ev_e2e_start));
        CUDA_CHECK(cudaEventCreate(&h->ev_e2e_stop));
        CUDA_CHECK(cudaEventCreate(&h->ev_phase_start));
        CUDA_CHECK(cudaEventCreate(&h->ev_phase_stop));
    }

    // Preserve full IEEE FP32 precision (disable TF32) for 100% sklearn parity
    CUBLAS_CHECK(cublasSetMathMode(h->cublas_handle, CUBLAS_DEFAULT_MATH));

    {
        // Compute per-feature mean in double precision to prevent catastrophic
        // cancellation in ||a||^2 + ||b||^2 - 2(a·b) on large-offset datasets.
        std::vector<double> mean_acc(static_cast<size_t>(n_features), 0.0);
        for (int i = 0; i < n_train; ++i) {
            const float* row = x_train + static_cast<size_t>(i) * static_cast<size_t>(n_features);
            for (int d = 0; d < n_features; ++d) {
                mean_acc[static_cast<size_t>(d)] += static_cast<double>(row[d]);
            }
        }
        std::vector<float> feature_mean(static_cast<size_t>(n_features), 0.0f);
        const double inv_n = 1.0 / static_cast<double>(n_train);
        for (int d = 0; d < n_features; ++d) {
            feature_mean[static_cast<size_t>(d)] =
                static_cast<float>(mean_acc[static_cast<size_t>(d)] * inv_n);
        }

        const size_t x_train_bytes =
            static_cast<size_t>(n_train) * static_cast<size_t>(n_features) * sizeof(float);
        const size_t y_train_bytes = static_cast<size_t>(n_train) * sizeof(int);
        const size_t norms_bytes = static_cast<size_t>(n_train) * sizeof(float);
        const size_t mean_bytes = static_cast<size_t>(n_features) * sizeof(float);

        CUDA_CHECK(ensure_device_buffer(&h->d_x_train, &h->cap_x_train_bytes, x_train_bytes));
        CUDA_CHECK(ensure_device_buffer(&h->d_y_train, &h->cap_y_train_bytes, y_train_bytes));
        CUDA_CHECK(ensure_device_buffer(&h->d_train_norms, &h->cap_train_norms_bytes, norms_bytes));
        CUDA_CHECK(ensure_device_buffer(&h->d_feature_mean, &h->cap_feature_mean_bytes, mean_bytes));

        CUDA_CHECK(cudaMemcpy(h->d_x_train, x_train, x_train_bytes, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(h->d_y_train, y_train, y_train_bytes, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(h->d_feature_mean, feature_mean.data(), mean_bytes, cudaMemcpyHostToDevice));

        const int norm_tpb = choose_norm_tpb(n_features);
        compute_squared_norms_kernel<<<n_train, norm_tpb>>>(
            h->d_x_train, h->d_feature_mean, h->d_train_norms, n_train, n_features);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaDeviceSynchronize());

        h->n_train = n_train;
        h->n_features = n_features;
        h->n_classes = n_classes;
    }

    return 0;

cleanup:
    if (handle_ptr != nullptr && *handle_ptr != nullptr) {
        kudann_opt_v4_close(*handle_ptr);
        *handle_ptr = nullptr;
    } else if (h != nullptr) {
        kudann_opt_v4_close(h);
    }
    return ret_code;
}

extern "C" int kudann_opt_v4_predict(
    void* handle,
    const float* x_test,
    int* y_pred_out,
    int n_test,
    int k,
    int threads_per_block,
    double* h2d_time_s,
    double* kernel_time_s,
    double* d2h_time_s,
    double* end_to_end_time_s,
    int* batch_size_out,
    int* num_batches_out,
    char* err_buf,
    int err_buf_len) {
    int ret_code = 0;
    if (err_buf != nullptr && err_buf_len > 0) {
        err_buf[0] = '\0';
    }

    if (handle == nullptr || x_test == nullptr || y_pred_out == nullptr) {
        if (err_buf != nullptr && err_buf_len > 0) {
            snprintf(err_buf, static_cast<size_t>(err_buf_len),
                     "Null pointer passed to kudann_opt_v4_predict");
        }
        return -1;
    }

    KudaNNOptV4Handle* h = static_cast<KudaNNOptV4Handle*>(handle);
    if (h->d_x_train == nullptr || h->d_y_train == nullptr ||
        h->d_train_norms == nullptr || h->d_feature_mean == nullptr ||
        h->cublas_handle == nullptr) {
        if (err_buf != nullptr && err_buf_len > 0) {
            snprintf(err_buf, static_cast<size_t>(err_buf_len),
                     "Device handle is not initialized");
        }
        return -1;
    }
    if (n_test <= 0 || k <= 0 || k > h->n_train ||
        threads_per_block <= 0 || threads_per_block > 1024) {
        if (err_buf != nullptr && err_buf_len > 0) {
            snprintf(err_buf, static_cast<size_t>(err_buf_len),
                     "Invalid predict parameters: n_test=%d k=%d n_train=%d tpb=%d",
                     n_test, k, h->n_train, threads_per_block);
        }
        return -1;
    }

    const bool need_global_votes = (k > K_CHUNK && h->n_classes > MAX_SMEM_CLASSES);
    size_t per_query_bytes =
        static_cast<size_t>(h->n_train) * sizeof(float) +
        static_cast<size_t>(h->n_features) * sizeof(float) +
        sizeof(float) +
        sizeof(int);
    if (need_global_votes) {
        per_query_bytes += static_cast<size_t>(h->n_classes) * sizeof(int);
    }
    size_t max_batch = MAX_TEMP_BYTES / per_query_bytes;
    if (max_batch < 1) max_batch = 1;
    if (max_batch > static_cast<size_t>(n_test)) max_batch = static_cast<size_t>(n_test);
    const int batch_cap = static_cast<int>(max_batch);

    CUDA_CHECK(cudaEventRecord(h->ev_e2e_start, 0));

    CUDA_CHECK(ensure_device_buffer(
        &h->d_x_test_batch,
        &h->cap_x_test_bytes,
        static_cast<size_t>(batch_cap) * static_cast<size_t>(h->n_features) * sizeof(float)));
    CUDA_CHECK(ensure_device_buffer(
        &h->d_test_norms,
        &h->cap_test_norms_bytes,
        static_cast<size_t>(batch_cap) * sizeof(float)));
    CUDA_CHECK(ensure_device_buffer(
        &h->d_dist_batch,
        &h->cap_dist_bytes,
        static_cast<size_t>(batch_cap) * static_cast<size_t>(h->n_train) * sizeof(float)));
    CUDA_CHECK(ensure_device_buffer(
        &h->d_y_pred_batch,
        &h->cap_y_pred_bytes,
        static_cast<size_t>(batch_cap) * sizeof(int)));
    if (need_global_votes) {
        CUDA_CHECK(ensure_device_buffer(
            &h->d_votes_batch,
            &h->cap_votes_bytes,
            static_cast<size_t>(batch_cap) * static_cast<size_t>(h->n_classes) * sizeof(int)));
    }

    {
        double total_h2d_ms = 0.0;
        double total_kernel_ms = 0.0;
        double total_d2h_ms = 0.0;
        int num_batches = 0;

        const int norm_tpb = choose_norm_tpb(h->n_features);
        const float alpha = -2.0f;
        const float beta = 0.0f;

        CUBLAS_CHECK(cublasSetStream(h->cublas_handle, 0));

        for (int offset = 0; offset < n_test; offset += batch_cap) {
            const int B = (offset + batch_cap <= n_test) ? batch_cap : (n_test - offset);
            const float* h_x_batch =
                x_test + static_cast<size_t>(offset) * static_cast<size_t>(h->n_features);
            int* h_y_batch = y_pred_out + offset;
            float phase_ms = 0.0f;

            // H2D for test batch
            CUDA_CHECK(cudaEventRecord(h->ev_phase_start, 0));
            CUDA_CHECK(cudaMemcpy(
                h->d_x_test_batch,
                h_x_batch,
                static_cast<size_t>(B) * static_cast<size_t>(h->n_features) * sizeof(float),
                cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaEventRecord(h->ev_phase_stop, 0));
            CUDA_CHECK(cudaEventSynchronize(h->ev_phase_stop));
            CUDA_CHECK(cudaEventElapsedTime(&phase_ms, h->ev_phase_start, h->ev_phase_stop));
            total_h2d_ms += static_cast<double>(phase_ms);

            // Kernel phase: center + test norms + cuBLAS SGEMM (-2 * X_te * X_tr^T) + fused Top-k & voting
            CUDA_CHECK(cudaEventRecord(h->ev_phase_start, 0));
            compute_squared_norms_kernel<<<B, norm_tpb>>>(
                h->d_x_test_batch, h->d_feature_mean, h->d_test_norms, B, h->n_features);
            CUDA_CHECK(cudaGetLastError());

            CUBLAS_CHECK(cublasSgemm(
                h->cublas_handle,
                CUBLAS_OP_T,
                CUBLAS_OP_N,
                h->n_train,
                B,
                h->n_features,
                &alpha,
                h->d_x_train,
                h->n_features,
                h->d_x_test_batch,
                h->n_features,
                &beta,
                h->d_dist_batch,
                h->n_train));

            if (k == 1) {
                topk_vote_k1_kernel<<<B, threads_per_block>>>(
                    h->d_dist_batch,
                    h->d_train_norms,
                    h->d_test_norms,
                    h->d_y_train,
                    h->d_y_pred_batch,
                    h->n_train,
                    B);
            } else if (k <= 16) {
                topk_vote_small_k_kernel<16><<<B, threads_per_block>>>(
                    h->d_dist_batch,
                    h->d_train_norms,
                    h->d_test_norms,
                    h->d_y_train,
                    h->d_y_pred_batch,
                    h->n_train,
                    B,
                    h->n_classes,
                    k);
            } else if (k <= K_CHUNK) {
                topk_vote_small_k_kernel<K_CHUNK><<<B, threads_per_block>>>(
                    h->d_dist_batch,
                    h->d_train_norms,
                    h->d_test_norms,
                    h->d_y_train,
                    h->d_y_pred_batch,
                    h->n_train,
                    B,
                    h->n_classes,
                    k);
            } else {
                topk_vote_large_k_kernel<<<B, threads_per_block>>>(
                    h->d_dist_batch,
                    h->d_train_norms,
                    h->d_test_norms,
                    h->d_y_train,
                    h->d_y_pred_batch,
                    h->d_votes_batch,
                    h->n_train,
                    B,
                    h->n_classes,
                    k);
            }
            CUDA_CHECK(cudaGetLastError());
            CUDA_CHECK(cudaEventRecord(h->ev_phase_stop, 0));
            CUDA_CHECK(cudaEventSynchronize(h->ev_phase_stop));
            CUDA_CHECK(cudaEventElapsedTime(&phase_ms, h->ev_phase_start, h->ev_phase_stop));
            total_kernel_ms += static_cast<double>(phase_ms);

            // D2H for batch predictions
            CUDA_CHECK(cudaEventRecord(h->ev_phase_start, 0));
            CUDA_CHECK(cudaMemcpy(
                h_y_batch,
                h->d_y_pred_batch,
                static_cast<size_t>(B) * sizeof(int),
                cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaEventRecord(h->ev_phase_stop, 0));
            CUDA_CHECK(cudaEventSynchronize(h->ev_phase_stop));
            CUDA_CHECK(cudaEventElapsedTime(&phase_ms, h->ev_phase_start, h->ev_phase_stop));
            total_d2h_ms += static_cast<double>(phase_ms);

            ++num_batches;
        }

        CUDA_CHECK(cudaEventRecord(h->ev_e2e_stop, 0));
        CUDA_CHECK(cudaEventSynchronize(h->ev_e2e_stop));

        float e2e_ms = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&e2e_ms, h->ev_e2e_start, h->ev_e2e_stop));

        if (h2d_time_s != nullptr) *h2d_time_s = total_h2d_ms / 1000.0;
        if (kernel_time_s != nullptr) *kernel_time_s = total_kernel_ms / 1000.0;
        if (d2h_time_s != nullptr) *d2h_time_s = total_d2h_ms / 1000.0;
        if (end_to_end_time_s != nullptr) *end_to_end_time_s = static_cast<double>(e2e_ms) / 1000.0;
        if (batch_size_out != nullptr) *batch_size_out = batch_cap;
        if (num_batches_out != nullptr) *num_batches_out = num_batches;
    }

cleanup:
    return ret_code;
}
