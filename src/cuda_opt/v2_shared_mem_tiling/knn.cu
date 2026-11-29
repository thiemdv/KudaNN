#include <cuda_runtime.h>
#include <limits.h>
#include <math.h>
#include <stddef.h>
#include <stdio.h>

namespace {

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

struct KudannV2Context {
    float* d_x_train_T = nullptr;
    int* d_y_train = nullptr;
    int n_train = 0;
    int n_features = 0;
    int n_classes = 0;

    float* d_x_test = nullptr;
    float* d_x_test_T = nullptr;
    int* d_y_pred = nullptr;
    size_t cap_x_test_elems = 0;
    size_t cap_y_pred_elems = 0;

    float* d_scratch_dist = nullptr;
    int* d_scratch_idx = nullptr;
    int* d_scratch_lbl = nullptr;
    size_t cap_scratch_elems = 0;
};

__global__ void transpose_row_to_col_kernel(
    const float* __restrict__ src,
    float* __restrict__ dst,
    int rows,
    int cols) {
    __shared__ float tile[32][33];

    const int bx = blockIdx.x * 32;
    const int by = blockIdx.y * 32;
    const int tx = threadIdx.x;
    const int ty = threadIdx.y;

    const int in_col = bx + tx;
    for (int offset = 0; offset < 32; offset += 8) {
        const int in_row = by + ty + offset;
        if (in_row < rows && in_col < cols) {
            tile[ty + offset][tx] =
                src[static_cast<size_t>(in_row) * static_cast<size_t>(cols) + in_col];
        }
    }
    __syncthreads();

    const int out_r = by + tx;
    for (int offset = 0; offset < 32; offset += 8) {
        const int out_c = bx + ty + offset;
        if (out_c < cols && out_r < rows) {
            dst[static_cast<size_t>(out_c) * static_cast<size_t>(rows) + out_r] =
                tile[tx][ty + offset];
        }
    }
}

template <int K_CAP>
__device__ __forceinline__ void insert_topk_reg(
    float dist,
    int train_lbl,
    int k,
    float (&top_dist)[K_CAP],
    int (&top_lbl)[K_CAP],
    float& threshold_dist,
    int& threshold_lbl) {
    if (threshold_lbl < 0 || dist < threshold_dist) {
        float cur_d = dist;
        int cur_l = train_lbl;
#pragma unroll
        for (int p = 0; p < K_CAP; ++p) {
            if (p < k) {
                const int pl = top_lbl[p];
                const float pd = top_dist[p];
                // Candidate train_idx is strictly increasing across the scan, so equal
                // distances must keep the earlier-seen neighbor already in top_dist[p].
                if (pl < 0 || cur_d < pd) {
                    top_dist[p] = cur_d;
                    cur_d = pd;
                    top_lbl[p] = cur_l;
                    cur_l = pl;
                }
            }
        }
#pragma unroll
        for (int p = 0; p < K_CAP; ++p) {
            if (p == k - 1) {
                threshold_dist = top_dist[p];
                threshold_lbl = top_lbl[p];
            }
        }
    }
}

template <int K_CAP>
__device__ __forceinline__ int vote_topk_reg(
    const int (&top_lbl)[K_CAP],
    int k,
    int n_classes) {
    if constexpr (K_CAP == 1) {
        return top_lbl[0];
    }
    if (k == 1) {
        return top_lbl[0];
    }

    constexpr int MAX_STACK_CLASSES = 64;
    if (n_classes <= MAX_STACK_CLASSES) {
        int votes[MAX_STACK_CLASSES];
        for (int c = 0; c < n_classes; ++c) {
            votes[c] = 0;
        }
#pragma unroll
        for (int p = 0; p < K_CAP; ++p) {
            if (p < k) {
                const int lbl = top_lbl[p];
                if (lbl >= 0 && lbl < n_classes) {
                    votes[lbl] += 1;
                }
            }
        }
        int best_class = 0;
        int best_count = -1;
        for (int c = 0; c < n_classes; ++c) {
            if (votes[c] > best_count) {
                best_count = votes[c];
                best_class = c;
            }
        }
        return best_class;
    }

    int best_class = 0;
    int best_count = -1;
#pragma unroll
    for (int i = 0; i < K_CAP; ++i) {
        if (i < k) {
            const int cls = top_lbl[i];
            int cnt = 0;
#pragma unroll
            for (int m = 0; m < K_CAP; ++m) {
                if (m < k && top_lbl[m] == cls) {
                    cnt += 1;
                }
            }
            if (cnt > best_count || (cnt == best_count && cls < best_class)) {
                best_count = cnt;
                best_class = cls;
            }
        }
    }
    return best_class;
}

template <int K_CAP, bool USE_SMEM>
__global__ void kudann_v2_topk_kernel(
    const float* __restrict__ x_train_T,
    const int* __restrict__ y_train,
    const float* __restrict__ x_test_T,
    int* __restrict__ y_pred,
    int n_train,
    int n_test,
    int n_features,
    int n_classes,
    int k,
    int tile_n) {
    extern __shared__ unsigned char smem_raw[];

    const int q_idx = blockIdx.x * blockDim.x + threadIdx.x;
    const bool active = (q_idx < n_test);

    float top_dist[K_CAP];
    int top_lbl[K_CAP];
#pragma unroll
    for (int p = 0; p < K_CAP; ++p) {
        top_dist[p] = INFINITY;
        top_lbl[p] = -1;
    }
    float threshold_dist = INFINITY;
    int threshold_lbl = -1;

    if constexpr (USE_SMEM) {
        float* s_x = reinterpret_cast<float*>(smem_raw);
        for (int j_base = 0; j_base < n_train; j_base += tile_n) {
            const int remaining = n_train - j_base;
            const int count = (remaining < tile_n) ? remaining : tile_n;
            int* s_y = reinterpret_cast<int*>(
                s_x + static_cast<size_t>(count) * static_cast<size_t>(n_features));

            const int total_elems = count * n_features;
            for (int idx = threadIdx.x; idx < total_elems; idx += blockDim.x) {
                const int d = idx / count;
                const int j_local = idx - d * count;
                s_x[idx] = x_train_T[static_cast<size_t>(d) * static_cast<size_t>(n_train) +
                                     (j_base + j_local)];
            }
            for (int j_local = threadIdx.x; j_local < count; j_local += blockDim.x) {
                s_y[j_local] = y_train[j_base + j_local];
            }
            __syncthreads();

            if (active) {
                for (int j_local = 0; j_local < count; j_local += 4) {
                    float cand_d[4];
                    int cand_l[4];
                    int n_cand = count - j_local;
                    if (n_cand >= 4) {
                        n_cand = 4;
                        float d0 = 0.0f;
                        float d1 = 0.0f;
                        float d2 = 0.0f;
                        float d3 = 0.0f;
                        for (int d = 0; d < n_features; ++d) {
                            const float xq =
                                x_test_T[static_cast<size_t>(d) * static_cast<size_t>(n_test) + q_idx];
                            const float* row =
                                s_x + static_cast<size_t>(d) * static_cast<size_t>(count) + j_local;
                            const float diff0 = xq - row[0];
                            const float diff1 = xq - row[1];
                            const float diff2 = xq - row[2];
                            const float diff3 = xq - row[3];
                            d0 += diff0 * diff0;
                            d1 += diff1 * diff1;
                            d2 += diff2 * diff2;
                            d3 += diff3 * diff3;
                        }
                        cand_d[0] = d0; cand_l[0] = s_y[j_local + 0];
                        cand_d[1] = d1; cand_l[1] = s_y[j_local + 1];
                        cand_d[2] = d2; cand_l[2] = s_y[j_local + 2];
                        cand_d[3] = d3; cand_l[3] = s_y[j_local + 3];
                    } else {
                        for (int u = 0; u < n_cand; ++u) {
                            float dist = 0.0f;
                            for (int d = 0; d < n_features; ++d) {
                                const float xq =
                                    x_test_T[static_cast<size_t>(d) * static_cast<size_t>(n_test) + q_idx];
                                const float xt =
                                    s_x[static_cast<size_t>(d) * static_cast<size_t>(count) + (j_local + u)];
                                const float diff = xq - xt;
                                dist += diff * diff;
                            }
                            cand_d[u] = dist;
                            cand_l[u] = s_y[j_local + u];
                        }
                    }
#pragma unroll 1
                    for (int u = 0; u < n_cand; ++u) {
                        insert_topk_reg<K_CAP>(cand_d[u], cand_l[u], k,
                                               top_dist, top_lbl,
                                               threshold_dist, threshold_lbl);
                    }
                }
            }
            __syncthreads();
        }
    } else {
        if (active) {
            for (int j = 0; j < n_train; j += 4) {
                float cand_d[4];
                int cand_l[4];
                int n_cand = n_train - j;
                if (n_cand >= 4) {
                    n_cand = 4;
                    float d0 = 0.0f;
                    float d1 = 0.0f;
                    float d2 = 0.0f;
                    float d3 = 0.0f;
                    for (int d = 0; d < n_features; ++d) {
                        const float xq =
                            x_test_T[static_cast<size_t>(d) * static_cast<size_t>(n_test) + q_idx];
                        const float* tr_row =
                            x_train_T + static_cast<size_t>(d) * static_cast<size_t>(n_train) + j;
                        const float diff0 = xq - tr_row[0];
                        const float diff1 = xq - tr_row[1];
                        const float diff2 = xq - tr_row[2];
                        const float diff3 = xq - tr_row[3];
                        d0 += diff0 * diff0;
                        d1 += diff1 * diff1;
                        d2 += diff2 * diff2;
                        d3 += diff3 * diff3;
                    }
                    cand_d[0] = d0; cand_l[0] = y_train[j + 0];
                    cand_d[1] = d1; cand_l[1] = y_train[j + 1];
                    cand_d[2] = d2; cand_l[2] = y_train[j + 2];
                    cand_d[3] = d3; cand_l[3] = y_train[j + 3];
                } else {
                    for (int u = 0; u < n_cand; ++u) {
                        float dist = 0.0f;
                        for (int d = 0; d < n_features; ++d) {
                            const float xq =
                                x_test_T[static_cast<size_t>(d) * static_cast<size_t>(n_test) + q_idx];
                            const float xt =
                                x_train_T[static_cast<size_t>(d) * static_cast<size_t>(n_train) + (j + u)];
                            const float diff = xq - xt;
                            dist += diff * diff;
                        }
                        cand_d[u] = dist;
                        cand_l[u] = y_train[j + u];
                    }
                }
#pragma unroll 1
                for (int u = 0; u < n_cand; ++u) {
                    insert_topk_reg<K_CAP>(cand_d[u], cand_l[u], k,
                                           top_dist, top_lbl,
                                           threshold_dist, threshold_lbl);
                }
            }
        }
    }

    if (active) {
        y_pred[q_idx] = vote_topk_reg<K_CAP>(top_lbl, k, n_classes);
    }
}

__device__ __forceinline__ void insert_topk_scratch(
    float dist,
    int train_idx,
    int train_lbl,
    int q_idx,
    int n_test,
    int k,
    float* __restrict__ scratch_dist,
    int* __restrict__ scratch_idx,
    int* __restrict__ scratch_lbl,
    float& threshold_dist,
    int& threshold_idx) {
    if (dist < threshold_dist || (dist == threshold_dist && train_idx < threshold_idx)) {
        float cur_d = dist;
        int cur_i = train_idx;
        int cur_l = train_lbl;
        for (int p = 0; p < k; ++p) {
            const size_t pos = static_cast<size_t>(p) * static_cast<size_t>(n_test) + q_idx;
            const float pd = scratch_dist[pos];
            const int pi = scratch_idx[pos];
            if (cur_d < pd || (cur_d == pd && cur_i < pi)) {
                scratch_dist[pos] = cur_d;
                cur_d = pd;

                scratch_idx[pos] = cur_i;
                cur_i = pi;

                const int pl = scratch_lbl[pos];
                scratch_lbl[pos] = cur_l;
                cur_l = pl;
            }
        }
        const size_t last_pos =
            static_cast<size_t>(k - 1) * static_cast<size_t>(n_test) + q_idx;
        threshold_dist = scratch_dist[last_pos];
        threshold_idx = scratch_idx[last_pos];
    }
}

template <bool USE_SMEM>
__global__ void kudann_v2_topk_scratch_kernel(
    const float* __restrict__ x_train_T,
    const int* __restrict__ y_train,
    const float* __restrict__ x_test_T,
    int* __restrict__ y_pred,
    float* __restrict__ scratch_dist,
    int* __restrict__ scratch_idx,
    int* __restrict__ scratch_lbl,
    int n_train,
    int n_test,
    int n_features,
    int n_classes,
    int k,
    int tile_n) {
    extern __shared__ unsigned char smem_raw[];

    const int q_idx = blockIdx.x * blockDim.x + threadIdx.x;
    const bool active = (q_idx < n_test);

    if (active) {
        for (int p = 0; p < k; ++p) {
            const size_t pos = static_cast<size_t>(p) * static_cast<size_t>(n_test) + q_idx;
            scratch_dist[pos] = INFINITY;
            scratch_idx[pos] = INT_MAX;
            scratch_lbl[pos] = 0;
        }
    }
    float threshold_dist = INFINITY;
    int threshold_idx = INT_MAX;

    if constexpr (USE_SMEM) {
        float* s_x = reinterpret_cast<float*>(smem_raw);
        for (int j_base = 0; j_base < n_train; j_base += tile_n) {
            const int remaining = n_train - j_base;
            const int count = (remaining < tile_n) ? remaining : tile_n;
            int* s_y = reinterpret_cast<int*>(
                s_x + static_cast<size_t>(count) * static_cast<size_t>(n_features));

            const int total_elems = count * n_features;
            for (int idx = threadIdx.x; idx < total_elems; idx += blockDim.x) {
                const int d = idx / count;
                const int j_local = idx - d * count;
                s_x[idx] = x_train_T[static_cast<size_t>(d) * static_cast<size_t>(n_train) +
                                     (j_base + j_local)];
            }
            for (int j_local = threadIdx.x; j_local < count; j_local += blockDim.x) {
                s_y[j_local] = y_train[j_base + j_local];
            }
            __syncthreads();

            if (active) {
                int j_local = 0;
                for (; j_local + 3 < count; j_local += 4) {
                    float d0 = 0.0f;
                    float d1 = 0.0f;
                    float d2 = 0.0f;
                    float d3 = 0.0f;
                    for (int d = 0; d < n_features; ++d) {
                        const float xq =
                            x_test_T[static_cast<size_t>(d) * static_cast<size_t>(n_test) + q_idx];
                        const float* row =
                            s_x + static_cast<size_t>(d) * static_cast<size_t>(count) + j_local;
                        const float diff0 = xq - row[0];
                        const float diff1 = xq - row[1];
                        const float diff2 = xq - row[2];
                        const float diff3 = xq - row[3];
                        d0 += diff0 * diff0;
                        d1 += diff1 * diff1;
                        d2 += diff2 * diff2;
                        d3 += diff3 * diff3;
                    }
                    insert_topk_scratch(d0, j_base + j_local + 0, s_y[j_local + 0], q_idx, n_test, k,
                                        scratch_dist, scratch_idx, scratch_lbl,
                                        threshold_dist, threshold_idx);
                    insert_topk_scratch(d1, j_base + j_local + 1, s_y[j_local + 1], q_idx, n_test, k,
                                        scratch_dist, scratch_idx, scratch_lbl,
                                        threshold_dist, threshold_idx);
                    insert_topk_scratch(d2, j_base + j_local + 2, s_y[j_local + 2], q_idx, n_test, k,
                                        scratch_dist, scratch_idx, scratch_lbl,
                                        threshold_dist, threshold_idx);
                    insert_topk_scratch(d3, j_base + j_local + 3, s_y[j_local + 3], q_idx, n_test, k,
                                        scratch_dist, scratch_idx, scratch_lbl,
                                        threshold_dist, threshold_idx);
                }
                for (; j_local < count; ++j_local) {
                    float dist = 0.0f;
                    for (int d = 0; d < n_features; ++d) {
                        const float xq =
                            x_test_T[static_cast<size_t>(d) * static_cast<size_t>(n_test) + q_idx];
                        const float xt =
                            s_x[static_cast<size_t>(d) * static_cast<size_t>(count) + j_local];
                        const float diff = xq - xt;
                        dist += diff * diff;
                    }
                    insert_topk_scratch(dist, j_base + j_local, s_y[j_local], q_idx, n_test, k,
                                        scratch_dist, scratch_idx, scratch_lbl,
                                        threshold_dist, threshold_idx);
                }
            }
            __syncthreads();
        }
    } else {
        if (active) {
            int j = 0;
            for (; j + 3 < n_train; j += 4) {
                float d0 = 0.0f;
                float d1 = 0.0f;
                float d2 = 0.0f;
                float d3 = 0.0f;
                for (int d = 0; d < n_features; ++d) {
                    const float xq =
                        x_test_T[static_cast<size_t>(d) * static_cast<size_t>(n_test) + q_idx];
                    const float* tr_row =
                        x_train_T + static_cast<size_t>(d) * static_cast<size_t>(n_train) + j;
                    const float diff0 = xq - tr_row[0];
                    const float diff1 = xq - tr_row[1];
                    const float diff2 = xq - tr_row[2];
                    const float diff3 = xq - tr_row[3];
                    d0 += diff0 * diff0;
                    d1 += diff1 * diff1;
                    d2 += diff2 * diff2;
                    d3 += diff3 * diff3;
                }
                insert_topk_scratch(d0, j + 0, y_train[j + 0], q_idx, n_test, k,
                                    scratch_dist, scratch_idx, scratch_lbl,
                                    threshold_dist, threshold_idx);
                insert_topk_scratch(d1, j + 1, y_train[j + 1], q_idx, n_test, k,
                                    scratch_dist, scratch_idx, scratch_lbl,
                                    threshold_dist, threshold_idx);
                insert_topk_scratch(d2, j + 2, y_train[j + 2], q_idx, n_test, k,
                                    scratch_dist, scratch_idx, scratch_lbl,
                                    threshold_dist, threshold_idx);
                insert_topk_scratch(d3, j + 3, y_train[j + 3], q_idx, n_test, k,
                                    scratch_dist, scratch_idx, scratch_lbl,
                                    threshold_dist, threshold_idx);
            }
            for (; j < n_train; ++j) {
                float dist = 0.0f;
                for (int d = 0; d < n_features; ++d) {
                    const float xq =
                        x_test_T[static_cast<size_t>(d) * static_cast<size_t>(n_test) + q_idx];
                    const float xt =
                        x_train_T[static_cast<size_t>(d) * static_cast<size_t>(n_train) + j];
                    const float diff = xq - xt;
                    dist += diff * diff;
                }
                insert_topk_scratch(dist, j, y_train[j], q_idx, n_test, k,
                                    scratch_dist, scratch_idx, scratch_lbl,
                                    threshold_dist, threshold_idx);
            }
        }
    }

    if (active) {
        constexpr int MAX_STACK_CLASSES = 64;
        int best_class = 0;
        int best_count = -1;
        if (n_classes <= MAX_STACK_CLASSES) {
            int votes[MAX_STACK_CLASSES];
            for (int c = 0; c < n_classes; ++c) {
                votes[c] = 0;
            }
            for (int p = 0; p < k; ++p) {
                const int lbl = scratch_lbl[static_cast<size_t>(p) * static_cast<size_t>(n_test) + q_idx];
                if (lbl >= 0 && lbl < n_classes) {
                    votes[lbl] += 1;
                }
            }
            for (int c = 0; c < n_classes; ++c) {
                if (votes[c] > best_count) {
                    best_count = votes[c];
                    best_class = c;
                }
            }
        } else {
            for (int i = 0; i < k; ++i) {
                const int cls = scratch_lbl[static_cast<size_t>(i) * static_cast<size_t>(n_test) + q_idx];
                int cnt = 0;
                for (int m = 0; m < k; ++m) {
                    if (scratch_lbl[static_cast<size_t>(m) * static_cast<size_t>(n_test) + q_idx] == cls) {
                        cnt += 1;
                    }
                }
                if (cnt > best_count || (cnt == best_count && cls < best_class)) {
                    best_count = cnt;
                    best_class = cls;
                }
            }
        }
        y_pred[q_idx] = best_class;
    }
}

void free_train_buffers(KudannV2Context* ctx) {
    if (ctx == nullptr) return;
    if (ctx->d_x_train_T != nullptr) {
        cudaFree(ctx->d_x_train_T);
        ctx->d_x_train_T = nullptr;
    }
    if (ctx->d_y_train != nullptr) {
        cudaFree(ctx->d_y_train);
        ctx->d_y_train = nullptr;
    }
    ctx->n_train = 0;
    ctx->n_features = 0;
    ctx->n_classes = 0;
}

void free_work_buffers(KudannV2Context* ctx) {
    if (ctx == nullptr) return;
    if (ctx->d_x_test != nullptr) {
        cudaFree(ctx->d_x_test);
        ctx->d_x_test = nullptr;
    }
    if (ctx->d_x_test_T != nullptr) {
        cudaFree(ctx->d_x_test_T);
        ctx->d_x_test_T = nullptr;
    }
    if (ctx->d_y_pred != nullptr) {
        cudaFree(ctx->d_y_pred);
        ctx->d_y_pred = nullptr;
    }
    if (ctx->d_scratch_dist != nullptr) {
        cudaFree(ctx->d_scratch_dist);
        ctx->d_scratch_dist = nullptr;
    }
    if (ctx->d_scratch_idx != nullptr) {
        cudaFree(ctx->d_scratch_idx);
        ctx->d_scratch_idx = nullptr;
    }
    if (ctx->d_scratch_lbl != nullptr) {
        cudaFree(ctx->d_scratch_lbl);
        ctx->d_scratch_lbl = nullptr;
    }
    ctx->cap_x_test_elems = 0;
    ctx->cap_y_pred_elems = 0;
    ctx->cap_scratch_elems = 0;
}

}  // namespace

extern "C" int kudann_v2_fit(
    void** ctx_handle,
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
    if (ctx_handle == nullptr || x_train == nullptr || y_train == nullptr) {
        if (err_buf != nullptr && err_buf_len > 0) {
            snprintf(err_buf, static_cast<size_t>(err_buf_len),
                     "Null pointer passed to kudann_v2_fit");
        }
        return -1;
    }
    if (n_train <= 0 || n_features <= 0 || n_classes <= 0) {
        if (err_buf != nullptr && err_buf_len > 0) {
            snprintf(err_buf, static_cast<size_t>(err_buf_len),
                     "Invalid dimensions in kudann_v2_fit: n_train=%d n_features=%d n_classes=%d",
                     n_train, n_features, n_classes);
        }
        return -1;
    }

    KudannV2Context* ctx = static_cast<KudannV2Context*>(*ctx_handle);
    if (ctx == nullptr) {
        ctx = new KudannV2Context();
        *ctx_handle = ctx;
    } else {
        free_train_buffers(ctx);
    }

    float* d_tmp_train = nullptr;
    const size_t x_train_elems =
        static_cast<size_t>(n_train) * static_cast<size_t>(n_features);
    const size_t x_train_bytes = x_train_elems * sizeof(float);
    const size_t y_train_bytes = static_cast<size_t>(n_train) * sizeof(int);

    CUDA_CHECK(cudaMalloc(&ctx->d_x_train_T, x_train_bytes));
    CUDA_CHECK(cudaMalloc(&ctx->d_y_train, y_train_bytes));
    CUDA_CHECK(cudaMemcpy(ctx->d_y_train, y_train, y_train_bytes, cudaMemcpyHostToDevice));

    if (n_features == 1) {
        CUDA_CHECK(cudaMemcpy(ctx->d_x_train_T, x_train, x_train_bytes, cudaMemcpyHostToDevice));
    } else {
        CUDA_CHECK(cudaMalloc(&d_tmp_train, x_train_bytes));
        CUDA_CHECK(cudaMemcpy(d_tmp_train, x_train, x_train_bytes, cudaMemcpyHostToDevice));

        dim3 block(32, 8);
        dim3 grid((n_features + 31) / 32, (n_train + 31) / 32);
        transpose_row_to_col_kernel<<<grid, block>>>(
            d_tmp_train, ctx->d_x_train_T, n_train, n_features);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaFree(d_tmp_train));
        d_tmp_train = nullptr;
    }

    ctx->n_train = n_train;
    ctx->n_features = n_features;
    ctx->n_classes = n_classes;
    return 0;

cleanup:
    if (d_tmp_train != nullptr) {
        cudaFree(d_tmp_train);
    }
    free_train_buffers(ctx);
    return ret_code;
}

extern "C" int kudann_v2_predict(
    void* ctx_ptr,
    const float* x_test,
    int* y_pred_out,
    int n_test,
    int k,
    int threads_per_block,
    int* tile_n_out,
    int* used_smem_out,
    double* h2d_time_s,
    double* kernel_time_s,
    double* d2h_time_s,
    double* end_to_end_time_s,
    char* err_buf,
    int err_buf_len) {
    int ret_code = 0;
    if (err_buf != nullptr && err_buf_len > 0) {
        err_buf[0] = '\0';
    }

    KudannV2Context* ctx = static_cast<KudannV2Context*>(ctx_ptr);
    if (ctx == nullptr || ctx->d_x_train_T == nullptr || ctx->d_y_train == nullptr) {
        if (err_buf != nullptr && err_buf_len > 0) {
            snprintf(err_buf, static_cast<size_t>(err_buf_len),
                     "Device training cache is not initialized");
        }
        return -1;
    }
    if (x_test == nullptr || y_pred_out == nullptr) {
        if (err_buf != nullptr && err_buf_len > 0) {
            snprintf(err_buf, static_cast<size_t>(err_buf_len),
                     "Null pointer passed to kudann_v2_predict");
        }
        return -1;
    }

    const int n_train = ctx->n_train;
    const int n_features = ctx->n_features;
    const int n_classes = ctx->n_classes;

    if (n_test <= 0 || k <= 0 || k > n_train ||
        threads_per_block < 1 || threads_per_block > 1024) {
        if (err_buf != nullptr && err_buf_len > 0) {
            snprintf(err_buf, static_cast<size_t>(err_buf_len),
                     "Invalid predict parameters: n_train=%d n_test=%d k=%d tpb=%d",
                     n_train, n_test, k, threads_per_block);
        }
        return -1;
    }

    cudaEvent_t ev_e2e_start = nullptr;
    cudaEvent_t ev_e2e_stop = nullptr;
    cudaEvent_t ev_h2d_start = nullptr;
    cudaEvent_t ev_h2d_stop = nullptr;
    cudaEvent_t ev_kernel_start = nullptr;
    cudaEvent_t ev_kernel_stop = nullptr;
    cudaEvent_t ev_d2h_start = nullptr;
    cudaEvent_t ev_d2h_stop = nullptr;

    const size_t x_test_elems =
        static_cast<size_t>(n_test) * static_cast<size_t>(n_features);
    const size_t x_test_bytes = x_test_elems * sizeof(float);
    const size_t y_pred_elems = static_cast<size_t>(n_test);
    const size_t y_pred_bytes = y_pred_elems * sizeof(int);
    int tile_n = 0;
    size_t smem_bytes = 0;

    CUDA_CHECK(cudaEventCreate(&ev_e2e_start));
    CUDA_CHECK(cudaEventCreate(&ev_e2e_stop));
    CUDA_CHECK(cudaEventCreate(&ev_h2d_start));
    CUDA_CHECK(cudaEventCreate(&ev_h2d_stop));
    CUDA_CHECK(cudaEventCreate(&ev_kernel_start));
    CUDA_CHECK(cudaEventCreate(&ev_kernel_stop));
    CUDA_CHECK(cudaEventCreate(&ev_d2h_start));
    CUDA_CHECK(cudaEventCreate(&ev_d2h_stop));

    CUDA_CHECK(cudaEventRecord(ev_e2e_start, 0));

    if (x_test_elems > ctx->cap_x_test_elems) {
        if (ctx->d_x_test != nullptr) {
            CUDA_CHECK(cudaFree(ctx->d_x_test));
            ctx->d_x_test = nullptr;
        }
        if (ctx->d_x_test_T != nullptr) {
            CUDA_CHECK(cudaFree(ctx->d_x_test_T));
            ctx->d_x_test_T = nullptr;
        }
        ctx->cap_x_test_elems = 0;
        CUDA_CHECK(cudaMalloc(&ctx->d_x_test, x_test_bytes));
        CUDA_CHECK(cudaMalloc(&ctx->d_x_test_T, x_test_bytes));
        ctx->cap_x_test_elems = x_test_elems;
    }
    if (y_pred_elems > ctx->cap_y_pred_elems) {
        if (ctx->d_y_pred != nullptr) {
            CUDA_CHECK(cudaFree(ctx->d_y_pred));
            ctx->d_y_pred = nullptr;
        }
        ctx->cap_y_pred_elems = 0;
        CUDA_CHECK(cudaMalloc(&ctx->d_y_pred, y_pred_bytes));
        ctx->cap_y_pred_elems = y_pred_elems;
    }

    if (k > 32) {
        const size_t scratch_elems =
            static_cast<size_t>(k) * static_cast<size_t>(n_test);
        if (scratch_elems > ctx->cap_scratch_elems) {
            if (ctx->d_scratch_dist != nullptr) {
                CUDA_CHECK(cudaFree(ctx->d_scratch_dist));
                ctx->d_scratch_dist = nullptr;
            }
            if (ctx->d_scratch_idx != nullptr) {
                CUDA_CHECK(cudaFree(ctx->d_scratch_idx));
                ctx->d_scratch_idx = nullptr;
            }
            if (ctx->d_scratch_lbl != nullptr) {
                CUDA_CHECK(cudaFree(ctx->d_scratch_lbl));
                ctx->d_scratch_lbl = nullptr;
            }
            ctx->cap_scratch_elems = 0;
            CUDA_CHECK(cudaMalloc(&ctx->d_scratch_dist, scratch_elems * sizeof(float)));
            CUDA_CHECK(cudaMalloc(&ctx->d_scratch_idx, scratch_elems * sizeof(int)));
            CUDA_CHECK(cudaMalloc(&ctx->d_scratch_lbl, scratch_elems * sizeof(int)));
            ctx->cap_scratch_elems = scratch_elems;
        }
    }

    // Dynamically compute tile_n strictly within 48 KiB default shared memory/block.
    {
        int device_id = 0;
        CUDA_CHECK(cudaGetDevice(&device_id));
        int dev_max_smem = 49152;
        CUDA_CHECK(cudaDeviceGetAttribute(&dev_max_smem,
                                          cudaDevAttrMaxSharedMemoryPerBlock,
                                          device_id));
        const int max_smem_bytes = (dev_max_smem < 49152) ? dev_max_smem : 49152;
        const size_t bytes_per_sample =
            (static_cast<size_t>(n_features) + 1ULL) * sizeof(float);
        if (bytes_per_sample <= static_cast<size_t>(max_smem_bytes)) {
            int max_tile_n =
                static_cast<int>(static_cast<size_t>(max_smem_bytes) / bytes_per_sample);
            tile_n = (max_tile_n > 256) ? 256 : max_tile_n;
            if (tile_n >= 32) {
                tile_n = (tile_n / 32) * 32;
            }
            if (tile_n > n_train) {
                tile_n = n_train;
            }
            smem_bytes = static_cast<size_t>(tile_n) * bytes_per_sample;
        }
    }
    if (tile_n_out != nullptr) *tile_n_out = tile_n;
    if (used_smem_out != nullptr) *used_smem_out = static_cast<int>(smem_bytes);

    CUDA_CHECK(cudaEventRecord(ev_h2d_start, 0));
    CUDA_CHECK(cudaMemcpy(ctx->d_x_test, x_test, x_test_bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaEventRecord(ev_h2d_stop, 0));
    CUDA_CHECK(cudaEventSynchronize(ev_h2d_stop));

    {
        const int grid_size = (n_test + threads_per_block - 1) / threads_per_block;
        CUDA_CHECK(cudaEventRecord(ev_kernel_start, 0));

        if (n_features == 1) {
            CUDA_CHECK(cudaMemcpy(ctx->d_x_test_T, ctx->d_x_test, x_test_bytes,
                                  cudaMemcpyDeviceToDevice));
        } else {
            dim3 t_block(32, 8);
            dim3 t_grid((n_features + 31) / 32, (n_test + 31) / 32);
            transpose_row_to_col_kernel<<<t_grid, t_block>>>(
                ctx->d_x_test, ctx->d_x_test_T, n_test, n_features);
            CUDA_CHECK(cudaGetLastError());
        }

        const bool use_smem = (tile_n > 0);
        if (k == 1) {
            if (use_smem) {
                kudann_v2_topk_kernel<1, true><<<grid_size, threads_per_block, smem_bytes>>>(
                    ctx->d_x_train_T, ctx->d_y_train, ctx->d_x_test_T, ctx->d_y_pred,
                    n_train, n_test, n_features, n_classes, k, tile_n);
            } else {
                kudann_v2_topk_kernel<1, false><<<grid_size, threads_per_block, 0>>>(
                    ctx->d_x_train_T, ctx->d_y_train, ctx->d_x_test_T, ctx->d_y_pred,
                    n_train, n_test, n_features, n_classes, k, 0);
            }
        } else if (k <= 4) {
            if (use_smem) {
                kudann_v2_topk_kernel<4, true><<<grid_size, threads_per_block, smem_bytes>>>(
                    ctx->d_x_train_T, ctx->d_y_train, ctx->d_x_test_T, ctx->d_y_pred,
                    n_train, n_test, n_features, n_classes, k, tile_n);
            } else {
                kudann_v2_topk_kernel<4, false><<<grid_size, threads_per_block, 0>>>(
                    ctx->d_x_train_T, ctx->d_y_train, ctx->d_x_test_T, ctx->d_y_pred,
                    n_train, n_test, n_features, n_classes, k, 0);
            }
        } else if (k <= 8) {
            if (use_smem) {
                kudann_v2_topk_kernel<8, true><<<grid_size, threads_per_block, smem_bytes>>>(
                    ctx->d_x_train_T, ctx->d_y_train, ctx->d_x_test_T, ctx->d_y_pred,
                    n_train, n_test, n_features, n_classes, k, tile_n);
            } else {
                kudann_v2_topk_kernel<8, false><<<grid_size, threads_per_block, 0>>>(
                    ctx->d_x_train_T, ctx->d_y_train, ctx->d_x_test_T, ctx->d_y_pred,
                    n_train, n_test, n_features, n_classes, k, 0);
            }
        } else if (k <= 16) {
            if (use_smem) {
                kudann_v2_topk_kernel<16, true><<<grid_size, threads_per_block, smem_bytes>>>(
                    ctx->d_x_train_T, ctx->d_y_train, ctx->d_x_test_T, ctx->d_y_pred,
                    n_train, n_test, n_features, n_classes, k, tile_n);
            } else {
                kudann_v2_topk_kernel<16, false><<<grid_size, threads_per_block, 0>>>(
                    ctx->d_x_train_T, ctx->d_y_train, ctx->d_x_test_T, ctx->d_y_pred,
                    n_train, n_test, n_features, n_classes, k, 0);
            }
        } else if (k <= 32) {
            if (use_smem) {
                kudann_v2_topk_kernel<32, true><<<grid_size, threads_per_block, smem_bytes>>>(
                    ctx->d_x_train_T, ctx->d_y_train, ctx->d_x_test_T, ctx->d_y_pred,
                    n_train, n_test, n_features, n_classes, k, tile_n);
            } else {
                kudann_v2_topk_kernel<32, false><<<grid_size, threads_per_block, 0>>>(
                    ctx->d_x_train_T, ctx->d_y_train, ctx->d_x_test_T, ctx->d_y_pred,
                    n_train, n_test, n_features, n_classes, k, 0);
            }
        } else {
            if (use_smem) {
                kudann_v2_topk_scratch_kernel<true><<<grid_size, threads_per_block, smem_bytes>>>(
                    ctx->d_x_train_T, ctx->d_y_train, ctx->d_x_test_T, ctx->d_y_pred,
                    ctx->d_scratch_dist, ctx->d_scratch_idx, ctx->d_scratch_lbl,
                    n_train, n_test, n_features, n_classes, k, tile_n);
            } else {
                kudann_v2_topk_scratch_kernel<false><<<grid_size, threads_per_block, 0>>>(
                    ctx->d_x_train_T, ctx->d_y_train, ctx->d_x_test_T, ctx->d_y_pred,
                    ctx->d_scratch_dist, ctx->d_scratch_idx, ctx->d_scratch_lbl,
                    n_train, n_test, n_features, n_classes, k, 0);
            }
        }

        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaEventRecord(ev_kernel_stop, 0));
        CUDA_CHECK(cudaEventSynchronize(ev_kernel_stop));
        CUDA_CHECK(cudaDeviceSynchronize());
    }

    CUDA_CHECK(cudaEventRecord(ev_d2h_start, 0));
    CUDA_CHECK(cudaMemcpy(y_pred_out, ctx->d_y_pred, y_pred_bytes, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaEventRecord(ev_d2h_stop, 0));
    CUDA_CHECK(cudaEventSynchronize(ev_d2h_stop));

    CUDA_CHECK(cudaEventRecord(ev_e2e_stop, 0));
    CUDA_CHECK(cudaEventSynchronize(ev_e2e_stop));

    {
        float h2d_ms = 0.0f;
        float kernel_ms = 0.0f;
        float d2h_ms = 0.0f;
        float e2e_ms = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&h2d_ms, ev_h2d_start, ev_h2d_stop));
        CUDA_CHECK(cudaEventElapsedTime(&kernel_ms, ev_kernel_start, ev_kernel_stop));
        CUDA_CHECK(cudaEventElapsedTime(&d2h_ms, ev_d2h_start, ev_d2h_stop));
        CUDA_CHECK(cudaEventElapsedTime(&e2e_ms, ev_e2e_start, ev_e2e_stop));

        if (h2d_time_s != nullptr) *h2d_time_s = static_cast<double>(h2d_ms) / 1000.0;
        if (kernel_time_s != nullptr) *kernel_time_s = static_cast<double>(kernel_ms) / 1000.0;
        if (d2h_time_s != nullptr) *d2h_time_s = static_cast<double>(d2h_ms) / 1000.0;
        if (end_to_end_time_s != nullptr) *end_to_end_time_s = static_cast<double>(e2e_ms) / 1000.0;
    }

cleanup:
    if (ev_e2e_start != nullptr) cudaEventDestroy(ev_e2e_start);
    if (ev_e2e_stop != nullptr) cudaEventDestroy(ev_e2e_stop);
    if (ev_h2d_start != nullptr) cudaEventDestroy(ev_h2d_start);
    if (ev_h2d_stop != nullptr) cudaEventDestroy(ev_h2d_stop);
    if (ev_kernel_start != nullptr) cudaEventDestroy(ev_kernel_start);
    if (ev_kernel_stop != nullptr) cudaEventDestroy(ev_kernel_stop);
    if (ev_d2h_start != nullptr) cudaEventDestroy(ev_d2h_start);
    if (ev_d2h_stop != nullptr) cudaEventDestroy(ev_d2h_stop);
    return ret_code;
}

extern "C" void kudann_v2_destroy(void* ctx_ptr) {
    if (ctx_ptr == nullptr) return;
    KudannV2Context* ctx = static_cast<KudannV2Context*>(ctx_ptr);
    free_work_buffers(ctx);
    free_train_buffers(ctx);
    delete ctx;
}
