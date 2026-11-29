#include <cuda_runtime.h>
#include <float.h>
#include <limits.h>
#include <math.h>
#include <stddef.h>
#include <stdio.h>

namespace {

constexpr int SMEM_QUERY_CAP = 2048;  // 8 KiB
constexpr int SMEM_VOTE_CAP = 1024;   // 4 KiB
constexpr int MAX_WARPS = 32;         // 1024 threads / 32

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

struct KudannV3TrainCache {
    float* d_x_train_T = nullptr;
    int* d_y_train = nullptr;
    int n_train = 0;
    int n_features = 0;
    int n_classes = 0;
};

__device__ __forceinline__ bool is_better_dist_idx(
    float d1, int i1, float d2, int i2) {
    return (d1 < d2) || (d1 == d2 && i1 < i2);
}

__device__ __forceinline__ bool is_strictly_after_cutoff(
    float d, int idx, float cut_d, int cut_idx) {
    return (d > cut_d) || (d == cut_d && idx > cut_idx);
}

__device__ __forceinline__ bool is_better_vote(
    int cnt1, int cls1, int cnt2, int cls2) {
    return (cnt1 > cnt2) || (cnt1 == cnt2 && cls1 < cls2);
}

__device__ void block_min_reduce(
    float my_d,
    int my_i,
    int tid,
    int warp_id,
    int lane_id,
    int num_warps,
    int active_lanes,
    unsigned int warp_mask,
    float* s_warp_d,
    int* s_warp_i,
    int* s_warp_t,
    float* s_win_d,
    int* s_win_i,
    int* s_win_t) {
    float best_d = my_d;
    int best_i = my_i;
    int best_t = tid;

    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        if (offset < active_lanes) {
            float other_d = __shfl_down_sync(warp_mask, best_d, offset);
            int other_i = __shfl_down_sync(warp_mask, best_i, offset);
            int other_t = __shfl_down_sync(warp_mask, best_t, offset);
            if (lane_id + offset < active_lanes) {
                if (is_better_dist_idx(other_d, other_i, best_d, best_i)) {
                    best_d = other_d;
                    best_i = other_i;
                    best_t = other_t;
                }
            }
        }
    }

    if (num_warps > 1) {
        if (lane_id == 0) {
            s_warp_d[warp_id] = best_d;
            s_warp_i[warp_id] = best_i;
            s_warp_t[warp_id] = best_t;
        }
        __syncthreads();

        if (warp_id == 0) {
            if (lane_id < num_warps) {
                best_d = s_warp_d[lane_id];
                best_i = s_warp_i[lane_id];
                best_t = s_warp_t[lane_id];
            } else {
                best_d = INFINITY;
                best_i = INT_MAX;
                best_t = -1;
            }
            #pragma unroll
            for (int offset = 16; offset > 0; offset >>= 1) {
                float other_d = __shfl_down_sync(0xFFFFFFFFu, best_d, offset);
                int other_i = __shfl_down_sync(0xFFFFFFFFu, best_i, offset);
                int other_t = __shfl_down_sync(0xFFFFFFFFu, best_t, offset);
                if (is_better_dist_idx(other_d, other_i, best_d, best_i)) {
                    best_d = other_d;
                    best_i = other_i;
                    best_t = other_t;
                }
            }
        }
    }

    if (tid == 0) {
        *s_win_d = best_d;
        *s_win_i = best_i;
        *s_win_t = best_t;
    }
    __syncthreads();
}

__device__ int block_argmax_vote(
    int my_cnt,
    int my_cls,
    int tid,
    int warp_id,
    int lane_id,
    int num_warps,
    int active_lanes,
    unsigned int warp_mask,
    int* s_warp_cnt,
    int* s_warp_cls,
    int* s_win_cls) {
    int best_cnt = my_cnt;
    int best_cls = my_cls;

    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        if (offset < active_lanes) {
            int other_cnt = __shfl_down_sync(warp_mask, best_cnt, offset);
            int other_cls = __shfl_down_sync(warp_mask, best_cls, offset);
            if (lane_id + offset < active_lanes) {
                if (is_better_vote(other_cnt, other_cls, best_cnt, best_cls)) {
                    best_cnt = other_cnt;
                    best_cls = other_cls;
                }
            }
        }
    }

    if (num_warps > 1) {
        if (lane_id == 0) {
            s_warp_cnt[warp_id] = best_cnt;
            s_warp_cls[warp_id] = best_cls;
        }
        __syncthreads();

        if (warp_id == 0) {
            if (lane_id < num_warps) {
                best_cnt = s_warp_cnt[lane_id];
                best_cls = s_warp_cls[lane_id];
            } else {
                best_cnt = -1;
                best_cls = 0;
            }
            #pragma unroll
            for (int offset = 16; offset > 0; offset >>= 1) {
                int other_cnt = __shfl_down_sync(0xFFFFFFFFu, best_cnt, offset);
                int other_cls = __shfl_down_sync(0xFFFFFFFFu, best_cls, offset);
                if (is_better_vote(other_cnt, other_cls, best_cnt, best_cls)) {
                    best_cnt = other_cnt;
                    best_cls = other_cls;
                }
            }
        }
    }

    if (tid == 0) {
        *s_win_cls = best_cls;
    }
    __syncthreads();
    return *s_win_cls;
}

template <int B>
__global__ void kudann_v3_kernel(
    const float* __restrict__ x_train_T,
    const int* __restrict__ y_train,
    const float* __restrict__ x_test,
    int* __restrict__ y_pred,
    int* __restrict__ topk_labels_scratch,
    int n_train,
    int n_test,
    int n_features,
    int n_classes,
    int k) {
    const int q = static_cast<int>(blockIdx.x);
    if (q >= n_test) {
        return;
    }

    const int tid = static_cast<int>(threadIdx.x);
    const int bdim = static_cast<int>(blockDim.x);
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    const int num_warps = (bdim + 31) >> 5;
    const int warp_start = warp_id << 5;
    const int rem = bdim - warp_start;
    const int active_lanes = (rem < 32) ? rem : 32;
    const unsigned int warp_mask =
        (active_lanes == 32) ? 0xFFFFFFFFu : ((1u << active_lanes) - 1u);

    __shared__ float s_query[SMEM_QUERY_CAP];
    __shared__ float s_warp_d[MAX_WARPS];
    __shared__ int s_warp_i[MAX_WARPS];
    __shared__ int s_warp_t[MAX_WARPS];
    __shared__ float s_win_d;
    __shared__ int s_win_i;
    __shared__ int s_win_t;
    __shared__ float s_cutoff_d;
    __shared__ int s_cutoff_i;
    __shared__ int s_votes[SMEM_VOTE_CAP];

    const float* te_row =
        x_test + static_cast<size_t>(q) * static_cast<size_t>(n_features);
    const bool use_smem_query = (n_features <= SMEM_QUERY_CAP);
    if (use_smem_query) {
        for (int d = tid; d < n_features; d += bdim) {
            s_query[d] = te_row[d];
        }
    }

    const bool use_smem_votes = (k > 1) && (n_classes <= SMEM_VOTE_CAP);
    if (use_smem_votes) {
        for (int c = tid; c < n_classes; c += bdim) {
            s_votes[c] = 0;
        }
    }

    if (tid == 0) {
        s_cutoff_d = -1.0f;
        s_cutoff_i = -1;
    }
    __syncthreads();

    int* q_scratch = (topk_labels_scratch != nullptr)
                         ? (topk_labels_scratch +
                            static_cast<size_t>(q) * static_cast<size_t>(k))
                         : nullptr;

    int extracted = 0;
    while (extracted < k) {
        float local_d[B];
        int local_i[B];

        #pragma unroll
        for (int m = 0; m < B; ++m) {
            local_d[m] = INFINITY;
            local_i[m] = INT_MAX;
        }

        const float cut_d = s_cutoff_d;
        const int cut_i = s_cutoff_i;
        const bool check_cutoff = (extracted > 0);

        for (int j = tid; j < n_train; j += bdim) {
            float sum = 0.0f;
            if (use_smem_query) {
                #pragma unroll 4
                for (int d = 0; d < n_features; ++d) {
                    float tr_val = x_train_T[static_cast<size_t>(d) *
                                                 static_cast<size_t>(n_train) +
                                             static_cast<size_t>(j)];
                    float diff = s_query[d] - tr_val;
                    sum += diff * diff;
                }
            } else {
                #pragma unroll 4
                for (int d = 0; d < n_features; ++d) {
                    float tr_val = x_train_T[static_cast<size_t>(d) *
                                                 static_cast<size_t>(n_train) +
                                             static_cast<size_t>(j)];
                    float diff = te_row[d] - tr_val;
                    sum += diff * diff;
                }
            }

            if (check_cutoff && !is_strictly_after_cutoff(sum, j, cut_d, cut_i)) {
                continue;
            }

            if (is_better_dist_idx(sum, j, local_d[B - 1], local_i[B - 1])) {
                local_d[B - 1] = sum;
                local_i[B - 1] = j;
                #pragma unroll
                for (int m = B - 1; m > 0; --m) {
                    if (is_better_dist_idx(local_d[m], local_i[m],
                                           local_d[m - 1], local_i[m - 1])) {
                        float td = local_d[m - 1];
                        int ti = local_i[m - 1];
                        local_d[m - 1] = local_d[m];
                        local_i[m - 1] = local_i[m];
                        local_d[m] = td;
                        local_i[m] = ti;
                    }
                }
            }
        }

        const int rem_k = k - extracted;
        const int take = (rem_k < B) ? rem_k : B;

        for (int r = 0; r < take; ++r) {
            block_min_reduce(
                local_d[0],
                local_i[0],
                tid,
                warp_id,
                lane_id,
                num_warps,
                active_lanes,
                warp_mask,
                s_warp_d,
                s_warp_i,
                s_warp_t,
                &s_win_d,
                &s_win_i,
                &s_win_t);

            if (tid == 0) {
                const int lbl = y_train[s_win_i];
                if (k == 1) {
                    y_pred[q] = lbl;
                } else if (use_smem_votes) {
                    if (lbl >= 0 && lbl < n_classes) {
                        s_votes[lbl] += 1;
                    }
                } else if (q_scratch != nullptr) {
                    q_scratch[extracted + r] = lbl;
                }
                if (r == take - 1) {
                    s_cutoff_d = s_win_d;
                    s_cutoff_i = s_win_i;
                }
            }

            if (tid == s_win_t) {
                #pragma unroll
                for (int m = 0; m < B - 1; ++m) {
                    local_d[m] = local_d[m + 1];
                    local_i[m] = local_i[m + 1];
                }
                local_d[B - 1] = INFINITY;
                local_i[B - 1] = INT_MAX;
            }
            __syncthreads();
        }

        extracted += take;
    }

    if (k == 1) {
        return;
    }

    if (use_smem_votes) {
        int my_best_cnt = -1;
        int my_best_cls = 0;
        for (int c = tid; c < n_classes; c += bdim) {
            int cnt = s_votes[c];
            if (is_better_vote(cnt, c, my_best_cnt, my_best_cls)) {
                my_best_cnt = cnt;
                my_best_cls = c;
            }
        }
        int winner = block_argmax_vote(
            my_best_cnt,
            my_best_cls,
            tid,
            warp_id,
            lane_id,
            num_warps,
            active_lanes,
            warp_mask,
            s_warp_i,
            s_warp_t,
            &s_win_i);
        if (tid == 0) {
            y_pred[q] = winner;
        }
    } else if (q_scratch != nullptr) {
        int my_best_cnt = -1;
        int my_best_cls = 0;
        for (int r = tid; r < k; r += bdim) {
            int c = q_scratch[r];
            int cnt = 0;
            for (int j = 0; j < k; ++j) {
                if (q_scratch[j] == c) {
                    ++cnt;
                }
            }
            if (is_better_vote(cnt, c, my_best_cnt, my_best_cls)) {
                my_best_cnt = cnt;
                my_best_cls = c;
            }
        }
        int winner = block_argmax_vote(
            my_best_cnt,
            my_best_cls,
            tid,
            warp_id,
            lane_id,
            num_warps,
            active_lanes,
            warp_mask,
            s_warp_i,
            s_warp_t,
            &s_win_i);
        if (tid == 0) {
            y_pred[q] = winner;
        }
    }
}

}  // namespace

extern "C" int kudann_v3_upload_train(
    const float* x_train_T,
    const int* y_train,
    int n_train,
    int n_features,
    int n_classes,
    void** handle_out,
    char* err_buf,
    int err_buf_len) {
    int ret_code = 0;
    if (err_buf != nullptr && err_buf_len > 0) {
        err_buf[0] = '\0';
    }
    if (handle_out == nullptr) {
        if (err_buf != nullptr && err_buf_len > 0) {
            snprintf(err_buf, static_cast<size_t>(err_buf_len),
                     "Null handle_out passed to kudann_v3_upload_train");
        }
        return -1;
    }
    *handle_out = nullptr;

    if (x_train_T == nullptr || y_train == nullptr) {
        if (err_buf != nullptr && err_buf_len > 0) {
            snprintf(err_buf, static_cast<size_t>(err_buf_len),
                     "Null data pointer passed to kudann_v3_upload_train");
        }
        return -1;
    }
    if (n_train <= 0 || n_features <= 0 || n_classes <= 0) {
        if (err_buf != nullptr && err_buf_len > 0) {
            snprintf(err_buf, static_cast<size_t>(err_buf_len),
                     "Invalid dimensions: n_train=%d n_features=%d n_classes=%d",
                     n_train, n_features, n_classes);
        }
        return -1;
    }

    KudannV3TrainCache* cache = new KudannV3TrainCache();
    cache->n_train = n_train;
    cache->n_features = n_features;
    cache->n_classes = n_classes;

    const size_t x_bytes =
        static_cast<size_t>(n_train) * static_cast<size_t>(n_features) * sizeof(float);
    const size_t y_bytes = static_cast<size_t>(n_train) * sizeof(int);

    CUDA_CHECK(cudaMalloc(&cache->d_x_train_T, x_bytes));
    CUDA_CHECK(cudaMalloc(&cache->d_y_train, y_bytes));
    CUDA_CHECK(cudaMemcpy(cache->d_x_train_T, x_train_T, x_bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(cache->d_y_train, y_train, y_bytes, cudaMemcpyHostToDevice));

    *handle_out = static_cast<void*>(cache);
    return 0;

cleanup:
    if (cache != nullptr) {
        if (cache->d_x_train_T != nullptr) cudaFree(cache->d_x_train_T);
        if (cache->d_y_train != nullptr) cudaFree(cache->d_y_train);
        delete cache;
    }
    return ret_code;
}

extern "C" void kudann_v3_free_train(void* handle) {
    if (handle == nullptr) {
        return;
    }
    KudannV3TrainCache* cache = static_cast<KudannV3TrainCache*>(handle);
    if (cache->d_x_train_T != nullptr) {
        cudaFree(cache->d_x_train_T);
        cache->d_x_train_T = nullptr;
    }
    if (cache->d_y_train != nullptr) {
        cudaFree(cache->d_y_train);
        cache->d_y_train = nullptr;
    }
    delete cache;
}

extern "C" int kudann_v3_predict_cached(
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
    char* err_buf,
    int err_buf_len) {
    int ret_code = 0;
    if (err_buf != nullptr && err_buf_len > 0) {
        err_buf[0] = '\0';
    }

    if (handle == nullptr || x_test == nullptr || y_pred_out == nullptr) {
        if (err_buf != nullptr && err_buf_len > 0) {
            snprintf(err_buf, static_cast<size_t>(err_buf_len),
                     "Null pointer passed to kudann_v3_predict_cached");
        }
        return -1;
    }

    const KudannV3TrainCache* cache = static_cast<const KudannV3TrainCache*>(handle);
    if (cache->d_x_train_T == nullptr || cache->d_y_train == nullptr) {
        if (err_buf != nullptr && err_buf_len > 0) {
            snprintf(err_buf, static_cast<size_t>(err_buf_len),
                     "Device training cache is empty");
        }
        return -1;
    }

    if (n_test <= 0 || k <= 0 || k > cache->n_train ||
        threads_per_block <= 0 || threads_per_block > 1024) {
        if (err_buf != nullptr && err_buf_len > 0) {
            snprintf(err_buf, static_cast<size_t>(err_buf_len),
                     "Invalid predict arguments: n_test=%d k=%d n_train=%d tpb=%d",
                     n_test, k, cache->n_train, threads_per_block);
        }
        return -1;
    }

    float* d_x_test = nullptr;
    int* d_y_pred = nullptr;
    int* d_topk_scratch = nullptr;

    cudaEvent_t ev_e2e_start = nullptr;
    cudaEvent_t ev_e2e_stop = nullptr;
    cudaEvent_t ev_h2d_start = nullptr;
    cudaEvent_t ev_h2d_stop = nullptr;
    cudaEvent_t ev_kernel_start = nullptr;
    cudaEvent_t ev_kernel_stop = nullptr;
    cudaEvent_t ev_d2h_start = nullptr;
    cudaEvent_t ev_d2h_stop = nullptr;

    const size_t x_test_bytes =
        static_cast<size_t>(n_test) * static_cast<size_t>(cache->n_features) * sizeof(float);
    const size_t y_pred_bytes = static_cast<size_t>(n_test) * sizeof(int);
    const bool need_scratch = (k > 1) && (cache->n_classes > SMEM_VOTE_CAP);

    CUDA_CHECK(cudaEventCreate(&ev_e2e_start));
    CUDA_CHECK(cudaEventCreate(&ev_e2e_stop));
    CUDA_CHECK(cudaEventCreate(&ev_h2d_start));
    CUDA_CHECK(cudaEventCreate(&ev_h2d_stop));
    CUDA_CHECK(cudaEventCreate(&ev_kernel_start));
    CUDA_CHECK(cudaEventCreate(&ev_kernel_stop));
    CUDA_CHECK(cudaEventCreate(&ev_d2h_start));
    CUDA_CHECK(cudaEventCreate(&ev_d2h_stop));

    CUDA_CHECK(cudaEventRecord(ev_e2e_start, 0));

    CUDA_CHECK(cudaMalloc(&d_x_test, x_test_bytes));
    CUDA_CHECK(cudaMalloc(&d_y_pred, y_pred_bytes));
    if (need_scratch) {
        const size_t scratch_bytes =
            static_cast<size_t>(n_test) * static_cast<size_t>(k) * sizeof(int);
        CUDA_CHECK(cudaMalloc(&d_topk_scratch, scratch_bytes));
    }

    CUDA_CHECK(cudaEventRecord(ev_h2d_start, 0));
    CUDA_CHECK(cudaMemcpy(d_x_test, x_test, x_test_bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaEventRecord(ev_h2d_stop, 0));
    CUDA_CHECK(cudaEventSynchronize(ev_h2d_stop));

    CUDA_CHECK(cudaEventRecord(ev_kernel_start, 0));
    if (k == 1) {
        kudann_v3_kernel<1><<<n_test, threads_per_block>>>(
            cache->d_x_train_T,
            cache->d_y_train,
            d_x_test,
            d_y_pred,
            d_topk_scratch,
            cache->n_train,
            n_test,
            cache->n_features,
            cache->n_classes,
            k);
    } else if (k <= 8) {
        kudann_v3_kernel<8><<<n_test, threads_per_block>>>(
            cache->d_x_train_T,
            cache->d_y_train,
            d_x_test,
            d_y_pred,
            d_topk_scratch,
            cache->n_train,
            n_test,
            cache->n_features,
            cache->n_classes,
            k);
    } else {
        kudann_v3_kernel<16><<<n_test, threads_per_block>>>(
            cache->d_x_train_T,
            cache->d_y_train,
            d_x_test,
            d_y_pred,
            d_topk_scratch,
            cache->n_train,
            n_test,
            cache->n_features,
            cache->n_classes,
            k);
    }
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaEventRecord(ev_kernel_stop, 0));
    CUDA_CHECK(cudaEventSynchronize(ev_kernel_stop));
    CUDA_CHECK(cudaDeviceSynchronize());

    CUDA_CHECK(cudaEventRecord(ev_d2h_start, 0));
    CUDA_CHECK(cudaMemcpy(y_pred_out, d_y_pred, y_pred_bytes, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaEventRecord(ev_d2h_stop, 0));
    CUDA_CHECK(cudaEventSynchronize(ev_d2h_stop));

    CUDA_CHECK(cudaFree(d_x_test));
    d_x_test = nullptr;
    CUDA_CHECK(cudaFree(d_y_pred));
    d_y_pred = nullptr;
    if (d_topk_scratch != nullptr) {
        CUDA_CHECK(cudaFree(d_topk_scratch));
        d_topk_scratch = nullptr;
    }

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
    if (d_x_test != nullptr) cudaFree(d_x_test);
    if (d_y_pred != nullptr) cudaFree(d_y_pred);
    if (d_topk_scratch != nullptr) cudaFree(d_topk_scratch);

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
