#include <cuda_runtime.h>
#include <stddef.h>
#include <stdio.h>

namespace {

constexpr int kFastTopKMax = 32;
constexpr int kFastVotesMax = 64;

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

struct KudaNNOptV1Handle {
    float* d_x_train = nullptr;
    int* d_y_train = nullptr;
    int n_train = 0;
    int n_features = 0;
    int n_classes = 0;

    float* d_x_test = nullptr;
    int* d_y_pred = nullptr;
    int test_capacity = 0;

    float* d_scratch_dists = nullptr;
    int* d_scratch_indices = nullptr;
    size_t scratch_capacity = 0;
};

__device__ __forceinline__ bool is_worse(float d_a, int idx_a, float d_b, int idx_b) {
    return (d_a > d_b) || (d_a == d_b && idx_a > idx_b);
}

__device__ __forceinline__ float squared_euclidean(
    const float* __restrict__ te_row,
    const float* __restrict__ tr_row,
    int n_features) {
    float sum = 0.0f;
    for (int d = 0; d < n_features; ++d) {
        float diff = te_row[d] - tr_row[d];
        sum += diff * diff;
    }
    return sum;
}

__global__ void kudann_opt_v1_k1_kernel(
    const float* __restrict__ x_train,
    const int* __restrict__ y_train,
    const float* __restrict__ x_test,
    int* __restrict__ y_pred,
    int n_train,
    int n_test,
    int n_features) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_test) {
        return;
    }

    const float* te_row =
        x_test + static_cast<size_t>(idx) * static_cast<size_t>(n_features);

    float best_dist = squared_euclidean(te_row, x_train, n_features);
    int best_idx = 0;

    for (int j = 1; j < n_train; ++j) {
        const float* tr_row =
            x_train + static_cast<size_t>(j) * static_cast<size_t>(n_features);
        const float dist = squared_euclidean(te_row, tr_row, n_features);
        if (dist < best_dist) {
            best_dist = dist;
            best_idx = j;
        }
    }

    y_pred[idx] = y_train[best_idx];
}

__global__ void kudann_opt_v1_fast_topk_kernel(
    const float* __restrict__ x_train,
    const int* __restrict__ y_train,
    const float* __restrict__ x_test,
    int* __restrict__ y_pred,
    int n_train,
    int n_test,
    int n_features,
    int n_classes,
    int k) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_test) {
        return;
    }

    float heap_dist[kFastTopKMax];
    int heap_idx[kFastTopKMax];

    const float* te_row =
        x_test + static_cast<size_t>(idx) * static_cast<size_t>(n_features);

    // Build max-heap of first k elements ordered by (dist, train_idx).
    for (int j = 0; j < k; ++j) {
        const float* tr_row =
            x_train + static_cast<size_t>(j) * static_cast<size_t>(n_features);
        const float dist = squared_euclidean(te_row, tr_row, n_features);

        int pos = j;
        while (pos > 0) {
            const int parent = (pos - 1) >> 1;
            if (is_worse(dist, j, heap_dist[parent], heap_idx[parent])) {
                heap_dist[pos] = heap_dist[parent];
                heap_idx[pos] = heap_idx[parent];
                pos = parent;
            } else {
                break;
            }
        }
        heap_dist[pos] = dist;
        heap_idx[pos] = j;
    }

    // Stream remaining training samples; strict '<' preserves smaller train_idx on ties
    // because j is strictly larger than all indices already in the heap.
    for (int j = k; j < n_train; ++j) {
        const float* tr_row =
            x_train + static_cast<size_t>(j) * static_cast<size_t>(n_features);
        const float dist = squared_euclidean(te_row, tr_row, n_features);

        if (dist < heap_dist[0]) {
            int pos = 0;
            while (true) {
                const int left = (pos << 1) + 1;
                if (left >= k) {
                    break;
                }
                int worst_child = left;
                const int right = left + 1;
                if (right < k &&
                    is_worse(heap_dist[right], heap_idx[right],
                             heap_dist[left], heap_idx[left])) {
                    worst_child = right;
                }
                if (is_worse(heap_dist[worst_child], heap_idx[worst_child], dist, j)) {
                    heap_dist[pos] = heap_dist[worst_child];
                    heap_idx[pos] = heap_idx[worst_child];
                    pos = worst_child;
                } else {
                    break;
                }
            }
            heap_dist[pos] = dist;
            heap_idx[pos] = j;
        }
    }

    int best_class = 0;
    int best_count = -1;
    if (n_classes <= kFastVotesMax) {
        int votes[kFastVotesMax];
        for (int c = 0; c < n_classes; ++c) {
            votes[c] = 0;
        }
        for (int i = 0; i < k; ++i) {
            const int lbl = y_train[heap_idx[i]];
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
            const int lbl_i = y_train[heap_idx[i]];
            if (lbl_i < 0 || lbl_i >= n_classes) {
                continue;
            }
            int cnt = 0;
            for (int j = 0; j < k; ++j) {
                if (y_train[heap_idx[j]] == lbl_i) {
                    cnt += 1;
                }
            }
            if (cnt > best_count || (cnt == best_count && lbl_i < best_class)) {
                best_count = cnt;
                best_class = lbl_i;
            }
        }
    }

    y_pred[idx] = best_class;
}

__global__ void kudann_opt_v1_scratch_topk_kernel(
    const float* __restrict__ x_train,
    const int* __restrict__ y_train,
    const float* __restrict__ x_test,
    int* __restrict__ y_pred,
    float* __restrict__ scratch_dists,
    int* __restrict__ scratch_indices,
    int n_train,
    int n_test,
    int n_features,
    int n_classes,
    int k) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_test) {
        return;
    }

    const size_t stride = static_cast<size_t>(n_test);
    const size_t col = static_cast<size_t>(idx);
    const float* te_row =
        x_test + col * static_cast<size_t>(n_features);

    // Coalesced global scratch layout: element `pos` for query `idx` is at `pos * n_test + idx`.
    for (int j = 0; j < k; ++j) {
        const float* tr_row =
            x_train + static_cast<size_t>(j) * static_cast<size_t>(n_features);
        const float dist = squared_euclidean(te_row, tr_row, n_features);

        int pos = j;
        while (pos > 0) {
            const int parent = (pos - 1) >> 1;
            const size_t parent_off = static_cast<size_t>(parent) * stride + col;
            const float p_dist = scratch_dists[parent_off];
            const int p_idx = scratch_indices[parent_off];
            if (is_worse(dist, j, p_dist, p_idx)) {
                const size_t pos_off = static_cast<size_t>(pos) * stride + col;
                scratch_dists[pos_off] = p_dist;
                scratch_indices[pos_off] = p_idx;
                pos = parent;
            } else {
                break;
            }
        }
        const size_t final_off = static_cast<size_t>(pos) * stride + col;
        scratch_dists[final_off] = dist;
        scratch_indices[final_off] = j;
    }

    for (int j = k; j < n_train; ++j) {
        const float* tr_row =
            x_train + static_cast<size_t>(j) * static_cast<size_t>(n_features);
        const float dist = squared_euclidean(te_row, tr_row, n_features);

        if (dist < scratch_dists[col]) {
            int pos = 0;
            while (true) {
                const int left = (pos << 1) + 1;
                if (left >= k) {
                    break;
                }
                int worst_child = left;
                const size_t left_off = static_cast<size_t>(left) * stride + col;
                float worst_dist = scratch_dists[left_off];
                int worst_idx = scratch_indices[left_off];

                const int right = left + 1;
                if (right < k) {
                    const size_t right_off = static_cast<size_t>(right) * stride + col;
                    const float r_dist = scratch_dists[right_off];
                    const int r_idx = scratch_indices[right_off];
                    if (is_worse(r_dist, r_idx, worst_dist, worst_idx)) {
                        worst_child = right;
                        worst_dist = r_dist;
                        worst_idx = r_idx;
                    }
                }
                if (is_worse(worst_dist, worst_idx, dist, j)) {
                    const size_t pos_off = static_cast<size_t>(pos) * stride + col;
                    scratch_dists[pos_off] = worst_dist;
                    scratch_indices[pos_off] = worst_idx;
                    pos = worst_child;
                } else {
                    break;
                }
            }
            const size_t final_off = static_cast<size_t>(pos) * stride + col;
            scratch_dists[final_off] = dist;
            scratch_indices[final_off] = j;
        }
    }

    int best_class = 0;
    int best_count = -1;
    if (n_classes <= kFastVotesMax) {
        int votes[kFastVotesMax];
        for (int c = 0; c < n_classes; ++c) {
            votes[c] = 0;
        }
        for (int i = 0; i < k; ++i) {
            const int train_idx = scratch_indices[static_cast<size_t>(i) * stride + col];
            const int lbl = y_train[train_idx];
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
            const int lbl_i =
                y_train[scratch_indices[static_cast<size_t>(i) * stride + col]];
            if (lbl_i < 0 || lbl_i >= n_classes) {
                continue;
            }
            int cnt = 0;
            for (int j = 0; j < k; ++j) {
                const int lbl_j =
                    y_train[scratch_indices[static_cast<size_t>(j) * stride + col]];
                if (lbl_j == lbl_i) {
                    cnt += 1;
                }
            }
            if (cnt > best_count || (cnt == best_count && lbl_i < best_class)) {
                best_count = cnt;
                best_class = lbl_i;
            }
        }
    }

    y_pred[idx] = best_class;
}

void free_handle_buffers(KudaNNOptV1Handle* h) {
    if (h == nullptr) {
        return;
    }
    if (h->d_x_train != nullptr) {
        cudaFree(h->d_x_train);
        h->d_x_train = nullptr;
    }
    if (h->d_y_train != nullptr) {
        cudaFree(h->d_y_train);
        h->d_y_train = nullptr;
    }
    if (h->d_x_test != nullptr) {
        cudaFree(h->d_x_test);
        h->d_x_test = nullptr;
    }
    if (h->d_y_pred != nullptr) {
        cudaFree(h->d_y_pred);
        h->d_y_pred = nullptr;
    }
    if (h->d_scratch_dists != nullptr) {
        cudaFree(h->d_scratch_dists);
        h->d_scratch_dists = nullptr;
    }
    if (h->d_scratch_indices != nullptr) {
        cudaFree(h->d_scratch_indices);
        h->d_scratch_indices = nullptr;
    }
    h->test_capacity = 0;
    h->scratch_capacity = 0;
}

}  // namespace

extern "C" int kudann_opt_v1_create(
    const float* x_train,
    const int* y_train,
    int n_train,
    int n_features,
    int n_classes,
    void** out_handle,
    double* fit_h2d_time_s,
    char* err_buf,
    int err_buf_len) {
    int ret_code = 0;
    if (err_buf != nullptr && err_buf_len > 0) {
        err_buf[0] = '\0';
    }
    if (out_handle == nullptr) {
        if (err_buf != nullptr && err_buf_len > 0) {
            snprintf(err_buf, static_cast<size_t>(err_buf_len),
                     "out_handle is null in kudann_opt_v1_create");
        }
        return -1;
    }
    *out_handle = nullptr;

    if (x_train == nullptr || y_train == nullptr) {
        if (err_buf != nullptr && err_buf_len > 0) {
            snprintf(err_buf, static_cast<size_t>(err_buf_len),
                     "Null training pointer passed to kudann_opt_v1_create");
        }
        return -1;
    }
    if (n_train <= 0 || n_features <= 0 || n_classes <= 0) {
        if (err_buf != nullptr && err_buf_len > 0) {
            snprintf(err_buf, static_cast<size_t>(err_buf_len),
                     "Invalid dimensions in kudann_opt_v1_create: "
                     "n_train=%d n_features=%d n_classes=%d",
                     n_train, n_features, n_classes);
        }
        return -1;
    }

    KudaNNOptV1Handle* h = new KudaNNOptV1Handle();
    h->n_train = n_train;
    h->n_features = n_features;
    h->n_classes = n_classes;

    cudaEvent_t ev_start = nullptr;
    cudaEvent_t ev_stop = nullptr;

    const size_t x_train_bytes =
        static_cast<size_t>(n_train) * static_cast<size_t>(n_features) * sizeof(float);
    const size_t y_train_bytes = static_cast<size_t>(n_train) * sizeof(int);

    CUDA_CHECK(cudaEventCreate(&ev_start));
    CUDA_CHECK(cudaEventCreate(&ev_stop));

    CUDA_CHECK(cudaMalloc(&h->d_x_train, x_train_bytes));
    CUDA_CHECK(cudaMalloc(&h->d_y_train, y_train_bytes));

    CUDA_CHECK(cudaEventRecord(ev_start, 0));
    CUDA_CHECK(cudaMemcpy(h->d_x_train, x_train, x_train_bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(h->d_y_train, y_train, y_train_bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaEventRecord(ev_stop, 0));
    CUDA_CHECK(cudaEventSynchronize(ev_stop));

    if (fit_h2d_time_s != nullptr) {
        float h2d_ms = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&h2d_ms, ev_start, ev_stop));
        *fit_h2d_time_s = static_cast<double>(h2d_ms) / 1000.0;
    }

    cudaEventDestroy(ev_start);
    cudaEventDestroy(ev_stop);
    *out_handle = static_cast<void*>(h);
    return 0;

cleanup:
    if (ev_start != nullptr) cudaEventDestroy(ev_start);
    if (ev_stop != nullptr) cudaEventDestroy(ev_stop);
    free_handle_buffers(h);
    delete h;
    return ret_code;
}

extern "C" int kudann_opt_v1_predict(
    void* handle_ptr,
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

    if (handle_ptr == nullptr || x_test == nullptr || y_pred_out == nullptr) {
        if (err_buf != nullptr && err_buf_len > 0) {
            snprintf(err_buf, static_cast<size_t>(err_buf_len),
                     "Null pointer passed to kudann_opt_v1_predict");
        }
        return -1;
    }

    KudaNNOptV1Handle* h = static_cast<KudaNNOptV1Handle*>(handle_ptr);
    if (h->d_x_train == nullptr || h->d_y_train == nullptr) {
        if (err_buf != nullptr && err_buf_len > 0) {
            snprintf(err_buf, static_cast<size_t>(err_buf_len),
                     "Device training buffers are not initialized");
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

    cudaEvent_t ev_e2e_start = nullptr;
    cudaEvent_t ev_e2e_stop = nullptr;
    cudaEvent_t ev_h2d_start = nullptr;
    cudaEvent_t ev_h2d_stop = nullptr;
    cudaEvent_t ev_kernel_start = nullptr;
    cudaEvent_t ev_kernel_stop = nullptr;
    cudaEvent_t ev_d2h_start = nullptr;
    cudaEvent_t ev_d2h_stop = nullptr;

    const size_t x_test_bytes =
        static_cast<size_t>(n_test) * static_cast<size_t>(h->n_features) * sizeof(float);
    const size_t y_pred_bytes = static_cast<size_t>(n_test) * sizeof(int);

    CUDA_CHECK(cudaEventCreate(&ev_e2e_start));
    CUDA_CHECK(cudaEventCreate(&ev_e2e_stop));
    CUDA_CHECK(cudaEventCreate(&ev_h2d_start));
    CUDA_CHECK(cudaEventCreate(&ev_h2d_stop));
    CUDA_CHECK(cudaEventCreate(&ev_kernel_start));
    CUDA_CHECK(cudaEventCreate(&ev_kernel_stop));
    CUDA_CHECK(cudaEventCreate(&ev_d2h_start));
    CUDA_CHECK(cudaEventCreate(&ev_d2h_stop));

    CUDA_CHECK(cudaEventRecord(ev_e2e_start, 0));

    if (n_test > h->test_capacity) {
        if (h->d_x_test != nullptr) {
            CUDA_CHECK(cudaFree(h->d_x_test));
            h->d_x_test = nullptr;
        }
        if (h->d_y_pred != nullptr) {
            CUDA_CHECK(cudaFree(h->d_y_pred));
            h->d_y_pred = nullptr;
        }
        h->test_capacity = 0;

        CUDA_CHECK(cudaMalloc(&h->d_x_test, x_test_bytes));
        CUDA_CHECK(cudaMalloc(&h->d_y_pred, y_pred_bytes));
        h->test_capacity = n_test;
    }

    if (k > kFastTopKMax) {
        const size_t needed_scratch =
            static_cast<size_t>(n_test) * static_cast<size_t>(k);
        if (needed_scratch > h->scratch_capacity) {
            if (h->d_scratch_dists != nullptr) {
                CUDA_CHECK(cudaFree(h->d_scratch_dists));
                h->d_scratch_dists = nullptr;
            }
            if (h->d_scratch_indices != nullptr) {
                CUDA_CHECK(cudaFree(h->d_scratch_indices));
                h->d_scratch_indices = nullptr;
            }
            h->scratch_capacity = 0;

            CUDA_CHECK(cudaMalloc(&h->d_scratch_dists, needed_scratch * sizeof(float)));
            CUDA_CHECK(cudaMalloc(&h->d_scratch_indices, needed_scratch * sizeof(int)));
            h->scratch_capacity = needed_scratch;
        }
    }

    CUDA_CHECK(cudaEventRecord(ev_h2d_start, 0));
    CUDA_CHECK(cudaMemcpy(h->d_x_test, x_test, x_test_bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaEventRecord(ev_h2d_stop, 0));
    CUDA_CHECK(cudaEventSynchronize(ev_h2d_stop));

    {
        const int grid_size = (n_test + threads_per_block - 1) / threads_per_block;
        CUDA_CHECK(cudaEventRecord(ev_kernel_start, 0));
        if (k == 1) {
            kudann_opt_v1_k1_kernel<<<grid_size, threads_per_block>>>(
                h->d_x_train,
                h->d_y_train,
                h->d_x_test,
                h->d_y_pred,
                h->n_train,
                n_test,
                h->n_features);
        } else if (k <= kFastTopKMax) {
            kudann_opt_v1_fast_topk_kernel<<<grid_size, threads_per_block>>>(
                h->d_x_train,
                h->d_y_train,
                h->d_x_test,
                h->d_y_pred,
                h->n_train,
                n_test,
                h->n_features,
                h->n_classes,
                k);
        } else {
            kudann_opt_v1_scratch_topk_kernel<<<grid_size, threads_per_block>>>(
                h->d_x_train,
                h->d_y_train,
                h->d_x_test,
                h->d_y_pred,
                h->d_scratch_dists,
                h->d_scratch_indices,
                h->n_train,
                n_test,
                h->n_features,
                h->n_classes,
                k);
        }
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaEventRecord(ev_kernel_stop, 0));
        CUDA_CHECK(cudaEventSynchronize(ev_kernel_stop));
        CUDA_CHECK(cudaDeviceSynchronize());
    }

    CUDA_CHECK(cudaEventRecord(ev_d2h_start, 0));
    CUDA_CHECK(cudaMemcpy(y_pred_out, h->d_y_pred, y_pred_bytes, cudaMemcpyDeviceToHost));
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

extern "C" int kudann_opt_v1_destroy(void* handle_ptr) {
    if (handle_ptr == nullptr) {
        return 0;
    }
    KudaNNOptV1Handle* h = static_cast<KudaNNOptV1Handle*>(handle_ptr);
    free_handle_buffers(h);
    delete h;
    return 0;
}
