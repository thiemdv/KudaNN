#include <cuda_runtime.h>
#include <math.h>
#include <stddef.h>
#include <stdio.h>

namespace {

constexpr int ABLATION_TOPK_MAX = 32;
constexpr int ABLATION_MAX_CLASSES = 64;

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

__device__ __forceinline__ float compute_dist(
    const float* te_row,
    const float* tr_row,
    int n_features,
    bool use_sqrt) {
    float sum = 0.0f;
    for (int d = 0; d < n_features; ++d) {
        float diff = te_row[d] - tr_row[d];
        sum += diff * diff;
    }
    return use_sqrt ? sqrtf(sum) : sum;
}

__device__ __forceinline__ void bubble_sort_and_vote(
    float* dists,
    int* labels,
    int* votes,
    int* y_pred,
    int idx,
    int n_train,
    int n_classes,
    int k) {
    for (int i = 0; i < n_train - 1; ++i) {
        for (int j = 0; j < n_train - i - 1; ++j) {
            if (dists[j] > dists[j + 1]) {
                float tmp_d = dists[j];
                dists[j] = dists[j + 1];
                dists[j + 1] = tmp_d;

                int tmp_l = labels[j];
                labels[j] = labels[j + 1];
                labels[j + 1] = tmp_l;
            }
        }
    }
    for (int c = 0; c < n_classes; ++c) {
        votes[c] = 0;
    }
    for (int i = 0; i < k; ++i) {
        int lbl = labels[i];
        if (lbl >= 0 && lbl < n_classes) {
            votes[lbl] += 1;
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
    y_pred[idx] = best_class;
}

// Step A0 (Baseline) & A1 (-W3: no sqrtf): device malloc + Bubble Sort O(N^2)
template <bool USE_SQRT>
__global__ void ablation_malloc_bubble_kernel(
    const float* __restrict__ x_train,
    const int* __restrict__ y_train,
    const float* __restrict__ x_test,
    int* __restrict__ y_pred,
    int* __restrict__ oom_flag,
    int n_train,
    int n_test,
    int n_features,
    int n_classes,
    int k) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_test) return;

    float* dists = static_cast<float*>(malloc(static_cast<size_t>(n_train) * sizeof(float)));
    int* labels = static_cast<int*>(malloc(static_cast<size_t>(n_train) * sizeof(int)));
    int* votes = static_cast<int*>(malloc(static_cast<size_t>(n_classes) * sizeof(int)));

    if (dists == nullptr || labels == nullptr || votes == nullptr) {
        atomicExch(oom_flag, 1);
        if (dists != nullptr) free(dists);
        if (labels != nullptr) free(labels);
        if (votes != nullptr) free(votes);
        return;
    }

    const float* te_row = x_test + static_cast<size_t>(idx) * static_cast<size_t>(n_features);
    for (int j = 0; j < n_train; ++j) {
        const float* tr_row = x_train + static_cast<size_t>(j) * static_cast<size_t>(n_features);
        dists[j] = compute_dist(te_row, tr_row, n_features, USE_SQRT);
        labels[j] = y_train[j];
    }

    bubble_sort_and_vote(dists, labels, votes, y_pred, idx, n_train, n_classes, k);

    free(dists);
    free(labels);
    free(votes);
}

// Step A2 (-W3 -W1: no device malloc/free, preallocated global buffer + squared dist + Bubble Sort)
__global__ void ablation_no_malloc_bubble_kernel(
    const float* __restrict__ x_train,
    const int* __restrict__ y_train,
    const float* __restrict__ x_test,
    int* __restrict__ y_pred,
    float* __restrict__ scratch_dists,
    int* __restrict__ scratch_labels,
    int* __restrict__ scratch_votes,
    int n_train,
    int n_test,
    int n_features,
    int n_classes,
    int k) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_test) return;

    float* dists = scratch_dists + static_cast<size_t>(idx) * static_cast<size_t>(n_train);
    int* labels = scratch_labels + static_cast<size_t>(idx) * static_cast<size_t>(n_train);
    int* votes = scratch_votes + static_cast<size_t>(idx) * static_cast<size_t>(n_classes);

    const float* te_row = x_test + static_cast<size_t>(idx) * static_cast<size_t>(n_features);
    for (int j = 0; j < n_train; ++j) {
        const float* tr_row = x_train + static_cast<size_t>(j) * static_cast<size_t>(n_features);
        dists[j] = compute_dist(te_row, tr_row, n_features, false);
        labels[j] = y_train[j];
    }

    bubble_sort_and_vote(dists, labels, votes, y_pred, idx, n_train, n_classes, k);
}

// Step A3 (-W3 -W1 -W2: no malloc + squared dist + local Top-k max-heap O(N log k))
__device__ __forceinline__ bool is_worse_pair(float d_a, int i_a, float d_b, int i_b) {
    return (d_a > d_b) || (d_a == d_b && i_a > i_b);
}

__device__ __forceinline__ bool is_better_pair(float d_a, int i_a, float d_b, int i_b) {
    return (d_a < d_b) || (d_a == d_b && i_a < i_b);
}

__global__ void ablation_topk_heap_kernel(
    const float* __restrict__ x_train,
    const int* __restrict__ y_train,
    const float* __restrict__ x_test,
    int* __restrict__ y_pred,
    int n_train,
    int n_test,
    int n_features,
    int n_classes,
    int k) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_test) return;

    const float* te_row = x_test + static_cast<size_t>(idx) * static_cast<size_t>(n_features);

    float heap_d[ABLATION_TOPK_MAX];
    int heap_i[ABLATION_TOPK_MAX];
    int heap_l[ABLATION_TOPK_MAX];

    for (int j = 0; j < n_train; ++j) {
        const float* tr_row = x_train + static_cast<size_t>(j) * static_cast<size_t>(n_features);
        float d = compute_dist(te_row, tr_row, n_features, false);
        int lbl = y_train[j];

        if (j < k) {
            int pos = j;
            while (pos > 0) {
                int parent = (pos - 1) >> 1;
                if (is_worse_pair(d, j, heap_d[parent], heap_i[parent])) {
                    heap_d[pos] = heap_d[parent];
                    heap_i[pos] = heap_i[parent];
                    heap_l[pos] = heap_l[parent];
                    pos = parent;
                } else {
                    break;
                }
            }
            heap_d[pos] = d;
            heap_i[pos] = j;
            heap_l[pos] = lbl;
        } else if (is_better_pair(d, j, heap_d[0], heap_i[0])) {
            int pos = 0;
            while (true) {
                int left = (pos << 1) + 1;
                if (left >= k) break;
                int right = left + 1;
                int worst_child = left;
                if (right < k && is_worse_pair(heap_d[right], heap_i[right], heap_d[left], heap_i[left])) {
                    worst_child = right;
                }
                if (is_worse_pair(heap_d[worst_child], heap_i[worst_child], d, j)) {
                    heap_d[pos] = heap_d[worst_child];
                    heap_i[pos] = heap_i[worst_child];
                    heap_l[pos] = heap_l[worst_child];
                    pos = worst_child;
                } else {
                    break;
                }
            }
            heap_d[pos] = d;
            heap_i[pos] = j;
            heap_l[pos] = lbl;
        }
    }

    int votes[ABLATION_MAX_CLASSES];
    for (int c = 0; c < n_classes; ++c) votes[c] = 0;
    for (int i = 0; i < k; ++i) {
        int lbl = heap_l[i];
        if (lbl >= 0 && lbl < n_classes) votes[lbl] += 1;
    }
    int best_class = 0;
    int best_count = -1;
    for (int c = 0; c < n_classes; ++c) {
        if (votes[c] > best_count) {
            best_count = votes[c];
            best_class = c;
        }
    }
    y_pred[idx] = best_class;
}

}  // namespace

extern "C" int kudann_ablation_run(
    int variant_id,
    const float* x_train,
    const int* y_train,
    const float* x_test,
    int* y_pred_out,
    int n_train,
    int n_test,
    int n_features,
    int n_classes,
    int k,
    int threads_per_block,
    double* h2d_time_s,
    double* kernel_time_s,
    double* d2h_time_s,
    double* end_to_end_time_s,
    char* err_buf,
    int err_buf_len) {
    int ret_code = 0;
    if (err_buf != nullptr && err_buf_len > 0) err_buf[0] = '\0';

    if (variant_id < 0 || variant_id > 3 || k <= 0 || k > ABLATION_TOPK_MAX ||
        n_classes <= 0 || n_classes > ABLATION_MAX_CLASSES) {
        if (err_buf != nullptr && err_buf_len > 0) {
            snprintf(err_buf, static_cast<size_t>(err_buf_len),
                     "Invalid ablation params: variant_id=%d k=%d n_classes=%d",
                     variant_id, k, n_classes);
        }
        return -1;
    }

    float* d_x_train = nullptr;
    int* d_y_train = nullptr;
    float* d_x_test = nullptr;
    int* d_y_pred = nullptr;
    int* d_oom_flag = nullptr;
    float* d_scratch_dists = nullptr;
    int* d_scratch_labels = nullptr;
    int* d_scratch_votes = nullptr;
    int h_oom_flag = 0;

    cudaEvent_t ev_e2e_start = nullptr, ev_e2e_stop = nullptr;
    cudaEvent_t ev_h2d_start = nullptr, ev_h2d_stop = nullptr;
    cudaEvent_t ev_kernel_start = nullptr, ev_kernel_stop = nullptr;
    cudaEvent_t ev_d2h_start = nullptr, ev_d2h_stop = nullptr;

    const size_t x_train_bytes = static_cast<size_t>(n_train) * static_cast<size_t>(n_features) * sizeof(float);
    const size_t y_train_bytes = static_cast<size_t>(n_train) * sizeof(int);
    const size_t x_test_bytes = static_cast<size_t>(n_test) * static_cast<size_t>(n_features) * sizeof(float);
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

    CUDA_CHECK(cudaMalloc(&d_x_train, x_train_bytes));
    CUDA_CHECK(cudaMalloc(&d_y_train, y_train_bytes));
    CUDA_CHECK(cudaMalloc(&d_x_test, x_test_bytes));
    CUDA_CHECK(cudaMalloc(&d_y_pred, y_pred_bytes));
    CUDA_CHECK(cudaMalloc(&d_oom_flag, sizeof(int)));

    if (variant_id == 2) {
        CUDA_CHECK(cudaMalloc(&d_scratch_dists, static_cast<size_t>(n_test) * static_cast<size_t>(n_train) * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_scratch_labels, static_cast<size_t>(n_test) * static_cast<size_t>(n_train) * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&d_scratch_votes, static_cast<size_t>(n_test) * static_cast<size_t>(n_classes) * sizeof(int)));
    }

    CUDA_CHECK(cudaEventRecord(ev_h2d_start, 0));
    CUDA_CHECK(cudaMemcpy(d_x_train, x_train, x_train_bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_y_train, y_train, y_train_bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_x_test, x_test, x_test_bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(d_oom_flag, 0, sizeof(int)));
    CUDA_CHECK(cudaEventRecord(ev_h2d_stop, 0));
    CUDA_CHECK(cudaEventSynchronize(ev_h2d_stop));

    if (variant_id == 0 || variant_id == 1) {
        const size_t per_thread = static_cast<size_t>(n_train) * (sizeof(float) + sizeof(int)) +
                                  static_cast<size_t>(n_classes) * sizeof(int);
        const size_t raw_heap = static_cast<size_t>(n_test) * per_thread;
        const size_t desired = raw_heap * 2ULL + 16ULL * 1024ULL * 1024ULL;
        const size_t min_init = 1536ULL * 1024ULL * 1024ULL;
        size_t free_b = 0, total_b = 0;
        CUDA_CHECK(cudaMemGetInfo(&free_b, &total_b));
        size_t cur_heap = 0;
        CUDA_CHECK(cudaDeviceGetLimit(&cur_heap, cudaLimitMallocHeapSize));
        size_t safe_cap = (free_b / 100ULL) * 85ULL;
        size_t init_cap = (free_b / 100ULL) * 50ULL;
        size_t target = desired;
        if (cur_heap < min_init && init_cap > target) {
            target = (min_init < init_cap) ? min_init : init_cap;
        }
        if (safe_cap > 0 && target > safe_cap) target = safe_cap;
        if (target > cur_heap) {
            CUDA_CHECK(cudaDeviceSetLimit(cudaLimitMallocHeapSize, target));
        }
    }

    {
        const int grid_size = (n_test + threads_per_block - 1) / threads_per_block;
        CUDA_CHECK(cudaEventRecord(ev_kernel_start, 0));
        if (variant_id == 0) {
            ablation_malloc_bubble_kernel<true><<<grid_size, threads_per_block>>>(
                d_x_train, d_y_train, d_x_test, d_y_pred, d_oom_flag,
                n_train, n_test, n_features, n_classes, k);
        } else if (variant_id == 1) {
            ablation_malloc_bubble_kernel<false><<<grid_size, threads_per_block>>>(
                d_x_train, d_y_train, d_x_test, d_y_pred, d_oom_flag,
                n_train, n_test, n_features, n_classes, k);
        } else if (variant_id == 2) {
            ablation_no_malloc_bubble_kernel<<<grid_size, threads_per_block>>>(
                d_x_train, d_y_train, d_x_test, d_y_pred,
                d_scratch_dists, d_scratch_labels, d_scratch_votes,
                n_train, n_test, n_features, n_classes, k);
        } else {
            ablation_topk_heap_kernel<<<grid_size, threads_per_block>>>(
                d_x_train, d_y_train, d_x_test, d_y_pred,
                n_train, n_test, n_features, n_classes, k);
        }
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaEventRecord(ev_kernel_stop, 0));
        CUDA_CHECK(cudaEventSynchronize(ev_kernel_stop));
    }

    CUDA_CHECK(cudaEventRecord(ev_d2h_start, 0));
    CUDA_CHECK(cudaMemcpy(y_pred_out, d_y_pred, y_pred_bytes, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(&h_oom_flag, d_oom_flag, sizeof(int), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaEventRecord(ev_d2h_stop, 0));
    CUDA_CHECK(cudaEventSynchronize(ev_d2h_stop));

    if (h_oom_flag != 0) {
        ret_code = -2;
        if (err_buf != nullptr && err_buf_len > 0) {
            snprintf(err_buf, static_cast<size_t>(err_buf_len), "Device malloc OOM in ablation");
        }
        goto cleanup;
    }

    if (d_x_train) { cudaFree(d_x_train); d_x_train = nullptr; }
    if (d_y_train) { cudaFree(d_y_train); d_y_train = nullptr; }
    if (d_x_test) { cudaFree(d_x_test); d_x_test = nullptr; }
    if (d_y_pred) { cudaFree(d_y_pred); d_y_pred = nullptr; }
    if (d_oom_flag) { cudaFree(d_oom_flag); d_oom_flag = nullptr; }
    if (d_scratch_dists) { cudaFree(d_scratch_dists); d_scratch_dists = nullptr; }
    if (d_scratch_labels) { cudaFree(d_scratch_labels); d_scratch_labels = nullptr; }
    if (d_scratch_votes) { cudaFree(d_scratch_votes); d_scratch_votes = nullptr; }

    CUDA_CHECK(cudaEventRecord(ev_e2e_stop, 0));
    CUDA_CHECK(cudaEventSynchronize(ev_e2e_stop));

    {
        float h2d_ms = 0.0f, kernel_ms = 0.0f, d2h_ms = 0.0f, e2e_ms = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&h2d_ms, ev_h2d_start, ev_h2d_stop));
        CUDA_CHECK(cudaEventElapsedTime(&kernel_ms, ev_kernel_start, ev_kernel_stop));
        CUDA_CHECK(cudaEventElapsedTime(&d2h_ms, ev_d2h_start, ev_d2h_stop));
        CUDA_CHECK(cudaEventElapsedTime(&e2e_ms, ev_e2e_start, ev_e2e_stop));

        if (h2d_time_s) *h2d_time_s = static_cast<double>(h2d_ms) / 1000.0;
        if (kernel_time_s) *kernel_time_s = static_cast<double>(kernel_ms) / 1000.0;
        if (d2h_time_s) *d2h_time_s = static_cast<double>(d2h_ms) / 1000.0;
        if (end_to_end_time_s) *end_to_end_time_s = static_cast<double>(e2e_ms) / 1000.0;
    }

cleanup:
    if (d_x_train) cudaFree(d_x_train);
    if (d_y_train) cudaFree(d_y_train);
    if (d_x_test) cudaFree(d_x_test);
    if (d_y_pred) cudaFree(d_y_pred);
    if (d_oom_flag) cudaFree(d_oom_flag);
    if (d_scratch_dists) cudaFree(d_scratch_dists);
    if (d_scratch_labels) cudaFree(d_scratch_labels);
    if (d_scratch_votes) cudaFree(d_scratch_votes);

    if (ev_e2e_start) cudaEventDestroy(ev_e2e_start);
    if (ev_e2e_stop) cudaEventDestroy(ev_e2e_stop);
    if (ev_h2d_start) cudaEventDestroy(ev_h2d_start);
    if (ev_h2d_stop) cudaEventDestroy(ev_h2d_stop);
    if (ev_kernel_start) cudaEventDestroy(ev_kernel_start);
    if (ev_kernel_stop) cudaEventDestroy(ev_kernel_stop);
    if (ev_d2h_start) cudaEventDestroy(ev_d2h_start);
    if (ev_d2h_stop) cudaEventDestroy(ev_d2h_stop);

    return ret_code;
}
