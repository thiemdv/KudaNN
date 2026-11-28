#include <cuda_runtime.h>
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

__global__ void kudann_baseline_kernel(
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
    if (idx >= n_test) {
        return;
    }

    float* dists = static_cast<float*>(
        malloc(static_cast<size_t>(n_train) * sizeof(float)));
    int* labels = static_cast<int*>(
        malloc(static_cast<size_t>(n_train) * sizeof(int)));
    int* votes = static_cast<int*>(
        malloc(static_cast<size_t>(n_classes) * sizeof(int)));

    if (dists == nullptr || labels == nullptr || votes == nullptr) {
        atomicExch(oom_flag, 1);
        if (dists != nullptr) free(dists);
        if (labels != nullptr) free(labels);
        if (votes != nullptr) free(votes);
        return;
    }

    const float* te_row =
        x_test + static_cast<size_t>(idx) * static_cast<size_t>(n_features);

    // 1. Compute Euclidean distance to every training sample (Listing 3)
    for (int j = 0; j < n_train; ++j) {
        const float* tr_row =
            x_train + static_cast<size_t>(j) * static_cast<size_t>(n_features);
        float sum = 0.0f;
        for (int d = 0; d < n_features; ++d) {
            float diff = te_row[d] - tr_row[d];
            sum += diff * diff;
        }
        dists[j] = sqrtf(sum);
        labels[j] = y_train[j];
    }

    // 2. O(N_train^2) Bubble Sort in ascending distance order (Listing 3)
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

    // 3. Majority vote over first k sorted neighbors (tie -> smallest class)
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

    free(dists);
    free(labels);
    free(votes);
}

}  // namespace

extern "C" int kudann_baseline_predict(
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

    if (err_buf != nullptr && err_buf_len > 0) {
        err_buf[0] = '\0';
    }

    if (x_train == nullptr || y_train == nullptr || x_test == nullptr ||
        y_pred_out == nullptr) {
        if (err_buf != nullptr && err_buf_len > 0) {
            snprintf(err_buf, static_cast<size_t>(err_buf_len),
                     "Null pointer passed to kudann_baseline_predict");
        }
        return -1;
    }
    if (n_train <= 0 || n_test <= 0 || n_features <= 0 || n_classes <= 0 ||
        k <= 0 || k > n_train || threads_per_block <= 0) {
        if (err_buf != nullptr && err_buf_len > 0) {
            snprintf(err_buf, static_cast<size_t>(err_buf_len),
                     "Invalid dimensions/hyperparameters: n_train=%d n_test=%d "
                     "n_features=%d n_classes=%d k=%d tpb=%d",
                     n_train, n_test, n_features, n_classes, k,
                     threads_per_block);
        }
        return -1;
    }

    float* d_x_train = nullptr;
    int* d_y_train = nullptr;
    float* d_x_test = nullptr;
    int* d_y_pred = nullptr;
    int* d_oom_flag = nullptr;
    int h_oom_flag = 0;

    cudaEvent_t ev_e2e_start = nullptr;
    cudaEvent_t ev_e2e_stop = nullptr;
    cudaEvent_t ev_h2d_start = nullptr;
    cudaEvent_t ev_h2d_stop = nullptr;
    cudaEvent_t ev_kernel_start = nullptr;
    cudaEvent_t ev_kernel_stop = nullptr;
    cudaEvent_t ev_d2h_start = nullptr;
    cudaEvent_t ev_d2h_stop = nullptr;

    const size_t x_train_bytes =
        static_cast<size_t>(n_train) * static_cast<size_t>(n_features) * sizeof(float);
    const size_t y_train_bytes = static_cast<size_t>(n_train) * sizeof(int);
    const size_t x_test_bytes =
        static_cast<size_t>(n_test) * static_cast<size_t>(n_features) * sizeof(float);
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

    CUDA_CHECK(cudaEventRecord(ev_h2d_start, 0));
    CUDA_CHECK(cudaMemcpy(d_x_train, x_train, x_train_bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_y_train, y_train, y_train_bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_x_test, x_test, x_test_bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(d_oom_flag, 0, sizeof(int)));
    CUDA_CHECK(cudaEventRecord(ev_h2d_stop, 0));
    CUDA_CHECK(cudaEventSynchronize(ev_h2d_stop));

    // Configure device malloc heap size for n_test concurrent threads.
    // Note: CUDA forbids resizing cudaLimitMallocHeapSize after a kernel using
    // device-side malloc has executed in the context, so on the first call we
    // pre-size the heap generously (up to 1536 MiB, clamped to 50% of free VRAM).
    {
        const size_t per_thread_bytes =
            static_cast<size_t>(n_train) * (sizeof(float) + sizeof(int)) +
            static_cast<size_t>(n_classes) * sizeof(int);
        const size_t raw_heap = static_cast<size_t>(n_test) * per_thread_bytes;
        const size_t overhead_pad = 16ULL * 1024ULL * 1024ULL;
        const size_t desired_heap =
            (raw_heap <= (static_cast<size_t>(-1) - overhead_pad) / 2ULL)
                ? (raw_heap * 2ULL + overhead_pad)
                : static_cast<size_t>(-1);
        const size_t min_initial_heap = 1536ULL * 1024ULL * 1024ULL;

        size_t free_bytes = 0;
        size_t total_bytes = 0;
        CUDA_CHECK(cudaMemGetInfo(&free_bytes, &total_bytes));

        size_t current_heap = 0;
        CUDA_CHECK(cudaDeviceGetLimit(&current_heap, cudaLimitMallocHeapSize));

        // Leave >=15% free VRAM headroom for driver/runtime
        const size_t safe_cap = (free_bytes / 100ULL) * 85ULL;
        const size_t initial_cap = (free_bytes / 100ULL) * 50ULL;
        size_t target_heap = desired_heap;
        if (current_heap < min_initial_heap && initial_cap > target_heap) {
            target_heap = (min_initial_heap < initial_cap) ? min_initial_heap : initial_cap;
        }
        if (safe_cap > 0 && target_heap > safe_cap) {
            target_heap = safe_cap;
        }
        if (target_heap > current_heap) {
            CUDA_CHECK(cudaDeviceSetLimit(cudaLimitMallocHeapSize, target_heap));
        }
    }

    {
        const int grid_size = (n_test + threads_per_block - 1) / threads_per_block;
        CUDA_CHECK(cudaEventRecord(ev_kernel_start, 0));
        kudann_baseline_kernel<<<grid_size, threads_per_block>>>(
            d_x_train,
            d_y_train,
            d_x_test,
            d_y_pred,
            d_oom_flag,
            n_train,
            n_test,
            n_features,
            n_classes,
            k);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaEventRecord(ev_kernel_stop, 0));
        CUDA_CHECK(cudaEventSynchronize(ev_kernel_stop));
        CUDA_CHECK(cudaDeviceSynchronize());
    }

    CUDA_CHECK(cudaEventRecord(ev_d2h_start, 0));
    CUDA_CHECK(cudaMemcpy(y_pred_out, d_y_pred, y_pred_bytes, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(&h_oom_flag, d_oom_flag, sizeof(int), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaEventRecord(ev_d2h_stop, 0));
    CUDA_CHECK(cudaEventSynchronize(ev_d2h_stop));

    if (h_oom_flag != 0) {
        ret_code = -2;
        if (err_buf != nullptr && err_buf_len > 0) {
            snprintf(err_buf, static_cast<size_t>(err_buf_len),
                     "Device-side malloc failed (OOM) inside kudann_baseline_kernel "
                     "(n_train=%d, n_test=%d, n_classes=%d)",
                     n_train, n_test, n_classes);
        }
        goto cleanup;
    }

    CUDA_CHECK(cudaFree(d_x_train));
    d_x_train = nullptr;
    CUDA_CHECK(cudaFree(d_y_train));
    d_y_train = nullptr;
    CUDA_CHECK(cudaFree(d_x_test));
    d_x_test = nullptr;
    CUDA_CHECK(cudaFree(d_y_pred));
    d_y_pred = nullptr;
    CUDA_CHECK(cudaFree(d_oom_flag));
    d_oom_flag = nullptr;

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
    if (d_x_train != nullptr) cudaFree(d_x_train);
    if (d_y_train != nullptr) cudaFree(d_y_train);
    if (d_x_test != nullptr) cudaFree(d_x_test);
    if (d_y_pred != nullptr) cudaFree(d_y_pred);
    if (d_oom_flag != nullptr) cudaFree(d_oom_flag);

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
