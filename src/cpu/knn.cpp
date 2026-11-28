#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <exception>
#include <vector>

namespace {

struct Neighbor {
    float dist;
    int index;
    int label;
};

inline float euclidean_distance(const float* a, const float* b, int n_features) {
    float sum = 0.0f;
    for (int d = 0; d < n_features; ++d) {
        const float diff = a[d] - b[d];
        sum += diff * diff;
    }
    return sqrtf(sum);
}

inline int select_majority_class(const std::vector<int>& votes, int n_classes) {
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

}  // namespace

extern "C" int knn_cpu_predict(
    const float* x_train,
    const int* y_train,
    const float* x_test,
    int* y_pred_out,
    int n_train,
    int n_test,
    int n_features,
    int n_classes,
    int k,
    int sort_algo_id,
    double* kernel_time_s,
    double* end_to_end_time_s,
    char* err_buf,
    int err_buf_len) {
    if (err_buf != nullptr && err_buf_len > 0) {
        err_buf[0] = '\0';
    }

    if (x_train == nullptr || y_train == nullptr || x_test == nullptr ||
        y_pred_out == nullptr) {
        if (err_buf != nullptr && err_buf_len > 0) {
            snprintf(err_buf, static_cast<size_t>(err_buf_len),
                     "Null pointer passed to knn_cpu_predict");
        }
        return -1;
    }
    if (n_train <= 0 || n_test <= 0 || n_features <= 0 || n_classes <= 0 ||
        k <= 0 || k > n_train) {
        if (err_buf != nullptr && err_buf_len > 0) {
            snprintf(err_buf, static_cast<size_t>(err_buf_len),
                     "Invalid dimensions/hyperparameters: n_train=%d n_test=%d "
                     "n_features=%d n_classes=%d k=%d",
                     n_train, n_test, n_features, n_classes, k);
        }
        return -1;
    }
    if (sort_algo_id != 0 && sort_algo_id != 1) {
        if (err_buf != nullptr && err_buf_len > 0) {
            snprintf(err_buf, static_cast<size_t>(err_buf_len),
                     "Invalid sort_algo_id=%d (expected 0=bubble or 1=partial_sort)",
                     sort_algo_id);
        }
        return -1;
    }

    try {
        const auto t_e2e_start = std::chrono::steady_clock::now();
        std::chrono::steady_clock::time_point t_kernel_start;
        std::chrono::steady_clock::time_point t_kernel_end;

        {
            std::vector<int> votes(static_cast<size_t>(n_classes), 0);
            std::vector<float> dists;
            std::vector<int> labels;
            std::vector<Neighbor> neighbors;

            if (sort_algo_id == 0) {
                dists.resize(static_cast<size_t>(n_train));
                labels.resize(static_cast<size_t>(n_train));
            } else {
                neighbors.resize(static_cast<size_t>(n_train));
            }

            t_kernel_start = std::chrono::steady_clock::now();

            for (int idx = 0; idx < n_test; ++idx) {
                const float* te_row =
                    x_test + static_cast<size_t>(idx) * static_cast<size_t>(n_features);

                std::fill(votes.begin(), votes.end(), 0);

                if (sort_algo_id == 0) {
                    // 1. Compute Euclidean distance to every training sample (Algorithm 1 / Listing 3)
                    for (int j = 0; j < n_train; ++j) {
                        const float* tr_row =
                            x_train + static_cast<size_t>(j) * static_cast<size_t>(n_features);
                        dists[static_cast<size_t>(j)] =
                            euclidean_distance(te_row, tr_row, n_features);
                        labels[static_cast<size_t>(j)] = y_train[j];
                    }

                    // 2. O(N_train^2) Bubble Sort in ascending distance order
                    for (int i = 0; i < n_train - 1; ++i) {
                        for (int j = 0; j < n_train - i - 1; ++j) {
                            const size_t cur = static_cast<size_t>(j);
                            const size_t nxt = cur + 1;
                            if (dists[cur] > dists[nxt]) {
                                const float tmp_d = dists[cur];
                                dists[cur] = dists[nxt];
                                dists[nxt] = tmp_d;

                                const int tmp_l = labels[cur];
                                labels[cur] = labels[nxt];
                                labels[nxt] = tmp_l;
                            }
                        }
                    }

                    // 3. Tally votes over first k sorted neighbors
                    for (int i = 0; i < k; ++i) {
                        const int lbl = labels[static_cast<size_t>(i)];
                        if (lbl >= 0 && lbl < n_classes) {
                            votes[static_cast<size_t>(lbl)] += 1;
                        }
                    }
                } else {
                    for (int j = 0; j < n_train; ++j) {
                        const float* tr_row =
                            x_train + static_cast<size_t>(j) * static_cast<size_t>(n_features);
                        neighbors[static_cast<size_t>(j)] = Neighbor{
                            euclidean_distance(te_row, tr_row, n_features),
                            j,
                            y_train[j],
                        };
                    }

                    std::partial_sort(
                        neighbors.begin(),
                        neighbors.begin() + k,
                        neighbors.end(),
                        [](const Neighbor& a, const Neighbor& b) {
                            return (a.dist < b.dist) ||
                                   (a.dist == b.dist && a.index < b.index);
                        });

                    for (int i = 0; i < k; ++i) {
                        const int lbl = neighbors[static_cast<size_t>(i)].label;
                        if (lbl >= 0 && lbl < n_classes) {
                            votes[static_cast<size_t>(lbl)] += 1;
                        }
                    }
                }

                y_pred_out[idx] = select_majority_class(votes, n_classes);
            }

            t_kernel_end = std::chrono::steady_clock::now();
        }

        const auto t_e2e_end = std::chrono::steady_clock::now();

        if (kernel_time_s != nullptr) {
            *kernel_time_s =
                std::chrono::duration<double>(t_kernel_end - t_kernel_start).count();
        }
        if (end_to_end_time_s != nullptr) {
            *end_to_end_time_s =
                std::chrono::duration<double>(t_e2e_end - t_e2e_start).count();
        }
        return 0;
    } catch (const std::exception& ex) {
        if (err_buf != nullptr && err_buf_len > 0) {
            snprintf(err_buf, static_cast<size_t>(err_buf_len),
                     "C++ exception in knn_cpu_predict: %s", ex.what());
        }
        return -2;
    } catch (...) {
        if (err_buf != nullptr && err_buf_len > 0) {
            snprintf(err_buf, static_cast<size_t>(err_buf_len),
                     "Unknown C++ exception in knn_cpu_predict");
        }
        return -2;
    }
}
