# Báo cáo Tái lập Thực nghiệm Bài báo KudaNN (Giai đoạn 2)

Báo cáo này trình bày kết quả tái lập thực nghiệm bài báo tham chiếu ***Paralleled K-Nearest Neighbors Algorithm*** (ENSIAS — mô hình PRAM CREW trên CUDA, Listing 3 baseline) trên hệ thống phần cứng mục tiêu **NVIDIA GeForce RTX 4050 Laptop GPU (`sm_89`)**, đối chiếu trực tiếp với các số liệu được công bố trong bài báo và phân tích nguyên nhân giới hạn hiệu năng của phiên bản cơ sở nhằm định hướng cho **Giai đoạn 3 (Tối ưu hóa CUDA)**.

> **Nguyên tắc dữ liệu:** Mọi số liệu thực nghiệm trong báo cáo này đều được trích xuất trực tiếp từ các tệp kết quả đã lưu trong `benchmarks/results/`:
> - Thí nghiệm 1 (Iris): [`benchmarks/results/exp1_iris_20261128_081754.json`](../../benchmarks/results/exp1_iris_20261128_081754.json) ([CSV](../../benchmarks/results/exp1_iris_20261128_081754.csv))
> - Thí nghiệm 2 (Scaling): [`benchmarks/results/exp2_scaling_20261128_081754.json`](../../benchmarks/results/exp2_scaling_20261128_081754.json) ([CSV](../../benchmarks/results/exp2_scaling_20261128_081754.csv))
> - Thí nghiệm 3 (Thread Sweep): [`benchmarks/results/exp3_thread_sweep_20261128_081754.json`](../../benchmarks/results/exp3_thread_sweep_20261128_081754.json) ([CSV](../../benchmarks/results/exp3_thread_sweep_20261128_081754.csv))

---

## 1. Bảng so sánh Phần cứng & Phần mềm

| Thành phần | Bài báo tham chiếu (ENSIAS) | Hệ thống tái lập (KudaNN Workspace) |
| :--- | :--- | :--- |
| **GPU** | NVIDIA GeForce RTX 3070 Laptop GPU | NVIDIA GeForce RTX 4050 Laptop GPU (`6141 MiB`) |
| **Kiến trúc CUDA (Compute Capability)** | Ampere (`sm_86`) | Ada Lovelace (`sm_89`) |
| **CPU** | AMD Ryzen 9 5900HS | 12th Gen Intel(R) Core(TM) i5-12450H (`12` logical cores) |
| **Hệ điều hành** | Không nêu chi tiết (Windows/Linux) | `Linux-6.18.58.1-microsoft-standard-WSL2-x86_64-with-glibc2.43` |
| **CUDA Driver & Compiler** | CUDA Toolkit (theo bài báo) | Driver `610.78`, `CUDA 13.3 (V13.3.73)` (`nvcc -O3 -arch=sm_89`) |
| **CPU Compiler & Triển khai** | Thuật toán tuần tự trên CPU (Algorithm 1) | C++17 `g++ -O3 -shared -fPIC -std=c++17` (`src/cpu/knn.cpp`) |
| **Môi trường Python & Thư viện** | — | Python `3.14.4`, NumPy `2.5.5`, scikit-learn `1.9.1`, Matplotlib `3.11.2` |
| **Kiểu dữ liệu & Tham số KNN** | Euclidean, $k = 3$ | `float32` / `int32`, Euclidean, $k = 3$, `seed = 42` |

---

## 2. Thiết lập Thực nghiệm & Phương pháp Đo thời gian

### 2.1. Tập dữ liệu và Cấu hình Thí nghiệm
Các tập dữ liệu được sinh tất định từ [`src/common/datasets.py`](../../src/common/datasets.py) với `random_state = 42`, tỷ lệ kiểm tra `test_ratio = 0.2`, và số láng giềng `k = 3`:
1. **Thí nghiệm 1 — Iris (`exp1_iris`):** Bộ dữ liệu Iris chuẩn gồm `150` mẫu (`n_train = 120`, `n_test = 30`, `n_features = 4`, `n_classes = 3`), phân tầng (`stratify=True`), `threads_per_block = 256`, `blocks = 1`. So sánh `sklearn (brute)`, `cpu` (`sort_algo="bubble"`), và `cuda_baseline`.
2. **Thí nghiệm 2 — Scaling (`exp2_scaling`):** Sinh dữ liệu tổng hợp (`n_features = 5`, `n_classes = 3`) theo 6 mốc kích thước của bài báo `N in {728, 2912, 3751, 5824, 7111, 11648}` với cấu hình `threads_per_block = 256` và `blocks = ceil(n_test / 256)`. Đánh giá độ chính xác, tính tương đồng dự đoán (`parity_vs_sklearn`, `parity_vs_cpu`), thời gian thực thi và hệ số tăng tốc $T_{\text{seq}} / T_{\text{cuda}}$.
3. **Thí nghiệm 3 — Threads-per-Block Sweep (`exp3_thread_sweep`):** Cố định bộ dữ liệu `N = 7111` (`n_train = 5688`, `n_test = 1423`), quét cấu hình `threads_per_block in {16, 32, 64, 128, 256}` tương ứng số block lần lượt là `{89, 45, 23, 12, 6}` trên `cuda_baseline`.

### 2.2. Phân tách Thời gian (`kernel_time_s` vs `end_to_end_time_s`), Warmup & Adaptive Repeats
- **Đo thời gian GPU (`src/cuda_baseline/knn.cu:178-306`):** Sử dụng `cudaEventRecord` / `cudaEventSynchronize` và `cudaEventElapsedTime` để tách bạch 4 thành phần:
  - `h2d_time_s`: Thời gian sao chép dữ liệu Host-to-Device (`x_train`, `y_train`, `x_test`) và `cudaMemset` cờ OOM.
  - `kernel_time_s`: Thời gian thuần thực thi kernel `kudann_baseline_kernel` (kèm `cudaDeviceSynchronize()`).
  - `d2h_time_s`: Thời gian sao chép kết quả Device-to-Host (`y_pred`, `oom_flag`).
  - `end_to_end_time_s`: Toàn bộ vòng đời một lời gọi `predict` trên GPU, bao gồm `cudaMalloc`, `h2d`, điều chỉnh `cudaLimitMallocHeapSize` (nếu cần ở lần đầu), `kernel`, `d2h`, và `cudaFree`.
- **Đo thời gian CPU & Reference:** `cpu` đo bằng `std::chrono::steady_clock` trong C++ (`src/cpu/knn.cpp:87-189`), còn `sklearn_brute` (`algorithm="brute"`, `metric="euclidean"`) đo bằng `time.perf_counter()` (`benchmarks/runner.py:235-237`).
- **Warmup (`warmup_runs`):** Luôn chạy khởi động trước khi bấm giờ để ổn định cache CPU, khởi tạo ngữ cảnh CUDA và cấp phát trước `cudaLimitMallocHeapSize` trên GPU:
  - `cuda_baseline`: `2` lần warmup ở cả 3 thí nghiệm.
  - `cpu`: `2` lần warmup ở Exp 1 (Iris) và `1` lần warmup ở Exp 2.
  - `sklearn_brute`: `1` lần warmup trên tập con thăm dò (`min(8, len(X_test))`) ở cả 3 thí nghiệm.
- **Số lần lặp thích nghi (`repeats` & thống kê):**
  - `sklearn_brute`: `5` repeats ở Exp 1–2 và `3` repeats ở Exp 3.
  - `cpu`: `5` repeats cho Iris và `N=728`; `3` repeats cho `N in {2912, 3751}`; `1` repeat cho các kích thước nặng $O(N^2)$ `N in {5824, 7111, 11648}`.
  - `cuda_baseline`: `5` repeats cho Iris và `N=728`; `3` repeats cho `N >= 2912` và toàn bộ Exp 3.
  - Độ lệch chuẩn mẫu (`std`) tính với `ddof = 1` khi `repeats > 1` và bằng `0.0` khi `repeats = 1` (`benchmarks/runner.py:183-195`).

---

## 3. Kết quả Thực nghiệm Chi tiết

### 3.1. Thí nghiệm 1: Kiểm chứng trên tập Iris (`k = 3`, `tpb = 256`, `N = 150`)
*Nguồn: [`benchmarks/results/exp1_iris_20261128_081754.json`](../../benchmarks/results/exp1_iris_20261128_081754.json)*

| Backend | `n_train` / `n_test` | Accuracy | Parity vs `sklearn` / `cpu` | `kernel_time_s` Median | `kernel_time_s` Mean ± Std | `kernel_time_s` Min | `end_to_end_time_s` Median | `end_to_end_time_s` Mean ± Std | `end_to_end_time_s` Min | `h2d` / `d2h` Median (s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `sklearn (brute)` | 120 / 30 | `1.0000` | `True` (0) / — | `0.000720` | `0.000752 ± 0.000192` | `0.000581` | `0.000720` | `0.000752 ± 0.000192` | `0.000581` | `0.000000` / `0.000000` |
| `cpu` (`bubble`) | 120 / 30 | `1.0000` | `True` (0) / `True` (0) | `0.000780` | `0.000806 ± 0.000053` | `0.000774` | `0.000780` | `0.000806 ± 0.000053` | `0.000774` | `0.000000` / `0.000000` |
| `cuda_baseline` | 120 / 30 | `1.0000` | `True` (0) / `True` (0) | `0.002537` | `0.002525 ± 0.000020` | `0.002501` | `0.003433` | `0.003418 ± 0.000044` | `0.003362` | `0.000110` / `0.000115` |

**Đối chiếu với bài báo:** Bài báo ghi nhận độ chính xác trên Iris đạt `1.0`, thời gian CPU là `0.001s` và thời gian CUDA là `0.019s`. Kết quả tái lập của chúng tôi đạt độ chính xác `1.0000` và khớp hoàn toàn (`0` sai khác) giữa `sklearn`, `cpu` và `cuda_baseline`. Đồng thời, xu hướng **CPU nhanh hơn GPU trên dữ liệu nhỏ** được tái lập chính xác (`0.000780s` trên CPU vs `0.003433s` end-to-end / `0.002537s` kernel trên RTX 4050) do chi phí khởi chạy kernel, `malloc`/`free` trên device và truyền bộ nhớ H2D/D2H (`~0.000896s` chênh lệch giữa `e2e` và `kernel`).

---

### 3.2. Thí nghiệm 2: Khả năng mở rộng CPU vs CUDA Baseline (`tpb = 256`, `k = 3`)
*Nguồn: [`benchmarks/results/exp2_scaling_20261128_081754.json`](../../benchmarks/results/exp2_scaling_20261128_081754.json)*

#### Bảng 2a: Thời gian thực thi chi tiết theo kích thước mẫu `N`

| `N` (`train` / `test`) | `blocks` (`cuda`) | Backend | Repeats | Accuracy | Parity (`sklearn` / `cpu`) | `kernel_time_s` Median (s) | `kernel_time_s` Mean ± Std (s) | `kernel_time_s` Min (s) | `end_to_end_time_s` Median (s) | `end_to_end_time_s` Mean ± Std (s) | `end_to_end_time_s` Min (s) | `h2d` / `d2h` Median (s) |
| :---: | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **728** (582 / 146) | 1 | `sklearn (brute)` | 5 | `0.842466` | `True` / — | `0.001984` | `0.002421 ± 0.001025` | `0.001385` | `0.001984` | `0.002421 ± 0.001025` | `0.001385` | `0` / `0` |
| **728** (582 / 146) | 1 | `cpu` | 5 | `0.842466` | `True` / `True` | `0.077613` | `0.076861 ± 0.001543` | `0.074267` | `0.077644` | `0.076870 ± 0.001547` | `0.074270` | `0` / `0` |
| **728** (582 / 146) | 1 | `cuda_baseline` | 5 | `0.842466` | `True` / `True` | `0.072456` | `0.072550 ± 0.008783` | `0.060061` | `0.074338` | `0.074679 ± 0.008874` | `0.062175` | `0.000243` / `0.000403` |
| **2912** (2329 / 583) | 3 | `sklearn (brute)` | 5 | `0.950257` | `True` / — | `0.002836` | `0.004432 ± 0.004418` | `0.001930` | `0.002836` | `0.004432 ± 0.004418` | `0.001930` | `0` / `0` |
| **2912** (2329 / 583) | 3 | `cpu` | 3 | `0.950257` | `True` / `True` | `4.671451` | `4.675308 ± 0.024654` | `4.652809` | `4.671455` | `4.675312 ± 0.024654` | `4.652813` | `0` / `0` |
| **2912** (2329 / 583) | 3 | `cuda_baseline` | 3 | `0.950257` | `True` / `True` | `1.413170` | `1.413908 ± 0.002236` | `1.412134` | `1.415205` | `1.415745 ± 0.002345` | `1.413717` | `0.000199` / `0.000129` |
| **3751** (3000 / 751) | 3 | `sklearn (brute)` | 5 | `0.990679` | `True` / — | `0.003863` | `0.005510 ± 0.004565` | `0.002663` | `0.003863` | `0.005510 ± 0.004565` | `0.002663` | `0` / `0` |
| **3751** (3000 / 751) | 3 | `cpu` | 3 | `0.990679` | `True` / `True` | `10.156374` | `10.158169 ± 0.072634` | `10.086449` | `10.156379` | `10.158174 ± 0.072634` | `10.086454` | `0` / `0` |
| **3751** (3000 / 751) | 3 | `cuda_baseline` | 3 | `0.990679` | `True` / `True` | `2.573164` | `2.578018 ± 0.010607` | `2.570706` | `2.576249` | `2.580540 ± 0.010170` | `2.573219` | `0.000276` / `0.000129` |
| **5824** (4659 / 1165) | 5 | `sklearn (brute)` | 5 | `0.920172` | `True` / — | `0.007471` | `0.007400 ± 0.000459` | `0.006683` | `0.007471` | `0.007400 ± 0.000459` | `0.006683` | `0` / `0` |
| **5824** (4659 / 1165) | 5 | `cpu` | 1 | `0.920172` | `True` / `True` | `37.921329` | `37.921329 ± 0.000000` | `37.921329` | `37.921334` | `37.921334 ± 0.000000` | `37.921334` | `0` / `0` |
| **5824** (4659 / 1165) | 5 | `cuda_baseline` | 3 | `0.920172` | `True` / `True` | `6.527474` | `6.521805 ± 0.013131` | `6.506791` | `6.529422` | `6.523901 ± 0.013387` | `6.508636` | `0.000150` / `0.000246` |
| **7111** (5688 / 1423) | 6 | `sklearn (brute)` | 5 | `0.958538` | `True` / — | `0.008787` | `0.009123 ± 0.000948` | `0.008239` | `0.008787` | `0.009123 ± 0.000948` | `0.008239` | `0` / `0` |
| **7111** (5688 / 1423) | 6 | `cpu` | 1 | `0.958538` | `True` / `True` | `75.840822` | `75.840822 ± 0.000000` | `75.840822` | `75.840828` | `75.840828 ± 0.000000` | `75.840828` | `0` / `0` |
| **7111** (5688 / 1423) | 6 | `cuda_baseline` | 3 | `0.958538` | `True` / `True` | `10.223829` | `10.214785 ± 0.102836` | `10.107725` | `10.227115` | `10.217589 ± 0.102944` | `10.110213` | `0.000254` / `0.000184` |
| **11648** (9318 / 2330) | 10 | `sklearn (brute)` | 5 | `0.926180` | `True` / — | `0.018004` | `0.019622 ± 0.003192` | `0.017258` | `0.018004` | `0.019622 ± 0.003192` | `0.017258` | `0` / `0` |
| **11648** (9318 / 2330) | 10 | `cpu` | 1 | `0.926180` | `True` / `True` | `316.659334` | `316.659334 ± 0.000000` | `316.659334` | `316.659342` | `316.659342 ± 0.000000` | `316.659342` | `0` / `0` |
| **11648** (9318 / 2330) | 10 | `cuda_baseline` | 3 | `0.926180` | `True` / `True` | `51.813176` | `51.661004 ± 0.331490` | `51.280750` | `51.815340` | `51.663186 ± 0.331924` | `51.282461` | `0.000170` / `0.000288` |

#### Bảng 2b: Hệ số tăng tốc Acceleration ($T_{\text{seq}} / T_{\text{cuda}}$) của `cuda_baseline` so với `cpu`

| `N` | `cpu` Median E2E (s) | `cuda_baseline` Kernel Median (s) | `cuda_baseline` E2E Median (s) | Acc. Kernel (Median) | Acc. Kernel (Mean) | Acc. E2E (Median) | Acc. E2E (Mean) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **728** | `0.077644` | `0.072456` | `0.074338` | `1.071177x` | `1.059424x` | `1.044479x` | `1.029343x` |
| **2912** | `4.671455` | `1.413170` | `1.415205` | `3.305653x` | `3.306657x` | `3.300903x` | `3.302369x` |
| **3751** | `10.156379` | `2.573164` | `2.576249` | `3.947038x` | `3.940302x` | `3.942314x` | `3.936453x` |
| **5824** | `37.921334` | `6.527474` | `6.529422` | `5.809496x` | `5.814545x` | `5.807762x` | `5.812678x` |
| **7111** | `75.840828` | `10.223829` | `10.227115` | `7.418045x` | `7.424613x` | `7.415662x` | `7.422576x` |
| **11648** | `316.659342` | `51.813176` | `51.815340` | `6.111560x` | `6.129562x` | `6.111305x` | `6.129303x` |

![Hình 4: So sánh thời gian thực thi CPU tuần tự và CUDA Baseline theo kích thước dữ liệu](figures/fig4_cpu_vs_cuda_scaling.png)

![Hình 5: Hệ số tăng tốc CUDA Baseline so với CPU tuần tự theo kích thước dữ liệu](figures/fig5_acceleration_vs_size.png)

---

### 3.3. Thí nghiệm 3: Khảo sát Threads per Block trên `N = 7111` (`n_train = 5688`, `n_test = 1423`, `k = 3`, `repeats = 3`)
*Nguồn: [`benchmarks/results/exp3_thread_sweep_20261128_081754.json`](../../benchmarks/results/exp3_thread_sweep_20261128_081754.json)*

| `threads_per_block` | `blocks` | Accuracy | Parity vs `sklearn` | `kernel_time_s` Median (s) | `kernel_time_s` Mean ± Std (s) | `kernel_time_s` Min (s) | `end_to_end_time_s` Median (s) | `end_to_end_time_s` Mean ± Std (s) | `end_to_end_time_s` Min (s) | `h2d` / `d2h` Median (s) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **16** | 89 | `0.958538` | `True` (0) | **`8.290869`** | `8.343433 ± 0.099811` | `8.280890` | **`8.293027`** | `8.345460 ± 0.099499` | `8.283143` | `0.000178` / `0.000141` |
| **32** | 45 | `0.958538` | `True` (0) | `11.202281` | `11.176865 ± 0.136821` | `11.029118` | `11.204051` | `11.178895 ± 0.137053` | `11.031007` | `0.000236` / `0.000355` |
| **64** | 23 | `0.958538` | `True` (0) | `11.099419` | `11.058960 ± 0.203916` | `10.837848` | `11.101481` | `11.061083 ± 0.203884` | `10.840023` | `0.000224` / `0.000277` |
| **128** | 12 | `0.958538` | `True` (0) | `11.142577` | `11.296876 ± 0.311508` | `11.092635` | `11.144455` | `11.298750 ± 0.311545` | `11.094464` | `0.000240` / `0.000130` |
| **256** | 6 | `0.958538` | `True` (0) | `12.123371` | `12.124817 ± 0.011354` | `12.114255` | `12.125418` | `12.126784 ± 0.011235` | `12.116295` | `0.000234` / `0.000205` |

![Hình 6: Thời gian thực thi CUDA Baseline theo số luồng trên mỗi block tại N=7111](figures/fig6_cuda_threads_sweep.png)

---

## 4. Phân tích Tương đồng & Khác biệt giữa Tái lập (`sm_89`) và Bài báo

### 4.1. Những điểm tương đồng được xác nhận
1. **Độ chính xác và tính nhất quán số học tuyệt đối:** Mọi bộ dữ liệu từ Iris (`1.0000`) đến toàn bộ 6 mốc kích thước tổng hợp (`0.842466` đến `0.990679`) và cả 5 cấu hình thread-block đều đạt `parity_vs_sklearn = True` và `parity_vs_cpu = True` (`0` mẫu sai lệch).
2. **Đường cong suy giảm hiệu năng CPU theo luật bình phương (Fig. 4):** Thời gian chạy CPU Bubble Sort tăng bùng nổ từ `0.077644s` (`N=728`) lên `75.840828s` (`N=7111`) và chạm `316.659342s` tại `N=11648` — tái hiện đúng nhận định của bài báo rằng CPU vượt ngưỡng `>200s` tại `N=11648`.
3. **Điểm hòa vốn trên dữ liệu nhỏ (Exp 1 Iris):** Ở kích thước nhỏ (`N=150`, `n_test=30`), CPU (`0.000780s`) nhanh hơn CUDA (`0.003433s` e2e; `0.002537s` kernel), đồng nhất với xu hướng trong bài báo (`0.001s` CPU vs `0.019s` CUDA). Nguyên nhân là độ trễ khởi chạy kernel, truyền PCIe và cấp phát `malloc`/`free` trên GPU lấn át lợi thế song song khi số truy vấn quá ít.

### 4.2. Những khác biệt định lượng và Lý giải kỹ thuật trung thực
Bên cạnh các xu hướng phù hợp, số liệu tái lập trung thực của phiên bản Listing 3 trên RTX 4050 cho thấy hai khác biệt lớn so với các con số tuyệt đối trong bài báo:
1. **Hệ số tăng tốc đạt đỉnh `7.42x` (`N=7111`) và `6.11x` (`N=11648`), thay vì `>2500x` như bài báo:**
   - Trong cài đặt trung thực theo Listing 3 (`src/cuda_baseline/knn.cu:38-82`), mỗi thread GPU thực hiện đầy đủ `malloc` mảng `dists`/`labels` kích thước `n_train` và chạy vòng lặp Bubble Sort $O(N_{\text{train}}^2)$ trên bộ nhớ heap toàn cục. Tại `N=11648` (`n_train = 9318`, `n_test = 2330`), mỗi trong số `2330` thread phải thực hiện ~`43.4 triệu` phép so sánh/hoán đổi trên heap chậm chạp, khiến riêng kernel CUDA đã mất `51.813176s`.
   - Đồng thời, CPU baseline của chúng tôi là mã C++ biên dịch tối ưu `g++ -O3` (`src/cpu/knn.py:45-55`) chạy trên Intel i5-12450H với bộ nhớ đệm L1/L2 CPU rất thân thiện cho truy cập tuần tự của Bubble Sort, đạt `316.659342s` ở `N=11648`. Do đó tỉ số $316.659342 / 51.815340 = 6.111305\text{x}$ phản ánh đúng giới hạn vật lý của một kernel vừa cấp phát heap vừa chạy $O(N^2)$ Bubble Sort trên mỗi thread.
   - Con số `>2500x` tại `N=11648` và `~0.053s` tại `N=7111` trong bài báo gợi ý rằng kết quả benchmark thực tế mà tác giả chạy để vẽ Fig. 4–6 nhiều khả năng không sử dụng đúng hoàn toàn thuật toán Bubble Sort $O(N_{\text{train}}^2)$ + `malloc` trên heap trong mỗi thread như mã giả Listing 3, hoặc sử dụng một bản CPU baseline chậm hơn đáng kể (ví dụ Python thuần/không bật `-O3`).
2. **Thí nghiệm 3 (`N=7111`) nhanh nhất tại `tpb = 16` (`8.290869s`) thay vì `tpb = 32` (`~0.053s`):**
   - Trong bài báo, RTX 3070 (`sm_86`) nhanh nhất ở `tpb = 32` (`~0.053s`). Trên RTX 4050 (`sm_89`, ít SM hơn RTX 3070), với `n_test = 1423`, cấu hình `tpb = 256` chỉ tạo ra `6` blocks, khiến phần lớn các SM của GPU hoàn toàn nhàn rỗi (`12.123371s`).
   - Khi hạ xuống `tpb = 16`, số blocks tăng lên `89` blocks, phủ kín toàn bộ các SM trên RTX 4050 và phân tán áp lực cấp phát heap / độ trễ bộ nhớ đều hơn giữa các SM, giúp rút thời gian kernel xuống `8.290869s` (nhanh hơn `31.6%` so với `tpb = 256`, và nhanh hơn `11.202281s` tại `tpb = 32` với `45` blocks). Từ `tpb = 32` đến `128`, thời gian đi ngang quanh `11.10s–11.20s` trước khi chậm thêm ở `tpb = 256` (`12.123371s`) do thiếu block để lấp đầy các SM.
3. **Tỷ trọng `kernel_time_s` vs `end_to_end_time_s` và đối chứng `sklearn (brute)`:**
   - Từ `N = 2912` đến `N = 11648`, `h2d_median` (`0.000150s–0.000276s`) và `d2h_median` (`0.000129s–0.000288s`) cộng gộp luôn nhỏ hơn `0.0033s`, nên `kernel_time_s` chiếm `>99.7%` `end_to_end_time_s`.
   - Trong khi đó, `sklearn (brute)` sử dụng phép tính khoảng cách vectorized (BLAS) kết hợp chọn lọc tuyến tính `argpartition` chỉ mất `0.018004s` tại `N=11648` — nhanh hơn `cuda_baseline` (`51.815340s`) tới **`~2,878x`**. Điều này chứng minh rào cản hiệu năng nằm hoàn toàn ở thiết kế thuật toán trong kernel chứ không phải ở giao tiếp PCIe.

---

## 5. Cầu nối sang Giai đoạn 3: 5 Nút thắt Cổ chai cần Tối ưu trên CUDA

Phân tích mã nguồn [`src/cuda_baseline/knn.cu`](../../src/cuda_baseline/knn.cu) và số liệu Giai đoạn 2 chỉ ra 5 nút thắt cốt lõi làm định hướng trực tiếp cho các biến thể tối ưu CUDA ở Giai đoạn 3:

1. **Cấp phát `malloc`/`free` bên trong kernel (`src/cuda_baseline/knn.cu:38-43, 105-107`):** Mỗi thread gọi `malloc` ba lần trên device heap toàn cục, buộc phải cấu hình `cudaLimitMallocHeapSize` lớn (tới `1536 MiB`), gây phân mảnh, tăng độ trễ truy cập bộ nhớ toàn cục và dễ gặp OOM khi $N_{\text{train}} \times N_{\text{test}}$ tăng cao. *Hướng khắc phục:* Loại bỏ hoàn toàn `malloc`/`free` trong kernel; dùng thanh ghi/shared memory cho danh sách Top-$k$ hoặc cấp phát trước bộ đệm cố định từ host.
2. **Sắp xếp Bubble Sort $O(N_{\text{train}}^2)$ (`src/cuda_baseline/knn.cu:70-82`):** Vòng lặp lồng nhau hoán đổi toàn bộ mảng `dists` và `labels` kích thước `n_train` trên global memory trong khi thuật toán KNN chỉ cần đúng `k = 3` láng giềng nhỏ nhất. *Hướng khắc phục:* Thay bằng thuật toán duy trì Top-$k$ trực tuyến $O(N_{\text{train}} \cdot k)$ trong thanh ghi (register insertion/max-heap) hoặc rút gọn song song (parallel reduction / warp-select).
3. **Tính `sqrtf()` dư thừa cho mọi cặp điểm (`src/cuda_baseline/knn.cu:65`):** Hàm căn bậc hai $\sqrt{x}$ đồng biến trên miền không âm; việc gọi `sqrtf(sum)` cho $N_{\text{test}} \times N_{\text{train}}$ cặp điểm tốn chu kỳ tính toán SFU không cần thiết. *Hướng khắc phục:* So sánh trực tiếp bình phương khoảng cách $\sum (x_d - y_d)^2$.
4. **Truy cập bộ nhớ toàn cục không kết dính — Uncoalesced Global Memory (`src/cuda_baseline/knn.cu:53-64`):** Các thread liền kề đọc `te_row` ở các bước nhảy cách nhau `n_features` phần tử và cùng đọc tuần tự các hàng `tr_row` với sải bước không tối ưu, không tái sử dụng dữ liệu huấn luyện qua Shared Memory. *Hướng khắc phục:* Áp dụng Shared Memory Tiling (nạp từng khối `x_train` vào `__shared__` để tái sử dụng cho mọi thread trong block) và tối ưu bố cục dữ liệu (coalesced / SoA).
5. **Độ mịn song song thô — 1 thread cho mỗi mẫu test (`src/cuda_baseline/knn.cu:33-36`):** Khi `n_test` chỉ có vài trăm đến vài nghìn mẫu (ví dụ `1423` ở `N=7111`), số lượng thread tối đa chỉ bằng `n_test`, không đủ khối lượng công việc và số block để giữ bão hòa các SM ở `tpb=256` (như đã thấy ở Exp 3). *Hướng khắc phục:* Chuyển sang song song hóa 2D (nhiều thread hoặc cả block/warp hợp tác tính khoảng cách và rút gọn cho một hoặc một nhóm truy vấn).

---

> **Ghi chú đối chiếu phương pháp đo giữa Giai đoạn 2 và Giai đoạn 3:**
> - Trong Giai đoạn 2, `scikit-learn` (`KNeighborsClassifier(algorithm="brute", metric="euclidean")`) sử dụng mặc định `n_jobs=1` (đơn luồng) và được đo bằng `time.perf_counter()` quanh `predict()`, trong khi thời gian E2E của GPU dùng `cudaEvent` bên trong thư viện C (`h2d + kernel + d2h`, không bao gồm chi phí gọi Python/ctypes).
> - Sự chênh lệch nhỏ giữa các phiên chạy riêng lẻ (ví dụ thời gian `sklearn` ở `N=728` hay `N=11648` giữa Giai đoạn 2 và các lần đo khác) là hiện tượng bình thường của điều tiết nhiệt và xung nhịp động trên CPU/GPU laptop dưới WSL2. Để so sánh công bằng tuyệt đối cùng điều kiện đo (`wall_e2e` phía Python, cả `n_jobs=1` lẫn `n_jobs=-1`, chạy xen kẽ `15` lượt kèm `Median / IQR / Min`), xem báo cáo Giai đoạn 3 tại [`reports/cuda_optimization/README.md`](../cuda_optimization/README.md).
