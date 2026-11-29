# Báo cáo Phân tích & Tối ưu hóa KudaNN trên CUDA (`sm_89`) — Giai đoạn 3

Báo cáo này trình bày kết quả chẩn đoán các nút thắt cổ chai của phiên bản cơ sở **KudaNN** (*Paralleled K-Nearest Neighbors Algorithm*, ENSIAS — Listing 3), nghiên cứu tách từng yếu tố (**Ablation Study** `W3 → W1 → W2`), thiết kế kiến trúc của **4 biến thể tối ưu hóa CUDA độc lập (`v1` → `v4`)**, dữ liệu biên dịch `ptxas`, và đánh giá thực nghiệm xen kẽ công bằng (`15` lần lặp) trên **4 chế độ tải (Regime A, B, C, D)** trên phần cứng mục tiêu **NVIDIA GeForce RTX 4050 Laptop GPU (`sm_89`)**.

> **Nguyên tắc dữ liệu & phạm vi đo lường:** Toàn bộ số liệu, thông số phần cứng, thống kê `ptxas`, và trích dẫn mã nguồn trong báo cáo này được trích xuất trực tiếp từ các tệp artifact đã lưu và mã nguồn thực tế trong repository:
> - Tài nguyên biên dịch & thông số GPU: [`benchmarks/results/opt_ptxas_resources.json`](../../benchmarks/results/opt_ptxas_resources.json)
> - Thí nghiệm tách biến tối ưu (Ablation `W3 → W1 → W2`): [`benchmarks/results/opt_ablation_w1_w2_w3.json`](../../benchmarks/results/opt_ablation_w1_w2_w3.json) ([CSV](../../benchmarks/results/opt_ablation_w1_w2_w3.csv))
> - Regime A — Iris (`N=150`): [`benchmarks/results/opt_regime_a_iris.json`](../../benchmarks/results/opt_regime_a_iris.json) ([CSV](../../benchmarks/results/opt_regime_a_iris.csv))
> - Regime A — Paper Scaling (`N=150..11648`): [`benchmarks/results/opt_regime_a_paper_scaling.json`](../../benchmarks/results/opt_regime_a_paper_scaling.json) ([CSV](../../benchmarks/results/opt_regime_a_paper_scaling.csv))
> - Regime B — Dimensionality Sweep (`D=5..128`): [`benchmarks/results/opt_regime_b_dim_sweep.json`](../../benchmarks/results/opt_regime_b_dim_sweep.json) ([CSV](../../benchmarks/results/opt_regime_b_dim_sweep.csv))
> - Regime C — $k$-Value Sweep (`k=1..63`): [`benchmarks/results/opt_regime_c_k_sweep.json`](../../benchmarks/results/opt_regime_c_k_sweep.json) ([CSV](../../benchmarks/results/opt_regime_c_k_sweep.csv))
> - Regime D — Beyond-Paper Large-$N$ (`N=11648..50000`): [`benchmarks/results/opt_regime_d_large_n.json`](../../benchmarks/results/opt_regime_d_large_n.json) ([CSV](../../benchmarks/results/opt_regime_d_large_n.csv))
> - Dữ liệu đối chiếu Giai đoạn 2 (`cpu bubble`, `cuda_baseline`): [`exp1_iris_20261128_081754.json`](../../benchmarks/results/exp1_iris_20261128_081754.json) và [`exp2_scaling_20261128_081754.json`](../../benchmarks/results/exp2_scaling_20261128_081754.json)

---

## 1. Phần cứng, Phương pháp Đo lường Công bằng & Giới hạn Môi trường

### 1.1. Thông số Phần cứng & Môi trường Thực thi
*Nguồn: [`benchmarks/results/opt_ptxas_resources.json`](../../benchmarks/results/opt_ptxas_resources.json) & metadata trong `benchmarks/results/opt_regime_*.json`.*

| Thành phần | Giá trị đo được thực tế | Ý nghĩa đối với tối ưu hóa CUDA KNN |
| :--- | :--- | :--- |
| **GPU** | `NVIDIA GeForce RTX 4050 Laptop GPU` (`sm_89`) | Kiến trúc Ada Lovelace (`compute_capability = 8.9`) |
| **Streaming Multiprocessors (SM)** | `20` SMs (`1536` threads/SM, `warp_size = 32`) | Tổng công suất tối đa: `960` warps đồng thời (`30,720` threads) |
| **Giới hạn Block / SM** | `1024` threads/block; `65,536` regs/SM (`65,536` regs/block) | `tpb=256` với `>64` regs/thread giới hạn occupancy xuống $\le 3$ blocks/SM (`50%`) |
| **Shared Memory** | `49,152 B` (`48 KiB`)/block; `102,400 B` (`100 KiB`)/SM | Đủ chứa các tile `X_train` hoặc query/histogram mà không cần opt-in `>48 KiB` |
| **L2 Cache** | `25,165,824 B` (**`24.0 MiB`**) | Chứa trọn `X_train` nhỏ nhưng tràn ngay nếu ghi ma trận khoảng cách $N_{test} \times N_{train}$ |
| **VRAM & Băng thông lý thuyết** | `6,438,780,928 B` (`6140.5 MiB` / `6141 MiB`); bus `96-bit`, `8001 MHz` $\Rightarrow$ **`192.02 GB/s`** | Bus ngoài hẹp (`96-bit`); rất nhạy cảm với truy cập uncoalesced và ghi/đọc ma trận trung gian |
| **Xung nhịp GPU** | Base `1605 MHz` (max boost `3105 MHz`) | Dao động xung boost/thermal trên GPU laptop dưới WSL2 có thể tạo độ phân tán (IQR) |
| **CPU & Phần mềm** | `12th Gen Intel(R) Core(TM) i5-12450H` (`12` logical cores), Driver `610.78`, `CUDA 13.3 (V13.3.73)`, Python `3.14.4`, NumPy `2.5.5`, scikit-learn `1.9.1`, Matplotlib `3.11.2` | Biên dịch với `nvcc -O3 -arch=sm_89`; độ chính xác `float32` (`CUBLAS_DEFAULT_MATH`) khớp 100% `sklearn` |

### 1.2. Phương pháp Đo lường & Cách hiểu Số liệu Speedup
Để khắc phục sai lệch khi đo chéo giữa các phiên chạy và khác biệt ranh giới đo giữa Python với C/CUDA:
1. **Chạy xen kẽ cùng phiên (Interleaved Round-Robin, `repeats = 15`):** Tại mỗi cấu hình `(N, D, k)`, `benchmarks/opt_suite.py` thực hiện `warmup = 3` và xoay vòng xen kẽ toàn bộ các backend (`sklearn_brute (n_jobs=1)`, `sklearn_brute_mt (n_jobs=-1)`, `cpu (partial_sort)`, `v1`, `v2`, `v3`, `v4`) qua `15` lượt lặp (`cpu partial_sort` ở `N >= 25000` dùng `5` lượt để kiểm soát thời gian chạy) nhằm chia đều tác động điều tiết nhiệt (thermal throttling) / boost xung nhịp giữa các backend.
2. **Tách rõ 3 tầng thời gian:**
   - **`wall_e2e_time_s` (Chính để so sánh công bằng với `sklearn`):** Đo bằng `time.perf_counter()` ở phía Python bao trọn `backend.predict(X_test)`, bao gồm cả kiểm tra input, ctypes FFI, truyền dữ liệu host-device, kernel GPU, đồng bộ và trả về mảng NumPy — đúng cùng ranh giới đo với `sklearn.neighbors.KNeighborsClassifier.predict()`. Lưu ý `X_train` đã được nạp trong `fit()` ở cả `sklearn` và các backend KudaNN `v1`–`v4`.
   - **`end_to_end_time_s` (`cudaEvent` bên trong C/CUDA):** Đo chi phí truyền `X_test` (H2D) + toàn bộ kernel + đọc `y_pred` (D2H) + bộ đệm thiết bị ở tầng native.
   - **`kernel_time_s`:** Đo riêng phần thực thi tính toán trên GPU (hoặc hàm lõi C++ với CPU).
3. **Báo cáo `Median`, `IQR` ($Q_{75} - Q_{25}$), và `Min`:** GPU laptop trên WSL2 có thể gặp gai trễ hoặc tụt xung ngắn hạn giữa các lượt lặp (ví dụ `v4` ở Regime B `D=5` có `min = 1.5370 ms` nhưng `median = 11.2568 ms`, `iqr = 9.7449 ms`, hay `v1` ở `D=128` có `iqr = 248.5556 ms`). Cặp `median + IQR + min` phản ánh trung thực cả hiệu năng điển hình lẫn mức nhiễu hệ thống.
4. **Phân biệt Speedup Thuật toán vs Speedup Phần cứng:** Tỷ lệ tăng tốc lên tới hàng chục nghìn lần so với `cuda_baseline` hay `cpu (bubble)` chủ yếu đến từ **đổi độ phức tạp thuật toán** ($O(N_{\text{train}}^2)$ Bubble Sort $\rightarrow O(N_{\text{train}} \log k)$ Top-$k$, được chứng minh trực tiếp ở Mục 2). Do đó, báo cáo lấy **Speedup `wall_e2e` so với `sklearn (brute, n_jobs=1)` và `sklearn (brute, n_jobs=-1)`** làm thước đo thực chất hàng đầu.
5. **Giới hạn công cụ trong môi trường đo:** Công cụ phân tích phần cứng NVIDIA Nsight Compute/Systems (`ncu`/`nsys`) và các thư viện đối chiếu GPU bên ngoài (`torch`, `faiss`, `cupy`) **không được cài đặt** trong môi trường thực nghiệm này. Các lập luận về occupancy, băng thông và tràn L2 dựa trên số liệu biên dịch `ptxas`, mô hình lưu lượng bộ nhớ định lượng và thực nghiệm ablation thay cho hardware performance counters trực tiếp.

---

## 2. Chẩn đoán 6 Điểm yếu (`W1`–`W6`) & Thí nghiệm Tách biến (`W3 → W1 → W2`)

### 2.1. Sáu Điểm yếu Cấu trúc của `cuda_baseline` (Listing 3)
Phiên bản cơ sở [`src/cuda_baseline/knn.cu`](../../src/cuda_baseline/knn.cu) triển khai trung thực Listing 3 của bài báo gốc (`40` registers, `0 B` stack, `0/0` spills). Tại `N = 11648` (`9318/2330`, `D = 5`, `k = 3`), kernel tốn **`51,813.18 ms`** (`51.82 s`).

| Mã | Điểm yếu trong `cuda_baseline` | Dẫn chứng mã nguồn (`file:line`) | Tác động kiến trúc & Định lượng |
| :--- | :--- | :--- | :--- |
| **W1** | **Cấp phát `malloc`/`free` động trong kernel** | [`src/cuda_baseline/knn.cu:38-51`](../../src/cuda_baseline/knn.cu#L38-L51), [`L105-107`](../../src/cuda_baseline/knn.cu#L105-L107), [`L207-239`](../../src/cuda_baseline/knn.cu#L207-L239) | Mỗi thread gọi `malloc` 3 lần trên global device heap (tại `N=11648`, cần `74,556 B/thread`, phải nâng `cudaLimitMallocHeapSize` tới `1536 MiB`), gây tranh chấp khóa heap và trễ truy cập global heap. |
| **W2** | **Bubble Sort $O(N_{\text{train}}^2)$ trên toàn mảng khoảng cách** | [`src/cuda_baseline/knn.cu:70-82`](../../src/cuda_baseline/knn.cu#L70-L82) | Sắp xếp nổi bọt toàn bộ `n_train` phần tử dù chỉ cần $k$ láng giềng. Tại `N=11648`, mỗi trong `2330` thread thực hiện $9318 \times 9317 / 2 \approx 43.41\text{ triệu}$ phép so sánh/hoán đổi trên global heap (`~101.14 tỷ` lượt toàn kernel). |
| **W3** | **Gọi `sqrtf()` dư thừa cho mọi cặp điểm** | [`src/cuda_baseline/knn.cu:65`](../../src/cuda_baseline/knn.cu#L65) | Hàm $x \mapsto \sqrt{x}$ đồng biến trên $[0, +\infty)$, nên $\|x - y\|_2^2$ giữ nguyên thứ tự láng giềng. |
| **W4** | **Truy cập Global Memory uncoalesced (AoS `[N, D]`)** | [`src/cuda_baseline/knn.cu:53-67`](../../src/cuda_baseline/knn.cu#L53-L67) | Các thread liền kề đọc `te_row[d]` với bước nhảy `stride = D`; không tái sử dụng `X_train` qua `__shared__`. Khi `D` tăng lên `128`, `v1` (giữ AoS) sụt nặng và chậm hơn `sklearn`. |
| **W5** | **Độ mịn song song thô: 1 thread / 1 truy vấn** | [`src/cuda_baseline/knn.cu:33-36`](../../src/cuda_baseline/knn.cu#L33-L36), [`L242`](../../src/cuda_baseline/knn.cu#L242) | Số block bằng $\lceil N_{\text{test}} / 256 \rceil$. Tại Iris (`1` block) hay `N=7111` (`6` blocks), đa số trong `20` SMs của RTX 4050 bị nhàn rỗi. |
| **W6** | **Cấp phát & sao chép lại `X_train` ở mỗi lần `predict()`** | [`src/cuda_baseline/knn.cu:189-198`](../../src/cuda_baseline/knn.cu#L189-L198), [`L278-287`](../../src/cuda_baseline/knn.cu#L278-L287) | Trả chi phí `cudaMalloc` + `cudaMemcpy` + `cudaFree` trên mỗi lần dự đoán thay vì giữ `X_train` sau `fit()`. |

### 2.2. Thí nghiệm Tách yếu tố Tối ưu (Ablation Study: `W3 → W1 → W2`)
*Nguồn: [`benchmarks/ablation_kernels.cu`](../../benchmarks/ablation_kernels.cu), [`benchmarks/ablation.py`](../../benchmarks/ablation.py), [`benchmarks/results/opt_ablation_w1_w2_w3.json`](../../benchmarks/results/opt_ablation_w1_w2_w3.json).*

Để tách bạch mức đóng góp thực sự của từng thay đổi so với `cuda_baseline` (thay vì gộp chung trong `v1`), ta đo chuỗi biến thể tuần tự trên 1-thread/query với dữ liệu `N = 2912` (`2329/583`, `reps = 3`) và `N = 7111` (`5688/1423`, `reps = 2`), tất cả đều đạt **`mismatches_vs_sklearn = 0`**:

| Quy mô `N` | Bước Ablation | Thay đổi cô lập | `kernel` Median (ms) | `kernel` IQR / Min (ms) | `e2e` Median (ms) | Tăng tốc tích lũy (vs `A0`) | Tăng tốc từng bước (vs bước trước) |
| :---: | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **2912** | `A0_baseline` | Listing 3 (`malloc` + `sqrtf` + Bubble) | `1,411.1056` | `3.6920` / `1,408.4844` | `1,412.6521` | `1.00x` | `1.00x` |
| **2912** | `A1_no_sqrtf` | Khử **W3** (bỏ `sqrtf()`) | `1,409.7633` | `3.5768` / `1,406.6862` | `1,411.7136` | `1.00x` | **`1.00x`** |
| **2912** | `A2_no_malloc` | Khử **W3 + W1** (bộ đệm cấp phát sẵn thay `malloc`) | `1,323.4288` | `1.3389` / `1,321.7269` | `1,327.1536` | `1.07x` | **`1.07x`** |
| **2912** | `A3_topk_heap` | Khử **W3 + W1 + W2** (Max-Heap $O(N \log k)$ trong stack) | **`0.6062`** | `0.0154` / `0.6011` | **`1.6733`** | **`2,327.76x`** | **`2,183.13x`** |
| **7111** | `A0_baseline` | Listing 3 (`malloc` + `sqrtf` + Bubble) | `10,098.1582` | `3.0098` / `10,095.1484` | `10,100.8359` | `1.00x` | `1.00x` |
| **7111** | `A1_no_sqrtf` | Khử **W3** (bỏ `sqrtf()`) | `10,097.7080` | `8.6680` / `10,089.0400` | `10,100.3555` | `1.00x` | **`1.00x`** |
| **7111** | `A2_no_malloc` | Khử **W3 + W1** (bộ đệm cấp phát sẵn thay `malloc`) | `8,845.8169` | `0.3921` / `8,845.4248` | `8,851.0249` | `1.14x` | **`1.14x`** |
| **7111** | `A3_topk_heap` | Khử **W3 + W1 + W2** (Max-Heap $O(N \log k)$ trong stack) | **`1.5001`** | `0.0184` / `1.4817` | **`2.6627`** | **`6,731.75x`** | **`5,896.90x`** |

![Hình 5: Thí nghiệm Ablation tách đóng góp của -W3, -W1 và -W2](figures/opt_fig5_ablation_w1_w2_w3.png)

**Kết luận từ Ablation:**
- Trong khi Bubble Sort $O(N^2)$ vẫn tồn tại, chi phí SFU `sqrtf()` (**W3**) hoàn toàn bị che khuất (`1.00x`), và ngay cả việc loại bỏ `malloc`/`free` trên heap (**W1**) chỉ giúp giảm **`1.07x–1.14x`** do phần áp đảo thời gian vẫn nằm ở hàng chục triệu vòng lặp hoán đổi trên global memory.
- **99.98%+ mức tăng tốc từ `A0` lên `A3` đến từ W2** (`2,183.13x` tại `N=2912`, `5,896.90x` tại `N=7111`): chuyển từ Bubble Sort $O(N_{\text{train}}^2)$ sang Max-Heap cục bộ $O(N_{\text{train}} \log k)$. Điều này khẳng định con số hàng chục nghìn lần so với `cuda_baseline` là **cải tiến thuật toán + GPU**, còn đánh giá năng lực song song hóa GPU thuần túy phải đối chiếu trực tiếp với `sklearn (brute)` ở Mục 4.

---

## 3. Thiết kế Kiến trúc & Tài nguyên Biên dịch (`ptxas`) của 4 Biến thể (`v1` → `v4`)

Cả 4 biến thể đều tuân thủ giao diện [`BaseKNN`](../../src/common/interface.py), tiền tải dữ liệu huấn luyện trong `_on_fit()`, sử dụng khoảng cách bình phương `float32`, từ chối đầu vào `NaN`/`Inf`, và bảo toàn quy tắc phá vỡ đồng hạng tất định (chỉ số train nhỏ hơn thắng khi khoảng cách bằng nhau; mã lớp nhỏ hơn thắng khi số phiếu bằng nhau).

### 3.1. Tổng quan Kiến trúc So sánh

| Biến thể & Đường dẫn | Điểm yếu khắc phục | Bố cục dữ liệu | Độ mịn song song | Thuật toán Top-$k$ & Bỏ phiếu | Chiến lược Bộ nhớ / VRAM |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **`cuda_baseline`** (`src/cuda_baseline/`) | — (Chuẩn đối chiếu) | AoS `[N, D]` | 1 thread / query | `malloc` + Bubble Sort $O(N^2)$ + `sqrtf` | Device heap (`<=1536 MiB`), cấp phát lại mỗi `predict` |
| **`v1_no_malloc_topk`** (`src/cuda_opt/v1_no_malloc_topk/`) | **W1, W2, W3, W6** | AoS `[N, D]` | 1 thread / query | 3 nhánh: `k=1` thanh ghi; `k<=32` Max-Heap cục bộ $O(N \log k)$; `k>32` Max-Heap trên global scratch kết dính `[k, n_test]` | Cache `X_train`/`y_train` khi `fit`; tái sử dụng buffer `X_test`/scratch |
| **`v2_shared_mem_tiling`** (`src/cuda_opt/v2_shared_mem_tiling/`) | **W1, W2, W3, W4, W6** | SoA chuyển vị `[D, N]` trên GPU | 1 thread / query (unroll `4` mẫu train/bước) | `K_CAP in {1,4,8,16,32}` insertion sort trong thanh ghi; `k>32` fallback mảng scratch kết dính `[k, n_test]` | Nạp tile `X_train_T` (`tile_n <= 256`, $\le 48\text{ KiB}$) vào `__shared__`; cache `X_train_T` & buffer test |
| **`v3_2d_parallel_distance`** (`src/cuda_opt/v3_2d_parallel_distance/`) | **W1, W2, W3, W4, W5, W6** | `X_train_T` `[D, N]`, `X_test` `[N_test, D]` | **1 block / query** (`grid = n_test`, `tpb` threads hợp tác) | Mỗi thread chọn top `B in {1,8,16}` cục bộ + `__shfl_down_sync` + SMEM rút gọn lặp theo lô `ceil(k/B)` | Lưu `s_query[D]` (`<=8 KiB`) và `s_votes[C]` (`<=4 KiB`) trong `__shared__`; không tạo ma trận khoảng cách $O(N_{test} N_{train})$ |
| **`v4_gemm_distance`** (`src/cuda_opt/v4_gemm_distance/`) | **W1, W2, W3, W4, W5, W6** | Row-major cho `cublasSgemm` (`CUBLAS_OP_T, CUBLAS_OP_N`) | **cuBLAS SGEMM** + **1 block / query** | `k=1` warp-min; `k<=64` per-thread Max-Heap + Heapsort + $k$ warp-min merges; `k>64` chia chunk `64` | Cache persistent `d_x_train`, `train_norms`, `d_feature_mean` (mean-centering tránh mất chính xác offset lớn) & **tái sử dụng toàn bộ workspace + CUDA events**; chia batch `MAX_TEMP_BYTES = 256 MiB` |

### 3.2. Thống kê Tài nguyên Biên dịch `ptxas` (`nvcc -O3 -arch=sm_89 --ptxas-options=-v`)
*Nguồn: [`benchmarks/results/opt_ptxas_resources.json`](../../benchmarks/results/opt_ptxas_resources.json) (toàn bộ 25 kernel đều có **`0` bytes spill stores và `0` bytes spill loads**).*

| Biến thể | Kernel Entry Function | Regs | Stack Frame (B) | Spill Stores / Loads (B) | Static SMEM (B) | Barriers | `cmem[0]` (B) | Compile Time (ms) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`cuda_baseline`** | `kudann_baseline_kernel` | 40 | 0 | 0 / 0 | 0 | 0 | 412 | 27.167 |
| **`v1`** | `kudann_opt_v1_k1_kernel` | 40 | 0 | 0 / 0 | 0 | 0 | 396 | 11.597 |
| **`v1`** | `kudann_opt_v1_fast_topk_kernel` (`k<=32`) | 40 | 512 | 0 / 0 | 0 | 0 | 404 | 31.752 |
| **`v1`** | `kudann_opt_v1_scratch_topk_kernel` (`k>32`) | 40 | 256 | 0 / 0 | 0 | 0 | 420 | 35.954 |
| **`v2`** | `transpose_row_to_col_kernel` | 22 | 0 | 0 / 0 | 4224 | 1 | 376 | 3.392 |
| **`v2`** | `kudann_v2_topk_kernel<1, false>` / `<1, true>` | 40 / 40 | 0 / 32 | 0 / 0 | 0* | 0 / 1 | 408 | 19.428 / 27.029 |
| **`v2`** | `kudann_v2_topk_kernel<4, false>` / `<4, true>` | 40 / 48 | 320 / 320 | 0 / 0 | 0* | 0 / 1 | 408 | 27.118 / 40.175 |
| **`v2`** | `kudann_v2_topk_kernel<8, false>` / `<8, true>` | 48 / 56 | 352 / 352 | 0 / 0 | 0* | 0 / 1 | 408 | 33.468 / 44.417 |
| **`v2`** | `kudann_v2_topk_kernel<16, false>` / `<16, true>` | **80 / 80** | 416 / 416 | 0 / 0 | 0* | 0 / 1 | 408 | 52.128 / 67.393 |
| **`v2`** | `kudann_v2_topk_kernel<32, false>` / `<32, true>` | **95 / 95** | 288 / 288 | 0 / 0 | 0* | 0 / 1 | 408 | 126.004 / 124.470 |
| **`v2`** | `kudann_v2_topk_scratch_kernel<false>` / `<true>` | 40 / 48 | 256 / 256 | 0 / 0 | 0* | 0 / 1 | 432 | 82.613 / 104.198 |
| **`v3`** | `kudann_v3_kernel<1>` | 40 | 0 | 0 / 0 | 12692 | 1 | 412 | 58.961 |
| **`v3`** | `kudann_v3_kernel<8>` | 64 | 0 | 0 / 0 | 12692 | 1 | 412 | 68.453 |
| **`v3`** | `kudann_v3_kernel<16>` | 64 | 0 | 0 / 0 | 12692 | 1 | 412 | 77.588 |
| **`v4`** | `compute_squared_norms_kernel` | 20 | 0 | 0 / 0 | 128 | 1 | 384 | 5.616 |
| **`v4`** | `topk_vote_k1_kernel` | 23 | 0 | 0 / 0 | 256 | 1 | 400 | 9.624 |
| **`v4`** | `topk_vote_small_k_kernel<16>` | 34 | 128 | 0 / 0 | 2564 | 1 | 408 | 28.180 |
| **`v4`** | `topk_vote_small_k_kernel<64>` | 34 | 512 | 0 / 0 | 2564 | 1 | 408 | 28.489 |
| **`v4`** | `topk_vote_large_k_kernel` (`k>64`) | 36 | 512 | 0 / 0 | 2308 | 1 | 416 | 24.973 |

*\*Lưu ý: Các kernel `v2` dùng `extern __shared__ unsigned char smem_raw[]` nên `ptxas` báo static SMEM là `0 B`; dung lượng dynamic SMEM thực cấp khi launch là `tile_n * (n_features + 1) * 4 B` (`6,144 B` tại `D=5, tile_n=256`; `17,408 B` tại `D=16, tile_n=256`; `33,792 B` tại `D=32, tile_n=256`; `41,600 B` tại `D=64, tile_n=160`; `33,024 B` tại `D=128, tile_n=64`).*

### 3.3. Chi tiết Thiết kế & Dẫn chứng Mã nguồn từng Biến thể

1. **`v1_no_malloc_topk`** ([`knn.cu`](../../src/cuda_opt/v1_no_malloc_topk/knn.cu), [`knn.py`](../../src/cuda_opt/v1_no_malloc_topk/knn.py)):
   - Lưu trữ dai dẳng `d_x_train`, `d_y_train` trong `KudaNNOptV1Handle` khi `fit()` ([`knn.cu:24-38`](../../src/cuda_opt/v1_no_malloc_topk/knn.cu#L24-L38), [`L375-456`](../../src/cuda_opt/v1_no_malloc_topk/knn.cu#L375-L456)), tái sử dụng `d_x_test`/`d_y_pred` và scratch theo `test_capacity`/`scratch_capacity` ([`L526-560`](../../src/cuda_opt/v1_no_malloc_topk/knn.cu#L526-L560)).
   - Loại bỏ `sqrtf()` bằng `squared_euclidean()` ([`L44-54`](../../src/cuda_opt/v1_no_malloc_topk/knn.cu#L44-L54)); chuyên biệt hóa `k=1` thanh ghi ([`L56-86`](../../src/cuda_opt/v1_no_malloc_topk/knn.cu#L56-L86)), `2 <= k <= 32` max-heap trên local stack (`kFastTopKMax = 32`, `512 B` frame, [`L7-8`](../../src/cuda_opt/v1_no_malloc_topk/knn.cu#L7-L8), [`L88-203`](../../src/cuda_opt/v1_no_malloc_topk/knn.cu#L88-L203)), và `k > 32` max-heap trên global scratch kết dính ([`L205-339`](../../src/cuda_opt/v1_no_malloc_topk/knn.cu#L205-L339)).

2. **`v2_shared_mem_tiling`** ([`knn.cu`](../../src/cuda_opt/v2_shared_mem_tiling/knn.cu), [`knn.py`](../../src/cuda_opt/v2_shared_mem_tiling/knn.py)):
   - Chuyển vị `X_train` lúc `fit` ([`L666-674`](../../src/cuda_opt/v2_shared_mem_tiling/knn.cu#L666-L674)) và `X_test` lúc `predict` ([`L855-860`](../../src/cuda_opt/v2_shared_mem_tiling/knn.cu#L855-L860)) sang bố cục SoA `[D, N]` qua `transpose_row_to_col_kernel` dùng `__shared__ float tile[32][33]` chống bank conflict ([`L42-72`](../../src/cuda_opt/v2_shared_mem_tiling/knn.cu#L42-L72)).
   - Nạp hợp tác từng khối `tile_n <= 256` vào dynamic `__shared__` $\le 48\text{ KiB}$ ([`L199-216`](../../src/cuda_opt/v2_shared_mem_tiling/knn.cu#L199-L216), [`L815-838`](../../src/cuda_opt/v2_shared_mem_tiling/knn.cu#L815-L838)) với unroll 4 (`j_local += 4`, [`L219-268`](../../src/cuda_opt/v2_shared_mem_tiling/knn.cu#L219-L268)).
   - Với `k <= 32`, dùng template `K_CAP in {1,4,8,16,32}` (`insert_topk_reg` insertion sort trong thanh ghi, [`L74-109`](../../src/cuda_opt/v2_shared_mem_tiling/knn.cu#L74-L109), [`L863-912`](../../src/cuda_opt/v2_shared_mem_tiling/knn.cu#L863-L912)); khi `k > 32`, fallback về `kudann_v2_topk_scratch_kernel` gọi `insert_topk_scratch` $O(k)$ tuyến tính trên global scratch ([`L332-369`](../../src/cuda_opt/v2_shared_mem_tiling/knn.cu#L332-L369), [`L371-563`](../../src/cuda_opt/v2_shared_mem_tiling/knn.cu#L371-L563)).

3. **`v3_2d_parallel_distance`** ([`knn.cu`](../../src/cuda_opt/v3_2d_parallel_distance/knn.cu), [`knn.py`](../../src/cuda_opt/v3_2d_parallel_distance/knn.py)):
   - Song song hóa 2D **1 block / query** (`grid_size = n_test`, [`L600-635`](../../src/cuda_opt/v3_2d_parallel_distance/knn.cu#L600-L635)): tải vector truy vấn vào `s_query[2048]` (`8 KiB`) và mảng phiếu `s_votes[1024]` (`4 KiB`) ([`L10-11`](../../src/cuda_opt/v3_2d_parallel_distance/knn.cu#L10-L11), [`L217-248`](../../src/cuda_opt/v3_2d_parallel_distance/knn.cu#L217-L248)).
   - Toàn block quét hợp tác `x_train_T` (`[D, N_train]`), giữ top `B in {1,8,16}` cục bộ trên mỗi thread rồi rút gọn cấp block bằng `block_min_reduce` (`__shfl_down_sync` + SMEM) lặp $\lceil k / B \rceil$ lượt ([`L51-124`](../../src/cuda_opt/v3_2d_parallel_distance/knn.cu#L51-L124), [`L256-363`](../../src/cuda_opt/v3_2d_parallel_distance/knn.cu#L256-L363)), cuối cùng bỏ phiếu qua `block_argmax_vote` ([`L126-187`](../../src/cuda_opt/v3_2d_parallel_distance/knn.cu#L126-L187), [`L370-426`](../../src/cuda_opt/v3_2d_parallel_distance/knn.cu#L370-L426)).

4. **`v4_gemm_distance` (Đã sửa triệt để cấp phát & sai số offset lớn)** ([`knn.cu`](../../src/cuda_opt/v4_gemm_distance/knn.cu), [`knn.py`](../../src/cuda_opt/v4_gemm_distance/knn.py)):
   - Áp dụng $\|a - b\|^2 = \|(a-\mu) - (b-\mu)\|^2 = \|a-\mu\|^2 + \|b-\mu\|^2 - 2 (a-\mu) \cdot (b-\mu)$ để vừa dùng GEMM tốc độ cao, vừa triệt tiêu mất chính xác dấu phẩy động (`catastrophic cancellation`) khi dữ liệu có độ lệch lớn (như `+10,000.0`).
   - Lúc `kudann_opt_v4_fit` ([`L717-814`](../../src/cuda_opt/v4_gemm_distance/knn.cu#L717-L814)): tắt TF32 (`CUBLAS_DEFAULT_MATH`, [`L759`](../../src/cuda_opt/v4_gemm_distance/knn.cu#L759)), tính trung bình theo từng chiều $\mu$ bằng tích lũy `double` trên host ([`L765-777`](../../src/cuda_opt/v4_gemm_distance/knn.cu#L765-L777)), và dùng `compute_squared_norms_kernel` ([`L138-184`](../../src/cuda_opt/v4_gemm_distance/knn.cu#L138-L184)) chuẩn hóa tại chỗ `row_ptr[d] - feature_mean[d]` ([`L160`](../../src/cuda_opt/v4_gemm_distance/knn.cu#L160)) đồng thời tính `d_train_norms`.
   - **Tái sử dụng workspace & CUDA events dai dẳng:** `KudaNNOptV4Handle` ([`L43-75`](../../src/cuda_opt/v4_gemm_distance/knn.cu#L43-L75)) lưu sẵn capacity của `d_x_test_batch`, `d_test_norms`, `d_dist_batch`, `d_y_pred_batch`, `d_votes_batch` cùng cặp event `ev_e2e_start/stop`, `ev_phase_start/stop`. Hàm `ensure_device_buffer` ([`L78-98`](../../src/cuda_opt/v4_gemm_distance/knn.cu#L78-L98)) chỉ cấp phát lại khi kích thước vượt dung lượng cũ. Trong `kudann_opt_v4_predict` ([`L816-1037`](../../src/cuda_opt/v4_gemm_distance/knn.cu#L816-L1037), giới hạn batch `MAX_TEMP_BYTES = 256 MiB` tại [`L13`](../../src/cuda_opt/v4_gemm_distance/knn.cu#L13)), các buffer được tái sử dụng trực tiếp ([`L880-901`](../../src/cuda_opt/v4_gemm_distance/knn.cu#L880-L901)) và **đã loại bỏ `cudaDeviceSynchronize()` dư thừa** sau mỗi batch, đưa tỷ lệ thời gian tính toán GPU thực ở `N=50000` lên **`91.2%`**.

---

## 4. Kết quả Thực nghiệm Toàn diện (Xen kẽ 15 Lượt, `wall_e2e` & `IQR`)

Tất cả các cấu hình chạy mới đều dùng `warmup_runs = 3`, `repeats = 15` (`cpu` ở `N >= 25000` dùng `repeats = 5`), `seed = 42`, `test_ratio = 0.2`, `threads_per_block = 256` (với CUDA), và đạt **`mismatches_vs_sklearn = 0` trên 100% các bản ghi**.

### 4.1. Regime A1 — Kiểm chứng trên tập Iris (`N=150`, `120/30`, `D=4`, `k=3`)
*Nguồn: [`benchmarks/results/opt_regime_a_iris.json`](../../benchmarks/results/opt_regime_a_iris.json) (`cpu bubble` & `cuda_baseline` đối chiếu từ [`exp1_iris_20261128_081754.json`](../../benchmarks/results/exp1_iris_20261128_081754.json)).*

| Backend | Acc. | `kernel` Med (ms) | `kernel` IQR / Min (ms) | `e2e` Med (ms) | **`wall_e2e` Med (ms)** | `wall_e2e` IQR / Min (ms) | Speedup vs `sklearn` (`n_jobs=1` / `-1`) **`wall_e2e`** | Speedup vs `cuda_baseline` (`kern` / `e2e`)* |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `sklearn (brute, n_jobs=1)` | `1.0000` | `0.7306` | `0.2206` / `0.6391` | `0.7306` | `0.7306` | `0.2206` / `0.6391` | `1.00x` / `1.98x` | `3.47x` / `4.70x` |
| `sklearn (brute, n_jobs=-1)` | `1.0000` | `1.4438` | `0.3573` / `0.9849` | `1.4438` | `1.4438` | `0.3573` / `0.9849` | `0.51x` / `1.00x` | `1.76x` / `2.38x` |
| **`cpu (partial_sort)`** | `1.0000` | `0.0193` | `0.0020` / `0.0184` | `0.0204` | **`0.0877`** | `0.0355` / `0.0548` | **`8.33x` / `16.47x`** | `131.31x` / `168.40x` |
| `cpu (bubble, Stg2)` | `1.0000` | `0.7798` | `0.0000` / `0.7735` | `0.7801` | — | — | — | `3.25x` / `4.40x` |
| `cuda_baseline (Stg2)` | `1.0000` | `2.5375` | `0.0000` / `2.5014` | `3.4329` | — | — | — | `1.00x` / `1.00x` |
| `cuda_opt_v1` | `1.0000` | `0.0573` | `0.0029` / `0.0500` | `0.3947` | `0.5868` | `0.2688` / `0.3488` | `1.24x` / `2.46x` | `44.25x` / `8.70x` |
| `cuda_opt_v2` | `1.0000` | `0.0532` | `0.0024` / `0.0410` | `0.3328` | `0.4634` | `0.1166` / `0.3354` | `1.58x` / `3.12x` | `47.65x` / `10.32x` |
| `cuda_opt_v3` | `1.0000` | **`0.0164`** | `0.0005` / `0.0122` | **`0.2882`** | `0.3977` | `0.1045` / `0.2658` | `1.84x` / `3.63x` | **`154.88x`** / `11.91x` |
| `cuda_opt_v4` | `1.0000` | `0.0799` | `0.0415` / `0.0430` | `0.3766` | `0.5001` | `0.2365` / `0.3221` | `1.46x` / `2.89x` | `31.77x` / `9.12x` |

*Ghi chú: Trên Iris siêu nhỏ (`120/30`), `cpu (partial_sort)` thắng tuyệt đối ở `wall_e2e` (`0.0877 ms`, nhanh gấp `4.53x` so với GPU nhanh nhất `v3` `0.3977 ms`) vì chi phí FFI + PCIe H2D/D2H + kernel launch chiếm `>95%` thời gian của GPU. Tương tự, `sklearn (n_jobs=-1)` chậm gần gấp đôi `sklearn (n_jobs=1)` (`1.4438 ms` vs `0.7306 ms`) do overhead điều phối 12 luồng.*

---

### 4.2. Regime A2 — Khả năng Mở rộng theo Bài báo (`N = 728..11648`, `D = 5`, `k = 3`, `tpb = 256`)
*Nguồn: [`benchmarks/results/opt_regime_a_paper_scaling.json`](../../benchmarks/results/opt_regime_a_paper_scaling.json) (`cpu bubble` & `cuda_baseline` từ [`exp2_scaling_20261128_081754.json`](../../benchmarks/results/exp2_scaling_20261128_081754.json)). Cột `vs cuda_baseline` phản ánh cải tiến **thuật toán ($O(N^2) \to O(N \log k)$) + GPU**.*

| `N` (`tr`/`te`, Acc.) | Backend | `kernel` Med (IQR) (ms) | `e2e` Med (ms) | **`wall_e2e` Med (ms)** | `wall_e2e` IQR / Min (ms) | Speedup vs `sklearn` (`1t` / `MT`) **`wall_e2e`** | Speedup vs `baseline` (`kern` / `e2e`) |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **728** (582/146, `0.842466`) | `sklearn (n_jobs=1)` / `(-1)` | `1.4463` / `1.8883` | `1.4463` / `1.8883` | `1.4463` / `1.8883` | `0.2312` / `1.2832` (1t) | `1.00x` / `0.77x` | `50.10x` / `51.40x` (1t) |
| **728** | `cpu (partial_sort)` | `0.3200` (`0.0136`) | `0.3208` | `0.4090` | `0.0537` / `0.3504` | `3.54x` / `4.62x` | `226.41x` / `231.71x` |
| **728** | `cpu (bubble, Stg2)` / `cuda_base` | `77.6133` / `72.4561` | `77.6443` / `74.3378` | — | — | — | `0.93x` / `1.00x` |
| **728** | `cuda_opt_v1` | `0.1987` (`0.0062`) | `0.4993` | `0.6571` | `0.3284` / `0.4500` | `2.20x` / `2.87x` | `364.73x` / `148.89x` |
| **728** | `cuda_opt_v2` | `0.1474` (`0.0113`) | `0.3776` | `0.4802` | `0.1659` / `0.3948` | `3.01x` / `3.93x` | `491.69x` / `196.87x` |
| **728** | **`cuda_opt_v3`** | **`0.0224`** (`0.0061`) | **`0.2553`** | **`0.3464`** | `0.0983` / `0.2760` | **`4.17x` / `5.45x`** | **`3,230.03x` / `291.18x`** |
| **728** | `cuda_opt_v4` | `0.0563` (`0.0173`) | `0.2696` | `0.3648` | `0.1316` / `0.2790` | `3.96x` / `5.18x` | `1,286.51x` / `275.77x` |
| **2912** (2329/583, `0.950257`) | `sklearn (n_jobs=1)` / `(-1)` | `2.8100` / `3.7625` | `2.8100` / `3.7625` | `2.8100` / `3.7625` | `0.6644` / `2.3250` (1t) | `1.00x` / `0.75x` | `502.92x` / `503.64x` (1t) |
| **2912** | `cpu (partial_sort)` | `4.7690` (`0.4874`) | `4.7727` | `4.8547` | `0.5446` / `4.5629` | `0.58x` / `0.78x` | `296.32x` / `296.52x` |
| **2912** | `cuda_baseline (Stg2)` | `1,413.1702` | `1,415.2050` | — | — | — | `1.00x` / `1.00x` |
| **2912** | `cuda_opt_v1` | `0.7844` (`0.0041`) | `1.1157` | `1.3829` | `0.2575` / `1.1203` | `2.03x` / `2.72x` | `1,801.63x` / `1,268.47x` |
| **2912** | `cuda_opt_v2` | `0.4771` (`0.0045`) | `0.7492` | `0.8629` | `0.1255` / `0.7704` | `3.26x` / `4.36x` | `2,962.27x` / `1,888.83x` |
| **2912** | **`cuda_opt_v3`** | **`0.1054`** (`0.0066`) | **`0.3717`** | **`0.5141`** | `0.1732` / `0.3733` | **`5.47x` / `7.32x`** | **`13,410.74x` / `3,807.59x`** |
| **2912** | `cuda_opt_v4` | `0.2294` (`0.0342`) | `0.5007` | `0.6345` | `0.1078` / `0.4528` | `4.43x` / `5.93x` | `6,160.93x` / `2,826.25x` |
| **3751** (3000/751, `0.990679`) | `sklearn (n_jobs=1)` / `(-1)` | `3.5446` / `4.2103` | `3.5446` / `4.2103` | `3.5446` / `4.2103` | `0.4398` / `2.9087` (1t) | `1.00x` / `0.84x` | `725.94x` / `726.81x` (1t) |
| **3751** | `cpu (partial_sort)` | `7.6589` (`0.8634`) | `7.6628` | `7.7686` | `0.9144` / `7.4794` | `0.46x` / `0.54x` | `335.97x` / `336.20x` |
| **3751** | `cuda_baseline (Stg2)` | `2,573.1636` | `2,576.2485` | — | — | — | `1.00x` / `1.00x` |
| **3751** | `cuda_opt_v1` | `1.0158` (`0.0072`) | `1.3712` | `1.6317` | `0.5490` / `1.3153` | `2.17x` / `2.58x` | `2,533.12x` / `1,878.83x` |
| **3751** | `cuda_opt_v2` | `0.5908` (`0.0097`) | `0.8790` | `1.0057` | `0.2152` / `0.8707` | `3.52x` / `4.19x` | `4,355.03x` / `2,930.75x` |
| **3751** | **`cuda_opt_v3`** | **`0.1526`** (`0.0059`) | **`0.3943`** | **`0.5011`** | `0.0629` / `0.4353` | **`7.07x` / `8.40x`** | **`16,864.80x` / `6,534.19x`** |
| **3751** | `cuda_opt_v4` | `0.2877` (`0.0236`) | `0.5055` | `0.5997` | `0.0841` / `0.5506` | `5.91x` / `7.02x` | `8,942.55x` / `5,096.40x` |
| **5824** (4659/1165, `0.920172`) | `sklearn (n_jobs=1)` / `(-1)` | `6.0528` / `7.1999` | `6.0528` / `7.1999` | `6.0528` / `7.1999` | `0.7137` / `5.6691` (1t) | `1.00x` / `0.84x` | `1,078.42x` / `1,078.74x` (1t) |
| **5824** | `cpu (partial_sort)` | `17.6815` (`1.7315`) | `17.6854` | `17.9008` | `1.8491` / `17.2635` | `0.34x` / `0.40x` | `369.17x` / `369.20x` |
| **5824** | `cuda_baseline (Stg2)` | `6,527.4736` | `6,529.4224` | — | — | — | `1.00x` / `1.00x` |
| **5824** | `cuda_opt_v1` | `1.5698` (`0.0022`) | `1.9650` | `2.2787` | `0.4615` / `1.8551` | `2.66x` / `3.16x` | `4,158.18x` / `3,322.82x` |
| **5824** | `cuda_opt_v2` | `0.8643` (`0.0020`) | `1.2035` | `1.3305` | `0.1673` / `1.1449` | `4.55x` / `5.41x` | `7,552.71x` / `5,425.27x` |
| **5824** | **`cuda_opt_v3`** | **`0.3225`** (`0.0007`) | **`0.6316`** | **`0.7504`** | `0.1758` / `0.6086` | **`8.07x` / `9.59x`** | **`20,240.48x` / `10,337.12x`** |
| **5824** | `cuda_opt_v4` | `0.4526` (`0.0139`) | `0.7279` | `0.8257` | `0.1688` / `0.6981` | `7.33x` / `8.72x` | `14,421.91x` / `8,969.77x` |
| **7111** (5688/1423, `0.958538`) | `sklearn (n_jobs=1)` / `(-1)` | `8.9050` / `9.9840` | `8.9050` / `9.9840` | `8.9050` / `9.9840` | `0.4761` / `8.3005` (1t) | `1.00x` / `0.89x` | `1,148.10x` / `1,148.47x` (1t) |
| **7111** | `cpu (partial_sort)` | `26.3266` (`1.6734`) | `26.3336` | `26.5105` | `1.7289` / `25.6565` | `0.34x` / `0.38x` | `388.35x` / `388.37x` |
| **7111** | `cuda_baseline (Stg2)` | `10,223.8291` | `10,227.1152` | — | — | — | `1.00x` / `1.00x` |
| **7111** | `cuda_opt_v1` | `2.3368` (`0.3979`) | `2.5805` | `2.7050` | `0.1386` / `2.4732` | `3.29x` / `3.69x` | `4,375.20x` / `3,963.21x` |
| **7111** | `cuda_opt_v2` | `1.0394` (`0.0118`) | `1.3155` | `1.4339` | `0.0906` / `1.3471` | `6.21x` / `6.96x` | `9,836.66x` / `7,774.20x` |
| **7111** | **`cuda_opt_v3`** | **`0.4608`** (`0.0035`) | **`0.7578`** | **`0.8401`** | `0.1006` / `0.7812` | **`10.60x` / `11.88x`** | **`22,187.13x` / `13,496.51x`** |
| **7111** | `cuda_opt_v4` | `0.6481` (`0.0348`) | `0.9074` | `1.0135` | `0.0944` / `0.9590` | `8.79x` / `9.85x` | `15,774.40x` / `11,270.89x` |
| **11648** (9318/2330, `0.926180`) | `sklearn (n_jobs=1)` / `(-1)` | `19.3061` / `20.3622` | `19.3061` / `20.3622` | `19.3061` / `20.3622` | `1.0463` / `16.3105` (1t) | `1.00x` / `0.95x` | `2,683.77x` / `2,683.88x` (1t) |
| **11648** | `cpu (partial_sort)` | `68.3010` (`3.6377`) | `68.3111` | `68.4968` | `3.6590` / `66.6904` | `0.28x` / `0.30x` | `758.60x` / `758.52x` |
| **11648** | `cpu (bubble, Stg2)` | `316,659.3337` | `316,659.3416` | — | — | — | `0.16x` / `0.16x` |
| **11648** | `cuda_baseline (Stg2)` | `51,813.1758` | `51,815.3398` | — | — | — | `1.00x` / `1.00x` |
| **11648** | `cuda_opt_v1` | `3.6700` (`0.5406`) | `4.0172` | `4.2122` | `0.2776` / `3.8906` | `4.58x` / `4.83x` | `14,118.09x` / `12,898.22x` |
| **11648** | `cuda_opt_v2` | `1.6456` (`0.0348`) | `2.0192` | `2.2181` | `0.2317` / `1.9437` | `8.70x` / `9.18x` | `31,486.50x` / `25,661.32x` |
| **11648** | **`cuda_opt_v3`** | **`1.1059`** (`0.0158`) | **`1.5025`** | **`1.7218`** | `0.1496` / `1.4456` | **`11.21x` / `11.83x`** | **`46,850.75x` / `34,485.44x`** |
| **11648** | `cuda_opt_v4` | `1.6220` (`0.0461`) | `1.9801` | `2.1712` | `0.1282` / `1.9190` | `8.89x` / `9.38x` | `31,943.69x` / `26,168.10x` |

*Đáng chú ý sau khi sửa bộ đệm dai dẳng cho `v4`: tại `N=11648, D=5`, `v4` nhảy vọt từ cấu hình không cache trước đó xuống còn **`2.1712 ms` `wall_e2e`** (`1.9801 ms` `cudaEvent e2e`) — vượt qua `v2` (`2.2181 ms` wall) và vươn lên vị trí thứ 2 ngay sau `v3` (`1.7218 ms` wall, **`11.21x`** so với `sklearn n_jobs=1`, **`12.85x`** nếu xét `cudaEvent e2e`).*

![Hình 1: So sánh độ trễ và hệ số tăng tốc so với CUDA Baseline và sklearn trên Regime A](figures/opt_fig1_paper_scaling_speedup.png)

---

### 4.3. Regime B — Quét Số chiều Đặc trưng `D in {5, 16, 32, 64, 128}` (`N=11648`, `9318/2330`, `k=3`)
*Nguồn: [`benchmarks/results/opt_regime_b_dim_sweep.json`](../../benchmarks/results/opt_regime_b_dim_sweep.json)*

*Lưu ý về Accuracy ở Regime B:* Độ chính xác giảm dần theo `D` (`0.926180` tại `D=5` $\rightarrow$ `0.860944` tại `D=16` $\rightarrow$ `0.817167` tại `D=32` $\rightarrow$ `0.770815` tại `D=64` $\rightarrow$ `0.689270` tại `D=128`) là hệ quả trực tiếp của `make_paper_synthetic_dataset`, vốn giữ cố định `n_informative = 3` và điền thêm `D - 3` chiều nhiễu Gaussian khi `D` tăng.

| `D` (Acc.) | Backend | `kernel` Med (IQR, Min) (ms) | `e2e` Med (ms) | **`wall_e2e` Med (ms)** | `wall_e2e` IQR / Min (ms) | Speedup vs `sklearn` (`1t` / `MT`) **`wall_e2e`** |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| **5** (`0.926180`) | `sklearn (1t)` / `(MT)` | `18.1541` / `21.9997` | `18.1541` / `21.9997` | `18.1541` / `21.9997` | `0.9886` / `16.3967` (1t) | `1.00x` / `0.83x` |
| **5** | `cpu (partial_sort)` | `68.7169` (`2.3383`, `65.8992`) | `68.7236` | `68.9514` | `2.3453` / `66.1047` | `0.26x` / `0.32x` |
| **5** | `cuda_opt_v1` | `7.9258` (`6.8907`, `3.1928`) | `8.7991` | `9.2728` | `7.6742` / `4.0505` | `1.96x` / `2.37x` |
| **5** | `cuda_opt_v2` (`tile=256`) | `4.1738` (`3.0885`, `1.6415`) | `4.7606` | `5.0227` | `3.2558` / `1.9816` | `3.61x` / `4.38x` |
| **5** | **`cuda_opt_v3`** | **`2.8211`** (`2.0440`, `1.1028`) | **`3.3652`** | **`3.5576`** | `2.2882` / `1.5631` | **`5.10x` / `6.18x`** |
| **5** | `cuda_opt_v4`* | `11.2568` (`9.7449`, `1.5370`) | `11.7981` | `12.0838` | `10.0692` / `2.0362` | `1.50x` / `1.82x` |
| **16** (`0.860944`) | `sklearn (1t)` / `(MT)` | `22.5048` / `24.1726` | `22.5048` / `24.1726` | `22.5048` / `24.1726` | `2.4067` / `18.2323` (1t) | `1.00x` / `0.93x` |
| **16** | `cpu (partial_sort)` | `114.1673` (`3.4914`, `110.3207`) | `114.1740` | `114.4835` | `3.5298` / `110.5943` | `0.20x` / `0.21x` |
| **16** | `cuda_opt_v1` | `21.8621` (`2.3039`, `21.5186`) | `22.6288` | `23.1127` | `2.5804` / `22.3588` | `0.97x` / `1.05x` |
| **16** | `cuda_opt_v2` (`tile=256`) | `5.5640` (`0.5439`, `5.4543`) | `6.1720` | `6.6033` | `0.6217` / `5.9982` | `3.41x` / `3.66x` |
| **16** | `cuda_opt_v3` | `3.0111` (`0.4149`, `2.9339`) | `3.5848` | `3.9800` | `0.7619` / `3.4878` | `5.65x` / `6.07x` |
| **16** | **`cuda_opt_v4`** | **`2.4595`** (`4.4378`, `2.3924`) | **`2.8988`** | **`3.2053`** | `4.8145` / `2.8093` | **`7.02x` / `7.54x`** |
| **32** (`0.817167`) | `sklearn (1t)` / `(MT)` | `27.2534` / `30.3809` | `27.2534` / `30.3809` | `27.2534` / `30.3809` | `3.2831` / `21.7838` (1t) | `1.00x` / `0.90x` |
| **32** | `cpu (partial_sort)` | `207.5227` (`8.1474`, `196.2015`) | `207.5309` | `207.8917` | `8.1608` / `196.5214` | `0.13x` / `0.15x` |
| **32** | `cuda_opt_v1` *(chậm hơn sklearn)* | `34.4031` (`1.1113`, `34.3564`) | `35.1665` | `35.6925` | `0.8173` / `35.4156` | **`0.76x` / `0.85x`** |
| **32** | `cuda_opt_v2` (`tile=256`) | `4.0148` (`0.0668`, `3.9694`) | `4.5330` | `4.9538` | `0.4613` / `4.3571` | `5.50x` / `6.13x` |
| **32** | `cuda_opt_v3` | `2.0062` (`0.0997`, `1.9399`) | `2.5391` | `2.9171` | `0.1877` / `2.3855` | `9.34x` / `10.41x` |
| **32** | **`cuda_opt_v4`** | **`1.2785`** (`0.0799`, `1.2478`) | **`1.7791`** | **`2.1417`** | `0.3661` / `1.7572` | **`12.72x` / `14.19x`** |
| **64** (`0.770815`) | `sklearn (1t)` / `(MT)` | `39.1161` / `42.2880` | `39.1161` / `42.2880` | `39.1161` / `42.2880` | `5.0313` / `32.3179` (1t) | `1.00x` / `0.92x` |
| **64** | `cpu (partial_sort)` | `404.4724` (`4.6453`, `397.4861`) | `404.4821` | `405.0802` | `4.6799` / `397.9982` | `0.10x` / `0.10x` |
| **64** | `cuda_opt_v1` *(chậm hơn sklearn)* | `68.8621` (`0.4204`, `68.8407`) | `69.8974` | `70.6425` | `0.8382` / `70.2383` | **`0.55x` / `0.60x`** |
| **64** | `cuda_opt_v2` (`tile=160`) | `7.2046` (`0.0222`, `7.1798`) | `7.9282` | `8.4744` | `0.4876` / `8.0101` | `4.62x` / `4.99x` |
| **64** | `cuda_opt_v3` | `3.4646` (`0.1447`, `3.3204`) | `4.0920` | `4.6878` | `0.3190` / `4.3624` | `8.34x` / `9.02x` |
| **64** | **`cuda_opt_v4`** | **`1.4070`** (`0.0635`, `1.3753`) | **`1.9987`** | **`2.5405`** | `0.2397` / `2.0819` | **`15.40x` / `16.65x`** |
| **128** (`0.689270`) | `sklearn (1t)` / `(MT)` | `61.2595` / `63.1076` | `61.2595` / `63.1076` | `61.2595` / `63.1076` | `4.5764` / `49.8359` (1t) | `1.00x` / `0.97x` |
| **128** | `cpu (partial_sort)` | `965.3874` (`14.7700`, `942.3041`) | `965.4004` | `966.2481` | `14.8995` / `943.0146` | `0.06x` / `0.07x` |
| **128** | `cuda_opt_v1` *(chậm hơn sklearn)* | `140.4655` (`248.5556`, `135.4577`) | `141.2377` | `142.2117` | `249.3691` / `137.3663` | **`0.43x` / `0.44x`** |
| **128** | `cuda_opt_v2` (`tile=64`) | `18.7140` (`0.7915`, `13.3404`) | `19.3792` | `20.3818` | `1.2360` / `14.8060` | `3.01x` / `3.10x` |
| **128** | `cuda_opt_v3` | `9.3365` (`0.1717`, `6.5339`) | `11.0767` | `12.0212` | `0.6136` / `8.5535` | `5.10x` / `5.25x` |
| **128** | **`cuda_opt_v4`** | **`2.4028`** (`0.0690`, `1.7220`) | **`2.9654`** | **`3.8578`** | `0.2918` / `2.8082` | **`15.88x` / `16.36x`** (`20.66x` `cudaEvent e2e`) |

*\*Ghi chú nhiễu nhiệt ở Regime B `D=5` & `D=128`: Tại điểm `D=5`, GPU laptop bị giảm xung tức thời trong nửa sau phiên đo (`v4` có `min = 1.5370 ms` khớp mốc Regime A `1.6220 ms`, nhưng `median = 11.2568 ms` và `iqr = 9.7449 ms`); tương tự `v1` ở `D=128` có `min = 135.4577 ms` nhưng `iqr = 248.5556 ms`. Ngay khi bước sang `D >= 16`, **`v4` thống trị tuyệt đối ở cả `kernel`, `cudaEvent e2e` lẫn `wall_e2e`** trên mọi mốc `D=16, 32, 64, 128`.*

![Hình 2: Quét số chiều D=5..128 cho thấy sự suy thoái của v1, hiệu quả tiling của v2 và chiến thắng toàn diện của v4 ở D>=16](figures/opt_fig2_dim_sweep.png)

---

### 4.4. Regime C — Quét số láng giềng `k in {1, 3, 7, 15, 31, 63}` (`N=7111`, `5688/1423`, `D=5`)
*Nguồn: [`benchmarks/results/opt_regime_c_k_sweep.json`](../../benchmarks/results/opt_regime_c_k_sweep.json)*

| `k` (Acc.) | Backend | `kernel` Med (IQR, Min) (ms) | `e2e` Med (ms) | **`wall_e2e` Med (ms)** | `wall_e2e` IQR / Min (ms) | Speedup vs `sklearn` (`1t` / `MT`) **`wall_e2e`** |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| **1** (`0.955025`) | `sklearn (1t)` / `(MT)` | `7.8835` / `9.2493` | `7.8835` / `9.2493` | `7.8835` / `9.2493` | `1.3669` / `6.3695` (1t) | `1.00x` / `0.85x` |
| **1** | `cpu (partial_sort)` | `26.4252` (`1.8994`, `25.2832`) | `26.4309` | `26.6641` | `1.9786` / `25.4495` | `0.30x` / `0.35x` |
| **1** | `cuda_opt_v1` (`k1_register`) | `1.6046` (`0.3809`, `1.2185`) | `1.8523` | `2.0465` | `0.1923` / `1.8542` | `3.85x` / `4.52x` |
| **1** | `cuda_opt_v2` (`<1, true>`) | `0.7178` (`0.0492`, `0.7104`) | `1.0498` | `1.1889` | `0.1201` / `0.9870` | `6.63x` / `7.78x` |
| **1** | **`cuda_opt_v3`** (`<1>`) | **`0.1945`** (`0.0353`, `0.1608`) | **`0.5184`** | **`0.6414`** | `0.0981` / `0.4525` | **`12.29x` / `14.42x`** |
| **1** | `cuda_opt_v4` (`k1_kernel`) | `0.4220` (`0.0613`, `0.3492`) | `0.7139` | `0.8427` | `0.1096` / `0.6601` | `9.36x` / `10.98x` |
| **3** (`0.958538`) | `sklearn (1t)` / `(MT)` | `8.3992` / `9.6424` | `8.3992` / `9.6424` | `8.3992` / `9.6424` | `1.0585` / `7.3532` (1t) | `1.00x` / `0.87x` |
| **3** | `cpu (partial_sort)` | `26.1347` (`2.5661`, `24.8914`) | `26.1528` | `26.3699` | `2.6225` / `25.0487` | `0.32x` / `0.37x` |
| **3** | `cuda_opt_v1` | `1.7234` (`0.3712`, `1.3527`) | `1.9173` | `2.1246` | `0.1492` / `1.9861` | `3.95x` / `4.54x` |
| **3** | `cuda_opt_v2` (`<4, true>`) | `0.7158` (`0.0010`, `0.7148`) | `0.9862` | `1.1781` | `0.1721` / `0.9755` | `7.13x` / `8.18x` |
| **3** | **`cuda_opt_v3`** (`<8>`) | **`0.3217`** (`0.0036`, `0.3174`) | **`0.6349`** | **`0.7933`** | `0.1046` / `0.6211` | **`10.59x` / `12.16x`** |
| **3** | `cuda_opt_v4` (`<16>`) | `0.4946` (`0.0328`, `0.4628`) | `0.7909` | `0.9222` | `0.1985` / `0.7442` | `9.11x` / `10.46x` |
| **7** (`0.959944`) | `sklearn (1t)` / `(MT)` | `10.3150` / `10.8687` | `10.3150` / `10.8687` | `10.3150` / `10.8687` | `1.6616` / `8.4043` (1t) | `1.00x` / `0.95x` |
| **7** | `cpu (partial_sort)` | `27.2850` (`1.4555`, `26.2086`) | `27.2911` | `27.4079` | `1.4919` / `26.3504` | `0.38x` / `0.40x` |
| **7** | `cuda_opt_v1` | `6.6826` (`2.4110`, `3.8564`) | `6.9751` | `7.0597` | `1.9445` / `4.4887` | `1.46x` / `1.54x` |
| **7** | `cuda_opt_v2` (`<8, true>`) | `2.7853` (`0.3640`, `2.7771`) | `3.4133` | `3.5373` | `0.3275` / `3.1595` | `2.92x` / `3.07x` |
| **7** | **`cuda_opt_v3`** (`<8>`) | **`1.1776`** (`0.1121`, `1.0957`) | **`1.5548`** | **`1.7166`** | `0.1297` / `1.4883` | **`6.01x` / `6.33x`** |
| **7** | `cuda_opt_v4` (`<16>`) | `4.5363` (`0.1454`, `4.4114`) | `4.8927` | `5.0688` | `0.1511` / `4.7960` | `2.03x` / `2.14x` |
| **15** (`0.960647`) | `sklearn (1t)` / `(MT)` | `11.4594` / `13.8680` | `11.4594` / `13.8680` | `11.4594` / `13.8680` | `0.9927` / `10.7478` (1t) | `1.00x` / `0.83x` |
| **15** | `cpu (partial_sort)` | `29.9586` (`1.9847`, `29.2654`) | `29.9658` | `30.1511` | `2.1404` / `29.4608` | `0.38x` / `0.46x` |
| **15** | `cuda_opt_v1` | `6.7502` (`2.5754`, `4.1789`) | `7.0351` | `7.1550` | `1.5392` / `5.3982` | `1.60x` / `1.94x` |
| **15** | `cuda_opt_v2` (`<16, true>`, `80 regs`) | `4.3612` (`0.0323`, `4.3520`) | `4.6778` | `4.8518` | `0.1993` / `4.7362` | `2.36x` / `2.86x` |
| **15** | **`cuda_opt_v3`** (`<16>`) | **`1.8842`** (`0.0261`, `1.8596`) | **`2.1957`** | **`2.2997`** | `0.2156` / `2.1768` | **`4.98x` / `6.03x`** |
| **15** | `cuda_opt_v4` (`<16>`) | `6.1686` (`0.1695`, `6.0099`) | `6.4334` | `6.6207` | `0.2040` / `6.4528` | `1.73x` / `2.09x` |
| **31** (`0.953619`) | `sklearn (1t)` / `(MT)` | `17.3249` / `18.7483` | `17.3249` / `18.7483` | `17.3249` / `18.7483` | `1.3342` / `15.7469` (1t) | `1.00x` / `0.92x` |
| **31** | `cpu (partial_sort)` | `35.1999` (`2.5903`, `34.3006`) | `35.2099` | `35.3993` | `2.6280` / `34.4768` | `0.49x` / `0.53x` |
| **31** | `cuda_opt_v1` | `7.4025` (`0.7547`, `5.8317`) | `8.2433` | `8.5780` | `0.8578` / `7.2381` | `2.02x` / `2.19x` |
| **31** | `cuda_opt_v2` (`<32, true>`, `95 regs`) | `6.0856` (`0.9943`, `5.0760`) | `6.4593` | `6.6381` | `1.0501` / `5.4779` | `2.61x` / `2.82x` |
| **31** | **`cuda_opt_v3`** (`<16>`) | **`4.4974`** (`0.7229`, `3.7417`) | **`4.9695`** | **`5.1822`** | `1.0128` / `4.1907` | **`3.34x` / `3.62x`** |
| **31** | `cuda_opt_v4` (`<64>`) | `8.4951` (`1.0552`, `7.3431`) | `9.1063` | `9.2963` | `0.9832` / `7.7706` | `1.86x` / `2.02x` |
| **63** (`0.949403`) | `sklearn (1t)` / `(MT)` | `24.8871` / `28.9480` | `24.8871` / `28.9480` | `24.8871` / `28.9480` | `1.0548` / `23.3964` (1t) | `1.00x` / `0.86x` |
| **63** | `cpu (partial_sort)` | `47.6649` (`3.4946`, `44.9704`) | `47.6710` | `47.9166` | `3.4959` / `45.1644` | `0.52x` / `0.60x` |
| **63** | `cuda_opt_v1` (`global_scratch_heap`) | `3.7663` (`0.0501`, `3.7121`) | `4.2377` | `4.5283` | `0.2473` / `4.3118` | `5.50x` / `6.39x` |
| **63** | `cuda_opt_v2` *(global scratch fallback!)* | `35.6813` (`0.0317`, `35.6731`) | `36.2134` | `36.5083` | `0.1726` / `36.2307` | **`0.68x` / `0.79x`** |
| **63** | `cuda_opt_v3` (`<16>`) | `2.6255` (`0.0014`, `2.6225`) | `3.0433` | `3.2879` | `0.1008` / `3.0416` | `7.57x` / `8.80x` |
| **63** | **`cuda_opt_v4`** (`<64>`) | **`2.2825`** (`0.0698`, `2.2333`) | **`2.7408`** | **`2.9426`** | `0.1505` / `2.7207` | **`8.46x` / `9.84x`** |

![Hình 3: Quét k=1..63 cho thấy điểm gãy của v2 ở k=63 và chiến thắng của v4 tại k=63 sau khi cache workspace](figures/opt_fig3_k_sweep.png)

---

### 4.5. Regime D — Quy mô Lớn ngoài Bài báo (`N = 11648, 25000, 50000`, `D = 16`, `k = 5`) & An toàn VRAM
*Nguồn: [`benchmarks/results/opt_regime_d_large_n.json`](../../benchmarks/results/opt_regime_d_large_n.json)*

| `N` (`tr`/`te`, Acc.) | Backend | `kernel` Med (IQR, Min) (ms) | `e2e` Med (ms) | **`wall_e2e` Med (ms)** | `wall_e2e` IQR / Min (ms) | Speedup vs `sklearn` (`1t` / `MT`) **`wall_e2e`** | Peak VRAM (MiB) / Batch `v4` |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **11648** (9318/2330, `0.875536`) | `sklearn (1t)` / `(MT)` | `21.9597` / `25.4165` | `21.9597` / `25.4165` | `21.9597` / `25.4165` | `3.1152` / `20.2282` (1t) | `1.00x` / `0.86x` | — |
| **11648** | `cpu (partial_sort)` | `116.1235` (`3.8736`, `111.2431`) | `116.1314` | `116.5255` | `3.9163` / `111.6497` | `0.19x` / `0.22x` | — |
| **11648** | `cuda_opt_v1` | `19.0165` (`11.6452`, `9.0192`) | `19.6794` | `20.0958` | `11.7608` / `9.8164` | `1.09x` / `1.26x` | `0.755` |
| **11648** | `cuda_opt_v2` | `6.5645` (`3.8402`, `3.2080`) | `7.2172` | `7.5714` | `3.9791` / `3.6892` | `2.90x` / `3.36x` | `0.755` |
| **11648** | **`cuda_opt_v3`** | **`2.6918`** (`1.5841`, `1.2878`) | **`3.0907`** | **`3.4265`** | `1.8094` / `1.8123` | **`6.41x` / `7.42x`** | `0.755` |
| **11648** | `cuda_opt_v4` | `3.4563` (`1.9051`, `1.8673`) | `3.8605` | `4.1480` | `2.2986` / `2.3037` | `5.29x` / `6.13x` | `83.620` (`1 x 2330`, unb `82.821`) |
| **25000** (20000/5000, `0.929400`) | `sklearn (1t)` / `(MT)` | `86.0666` / `90.3691` | `86.0666` / `90.3691` | `86.0666` / `90.3691` | `11.3421` / `82.2104` (1t) | `1.00x` / `0.95x` | — |
| **25000** | `cpu (partial_sort)` | `527.2741` (`13.8559`, `521.3061`) | `527.2861` | `527.6437` | `13.8154` / `521.6968` | `0.16x` / `0.17x` | — |
| **25000** | `cuda_opt_v1` | `20.0478` (`3.4033`, `19.2803`) | `20.5680` | `21.0929` | `3.2921` / `20.2965` | `4.08x` / `4.28x` | `1.621` |
| **25000** | `cuda_opt_v2` | `6.7541` (`0.9704`, `6.5246`) | `7.2268` | `7.6146` | `1.0593` / `7.2099` | `11.30x` / `11.87x` | `1.621` |
| **25000** | **`cuda_opt_v3`** | **`5.6133`** (`0.5031`, `5.4533`) | **`6.0160`** | **`6.4532`** | `0.6526` / `6.0973` | **`13.34x` / `14.00x`** | `1.621` |
| **25000** | `cuda_opt_v4` | `7.4627` (`0.6431`, `7.0449`) | `8.2902` | `8.7218` | `0.5395` / `7.8146` | `9.87x` / `10.36x` | `257.341` (`2 x 3352`, unb `381.47`) |
| **50000** (40000/10000, `0.912200`) | `sklearn (1t)` / `(MT)` | `274.5163` / `269.9409` | `274.5163` / `269.9409` | `274.5163` / `269.9409` | `19.1304` / `252.9704` (1t) | `1.00x` / `1.02x` | — |
| **50000** | `cpu (partial_sort)` *(5 reps)* | `2,074.9210` (`9.5765`, `2,061.7338`) | `2,074.9420` | `2,075.4933` | `9.5643` / `2,062.2438` | `0.13x` / `0.13x` | — |
| **50000** | `cuda_opt_v1` | `80.8994` (`11.9351`, `76.1540`) | `81.5481` | `82.3684` | `12.0247` / `77.4409` | `3.33x` / `3.28x` | `3.242` |
| **50000** | **`cuda_opt_v2`** | **`19.1230`** (`6.3852`, `15.3474`) | **`20.0248`** | **`20.8498`** | `6.7926` / `16.6896` | **`13.17x` / `12.95x`** (`99.5x` vs `cpu`) | `3.242` |
| **50000** | `cuda_opt_v3` | `26.5205` (`6.5526`, `21.0496`) | `27.3994` | `28.0558` | `6.3237` / `22.3929` | `9.78x` / `9.62x` | `3.242` |
| **50000** | `cuda_opt_v4` | `33.0555` (`3.1777`, `28.7772`) | `36.2622` | `36.8330` | `3.3548` / `32.6387` | `7.45x` / `7.33x` | `258.599` (`6 x 1676`, unb `1525.879`) |

*An toàn VRAM trên RTX 4050 (`6140.5 MiB` total): Ở `N=50000`, ma trận khoảng cách không chia batch chiếm `1,525.88 MiB`. Nhờ chia `6` batch kích thước `1,676`, `v4` giữ đỉnh VRAM ở **`258.60 MiB`** (`vram_safe_under_6gib = True`), trong khi `v1`, `v2`, `v3` không tạo ma trận khoảng cách nên chỉ tiêu tốn **`3.24 MiB`**.*

![Hình 4: Mở rộng quy mô lớn tới N=50000 và phân tách thành phần độ trễ E2E](figures/opt_fig4_large_n_and_breakdown.png)

---

## 5. Giải thích Chuyên sâu: Tại sao Mỗi Biến thể Tăng tốc HOẶC Chậm đi

### 5.1. `v1_no_malloc_topk`: Khử `W1+W2+W3`, nhưng nghẽn nặng ở `D` cao (`W4`)
- Tại `N=11648, D=5`, `v1` giảm thời gian kernel từ `51,813.18 ms` xuống `3.6700 ms` (`4.2122 ms` wall E2E, `4.58x` vs `sklearn 1t`). Tuy nhiên khi `D` tăng lên `128` (Regime B), `v1` mất `140.4655 ms` kernel (`142.2117 ms` wall), tụt xuống **chậm hơn `sklearn` từ `D=32` (`0.76x`) đến `D=128` (`0.43x`)**.
- *Nguyên nhân vật lý:* `v1` giữ nguyên bố cục AoS `[N, D]` ([`src/cuda_opt/v1_no_malloc_topk/knn.cu:44-54, 106-135`](../../src/cuda_opt/v1_no_malloc_topk/knn.cu#L44-L54)). Hai thread liền kề đọc `te_row[d]` cách nhau `stride = D = 128` floats (`512 B`), triệt tiêu memory coalescing, và `10` blocks đọc lặp lại toàn bộ `X_train` từ VRAM/L2 mà không qua `__shared__`.
- Dù vậy, nhờ `binary max-heap` $O(\log k)$ trên scratch kết dính ở `k > 32`, `v1` vẫn giữ được `4.5283 ms` wall ở `k=63` (**nhanh gấp `8.06x`** `v2`).

### 5.2. `v2_shared_mem_tiling`: Vô địch quy mô lớn `N=50000, D=16`, nhưng sụp đổ ở `k=63`
- **Tại sao thắng ở `N=50000, D=16, k=5` (`20.8498 ms` wall, `13.17x` vs `sklearn`):** Tại `n_test = 10,000`, `grid_size = 40` blocks lấp đầy `20` SMs (`2` blocks/SM), và mỗi block nạp từng tile `X_train_T` vào `17,408 B` SMEM để tái sử dụng cho `256` truy vấn (giảm lưu lượng đọc `X_train_T` từ L2/DRAM ~256x so với `10,000` block của `v3`). Ở `D=128` (`N=11648`), tiling giúp `v2` (`18.7140 ms` kernel) nhanh hơn `v1` (`140.4655 ms`) **`7.51x`**.
- **Tại sao sụp ở `k=63` (`36.5083 ms` wall, `0.68x` vs `sklearn`):**
  1. Từ `k=1` đến `k=31`, mảng thanh ghi `top_dist[K_CAP]` đẩy số thanh ghi theo `ptxas` lên `80` (`K_CAP=16`) và `95` (`K_CAP=32`), tụt occupancy xuống `33.3%` (chỉ `2` blocks/SM).
  2. Vượt ngưỡng `k > 32`, `v2` fallback về `insert_topk_scratch` $O(k)$ tuyến tính ([`src/cuda_opt/v2_shared_mem_tiling/knn.cu:348-363`](../../src/cuda_opt/v2_shared_mem_tiling/knn.cu#L348-L363)) đọc/ghi trực tiếp trên global memory mỗi khi cập nhật top-$k$.

### 5.3. `v3_2d_parallel_distance`: Bão hòa SM ở `D=5` (`N<=11648`) và `k<=31`
- Thiết kế `1 block / query` tạo ngay `grid_size = n_test` blocks (`146` ở `N=728`, `2,330` ở `N=11648`), bão hòa `20` SMs ngay cả khi `N` vừa và nhỏ, đọc `X_train_T` (`<= 182 KiB` ở `N=11648, D=5`) hoàn toàn trong `24 MiB` L2 cache với `0 B` stack và `12,692 B` SMEM. Kết quả: dẫn đầu ở Regime A (`1.7218 ms` wall tại `N=11648`, **`11.21x`** vs `sklearn 1t`), Regime C `k=1..31`, và Regime D `N=11648, 25000`.
- Ngược lại, ở `D >= 16` (`N=11648`), vòng lặp cộng dồn tuần tự theo `D` trong thread bị `cublasSgemm` của `v4` vượt mặt; ở `N=50000`, `10,000` block lặp lại việc quét `X_train_T` (`2.56 MB` mỗi block) nên chậm hơn thiết kế tiled của `v2` (`28.0558 ms` vs `20.8498 ms`).

### 5.4. `v4_gemm_distance`: Tác động thực của Cache Workspace & Sức mạnh GEMM
- **Sau khi sửa lỗi cấp phát per-predict và đồng bộ từng batch:** Ở `N=50000`, `v4` đạt tỷ lệ `kernel / e2e = 33.0555 / 36.2622 = 91.2%` (`wall_e2e = 36.8330 ms`), tách biệt hoàn toàn chi phí `wall - cudaEvent` xuống chỉ `~0.19–0.89 ms`.
- **Thắng tuyệt đối ở `D >= 16` (Regime B) và `k = 63` (Regime C):**
  - Tại `D=16..128`, `v4` dẫn đầu cả **Kernel lẫn Wall E2E**: đạt **`3.8578 ms` wall E2E** tại `D=128` (**`15.88x` vs `sklearn 1t`**, **`16.36x` vs `sklearn MT`**, `20.66x` trên `cudaEvent e2e`, `3.12x` nhanh hơn `v3`).
  - Tại `k=63` (`N=7111, D=5`), nhờ workspace đã được cache, `v4` (`2.2825 ms` kernel, **`2.9426 ms` wall**, **`8.46x` vs `sklearn 1t`**) vượt qua cả `v3` (`3.2879 ms` wall) do `v3` phải quét lại `x_train_T` `ceil(63/16) = 4` lượt còn `v4` chỉ tính GEMM đúng 1 lần.
- **Giới hạn vật lý còn lại ở `N=50000` (`D=16`):** Ma trận khoảng cách `d_dist_batch` (`256 MiB` mỗi batch khi bị giới hạn bởi `MAX_TEMP_BYTES`) vẫn lớn hơn **`10.7x`** dung lượng `24.0 MiB` L2 cache của RTX 4050. Phép nhân SGEMM buộc phải ghi `d_dist_batch` ra VRAM `96-bit` (`192.02 GB/s`) rồi kernel `topk_vote_*` đọc ngược lại từ VRAM (`~3.0 GiB` lưu lượng hai chiều ở `N=50000`), khiến `v4` chậm hơn chiến lược không tạo ma trận khoảng cách của `v2` (`36.8330 ms` vs `20.8498 ms` wall).

---

## 6. Ma trận Khuyến nghị & Hướng Phát triển Tiếp theo

### 6.1. Ma trận Khuyến nghị Lựa chọn Thuật toán (Cập nhật sau sửa `v4`)

| Đặc trưng bài toán ($N_{\text{train}}, N_{\text{test}}, D, k$) | Lựa chọn tối ưu | Dẫn chứng thực nghiệm (`wall_e2e`) | Lý do kỹ thuật |
| :--- | :--- | :--- | :--- |
| **Tập siêu nhỏ hoặc gọi đơn lẻ không giữ `fit()`** ($N \lesssim 200$, $N_{\text{test}} \lesssim 50$) | **`cpu (partial_sort)`** | Iris (`N=150`): `0.0877 ms` vs `v3` `0.3977 ms` (`4.53x` nhanh hơn) | Tránh hoàn toàn chi phí Python/ctypes, H2D/D2H và launch kernel GPU. |
| **Chiều thấp & kích thước vừa, `k <= 31`** ($D \le 12$, $N \approx 700\text{–}25,000$) | **`cuda_opt_v3`** | `N=11648, D=5`: `1.7218 ms` (`11.21x` `sklearn 1t`); `N=25000, D=16`: `6.4532 ms` (`13.34x`) | `1 block/query` bão hòa 20 SMs; không sinh ma trận khoảng cách (`<= 1.62 MiB` VRAM). |
| **Số chiều trung bình đến cao** ($D \ge 16$, đặc biệt $D \ge 32\text{–}128$) | **`cuda_opt_v4`** | `D=32`: `2.1417 ms` (`12.72x`); `D=64`: `2.5405 ms` (`15.40x`); `D=128`: `3.8578 ms` (`15.88x`) | `cublasSgemm` tối đa hóa mật độ tính toán FMA khi chiều $D$ lớn; bộ đệm persistent loại bỏ overhead cấp phát; mean-centering bảo toàn độ chính xác. |
| **$k$ lớn ở chiều thấp** ($k \ge 32\text{–}63+$, $D \le 16$) | **`cuda_opt_v4`** (hỗ trợ tốt nhất ở `k=63`) hoặc **`cuda_opt_v3`** | `N=7111, D=5, k=63`: `v4` `2.9426 ms` (`8.46x`); `v3` `3.2879 ms` (`7.57x`) | **Tránh `v2`** khi `k > 32` do rơi về global scratch $O(k)$ (`36.51 ms`, chậm hơn `sklearn`). |
| **Tập lớn $N \ge 40,000$, $D \approx 16$, $k \le 32$, VRAM `6 GiB`** | **`cuda_opt_v2`** | `N=50000, D=16, k=5`: **`20.8498 ms`** (`13.17x` `sklearn`), chỉ **`3.24 MiB`** VRAM | `grid >= 40` bão hòa SM; SMEM tiling giảm đọc `X_train_T` và hoàn toàn không tốn VRAM ma trận khoảng cách. |

### 6.2. Hướng Mở rộng Kỹ thuật Tiếp theo
1. **Thay `insert_topk_scratch` $O(k)$ trong `v2` bằng Max-Heap hoặc Warp-Select:** Loại bỏ cú tụt hiệu năng `0.68x` của `v2` tại `k=63` và giới hạn thanh ghi `<= 64` ở nhánh template để nâng occupancy từ `33.3%` lên `>= 50%`.
2. **Kiến trúc lai Fused Tiled GEMM-KNN (`v2 + v4`, không ghi $D_{\text{mat}}$ ra VRAM):** Thực hiện tích ma trận từng tile $X_{\text{test\_tile}} \times X_{\text{train\_tile}}^T$ trực tiếp trong SMEM/thanh ghi và hợp nhất Top-$k$ ngay trên chip (kiểu FlashAttention), tránh ghi/đọc hàng trăm MiB ma trận khoảng cách tràn `24 MiB` L2 cache ở `N >= 50000`.
3. **Profiling phần cứng trên Linux gốc & Đối chiếu thư viện GPU khác:** Chạy Nsight Compute (`ncu`) trên Linux native (nơi hardware counters không bị giới hạn bởi lớp ảo hóa WSL2) để đo chính xác SM Occupancy, DRAM Throughput và L2 Hit Rate, đồng thời đối chiếu với `torch.cdist` + `topk` hoặc FAISS `GpuIndexFlatL2`.
4. **Mở rộng độ đo khoảng cách trong `BaseKNN`:** Triển khai `metric="cosine"` (chuẩn hóa $L_2$ một lần và tái sử dụng trực tiếp nhân SGEMM của `v4`) và `metric="manhattan"` / DTW trên cùng bộ kiểm thử `tests/test_knn_correctness.py`.
