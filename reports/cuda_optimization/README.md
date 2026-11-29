# Báo cáo Phân tích & Tối ưu hóa KudaNN trên CUDA (`sm_89`) — Giai đoạn 3

Báo cáo này trình bày kết quả chẩn đoán các nút thắt cổ chai của phiên bản cơ sở **KudaNN** (*Paralleled K-Nearest Neighbors Algorithm*, ENSIAS — Listing 3), thiết kế kiến trúc của **4 biến thể tối ưu hóa CUDA độc lập (`v1` → `v4`)**, dữ liệu biên dịch `ptxas`, và đánh giá thực nghiệm toàn diện trên **4 chế độ tải (Regime A, B, C, D)** trên phần cứng mục tiêu **NVIDIA GeForce RTX 4050 Laptop GPU (`sm_89`)**.

> **Nguyên tắc dữ liệu & chống bịa đặt số liệu:** Toàn bộ số liệu, thông số phần cứng, thống kê `ptxas`, và trích dẫn mã nguồn trong báo cáo này được trích xuất trực tiếp từ các tệp artifact đã lưu và mã nguồn thực tế trong repository:
> - Tài nguyên biên dịch & thông số GPU: [`benchmarks/results/opt_ptxas_resources.json`](../../benchmarks/results/opt_ptxas_resources.json)
> - Regime A — Iris (`N=150`): [`benchmarks/results/opt_regime_a_iris.json`](../../benchmarks/results/opt_regime_a_iris.json) ([CSV](../../benchmarks/results/opt_regime_a_iris.csv))
> - Regime A — Paper Scaling (`N=150..11648`): [`benchmarks/results/opt_regime_a_paper_scaling.json`](../../benchmarks/results/opt_regime_a_paper_scaling.json) ([CSV](../../benchmarks/results/opt_regime_a_paper_scaling.csv))
> - Regime B — Dimensionality Sweep (`D=5..128`): [`benchmarks/results/opt_regime_b_dim_sweep.json`](../../benchmarks/results/opt_regime_b_dim_sweep.json) ([CSV](../../benchmarks/results/opt_regime_b_dim_sweep.csv))
> - Regime C — $k$-Value Sweep (`k=1..63`): [`benchmarks/results/opt_regime_c_k_sweep.json`](../../benchmarks/results/opt_regime_c_k_sweep.json) ([CSV](../../benchmarks/results/opt_regime_c_k_sweep.csv))
> - Regime D — Beyond-Paper Large-$N$ (`N=11648..50000`): [`benchmarks/results/opt_regime_d_large_n.json`](../../benchmarks/results/opt_regime_d_large_n.json) ([CSV](../../benchmarks/results/opt_regime_d_large_n.csv))
> - Dữ liệu đối chiếu Giai đoạn 2 (`cpu bubble`, `cuda_baseline`): [`exp1_iris_20261128_081754.json`](../../benchmarks/results/exp1_iris_20261128_081754.json) và [`exp2_scaling_20261128_081754.json`](../../benchmarks/results/exp2_scaling_20261128_081754.json)

---

## 1. Bối cảnh Phần cứng (`sm_89`) & Phân tích Định lượng 6 Điểm yếu (`W1`–`W6`) của `cuda_baseline`

### 1.1. Thông số Phần cứng & Môi trường Thực thi (Xác thực từ Telemetry)
*Nguồn: [`benchmarks/results/opt_ptxas_resources.json`](../../benchmarks/results/opt_ptxas_resources.json)*

| Thành phần | Giá trị đo được thực tế | Ý nghĩa đối với tối ưu hóa CUDA KNN |
| :--- | :--- | :--- |
| **GPU** | `NVIDIA GeForce RTX 4050 Laptop GPU` (`sm_89`) | Kiến trúc Ada Lovelace (`compute_capability = 8.9`) |
| **Streaming Multiprocessors (SM)** | `20` SMs (`1536` threads/SM, `warp_size = 32`) | Tổng công suất tối đa: `960` warps đồng thời (`30,720` threads) |
| **Giới hạn Block / SM** | `1024` threads/block; `65,536` regs/SM (`65,536` regs/block) | `tpb=256` với `>64` regs/thread giới hạn occupancy xuống $\le 3$ blocks/SM (`50%`) |
| **Shared Memory** | `49,152 B` (`48 KiB`)/block; `102,400 B` (`100 KiB`)/SM | Đủ chứa các tile `X_train` hoặc query/histogram mà không cần kích hoạt opt-in `>48 KiB` |
| **L2 Cache** | `25,165,824 B` (**`24.0 MiB`**) | Lớn gấp ~12x các GPU laptop đời cũ; chứa trọn `X_train` nhỏ nhưng tràn nếu ghi ma trận $N_{test} \times N_{train}$ |
| **VRAM & Băng thông lý thuyết** | `6,438,780,928 B` (`6140.5 MiB` / `6141 MiB`); bus `96-bit`, `8001 MHz` $\Rightarrow$ **`192.02 GB/s`** | Băng thông bộ nhớ ngoài hẹp (`96-bit`); cực kỳ nhạy cảm với truy cập uncoalesced và ghi/đọc ma trận trung gian |
| **Xung nhịp GPU** | Base `1605 MHz` (max boost `3105 MHz`) | Tính toán FP32 rất nhanh nếu không bị nghẽn băng thông hoặc đồng bộ hóa |
| **CPU & Phần mềm** | `12th Gen Intel(R) Core(TM) i5-12450H` (`12` logical cores), Driver `610.78`, `CUDA 13.3 (V13.3.73)`, Python `3.14.4`, NumPy `2.5.5`, scikit-learn `1.9.1` | Biên dịch với `nvcc -O3 -arch=sm_89`; độ chính xác `float32` (`CUBLAS_DEFAULT_MATH`) khớp 100% `sklearn` |

### 1.2. Phân tích Định lượng 6 Điểm yếu (`W1`–`W6`) của `cuda_baseline` (Listing 3)

Phiên bản cơ sở [`src/cuda_baseline/knn.cu`](../../src/cuda_baseline/knn.cu) triển khai trung thực Listing 3 của bài báo tham chiếu. Khi biên dịch với `nvcc -O3 -arch=sm_89 --ptxas-options=-v`, kernel `kudann_baseline_kernel` báo cáo: **`40` registers, `0 B` stack frame, `0 B` spill loads/stores, `0 B` shared memory, `412 B cmem[0]`, `16 B cmem[4]`**. Tuy nhiên, tại `N = 11648` (`n_train = 9318`, `n_test = 2330`, `D = 5`, `k = 3`), kernel này mất **`51,813.18 ms` (`51.813 s`)** — chậm hơn cả `sklearn (brute)` trên CPU (`23.06 ms`) tới **~2,247x**. Nguyên nhân nằm ở 6 điểm yếu cấu trúc sau:

| Mã | Điểm yếu trong `cuda_baseline` | Dẫn chứng mã nguồn (`file:line`) | Bằng chứng định lượng & Tác động kiến trúc |
| :--- | :--- | :--- | :--- |
| **W1** | **Cấp phát `malloc`/`free` động trong kernel** | [`src/cuda_baseline/knn.cu:38-51`](../../src/cuda_baseline/knn.cu#L38-L51), [`L105-107`](../../src/cuda_baseline/knn.cu#L105-L107), [`L207-239`](../../src/cuda_baseline/knn.cu#L207-L239) | Mỗi thread gọi `malloc` 3 lần (`dists`, `labels`, `votes`) và `free` 3 lần trên global device heap. Tại `N=11648`, mỗi thread cần `9318*(4+4)+3*4 = 74,556 B`, tổng raw heap `173.7 MB` (lần chạy đầu cấp sẵn `cudaLimitMallocHeapSize` tới `1536 MiB`). Dù `ptxas` ghi `0 B` stack, toàn bộ mảng nằm trên global heap chậm chạp và gây tranh chấp khóa heap. Ngay cả trên Iris (`N=150`), kernel tốn `2.5375 ms` (so với `0.0766 ms` ở `v1` — chậm hơn `33.12x`). |
| **W2** | **Bubble Sort $O(N_{\text{train}}^2)$ trên toàn bộ mảng khoảng cách** | [`src/cuda_baseline/knn.cu:70-82`](../../src/cuda_baseline/knn.cu#L70-L82) | Sắp xếp nổi bọt toàn bộ `n_train` phần tử dù chỉ cần $k=3$ láng giềng. Tại `N=11648` (`n_train=9318`), mỗi trong `2330` thread thực hiện $9318 \times 9317 / 2 = 43.41\text{ triệu}$ vòng lặp so sánh/hoán đổi (`~101.14 tỷ` lượt toàn kernel) trên global heap. Khử `W1+W2+W3` ở `v1` giúp kernel giảm từ `51,813.18 ms` xuống `3.1908 ms` (**tăng tốc `16,238.38x`**). |
| **W3** | **Gọi `sqrtf()` dư thừa cho mọi cặp điểm** | [`src/cuda_baseline/knn.cu:65`](../../src/cuda_baseline/knn.cu#L65) | Hàm $x \mapsto \sqrt{x}$ đồng biến trên $[0, +\infty)$, nên thứ tự láng giềng với $\|x - y\|_2^2$ là hoàn toàn tương đương. Việc gọi `sqrtf(sum)` cho $2330 \times 9318 = 21.71\text{ triệu}$ cặp tại `N=11648` tiêu tốn chu kỳ SFU vô ích. |
| **W4** | **Truy cập Global Memory không kết dính (Uncoalesced AoS) & không tái sử dụng dữ liệu** | [`src/cuda_baseline/knn.cu:53-67`](../../src/cuda_baseline/knn.cu#L53-L67) | Dữ liệu `x_test` và `x_train` lưu dạng hàng `[N, D]` (AoS). Các thread liền kề trong warp (`idx` liên tiếp) đọc `te_row[d]` cách nhau bước nhảy `D` phần tử (`stride = D`). Khi `D` tăng lên `128` (Regime B), mỗi lần đọc `4 B` kéo theo cả cache line lãng phí và `x_train` bị đọc lặp lại từ L2/VRAM ở mọi block. Biến thể `v1` vẫn giữ bố cục AoS này nên sụt `42.45x` từ `D=5` (`3.1908 ms`) xuống `D=128` (`135.4396 ms`, chậm hơn `sklearn`!). |
| **W5** | **Độ mịn song song thô: 1 thread / 1 truy vấn** | [`src/cuda_baseline/knn.cu:33-36`](../../src/cuda_baseline/knn.cu#L33-L36), [`L242`](../../src/cuda_baseline/knn.cu#L242) | Với `tpb=256`, số block chỉ bằng $\lceil N_{\text{test}} / 256 \rceil$. Trên Iris (`n_test=30`), chỉ có `1` block (`30/30,720 = 0.098%` công suất thread, 19/20 SM nhàn rỗi). Tại `N=7111` (`n_test=1423`), chỉ có `6` blocks (`14/20` SM nhàn rỗi). Tại `N=11648` (`n_test=2330`), chỉ có `10` blocks (`10/20` SM nhàn rỗi). Ngay cả `v1` và `v2` vẫn bị nghẽn SM ở `N` nhỏ/trung bình do giữ mô hình 1-thread/query. |
| **W6** | **Cấp phát & sao chép lại `X_train` trên mỗi lần `predict()`** | [`src/cuda_baseline/knn.cu:189-198`](../../src/cuda_baseline/knn.cu#L189-L198), [`L278-287`](../../src/cuda_baseline/knn.cu#L278-L287) | `cuda_baseline` thực hiện `cudaMalloc`, `cudaMemcpy` (cả `X_train`, `y_train`, `X_test`) và `cudaFree` trong từng lần gọi `predict()`, làm `end_to_end_time_s` cộng thêm `~0.9–3.3 ms` cố định (ở Iris chiếm `26.1%` E2E: `2.5375 ms` kernel vs `3.4329 ms` E2E). |

---

## 2. Thiết kế Kiến trúc & Tài nguyên Biên dịch (`ptxas`) của 4 Biến thể (`v1` → `v4`)

Cả 4 biến thể đều tuân thủ giao diện [`BaseKNN`](../../src/common/interface.py#L74-L193) đóng băng, tiền tải dữ liệu huấn luyện trong `_on_fit()`, sử dụng khoảng cách bình phương `float32`, và bảo toàn quy tắc phá vỡ đồng hạng tất định (tie-breaking: chỉ số train nhỏ hơn ưu tiên khi khoảng cách bằng nhau; nhãn lớp mã hóa nhỏ hơn ưu tiên khi số phiếu bằng nhau).

### 2.1. Tổng quan Kiến trúc So sánh

| Biến thể & Đường dẫn | Điểm yếu khắc phục | Bố cục dữ liệu | Độ mịn song song | Thuật toán Top-$k$ & Bỏ phiếu | Chiến lược Bộ nhớ / VRAM |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **`cuda_baseline`** (`src/cuda_baseline/`) | — (Chuẩn đối chiếu) | AoS `[N, D]` | 1 thread / query | `malloc` + Bubble Sort $O(N^2)$ + `sqrtf` | Device heap (`<=1536 MiB`), cấp phát lại mỗi `predict` |
| **`v1_no_malloc_topk`** (`src/cuda_opt/v1_no_malloc_topk/`) | **W1, W2, W3, W6** | AoS `[N, D]` | 1 thread / query | 3 nhánh: `k=1` thanh ghi; `k<=32` Max-Heap cục bộ $O(N \log k)$; `k>32` Max-Heap trên global scratch kết dính `[k, n_test]` | Cache `X_train`/`y_train` khi `fit`; tái sử dụng buffer `X_test`/scratch |
| **`v2_shared_mem_tiling`** (`src/cuda_opt/v2_shared_mem_tiling/`) | **W1, W2, W3, W4, W6** | SoA chuyển vị `[D, N]` trên GPU | 1 thread / query (unroll `4` mẫu train/bước) | `K_CAP in {1,4,8,16,32}` insertion sort trong thanh ghi; `k>32` fallback mảng scratch kết dính `[k, n_test]` | Nạp tile `X_train_T` (`tile_n <= 256`, $\le 48\text{ KiB}$) vào `__shared__`; cache `X_train_T` & buffer test |
| **`v3_2d_parallel_distance`** (`src/cuda_opt/v3_2d_parallel_distance/`) | **W1, W2, W3, W4, W5, W6** | `X_train_T` `[D, N]`, `X_test` `[N_test, D]` | **1 block / query** (`grid = n_test`, `tpb` threads hợp tác) | Mỗi thread chọn top `B in {1,8,16}` cục bộ + `__shfl_down_sync` + SMEM rút gọn lặp theo lô `ceil(k/B)` | Lưu `s_query[D]` (`<=8 KiB`) và `s_votes[C]` (`<=4 KiB`) trong `__shared__`; không tạo ma trận khoảng cách $O(N_{test} N_{train})$ |
| **`v4_gemm_distance`** (`src/cuda_opt/v4_gemm_distance/`) | **W1, W2, W3, W4, W5, W6** | Row-major cho `cublasSgemm` (`CUBLAS_OP_T, CUBLAS_OP_N`) | **cuBLAS SGEMM** + **1 block / query** | `k=1` warp-min; `k<=64` per-thread Max-Heap + Heapsort + $k$ warp-min merges; `k>64` chia chunk `64` | Cache `X_train`, `train_norms`; tự động chia batch `MAX_TEMP_BYTES = 256 MiB` giữ an toàn dưới `6 GiB` VRAM |

### 2.2. Thống kê Tài nguyên Biên dịch `ptxas` (`nvcc -O3 -arch=sm_89 --ptxas-options=-v`)
*Nguồn: [`benchmarks/results/opt_ptxas_resources.json`](../../benchmarks/results/opt_ptxas_resources.json) (biên dịch file `.so` tạm trong `/tmp`, toàn bộ 25 kernel đều có **`0` bytes spill stores và `0` bytes spill loads**).*

| Biến thể | Kernel Entry Function | Regs | Stack Frame (B) | Spill Stores / Loads (B) | Static SMEM (B) | Barriers | `cmem[0]` (B) | Compile Time (ms) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`cuda_baseline`** | `kudann_baseline_kernel` | 40 | 0 | 0 / 0 | 0 | 0 | 412 | 27.214 |
| **`v1`** | `kudann_opt_v1_k1_kernel` | 40 | 0 | 0 / 0 | 0 | 0 | 396 | 12.392 |
| **`v1`** | `kudann_opt_v1_fast_topk_kernel` (`k<=32`) | 40 | 512 | 0 / 0 | 0 | 0 | 404 | 31.852 |
| **`v1`** | `kudann_opt_v1_scratch_topk_kernel` (`k>32`) | 40 | 256 | 0 / 0 | 0 | 0 | 420 | 35.862 |
| **`v2`** | `transpose_row_to_col_kernel` | 22 | 0 | 0 / 0 | 4224 | 1 | 376 | 3.550 |
| **`v2`** | `kudann_v2_topk_kernel<1, false>` / `<1, true>` | 40 / 40 | 0 / 32 | 0 / 0 | 0* | 0 / 1 | 408 | 19.994 / 27.524 |
| **`v2`** | `kudann_v2_topk_kernel<4, false>` / `<4, true>` | 40 / 48 | 320 / 320 | 0 / 0 | 0* | 0 / 1 | 408 | 27.746 / 43.616 |
| **`v2`** | `kudann_v2_topk_kernel<8, false>` / `<8, true>` | 48 / 56 | 352 / 352 | 0 / 0 | 0* | 0 / 1 | 408 | 34.485 / 46.260 |
| **`v2`** | `kudann_v2_topk_kernel<16, false>` / `<16, true>` | **80 / 80** | 416 / 416 | 0 / 0 | 0* | 0 / 1 | 408 | 53.521 / 71.663 |
| **`v2`** | `kudann_v2_topk_kernel<32, false>` / `<32, true>` | **95 / 95** | 288 / 288 | 0 / 0 | 0* | 0 / 1 | 408 | 134.705 / 137.911 |
| **`v2`** | `kudann_v2_topk_scratch_kernel<false>` / `<true>` | 40 / 48 | 256 / 256 | 0 / 0 | 0* | 0 / 1 | 432 | 91.592 / 112.711 |
| **`v3`** | `kudann_v3_kernel<1>` | 40 | 0 | 0 / 0 | 12692 | 1 | 412 | 64.206 |
| **`v3`** | `kudann_v3_kernel<8>` | 64 | 0 | 0 / 0 | 12692 | 1 | 412 | 71.167 |
| **`v3`** | `kudann_v3_kernel<16>` | 64 | 0 | 0 / 0 | 12692 | 1 | 412 | 83.044 |
| **`v4`** | `compute_squared_norms_kernel` | 20 | 0 | 0 / 0 | 128 | 1 | 376 | 5.974 |
| **`v4`** | `topk_vote_k1_kernel` | 23 | 0 | 0 / 0 | 256 | 1 | 400 | 12.905 |
| **`v4`** | `topk_vote_small_k_kernel<16>` | 34 | 128 | 0 / 0 | 2564 | 1 | 408 | 30.582 |
| **`v4`** | `topk_vote_small_k_kernel<64>` | 34 | 512 | 0 / 0 | 2564 | 1 | 408 | 29.019 |
| **`v4`** | `topk_vote_large_k_kernel` (`k>64`) | 36 | 512 | 0 / 0 | 2308 | 1 | 416 | 33.909 |

*\*Lưu ý: Các kernel `v2` dùng `extern __shared__ unsigned char smem_raw[]` nên `ptxas` báo static SMEM là `0 B`; dung lượng dynamic SMEM thực cấp khi launch là `tile_n * (n_features + 1) * 4 B` (ví dụ `6,144 B` tại `D=5, tile_n=256`; `17,408 B` tại `D=16, tile_n=256`; `33,792 B` tại `D=32, tile_n=256`; `41,600 B` tại `D=64, tile_n=160`; `33,024 B` tại `D=128, tile_n=64`).*

### 2.3. Chi tiết Thiết kế & Dẫn chứng Mã nguồn từng Biến thể

1. **`v1_no_malloc_topk`** ([`knn.cu`](../../src/cuda_opt/v1_no_malloc_topk/knn.cu), [`knn.py`](../../src/cuda_opt/v1_no_malloc_topk/knn.py)):
   - Lưu trữ dai dẳng `d_x_train`, `d_y_train` trong `KudaNNOptV1Handle` khi `fit()` ([`knn.cu:24-38`](../../src/cuda_opt/v1_no_malloc_topk/knn.cu#L24-L38), [`L375-456`](../../src/cuda_opt/v1_no_malloc_topk/knn.cu#L375-L456)), tái sử dụng `d_x_test`/`d_y_pred` và scratch theo `test_capacity`/`scratch_capacity` ([`L526-560`](../../src/cuda_opt/v1_no_malloc_topk/knn.cu#L526-L560)).
   - Loại bỏ `sqrtf()` bằng `squared_euclidean()` ([`L44-54`](../../src/cuda_opt/v1_no_malloc_topk/knn.cu#L44-L54)).
   - Chuyên biệt hóa 3 kernel: `k == 1` giữ cặp `(best_dist, best_idx)` hoàn toàn trong thanh ghi ([`L56-86`](../../src/cuda_opt/v1_no_malloc_topk/knn.cu#L56-L86)); `2 <= k <= 32` dùng max-heap tĩnh kích thước `kFastTopKMax = 32` trong local stack (`512 B` stack frame, `0` spill) ([`L7`](../../src/cuda_opt/v1_no_malloc_topk/knn.cu#L7), [`L88-203`](../../src/cuda_opt/v1_no_malloc_topk/knn.cu#L88-L203)); `k > 32` dùng max-heap trên global scratch bố trí kết dính `pos * n_test + idx` ([`L205-339`](../../src/cuda_opt/v1_no_malloc_topk/knn.cu#L205-L339)). Bỏ phiếu dùng mảng cục bộ `votes[64]` khi `n_classes <= 64` ([`L8`](../../src/cuda_opt/v1_no_malloc_topk/knn.cu#L8), [`L166-182`](../../src/cuda_opt/v1_no_malloc_topk/knn.cu#L166-L182)).

2. **`v2_shared_mem_tiling`** ([`knn.cu`](../../src/cuda_opt/v2_shared_mem_tiling/knn.cu), [`knn.py`](../../src/cuda_opt/v2_shared_mem_tiling/knn.py)):
   - Chuyển vị cả `X_train` (lúc `fit`, [`L666-674`](../../src/cuda_opt/v2_shared_mem_tiling/knn.cu#L666-L674)) và `X_test` (lúc `predict`, [`L855-860`](../../src/cuda_opt/v2_shared_mem_tiling/knn.cu#L855-L860)) sang bố cục SoA `[D, N]` qua kernel `transpose_row_to_col_kernel` dùng `__shared__ float tile[32][33]` chống bank conflict ([`L42-72`](../../src/cuda_opt/v2_shared_mem_tiling/knn.cu#L42-L72)). Nhờ vậy, các thread liên tiếp `q_idx` đọc `x_test_T[d * n_test + q_idx]` **kết dính 100%** (stride 1).
   - Nạp hợp tác từng khối `tile_n` (`<= 256`, làm tròn bội `32`) mẫu `X_train_T` và `y_train` vào dynamic `__shared__` trong giới hạn `48 KiB` (`49,152 B`) ([`L199-216`](../../src/cuda_opt/v2_shared_mem_tiling/knn.cu#L199-L216), [`L815-838`](../../src/cuda_opt/v2_shared_mem_tiling/knn.cu#L815-L838)). Mỗi thread tái sử dụng `s_x` với hệ số unroll 4 (`j_local += 4`, [`L219-268`](../../src/cuda_opt/v2_shared_mem_tiling/knn.cu#L219-L268)).
   - Với `k <= 32`, khởi tạo các bản thể template `K_CAP in {1, 4, 8, 16, 32}` dùng `insert_topk_reg` (insertion sort $O(k)$ trong thanh ghi, [`L74-109`](../../src/cuda_opt/v2_shared_mem_tiling/knn.cu#L74-L109), [`L863-912`](../../src/cuda_opt/v2_shared_mem_tiling/knn.cu#L863-L912)). Khi `k > 32`, fallback về `kudann_v2_topk_scratch_kernel` thực hiện `insert_topk_scratch` $O(k)$ tuyến tính trực tiếp trên global scratch ([`L332-369`](../../src/cuda_opt/v2_shared_mem_tiling/knn.cu#L332-L369), [`L371-563`](../../src/cuda_opt/v2_shared_mem_tiling/knn.cu#L371-L563)).

3. **`v3_2d_parallel_distance`** ([`knn.cu`](../../src/cuda_opt/v3_2d_parallel_distance/knn.cu), [`knn.py`](../../src/cuda_opt/v3_2d_parallel_distance/knn.py)):
   - Chuyển sang song song hóa 2 chiều **1 block cho mỗi truy vấn** (`grid_size = n_test`, [`L600-635`](../../src/cuda_opt/v3_2d_parallel_distance/knn.cu#L600-L635)).
   - Mỗi block tải trước vector truy vấn `te_row` vào `s_query[2048]` (`8 KiB`) trên `__shared__` (nếu `D <= 2048`) và xóa mảng phiếu `s_votes[1024]` (`4 KiB`) ([`L10-11`](../../src/cuda_opt/v3_2d_parallel_distance/knn.cu#L10-L11), [`L217-248`](../../src/cuda_opt/v3_2d_parallel_distance/knn.cu#L217-L248)).
   - Tất cả `blockDim.x` thread trong block quét hợp tác `x_train_T` (`[D, N_train]`, kết dính theo `j`) với bước nhảy `bdim`, giữ top `B` ứng viên cục bộ (`B=1` khi `k=1`, `B=8` khi `k<=8`, `B=16` khi `k>8`, [`L256-312`](../../src/cuda_opt/v3_2d_parallel_distance/knn.cu#L256-L312), [`L599-635`](../../src/cuda_opt/v3_2d_parallel_distance/knn.cu#L599-L635)). Sau mỗi lượt quét, block trích xuất `take <= B` phần tử nhỏ nhất toàn block bằng `block_min_reduce` dùng `__shfl_down_sync` + SMEM warp buffer ([`L51-124`](../../src/cuda_opt/v3_2d_parallel_distance/knn.cu#L51-L124), [`L317-363`](../../src/cuda_opt/v3_2d_parallel_distance/knn.cu#L317-L363)) và cập nhật `s_cutoff_d`, `s_cutoff_i` cho vòng quét tiếp theo (`ceil(k / B)` lượt). Cuối cùng `block_argmax_vote` tìm lớp đa số ([`L126-187`](../../src/cuda_opt/v3_2d_parallel_distance/knn.cu#L126-L187), [`L370-426`](../../src/cuda_opt/v3_2d_parallel_distance/knn.cu#L370-L426)). Tổng static SMEM cố định là `12,692 B` (`~12.4 KiB`), `0 B` stack, tối đa `64` regs.

4. **`v4_gemm_distance`** ([`knn.cu`](../../src/cuda_opt/v4_gemm_distance/knn.cu), [`knn.py`](../../src/cuda_opt/v4_gemm_distance/knn.py)):
   - Áp dụng đồng nhất thức $\|a - b\|^2 = \|a\|^2 + \|b\|^2 - 2 a \cdot b$. Lúc `fit()`, lưu `d_x_train`, thiết lập `CUBLAS_DEFAULT_MATH` (tắt TF32 để đảm bảo chuẩn IEEE FP32 khớp 100% `sklearn`, [`L658-659`](../../src/cuda_opt/v4_gemm_distance/knn.cu#L658-L659)), và tính trước `d_train_norms` bằng `compute_squared_norms_kernel` ([`L90-134`](../../src/cuda_opt/v4_gemm_distance/knn.cu#L90-L134), [`L674-678`](../../src/cuda_opt/v4_gemm_distance/knn.cu#L674-L678)).
   - Lúc `predict()`, giới hạn vùng đệm tạm dưới `MAX_TEMP_BYTES = 256 MiB` ([`L12`](../../src/cuda_opt/v4_gemm_distance/knn.cu#L12), [`L755-767`](../../src/cuda_opt/v4_gemm_distance/knn.cu#L755-L767)) để tự động chia batch truy vấn kích thước `B <= batch_cap`. Với mỗi batch: (i) `compute_squared_norms_kernel` tính $\|x_{\text{test}}\|^2$ ([`L820-822`](../../src/cuda_opt/v4_gemm_distance/knn.cu#L820-L822)); (ii) `cublasSgemm` (`CUBLAS_OP_T, CUBLAS_OP_N`, $\alpha = -2.0$, $\beta = 0.0$) tính $-2 X_{\text{train}} X_{\text{test}}^T$ vào `d_dist_batch` kích thước `[n_train, B]` theo column-major (tức `[B, n_train]` theo row-major, [`L824-838`](../../src/cuda_opt/v4_gemm_distance/knn.cu#L824-L838)); (iii) một trong 4 kernel (`k=1`, `k<=16`, `k<=64`, `k>64` với `K_CHUNK=64`) cộng norm, giữ max-heap cục bộ trên mỗi thread, heapsort tại chỗ và gộp kết dính cấp block bằng `warp_reduce_min_pair` ([`L136-577`](../../src/cuda_opt/v4_gemm_distance/knn.cu#L136-L577), [`L840-883`](../../src/cuda_opt/v4_gemm_distance/knn.cu#L840-L883)).
   - **Lưu ý thiết kế quan trọng ở `v4`:** Khác với `v1`/`v2`, hàm `kudann_opt_v4_predict` gọi `cudaMalloc` và `cudaFree` cho `d_x_test_batch`, `d_test_norms`, `d_dist_batch`, `d_y_pred_batch` trong **mỗi** lời gọi `predict()` ([`L776-785`](../../src/cuda_opt/v4_gemm_distance/knn.cu#L776-L785), [`L906-917`](../../src/cuda_opt/v4_gemm_distance/knn.cu#L906-L917)) và đồng bộ `cudaDeviceSynchronize()` sau mỗi batch ([`L887`](../../src/cuda_opt/v4_gemm_distance/knn.cu#L887)). Điều này ảnh hưởng trực tiếp tới chi phí E2E ở mục 4.4.

---

## 3. Kết quả Thực nghiệm Toàn diện (Regimes A, B, C, D)

Tất cả các cấu hình chạy mới trong Giai đoạn 3 đều thực hiện `warmup_runs = 2` (với `sklearn` dùng `1` lần warmup trên tập con thăm dò), `repeats = 5`, `seed = 42`, `test_ratio = 0.2`, `threads_per_block = 256` (trừ `sklearn` và `cpu`), và đạt **`accuracy` đồng nhất + `parity_vs_sklearn = True` (`0` mẫu sai khác trên toàn bộ 150 bản ghi của 5 tệp JSON)**.

### 3.1. Regime A1 — Kiểm chứng trên tập Iris (`N=150`, `n_train=120`, `n_test=30`, `D=4`, `k=3`)
*Nguồn: [`benchmarks/results/opt_regime_a_iris.json`](../../benchmarks/results/opt_regime_a_iris.json) (`cpu bubble` & `cuda_baseline` đối chiếu từ [`exp1_iris_20261128_081754.json`](../../benchmarks/results/exp1_iris_20261128_081754.json)).*

| Backend | Accuracy | Parity (`sklearn`) | `kernel` Median (ms) | `kernel` Mean ± Std (ms) | `e2e` Median (ms) | `e2e` Mean ± Std (ms) | `h2d` / `d2h` Median (ms) | Speedup vs `baseline` (Kernel / E2E) | Speedup vs `sklearn` (Kernel / E2E) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `sklearn (brute)` | `1.0000` | `True` (0) | `2.0979` | `3.4080 ± 3.8967` | `2.0979` | `3.4080 ± 3.8967` | `0.0000` / `0.0000` | `1.21x` / `1.64x` | `1.00x` / `1.00x` |
| `cpu (partial_sort)` | `1.0000` | `True` (0) | **`0.0159`** | `0.0190 ± 0.0070` | **`0.0161`** | `0.0193 ± 0.0073` | `0.0000` / `0.0000` | `159.82x` / **`213.50x`** | `132.13x` / **`130.47x`** |
| `cpu (bubble, Stage 2)` | `1.0000` | `True` (0) | `0.7798` | `0.8061 ± 0.0534` | `0.7801` | `0.8063 ± 0.0534` | `0.0000` / `0.0000` | `3.25x` / `4.40x` | `2.69x` / `2.69x` |
| `cuda_baseline (Stage 2)` | `1.0000` | `True` (0) | `2.5375` | `2.5249 ± 0.0201` | `3.4329` | `3.4184 ± 0.0442` | `0.1104` / `0.1153` | `1.00x` / `1.00x` | `0.83x` / `0.61x` |
| `cuda_opt_v1` | `1.0000` | `True` (0) | `0.0766` | `0.0759 ± 0.0055` | `0.3886` | `0.4756 ± 0.1738` | `0.0479` / `0.0863` | `33.12x` / `8.83x` | `27.38x` / `5.40x` |
| `cuda_opt_v2` | `1.0000` | `True` (0) | `0.0410` | `0.0410 ± 0.0000` | `0.2268` | `0.2345 ± 0.0181` | `0.0325` / `0.0531` | `61.95x` / `15.14x` | `51.22x` / `9.25x` |
| **`cuda_opt_v3`** | `1.0000` | `True` (0) | **`0.0092`** | `0.0094 ± 0.0004` | **`0.1795`** | `0.1794 ± 0.0023` | `0.0325` / `0.0526` | **`275.33x`** / `19.13x` | **`227.63x`** / `11.69x` |
| `cuda_opt_v4` | `1.0000` | `True` (0) | `0.1751` | `7.1784 ± 15.6927`* | `0.5140` | `7.5304 ± 15.6994`* | `0.0458` / `0.0855` | `14.49x` / `6.68x` | `11.98x` / `4.08x` |

*\*Ghi chú Iris: Ở `v4`, lượt lặp đầu tiên ghi nhận `35.2503 ms` kernel (`35.6140 ms` E2E) do JIT/khởi tạo heuristic cuBLAS SGEMM cho kích thước `(120, 30, 4)` khác kích thước probe warmup `(120, 8, 4)`, trong khi 4 lượt sau ổn định tại `0.1318–0.1965 ms`; do đó giá trị **median** (`0.1751 ms`) đại diện chính xác cho trạng thái ổn định. Ngoài ra, trên tập siêu nhỏ Iris, `cpu (partial_sort)` thắng tuyệt đối về E2E (`0.0161 ms` vs `0.1795 ms` của `v3`) vì độ trễ launch/PCIe trên GPU (`~0.17 ms`) lớn hơn cả thời gian tính toán trên CPU — dù riêng kernel của `v3` (`0.0092 ms`) đã nhanh hơn `cpu (partial_sort)` (`0.0159 ms`).*

---

### 3.2. Regime A2 — Khả năng Mở rộng theo Bài báo (`N = 728..11648`, `D = 5`, `k = 3`, `tpb = 256`)
*Nguồn: [`benchmarks/results/opt_regime_a_paper_scaling.json`](../../benchmarks/results/opt_regime_a_paper_scaling.json) (`cpu bubble` & `cuda_baseline` đối chiếu từ [`exp2_scaling_20261128_081754.json`](../../benchmarks/results/exp2_scaling_20261128_081754.json)).*

| `N` (`tr`/`te`) | Acc. | Backend | `kernel` Median (ms) | `kernel` Mean ± Std (ms) | `e2e` Median (ms) | `e2e` Mean ± Std (ms) | `h2d` / `d2h` (ms) | Speedup vs `baseline` (Kernel / E2E) | Speedup vs `sklearn` (Kernel / E2E) |
| :---: | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **728** (582/146) | `0.842466` | `sklearn (brute)` | `3.7704` | `3.4560 ± 1.0109` | `3.7704` | `3.4560 ± 1.0109` | `0` / `0` | `19.22x` / `19.72x` | `1.00x` / `1.00x` |
| **728** | `0.842466` | `cpu (partial_sort)` | `0.3315` | `0.3259 ± 0.0146` | `0.3319` | `0.3263 ± 0.0146` | `0` / `0` | `218.56x` / `223.99x` | `11.37x` / `11.36x` |
| **728** | `0.842466` | `cpu (bubble, Stg2)` | `77.6133` | `76.8614 ± 1.5433` | `77.6443` | `76.8703 ± 1.5470` | `0` / `0` | `0.93x` / `0.96x` | `0.05x` / `0.05x` |
| **728** | `0.842466` | `cuda_baseline` | `72.4561` | `72.5502 ± 8.7826` | `74.3378` | `74.6790 ± 8.8745` | `0.2434` / `0.4033` | `1.00x` / `1.00x` | `0.05x` / `0.05x` |
| **728** | `0.842466` | `cuda_opt_v1` | `0.1977` | `0.1980 ± 0.0005` | `0.5044` | `0.4654 ± 0.0879` | `0.0444` / `0.0510` | `366.56x` / `147.37x` | `19.07x` / `7.47x` |
| **728** | `0.842466` | `cuda_opt_v2` | `0.1464` | `0.1499 ± 0.0054` | `0.3248` | `0.3588 ± 0.0562` | `0.0327` / `0.0532` | `494.81x` / `228.90x` | `25.75x` / `11.61x` |
| **728** | `0.842466` | **`cuda_opt_v3`** | **`0.0215`** | `0.0215 ± 0.0000` | **`0.1960`** | `0.1967 ± 0.0023` | `0.0338` / `0.0510` | **`3,369.42x`** / **`379.34x`** | **`175.33x`** / **`19.24x`** |
| **728** | `0.842466` | `cuda_opt_v4` | `0.0274` | `0.0435 ± 0.0368` | `0.2379` | `0.2512 ± 0.0230` | `0.0339` / `0.0556` | `2,648.25x` / `312.53x` | `137.81x` / `15.85x` |
| **2912** (2329/583) | `0.950257` | `sklearn (brute)` | `3.0437` | `3.2657 ± 0.7766` | `3.0437` | `3.2657 ± 0.7766` | `0` / `0` | `464.30x` / `464.97x` | `1.00x` / `1.00x` |
| **2912** | `0.950257` | `cpu (partial_sort)` | `4.6801` | `4.8137 ± 0.3629` | `4.6814` | `4.8155 ± 0.3633` | `0` / `0` | `301.96x` / `302.30x` | `0.65x` / `0.65x` |
| **2912** | `0.950257` | `cuda_baseline` | `1,413.1702` | `1,413.9077 ± 2.2359` | `1,415.2050` | `1,415.7447 ± 2.3449` | `0.1995` / `0.1292` | `1.00x` / `1.00x` | `0.0022x` / `0.0022x` |
| **2912** | `0.950257` | `cuda_opt_v1` | `0.7822` | `0.7818 ± 0.0006` | `1.0287` | `1.1049 ± 0.1578` | `0.0411` / `0.0671` | `1,806.57x` / `1,375.67x` | `3.89x` / `2.96x` |
| **2912** | `0.950257` | `cuda_opt_v2` | `0.4659` | `0.4681 ± 0.0057` | `0.7637` | `0.7511 ± 0.0465` | `0.0362` / `0.0593` | `3,033.07x` / `1,853.14x` | `6.53x` / `3.99x` |
| **2912** | `0.950257` | **`cuda_opt_v3`** | **`0.1034`** | `0.1036 ± 0.0003` | **`0.2924`** | `0.2962 ± 0.0056` | `0.0350` / `0.0530` | **`13,663.85x`** / **`4,839.17x`** | **`29.43x`** / **`10.41x`** |
| **2912** | `0.950257` | `cuda_opt_v4` | `0.2509` | `0.2436 ± 0.0399` | `1.2525` | `1.2931 ± 0.2031` | `0.0436` / `0.0550` | `5,632.85x` / `1,129.86x` | `12.13x` / `2.43x` |
| **3751** (3000/751) | `0.990679` | `sklearn (brute)` | `3.9700` | `4.6047 ± 1.6716` | `3.9700` | `4.6047 ± 1.6716` | `0` / `0` | `648.15x` / `648.92x` | `1.00x` / `1.00x` |
| **3751** | `0.990679` | `cpu (partial_sort)` | `7.6610` | `7.8779 ± 0.6034` | `7.6650` | `7.8818 ± 0.6041` | `0` / `0` | `335.88x` / `336.11x` | `0.52x` / `0.52x` |
| **3751** | `0.990679` | `cuda_baseline` | `2,573.1636` | `2,578.0176 ± 10.6073` | `2,576.2485` | `2,580.5398 ± 10.1698` | `0.2762` / `0.1294` | `1.00x` / `1.00x` | `0.0015x` / `0.0015x` |
| **3751** | `0.990679` | `cuda_opt_v1` | `1.0076` | `1.0078 ± 0.0004` | `1.2995` | `1.3450 ± 0.1373` | `0.0356` / `0.0712` | `2,553.71x` / `1,982.51x` | `3.94x` / `3.06x` |
| **3751** | `0.990679` | `cuda_opt_v2` | `0.5806` | `0.5814 ± 0.0013` | `0.8491` | `0.8965 ± 0.1292` | `0.0340` / `0.0540` | `4,431.84x` / `3,034.02x` | `6.84x` / `4.68x` |
| **3751** | `0.990679` | **`cuda_opt_v3`** | **`0.1515`** | `0.1513 ± 0.0009` | **`0.3300`** | `0.3337 ± 0.0098` | `0.0344` / `0.0527` | **`16,985.92x`** / **`7,806.44x`** | **`26.21x`** / **`12.03x`** |
| **3751** | `0.990679` | `cuda_opt_v4` | `0.2816` | `0.3084 ± 0.0442` | `1.4423` | `1.4742 ± 0.1305` | `0.0513` / `0.0596` | `9,137.65x` / `1,786.20x` | `14.10x` / `2.75x` |
| **5824** (4659/1165) | `0.920172` | `sklearn (brute)` | `7.5451` | `7.7236 ± 0.9448` | `7.5451` | `7.7236 ± 0.9448` | `0` / `0` | `865.12x` / `865.38x` | `1.00x` / `1.00x` |
| **5824** | `0.920172` | `cpu (partial_sort)` | `17.6149` | `17.9625 ± 0.7830` | `17.6187` | `17.9669 ± 0.7833` | `0` / `0` | `370.56x` / `370.60x` | `0.43x` / `0.43x` |
| **5824** | `0.920172` | `cuda_baseline` | `6,527.4736` | `6,521.8045 ± 13.1313` | `6,529.4224` | `6,523.9009 ± 13.3870` | `0.1498` / `0.2461` | `1.00x` / `1.00x` | `0.0012x` / `0.0012x` |
| **5824** | `0.920172` | `cuda_opt_v1` | `1.5718` | `1.5773 ± 0.0147` | `2.0811` | `2.1355 ± 0.1776` | `0.0994` / `0.1048` | `4,152.76x` / `3,137.46x` | `4.80x` / `3.63x` |
| **5824** | `0.920172` | `cuda_opt_v2` | `0.8652` | `0.9119 ± 0.0989` | `1.0942` | `1.2052 ± 0.1793` | `0.0379` / `0.0668` | `7,544.89x` / `5,967.43x` | `8.72x` / `6.90x` |
| **5824** | `0.920172` | **`cuda_opt_v3`** | **`0.3225`** | `0.3227 ± 0.0005` | **`0.5123`** | `0.5317 ± 0.0313` | `0.0339` / `0.0604` | **`20,240.48x`** / **`12,744.81x`** | **`23.40x`** / **`14.73x`** |
| **5824** | `0.920172` | `cuda_opt_v4` | `0.5038` | `0.4925 ± 0.0378` | `2.0011` | `2.1720 ± 0.3689` | `0.0427` / `0.0569` | `12,956.27x` / `3,262.88x` | `14.98x` / `3.77x` |
| **7111** (5688/1423) | `0.958538` | `sklearn (brute)` | `9.8953` | `10.1356 ± 2.3452` | `9.8953` | `10.1356 ± 2.3452` | `0` / `0` | `1,033.20x` / `1,033.54x` | `1.00x` / `1.00x` |
| **7111** | `0.958538` | `cpu (partial_sort)` | `25.8047` | `26.6254 ± 1.7801` | `25.8090` | `26.6301 ± 1.7803` | `0` / `0` | `396.20x` / `396.26x` | `0.38x` / `0.38x` |
| **7111** | `0.958538` | `cuda_baseline` | `10,223.8291` | `10,214.7845 ± 102.8363` | `10,227.1152` | `10,217.5889 ± 102.9439` | `0.2542` / `0.1841` | `1.00x` / `1.00x` | `0.0010x` / `0.0010x` |
| **7111** | `0.958538` | `cuda_opt_v1` | `1.9384` | `1.9386 ± 0.0016` | `2.2173` | `2.2023 ± 0.0517` | `0.0351` / `0.0626` | `5,274.28x` / `4,612.33x` | `5.10x` / `4.46x` |
| **7111** | `0.958538` | `cuda_opt_v2` | `1.0380` | `1.0416 ± 0.0080` | `1.2542` | `1.3005 ± 0.1092` | `0.0307` / `0.0670` | `9,849.09x` / `8,154.24x` | `9.53x` / `7.89x` |
| **7111** | `0.958538` | **`cuda_opt_v3`** | **`0.4576`** | `0.4573 ± 0.0005` | **`0.6733`** | `0.6611 ± 0.0207` | `0.0319` / `0.0525` | **`22,343.85x`** / **`15,188.54x`** | **`21.63x`** / **`14.70x`** |
| **7111** | `0.958538` | `cuda_opt_v4` | `0.6492` | `0.6829 ± 0.0523` | `2.5313` | `2.5849 ± 0.1500` | `0.0575` / `0.0612` | `15,747.96x` / `4,040.27x` | `15.24x` / `3.91x` |
| **11648** (9318/2330) | `0.926180` | `sklearn (brute)` | `23.0624` | `22.2825 ± 1.7661` | `23.0624` | `22.2825 ± 1.7661` | `0` / `0` | `2,246.65x` / `2,246.75x` | `1.00x` / `1.00x` |
| **11648** | `0.926180` | `cpu (partial_sort)` | `68.2088` | `69.7035 ± 3.8444` | `68.2148` | `69.7104 ± 3.8445` | `0` / `0` | `759.63x` / `759.59x` | `0.34x` / `0.34x` |
| **11648** | `0.926180` | `cpu (bubble, Stg2)` | `316,659.3337` | `316,659.3337 ± 0.0000` | `316,659.3416` | `316,659.3416 ± 0.0000` | `0` / `0` | `0.16x` / `0.16x` | `0.00007x` / `0.00007x` |
| **11648** | `0.926180` | `cuda_baseline` | `51,813.1758` | `51,661.0039 ± 331.4896` | `51,815.3398` | `51,663.1862 ± 331.9243` | `0.1702` / `0.2881` | `1.00x` / `1.00x` | `0.0004x` / `0.0004x` |
| **11648** | `0.926180` | `cuda_opt_v1` | `3.1908` | `3.2231 ± 0.0531` | `3.5445` | `3.5785 ± 0.1336` | `0.0329` / `0.0707` | `16,238.38x` / `14,618.47x` | `7.23x` / `6.51x` |
| **11648** | `0.926180` | `cuda_opt_v2` | `1.6425` | `1.6517 ± 0.0134` | `1.9119` | `1.9642 ± 0.1063` | `0.0402` / `0.0772` | `31,545.39x` / `27,101.89x` | `14.04x` / `12.06x` |
| **11648** | `0.926180` | **`cuda_opt_v3`** | **`1.1049`** | `1.1154 ± 0.0161` | **`1.4293`** | `1.4654 ± 0.0668` | `0.0338` / `0.0814` | **`46,894.17x`** / **`36,252.76x`** | **`20.87x`** / **`16.14x`** |
| **11648** | `0.926180` | `cuda_opt_v4` | `1.6241` | `1.6406 ± 0.0543` | `5.4915` | `5.6632 ± 0.3404` | `0.0977` / `0.0595` | `31,903.41x` / `9,435.52x` | `14.20x` / `4.20x` |

*(Ghi chú: Để bảng gọn gàng, các mốc `cpu (bubble, Stg2)` trung gian cho `N=2912, 3751, 5824, 7111` là `4,671.45 ms`, `10,156.38 ms`, `37,921.33 ms`, `75,840.83 ms` theo `exp2_scaling_20261128_081754.json`. Khi so với `cpu (bubble)` tại `N=11648`, `v3` nhanh hơn **`221,551.6x`** E2E).*

![Hình 1: So sánh độ trễ E2E, hệ số tăng tốc so với CUDA Baseline và sklearn trên Regime A](figures/opt_fig1_paper_scaling_speedup.png)

---

### 3.3. Regime B — Quét Số chiều Đặc trưng `D in {5, 16, 32, 64, 128}` (`N=11648`, `n_train=9318`, `n_test=2330`, `k=3`)
*Nguồn: [`benchmarks/results/opt_regime_b_dim_sweep.json`](../../benchmarks/results/opt_regime_b_dim_sweep.json)*

| `D` | Acc. | Backend | `kernel` Median (ms) | `kernel` Mean ± Std (ms) | `e2e` Median (ms) | `e2e` Mean ± Std (ms) | `h2d` / `d2h` (ms) | Speedup vs `sklearn` (Kernel / E2E) |
| :---: | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **5** | `0.926180` | `sklearn (brute)` | `18.4331` | `20.8145 ± 6.3726` | `18.4331` | `20.8145 ± 6.3726` | `0` / `0` | `1.00x` / `1.00x` |
| **5** | `0.926180` | `cpu (partial_sort)` | `68.9054` | `72.7780 ± 7.2565` | `68.9138` | `72.7858 ± 7.2568` | `0` / `0` | `0.27x` / `0.27x` |
| **5** | `0.926180` | `cuda_opt_v1` | `3.1908` | `3.1973 ± 0.0157` | `3.5512` | `3.5669 ± 0.1264` | `0.0388` / `0.0644` | `5.78x` / `5.19x` |
| **5** | `0.926180` | `cuda_opt_v2` (`tile_n=256`) | `1.6435` | `1.6435 ± 0.0012` | `1.9047` | `1.9212 ± 0.0360` | `0.0375` / `0.0593` | `11.22x` / `9.68x` |
| **5** | `0.926180` | **`cuda_opt_v3`** | **`1.1028`** | `1.1028 ± 0.0007` | **`1.3404`** | `1.3329 ± 0.0202` | `0.0365` / `0.0541` | **`16.71x`** / **`13.75x`** |
| **5** | `0.926180` | `cuda_opt_v4` | `1.5626` | `1.5614 ± 0.0019` | `5.2477` | `5.2802 ± 0.0991` | `0.0499` / `0.0572` | `11.80x` / `3.51x` |
| **16** | `0.860944` | `sklearn (brute)` | `21.2351` | `22.9426 ± 3.4732` | `21.2351` | `22.9426 ± 3.4732` | `0` / `0` | `1.00x` / `1.00x` |
| **16** | `0.860944` | `cpu (partial_sort)` | `112.4319` | `114.3652 ± 3.1339` | `112.4379` | `114.3829 ± 3.1254` | `0` / `0` | `0.19x` / `0.19x` |
| **16** | `0.860944` | `cuda_opt_v1` | `13.0776` | `13.0763 ± 0.0083` | `13.6430` | `13.6943 ± 0.1364` | `0.1074` / `0.1777` | `1.62x` / `1.56x` |
| **16** | `0.860944` | `cuda_opt_v2` (`tile_n=256`) | `3.3706` | `3.3766 ± 0.0186` | `3.7258` | `3.7192 ± 0.1075` | `0.0438` / `0.0722` | `6.30x` / `5.70x` |
| **16** | `0.860944` | **`cuda_opt_v3`** | `1.8043` | `1.8004 ± 0.0095` | **`2.0549`** | `2.1111 ± 0.1474` | `0.0436` / `0.0596` | `11.77x` / **`10.33x`** |
| **16** | `0.860944` | `cuda_opt_v4` | **`1.6476`** | `1.6871 ± 0.0694` | `5.4073` | `5.4244 ± 0.1075` | `0.0615` / `0.0575` | **`12.89x`** / `3.93x` |
| **32** | `0.817167` | `sklearn (brute)` | `30.3167` | `31.7857 ± 2.6724` | `30.3167` | `31.7857 ± 2.6724` | `0` / `0` | `1.00x` / `1.00x` |
| **32** | `0.817167` | `cpu (partial_sort)` | `214.1380` | `222.5147 ± 24.5580` | `214.1448` | `222.5219 ± 24.5588` | `0` / `0` | `0.14x` / `0.14x` |
| **32** | `0.817167` | `cuda_opt_v1` *(chậm hơn sklearn)* | `34.3801` | `34.3818 ± 0.0183` | `35.0643` | `35.0849 ± 0.1089` | `0.1462` / `0.1647` | **`0.88x` / `0.86x`** |
| **32** | `0.817167` | `cuda_opt_v2` (`tile_n=256`) | `4.0410` | `4.0479 ± 0.0127` | `4.3957` | `4.3752 ± 0.0443` | `0.0682` / `0.0729` | `7.50x` / `6.90x` |
| **32** | `0.817167` | **`cuda_opt_v3`** | `1.9501` | `1.9550 ± 0.0144` | **`2.2850`** | `2.2856 ± 0.0587` | `0.0646` / `0.0688` | `15.55x` / **`13.27x`** |
| **32** | `0.817167` | `cuda_opt_v4` | **`1.2868`** | `1.2940 ± 0.0341` | `4.6289` | `4.7309 ± 0.3693` | `0.0941` / `0.0816` | **`23.56x`** / `6.55x` |
| **64** | `0.770815` | `sklearn (brute)` | `39.2075` | `40.7222 ± 7.8577` | `39.2075` | `40.7222 ± 7.8577` | `0` / `0` | `1.00x` / `1.00x` |
| **64** | `0.770815` | `cpu (partial_sort)` | `429.6605` | `429.0011 ± 5.2709` | `429.6675` | `429.0077 ± 5.2708` | `0` / `0` | `0.09x` / `0.09x` |
| **64** | `0.770815` | `cuda_opt_v1` *(chậm hơn sklearn)* | `76.6653` | `101.8379 ± 53.4211` | `77.2804` | `102.4655 ± 53.5599` | `0.2163` / `0.0978` | **`0.51x` / `0.51x`** |
| **64** | `0.770815` | `cuda_opt_v2` (`tile_n=160`) | `7.1383` | `7.1499 ± 0.0314` | `7.7349` | `7.7404 ± 0.1104` | `0.1526` / `0.1336` | `5.49x` / `5.07x` |
| **64** | `0.770815` | **`cuda_opt_v3`** | `3.4025` | `3.4045 ± 0.0615` | **`4.1326`** | `4.1121 ± 0.1493` | `0.1758` / `0.1142` | `11.52x` / **`9.49x`** |
| **64** | `0.770815` | `cuda_opt_v4` | **`1.3310`** | `1.3304 ± 0.0028` | `4.7605` | `4.7607 ± 0.1086` | `0.1325` / `0.0609` | **`29.46x`** / `8.24x` |
| **128** | `0.689270` | `sklearn (brute)` | `65.1352` | `65.5193 ± 8.1704` | `65.1352` | `65.5193 ± 8.1704` | `0` / `0` | `1.00x` / `1.00x` |
| **128** | `0.689270` | `cpu (partial_sort)` | `1,023.8501` | `1,049.8419 ± 60.9256` | `1,023.8572` | `1,049.8501 ± 60.9252` | `0` / `0` | `0.06x` / `0.06x` |
| **128** | `0.689270` | `cuda_opt_v1` *(chậm hơn sklearn)* | `135.4396` | `146.6291 ± 24.9826` | `136.2456` | `147.4127 ± 25.1092` | `0.2887` / `0.2118` | **`0.48x` / `0.48x`** |
| **128** | `0.689270` | `cuda_opt_v2` (`tile_n=64`) | `13.2697` | `13.2781 ± 0.0191` | `14.0452` | `14.1461 ± 0.2959` | `0.3004` / `0.1492` | `4.91x` / `4.64x` |
| **128** | `0.689270` | `cuda_opt_v3` | `6.2466` | `6.4951 ± 0.6071` | `6.8199` | `7.1052 ± 0.6466` | `0.2433` / `0.1190` | `10.43x` / `9.55x` |
| **128** | `0.689270` | **`cuda_opt_v4`** | **`2.0481`** | `1.9998 ± 0.1487` | **`5.8312`** | `5.8318 ± 0.2827` | `0.2356` / `0.0805` | **`31.80x`** / **`11.17x`** |

![Hình 2: Quét số chiều D=5..128 cho thấy sự suy thoái của v1, hiệu quả tiling của v2 và sự vượt trội của v4 ở D cao](figures/opt_fig2_dim_sweep.png)

---

### 3.4. Regime C — Quét số láng giềng `k in {1, 3, 7, 15, 31, 63}` (`N=7111`, `n_train=5688`, `n_test=1423`, `D=5`)
*Nguồn: [`benchmarks/results/opt_regime_c_k_sweep.json`](../../benchmarks/results/opt_regime_c_k_sweep.json)*

| `k` | Acc. | Backend | `kernel` Median (ms) | `kernel` Mean ± Std (ms) | `e2e` Median (ms) | `e2e` Mean ± Std (ms) | `h2d` / `d2h` (ms) | Speedup vs `sklearn` (Kernel / E2E) |
| :---: | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **1** | `0.955025` | `sklearn (brute)` | `11.7765` | `12.7063 ± 3.8018` | `11.7765` | `12.7063 ± 3.8018` | `0` / `0` | `1.00x` / `1.00x` |
| **1** | `0.955025` | `cpu (partial_sort)` | `32.8433` | `34.1055 ± 6.5177` | `32.8531` | `34.1237 ± 6.5164` | `0` / `0` | `0.36x` / `0.36x` |
| **1** | `0.955025` | `cuda_opt_v1` (`k1_register`) | `1.2224` | `1.2250 ± 0.0098` | `1.6540` | `1.6661 ± 0.0753` | `0.0826` / `0.1040` | `9.63x` / `7.12x` |
| **1** | `0.955025` | `cuda_opt_v2` (`<1, true>`) | `0.7104` | `0.7101 ± 0.0005` | `0.9801` | `0.9705 ± 0.0295` | `0.0348` / `0.0552` | `16.58x` / `12.02x` |
| **1** | `0.955025` | **`cuda_opt_v3`** (`<1>`) | **`0.1597`** | `0.1601 ± 0.0006` | **`0.3871`** | `0.4253 ± 0.0791` | `0.0366` / `0.0690` | **`73.72x`** / **`30.42x`** |
| **1** | `0.955025` | `cuda_opt_v4` (`k1_kernel`) | `0.3779` | `0.3876 ± 0.0351` | `2.1227` | `2.2705 ± 0.2583` | `0.0566` / `0.0580` | `31.17x` / `5.55x` |
| **3** | `0.958538` | `sklearn (brute)` | `8.8841` | `8.9791 ± 1.2176` | `8.8841` | `8.9791 ± 1.2176` | `0` / `0` | `1.00x` / `1.00x` |
| **3** | `0.958538` | `cpu (partial_sort)` | `26.1748` | `26.3462 ± 1.8779` | `26.1788` | `26.3509 ± 1.8786` | `0` / `0` | `0.34x` / `0.34x` |
| **3** | `0.958538` | `cuda_opt_v1` | `1.3545` | `1.3612 ± 0.0171` | `1.6548` | `1.6510 ± 0.0251` | `0.0486` / `0.0652` | `6.56x` / `5.37x` |
| **3** | `0.958538` | `cuda_opt_v2` (`<4, true>`) | `0.7731` | `0.7665 ± 0.0166` | `1.0893` | `1.0968 ± 0.0272` | `0.0509` / `0.0674` | `11.49x` / `8.16x` |
| **3** | `0.958538` | **`cuda_opt_v3`** (`<8>`) | **`0.3174`** | `0.3178 ± 0.0005` | **`0.5262`** | `0.5212 ± 0.0217` | `0.0288` / `0.0487` | **`27.99x`** / **`16.88x`** |
| **3** | `0.958538` | `cuda_opt_v4` (`<16>`) | `0.5414` | `0.5203 ± 0.0420` | `2.1515` | `2.1287 ± 0.0526` | `0.0487` / `0.0771` | `16.41x` / `4.13x` |
| **7** | `0.959944` | `sklearn (brute)` | `9.8819` | `10.0821 ± 0.6284` | `9.8819` | `10.0821 ± 0.6284` | `0` / `0` | `1.00x` / `1.00x` |
| **7** | `0.959944` | `cpu (partial_sort)` | `29.0525` | `29.7797 ± 3.5295` | `29.0601` | `29.7870 ± 3.5304` | `0` / `0` | `0.34x` / `0.34x` |
| **7** | `0.959944` | `cuda_opt_v1` | `1.3548` | `1.3553 ± 0.0009` | `1.5901` | `1.6225 ± 0.0575` | `0.0339` / `0.0591` | `7.29x` / `6.21x` |
| **7** | `0.959944` | `cuda_opt_v2` (`<8, true>`) | `0.9429` | `0.9429 ± 0.0008` | `1.1804` | `1.1898 ± 0.0388` | `0.0346` / `0.0593` | `10.48x` / `8.37x` |
| **7** | `0.959944` | **`cuda_opt_v3`** (`<8>`) | **`0.4024`** | `0.3994 ± 0.0107` | **`0.7274`** | `0.7342 ± 0.0299` | `0.0476` / `0.0735` | **`24.56x`** / **`13.59x`** |
| **7** | `0.959944` | `cuda_opt_v4` (`<16>`) | `0.9787` | `0.9819 ± 0.0059` | `2.7440` | `2.7248 ± 0.0854` | `0.0409` / `0.0570` | `10.10x` / `3.60x` |
| **15** | `0.960647` | `sklearn (brute)` | `13.1782` | `13.0745 ± 1.4017` | `13.1782` | `13.0745 ± 1.4017` | `0` / `0` | `1.00x` / `1.00x` |
| **15** | `0.960647` | `cpu (partial_sort)` | `30.5916` | `30.5921 ± 0.4888` | `30.5961` | `30.5982 ± 0.4893` | `0` / `0` | `0.43x` / `0.43x` |
| **15** | `0.960647` | `cuda_opt_v1` | `1.4684` | `1.4684 ± 0.0010` | `1.6961` | `1.7308 ± 0.0821` | `0.0336` / `0.0565` | `8.97x` / `7.77x` |
| **15** | `0.960647` | `cuda_opt_v2` (`<16, true>`, `80 regs`) | `1.5852` | `1.5753 ± 0.0378` | `2.0410` | `2.1814 ± 0.2196` | `0.0768` / `0.1277` | `8.31x` / `6.46x` |
| **15** | `0.960647` | **`cuda_opt_v3`** (`<16>`) | **`0.6482`** | `0.6481 ± 0.0001` | **`0.8587`** | `0.8540 ± 0.0123` | `0.0288` / `0.0564` | **`20.33x`** / **`15.35x`** |
| **15** | `0.960647` | `cuda_opt_v4` (`<16>`) | `1.7407` | `1.7623 ± 0.0362` | `3.4758` | `3.4850 ± 0.1658` | `0.0473` / `0.0711` | `7.57x` / `3.79x` |
| **31** | `0.953619` | `sklearn (brute)` | `17.5404` | `18.3915 ± 3.4278` | `17.5404` | `18.3915 ± 3.4278` | `0` / `0` | `1.00x` / `1.00x` |
| **31** | `0.953619` | `cpu (partial_sort)` | `35.9349` | `36.1000 ± 1.3824` | `35.9418` | `36.1065 ± 1.3830` | `0` / `0` | `0.49x` / `0.49x` |
| **31** | `0.953619` | `cuda_opt_v1` | `2.2198` | `2.2336 ± 0.0353` | `2.7126` | `2.7678 ± 0.1640` | `0.0609` / `0.1030` | `7.90x` / `6.47x` |
| **31** | `0.953619` | `cuda_opt_v2` (`<32, true>`, `95 regs`) | `1.7613` | `1.7639 ± 0.0056` | `2.0963` | `2.0710 ± 0.0792` | `0.0349` / `0.0561` | `9.96x` / `8.37x` |
| **31** | `0.953619` | **`cuda_opt_v3`** (`<16>`) | **`1.3005`** | `1.3012 ± 0.0011` | **`1.5452`** | `1.5572 ± 0.0461` | `0.0362` / `0.0571` | **`13.49x`** / **`11.35x`** |
| **31** | `0.953619` | `cuda_opt_v4` (`<64>`) | `2.1965` | `2.1957 ± 0.0399` | `4.2253` | `4.3003 ± 0.4013` | `0.0615` / `0.0698` | `7.99x` / `4.15x` |
| **63** | `0.949403` | `sklearn (brute)` | `25.7216` | `26.7949 ± 2.9988` | `25.7216` | `26.7949 ± 2.9988` | `0` / `0` | `1.00x` / `1.00x` |
| **63** | `0.949403` | `cpu (partial_sort)` | `46.8256` | `46.8125 ± 0.6932` | `46.8305` | `46.8189 ± 0.6941` | `0` / `0` | `0.55x` / `0.55x` |
| **63** | `0.949403` | `cuda_opt_v1` (`global_scratch_heap`) | `5.9973` | `5.9797 ± 0.0563` | `6.4111` | `6.4661 ± 0.1350` | `0.0403` / `0.1349` | `4.29x` / `4.01x` |
| **63** | `0.949403` | `cuda_opt_v2` *(global scratch fallback!)* | `39.4199` | `42.8266 ± 6.7091` | `40.1948` | `43.4429 ± 6.8818` | `0.0448` / `0.1734` | **`0.65x` / `0.64x`** |
| **63** | `0.949403` | **`cuda_opt_v3`** (`<16>`) | `2.9420` | `2.9414 ± 0.0020` | **`3.3081`** | `3.3888 ± 0.1220` | `0.0498` / `0.0771` | `8.74x` / **`7.78x`** |
| **63** | `0.949403` | `cuda_opt_v4` (`<64>`) | **`2.4534`** | `2.4578 ± 0.0183` | `4.3818` | `4.3557 ± 0.0967` | `0.0470` / `0.0672` | **`10.48x`** / `5.87x` |

![Hình 3: Quét k=1..63 cho thấy áp lực thanh ghi của v2 tại k=15..31 và cú sụp đổ ở k=63 khi rơi về global scratch](figures/opt_fig3_k_sweep.png)

---

### 3.5. Regime D — Mở rộng Quy mô Lớn ngoài Bài báo (`N = 11648, 25000, 50000`, `D = 16`, `k = 5`) & An toàn VRAM
*Nguồn: [`benchmarks/results/opt_regime_d_large_n.json`](../../benchmarks/results/opt_regime_d_large_n.json)*

| `N` (`tr`/`te`) | Acc. | Backend | `kernel` Median (ms) | `kernel` Mean ± Std (ms) | `e2e` Median (ms) | `e2e` Mean ± Std (ms) | `h2d` / `d2h` (ms) | Speedup vs `sklearn` (Kernel / E2E) | Peak VRAM (MiB) / Batch `v4` |
| :---: | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **11648** (9318/2330) | `0.875536` | `sklearn (brute)` | `22.3148` | `23.1702 ± 2.3597` | `22.3148` | `23.1702 ± 2.3597` | `0` / `0` | `1.00x` / `1.00x` | — |
| **11648** | `0.875536` | `cpu (partial_sort)` | `125.1639` | `125.8517 ± 10.5124` | `125.1712` | `125.8589 ± 10.5126` | `0` / `0` | `0.18x` / `0.18x` | — |
| **11648** | `0.875536` | `cuda_opt_v1` | `9.0331` | `9.0359 ± 0.0141` | `9.5031` | `9.5555 ± 0.1699` | `0.0565` / `0.0884` | `2.47x` / `2.35x` | `0.755` |
| **11648** | `0.875536` | `cuda_opt_v2` | `3.2088` | `3.2108 ± 0.0380` | `3.5351` | `3.5472 ± 0.0633` | `0.0532` / `0.1035` | `6.95x` / `6.31x` | `0.755` |
| **11648** | `0.875536` | **`cuda_opt_v3`** | **`1.3117`** | `1.3188 ± 0.0172` | **`1.5560`** | `1.5851 ± 0.0894` | `0.0466` / `0.0629` | **`17.01x`** / **`14.34x`** | `0.755` |
| **11648** | `0.875536` | `cuda_opt_v4` | `1.9306` | `1.9400 ± 0.0233` | `5.2630` | `5.2572 ± 0.1039` | `0.0595` / `0.0653` | `11.56x` / `4.24x` | `83.620` (`1 x 2330`) |
| **25000** (20000/5000) | `0.929400` | `sklearn (brute)` | `89.8432` | `92.0988 ± 6.8382` | `89.8432` | `92.0988 ± 6.8382` | `0` / `0` | `1.00x` / `1.00x` | — |
| **25000** | `0.929400` | `cpu (partial_sort)` | `577.2277` | `578.1626 ± 26.8190` | `577.2391` | `578.1739 ± 26.8195` | `0` / `0` | `0.16x` / `0.16x` | — |
| **25000** | `0.929400` | `cuda_opt_v1` | `30.2442` | `55.6407 ± 39.8576` | `30.7869` | `56.7771 ± 40.4974` | `0.1587` / `0.4441` | `2.97x` / `2.92x` | `1.621` |
| **25000** | `0.929400` | `cuda_opt_v2` | `9.2015` | `9.2332 ± 0.0872` | `10.0844` | `10.0167 ± 0.3060` | `0.1072` / `0.1805` | `9.76x` / `8.91x` | `1.621` |
| **25000** | `0.929400` | **`cuda_opt_v3`** | **`5.5370`** | `6.2705 ± 1.0893` | **`6.4275`** | `7.1322 ± 1.1398` | `0.1047` / `0.1517` | **`16.23x`** / **`13.98x`** | `1.621` |
| **25000** | `0.929400` | `cuda_opt_v4` | `7.4903` | `7.5161 ± 0.1582` | `16.4866` | `17.3239 ± 2.1827` | `0.1690` / `0.1571` | `11.99x` / `5.45x` | `257.341` (`2 x 3352`) |
| **50000** (40000/10000) | `0.912200` | `sklearn (brute)` | `272.2350` | `267.0171 ± 15.5482` | `272.2350` | `267.0171 ± 15.5482` | `0` / `0` | `1.00x` / `1.00x` | — |
| **50000** | `0.912200` | `cpu (partial_sort)` | `2,138.4633` | `2,157.5706 ± 87.2525` | `2,138.4812` | `2,157.5980 ± 87.2478` | `0` / `0` | `0.13x` / `0.13x` | — |
| **50000** | `0.912200` | `cuda_opt_v1` | `76.7265` | `87.9458 ± 16.6426` | `77.6861` | `88.7678 ± 16.7022` | `0.2034` / `0.1960` | `3.55x` / `3.50x` | `3.242` |
| **50000** | `0.912200` | **`cuda_opt_v2`** | **`15.3742`** | `15.5244 ± 0.3665` | **`16.0750`** | `16.2817 ± 0.3904` | `0.1918` / `0.1686` | **`17.71x`** / **`16.94x`** | `3.242` |
| **50000** | `0.912200` | `cuda_opt_v3` | `26.4771` | `25.2227 ± 2.0668` | `26.9460` | `25.8488 ± 2.0478` | `0.1831` / `0.1667` | `10.28x` / `10.10x` | `3.242` |
| **50000** | `0.912200` | `cuda_opt_v4` | `25.4631` | `25.7142 ± 0.7285` | `36.6840` | `36.8327 ± 1.8780` | `0.5123` / `0.4837` | `10.69x` / `7.42x` | `258.599` (`6 x 1676`) |

*An toàn VRAM trên RTX 4050 (`6140.5 MiB` total, `5070.0 MiB` free tại thời điểm benchmark): Ở `N=50000`, ma trận khoảng cách không chia batch chiếm `1,600,000,000 B` (**`1,525.88 MiB`**). Nhờ chia `6` batch kích thước `1,676`, `v4` giữ đỉnh VRAM ở **`258.60 MiB`** (`vram_safe_under_6gib = True`), trong khi `v1`, `v2`, `v3` không tạo ma trận khoảng cách nên chỉ tiêu tốn **`3.24 MiB`**.*

![Hình 4: Mở rộng quy mô lớn tới N=50000 và phân tách thành phần độ trễ E2E](figures/opt_fig4_large_n_and_breakdown.png)

---

## 4. Giải thích Chuyên sâu: Tại sao Mỗi Biến thể Tăng tốc HOẶC Chậm đi theo Từng Vùng Dữ liệu

### 4.1. `v1_no_malloc_topk`: Tăng tốc `16,238x` nhờ khử `W1+W2+W3`, nhưng sụt `42.45x` ở `D` cao (`W4`)
- **Tại sao tăng tốc vượt bậc ở `D=5`:** Chỉ bằng việc bỏ `malloc`/`free` trên heap, thay Bubble Sort $O(N_{\text{train}}^2)$ bằng max-heap $O(N_{\text{train}} \log k)$ trong local stack (`512 B` frame, `0` spill) và bỏ `sqrtf()`, `v1` giảm thời gian kernel tại `N=11648` từ `51,813.18 ms` xuống **`3.1908 ms`** (**`16,238.38x`**; E2E `3.5445 ms`, **`14,618.47x`**).
- **Tại sao sụt hiệu năng nghiêm trọng khi `D` tăng (Regime B):** Khi `D` tăng $25.6\times$ từ `5` lên `128`, thời gian kernel của `v1` tăng **`42.45x`** (từ `3.1908 ms` lên **`135.4396 ms`**), tụt xuống **chậm hơn cả `sklearn` trên CPU** từ `D=32` (`35.06 ms` vs `30.32 ms`, **`0.86x`**) đến `D=128` (`136.25 ms` vs `65.14 ms`, **`0.48x`**).
  - *Nguyên nhân vật lý:* `v1` giữ nguyên bố cục AoS `[N, D]` ([`src/cuda_opt/v1_no_malloc_topk/knn.cu:44-54, 106-135`](../../src/cuda_opt/v1_no_malloc_topk/knn.cu#L44-L54)). Mỗi warp 32 thread đọc `te_row[d]` với sải bước `stride = D = 128` floats (`512 B` giữa hai thread liền kề) — triệt tiêu hoàn toàn memory coalescing. Đồng thời, `10` blocks (mỗi block `256` thread) tự đọc lại toàn bộ `X_train` (`9,318 * 128 * 4 B = 4.77 MB`) mà không chia sẻ qua `__shared__`.
- **Tại sao `v1` lại vượt `v2` tại `k=15` và `k=63` (Regime C):** `v1` dùng **binary max-heap** có độ phức tạp cập nhật $O(\log k)$ cho cả `fast_topk` (`k<=32`) lẫn `scratch_topk` (`k>32`, layout kết dính `[k, n_test]`). Tại `k=63`, `v1` chỉ mất **`5.9973 ms`** kernel (`6.4111 ms` E2E), nhanh gấp **`6.57x`** so với `v2` (`39.4199 ms`).

### 4.2. `v2_shared_mem_tiling`: Sức mạnh của Tiling & SoA ở `D` cao và `N=50000`, nhưng bộc lộ điểm gãy thanh ghi & fallback ở `k` lớn
- **Tại sao thắng lớn ở `D` cao (Regime B) và `N=50000` (Regime D):**
  1. Ở `D=128, N=11648`, `v2` chuyển vị dữ liệu sang `[D, N]` và nạp từng tile `tile_n = 64` (`33,024 B` SMEM) vào `__shared__` để `256` thread trong cùng block dùng chung. Kết quả: kernel chỉ mất **`13.2697 ms`** — nhanh gấp **`10.21x`** so với `v1` (`135.4396 ms`) và nhanh hơn `sklearn` **`4.64x`** E2E.
  2. Ở **`N=50000, D=16, k=5` (Regime D)**, `v2` **vượt qua cả `v3` để dẫn đầu tuyệt đối** (`15.3742 ms` kernel / **`16.0750 ms`** E2E, nhanh hơn `sklearn` `16.94x`, hơn `cpu partial_sort` `133.03x`, và hơn `v3` `1.68x` E2E). Lý do: Tại `n_test = 10,000`, `grid_size = 40` blocks đã đủ lấp đầy `20` SMs (`2` blocks/SM), xóa nhược điểm thiếu block của `v2` ở `N=11648` (`10` blocks = `50%` SMs nhàn rỗi). Quan trọng hơn, `v2` chỉ đọc `X_train_T` (`2.56 MB`) từ L2/DRAM khoảng `40` lần (mỗi block đọc 1 lượt vào `17,408 B` SMEM rồi tái sử dụng cho 256 queries với unroll 4), giảm lượng đọc L2/DRAM theo hệ số **~256x** so với `10,000` block của `v3`!
- **Tại sao chậm đi khi `k` tăng (`k=15..31`) và sụp đổ tại `k=63` (Regime C):**
  1. **Áp lực thanh ghi (`ptxas`):** Nhánh `kudann_v2_topk_kernel<K_CAP, true>` đặt mảng `top_dist[K_CAP]` và `top_lbl[K_CAP]` trong thanh ghi kèm `#pragma unroll` ([`src/cuda_opt/v2_shared_mem_tiling/knn.cu:86-107, 188-194`](../../src/cuda_opt/v2_shared_mem_tiling/knn.cu#L86-L107)). Số thanh ghi tăng vọt từ **`40` (`K_CAP=1`) $\rightarrow$ `48` (`K_CAP=4`) $\rightarrow$ `56` (`K_CAP=8`) $\rightarrow$ `80` (`K_CAP=16`) $\rightarrow$ `95` (`K_CAP=32`)**. Trên RTX 4050 (`65,536` regs/SM, `tpb=256`), `80` regs giới hạn xuống tối đa `3` blocks/SM (`50%` occupancy), và `95` regs giới hạn xuống **`2` blocks/SM (`33.3%` occupancy)**! Kết hợp với insertion sort tuyến tính $O(k)$, `v2` chậm dần từ `0.9429 ms` (`k=7`) lên `1.5852 ms` (`k=15`, chậm hơn `v1` `1.4684 ms`) và `1.7613 ms` (`k=31`).
  2. **Vực thẳm `k > 32` (`k=63`):** Khi `k > 32`, `v2` chuyển sang `kudann_v2_topk_scratch_kernel<true>`, gọi `insert_topk_scratch` với vòng lặp `for (int p = 0; p < k; ++p)` ([`src/cuda_opt/v2_shared_mem_tiling/knn.cu:348-363`](../../src/cuda_opt/v2_shared_mem_tiling/knn.cu#L348-L363)) đọc/ghi **trực tiếp lên global scratch** tới $O(k)$ lần mỗi khi có phần tử lọt vào top-$k$. Thời gian kernel nhảy vọt **`22.38x`** từ `1.7613 ms` (`k=31`) lên **`39.4199 ms`** (`40.1948 ms` E2E), trở nên **chậm hơn `sklearn` (`0.64x`)**.

### 4.3. `v3_2d_parallel_distance`: Vô địch ở Regime A & C nhờ bão hòa SM, nhưng thua `v4` ở `D` cao và thua `v2` ở `N=50000`
- **Tại sao thống trị Regime A (`N <= 11648, D=5`) và Regime C (`k=1..63` E2E):**
  - Thiết kế `1 block / query` tạo ra `grid_size = n_test` blocks (`146` ở `N=728`, `1,423` ở `N=7111`, `2,330` ở `N=11648`), lập tức bão hòa toàn bộ `20` SMs và `960` warps của RTX 4050 ngay từ kích thước nhỏ.
  - `s_query` (`<= 8 KiB`) nằm trong SMEM, còn `x_train_T` (`~182 KiB` ở `N=11648, D=5`) nằm gọn trong `24 MiB` L2 cache và được 256 thread đọc **kết dính tuyệt đối**. Việc trích xuất Top-$k$ hợp tác qua `__shfl_down_sync` + SMEM dùng `64` regs, `0 B` stack và chỉ `12,692 B` SMEM (cho phép tới `3–4` blocks/SM). Vì vậy `v3` đạt **`1.1049 ms` kernel / `1.4293 ms` E2E** tại `N=11648` (**`36,252.8x`** vs `cuda_baseline`, **`16.14x`** vs `sklearn`).
- **Tại sao bị `v4` vượt mặt ở `D` cao (Regime B) và `k=63` kernel:**
  - `v3` không tận dụng nhân ma trận GEMM: mỗi cặp `(q, j)` vẫn chạy vòng lặp nối tiếp `D` bước (`D=128`) trong từng thread, khiến thời gian kernel tăng tuyến tính lên `6.2466 ms` tại `D=128` (gấp `3.05x` kernel của `v4` là `2.0481 ms`).
  - Tại `k=63`, `v3` dùng `B=16` nên phải quét lại `x_train_T` `ceil(63/16) = 4` lượt (`2.9420 ms` kernel vs `2.4534 ms` của `v4`, nhưng `v3` vẫn thắng E2E nhờ không có overhead cấp phát như `v4`: `3.3081 ms` vs `4.3818 ms`).
- **Tại sao bị `v2` vượt qua ở `N=50000, D=16, k=5` (Regime D):**
  - Ở `N=50000`, `v3` phóng `10,000` blocks (`10,000` lượt nạp/quét độc lập `X_train_T` kích thước `2.56 MB` $\Rightarrow$ tổng lưu lượng đọc L2/DRAM logic `~25.6 GB`, gấp ~250x so với `40` blocks tiled của `v2`), cộng thêm `5` vòng `block_min_reduce` (`__syncthreads()`) trên mỗi block, đẩy `v3` lên `26.4771 ms` (`26.9460 ms` E2E) so với `15.3742 ms` (`16.0750 ms` E2E) của `v2`.

### 4.4. `v4_gemm_distance`: Chiến thắng tuyệt đối ở `D` cao nhờ `cublasSgemm`, nhưng trả giá vì tràn `24 MiB` L2 và cấp phát per-predict
- **Tại sao thống trị hoàn toàn khi `D` lớn (Regime B, `D >= 32` kernel, `D=128` cả Kernel & E2E):**
  - Khi `D` tăng lên `64` và `128`, mật độ tính toán của phép nhân ma trận `-2 * X_train * X_test^T` tăng lên $2 \times 9318 \times 2330 \times 128 \approx 5.56\text{ GFLOPs}$. `cublasSgemm` tận dụng tối đa hệ thống pipeline FMA và bộ nhớ đệm dùng chung của thư viện cuBLAS, giúp thời gian kernel gần như phẳng từ `D=5` (`1.5626 ms`) đến `D=64` (`1.3310 ms`) và chỉ `2.0481 ms` tại `D=128` (**nhanh hơn `sklearn` `31.80x` kernel và `11.17x` E2E**).
  - Ở `k=63` (`N=7111, D=5`), `v4` chỉ tính ma trận khoảng cách **1 lần** rồi chia `256` thread mỗi query quét coalesced (`~22.2` phần tử/thread) với max-heap/heapsort cục bộ (`34 regs`, `512 B` stack), đạt **`2.4534 ms` kernel** (nhanh nhất trong 4 biến thể).
- **Tại sao chậm hơn `v3` (và `v2`) ở `D=5`, `N` nhỏ/trung bình và `N=50000` (hai nút thắt thực tế):**
  1. **Ma trận khoảng cách tràn `24 MiB` L2 Cache:** Tại `N=11648`, `d_dist_batch` kích thước `2330 * 9318 * 4 B = 82.82 MiB` — lớn gấp **`3.45x`** dung lượng `24.0 MiB` L2 của RTX 4050! Tại `N=50000`, ma trận đầy đủ lên tới `1,525.88 MiB` và ngay cả khi batch về `258.60 MiB` vẫn tràn L2 hơn `10x`. Do đó `cublasSgemm` phải ghi toàn bộ `d_dist_batch` ra VRAM ngoài (`96-bit`, `192.02 GB/s`), rồi kernel `topk_vote_*` lại đọc toàn bộ từ VRAM về (`~165.6 MiB` lưu lượng DRAM ở `N=11648`, mất ít nhất `~0.86 ms` vật lý chỉ để di chuyển ma trận trung gian). Ở `D=5`, tính toán trực tiếp tại chỗ như `v3` tránh hoàn toàn vòng đọc-ghi DRAM này.
  2. **Overhead `cudaMalloc`/`cudaFree` + đồng bộ per-batch trên mỗi `predict()`:** Tại `N=11648, D=5`, kernel `v4` chỉ mất `1.6241 ms` (tương đương `v2` `1.6425 ms`), nhưng E2E vọt lên **`5.4915 ms`** (chênh **`3.87 ms`** = `70.4%` E2E!). Tại `N=50000`, kernel mất `25.4631 ms` nhưng E2E lên tới **`36.6840 ms`** (chênh **`11.22 ms`**, trong đó phần `Alloc / Batch / Launch Overhead` ngoài `H2D/D2H` chiếm `~10.22 ms` = `27.9%` E2E như Hình 4!). Nguyên nhân trực tiếp nằm tại [`src/cuda_opt/v4_gemm_distance/knn.cu:776-785, 887, 906-917`](../../src/cuda_opt/v4_gemm_distance/knn.cu#L776-L785): `v4` cấp phát/giải phóng buffer tới `256 MiB` trong mỗi lần `predict()` và gọi `cudaDeviceSynchronize()` tuần tự qua từng batch trong `6` batch.

---

## 5. Ma trận Khuyến nghị Lựa chọn Thuật toán & Hướng Mở rộng Kỹ thuật

### 5.1. Ma trận Khuyến nghị Theo Đặc trưng Dữ liệu

| Đặc trưng bài toán ($N_{\text{train}}, N_{\text{test}}, D, k$, ràng buộc) | Lựa chọn tối ưu | Dữ liệu kiểm chứng thực tế | Lý do & Lưu ý triển khai |
| :--- | :--- | :--- | :--- |
| **Tập dữ liệu rất nhỏ hoặc gọi đơn lẻ không tái sử dụng `fit()`** ($N \lesssim 200$, $N_{\text{test}} \lesssim 50$) | **`cpu (partial_sort)`** | Iris (`N=150`): CPU `0.0161 ms` E2E vs `v3` `0.1795 ms` | Tránh được chi phí khởi tạo CUDA context, PCIe H2D/D2H và kernel launch. |
| **Số chiều thấp/trung bình, truy vấn nhỏ đến vừa** ($D \le 16$, $N \approx 700\text{–}25,000$, $k \le 32$) | **`cuda_opt_v3`** | `N=11648, D=5`: `1.4293 ms` E2E (`16.14x` vs `sklearn`); `N=25000, D=16`: `6.4275 ms` E2E | `1 block/query` bão hòa hết `20` SMs; không tốn VRAM ma trận khoảng cách (`<= 3.24 MiB`). |
| **$k$ lớn ở số chiều thấp** ($k \in [32, 63+]$, $D \le 16$) | **`cuda_opt_v3`** (ưu tiên E2E) hoặc **`cuda_opt_v4`** (nếu batch nhiều lần sau khi cache buffer) | `N=7111, D=5, k=63`: `v3` `3.3081 ms` E2E; `v4` `2.4534 ms` kernel | **Tránh `v2`** khi `k > 32` do rơi vào global scratch (`40.19 ms` E2E, chậm hơn `sklearn`). |
| **Số chiều cao** ($D \ge 32$, đặc biệt $D \ge 64\text{–}128$) | **`cuda_opt_v4`** (ưu tiên `D >= 64` hoặc cần kernel nhanh nhất); **`cuda_opt_v3`** (nếu muốn E2E thấp nhất ở `D=32..64` gọi ít) | `D=128, N=11648`: `v4` `2.0481 ms` kernel / `5.8312 ms` E2E (`11.17x` vs `sklearn`) | `cublasSgemm` biến nút thắt chiều $D$ thành phép nhân ma trận mật độ cao. |
| **Tập dữ liệu lớn, $N_{\text{test}}$ lớn, VRAM hạn chế** ($N \ge 40,000$, $D \approx 16$, $k \le 32$, GPU `6 GiB`) | **`cuda_opt_v2`** | `N=50000, D=16, k=5`: **`16.0750 ms` E2E** (`16.94x` vs `sklearn`), chỉ **`3.24 MiB`** VRAM | `grid_size >= 40` bão hòa SM; SMEM tiling giảm đọc `X_train_T` 256x; tiêu tốn VRAM không đáng kể. |

### 5.2. Hướng Mở rộng Kỹ thuật (Dựa trên các Nút thắt Đã Định lượng)
1. **Cache workspace trong `KudaNNOptV4Handle` & overlap batch qua CUDA Streams (`v4`):** Giữ lại các buffer `d_x_test_batch`, `d_dist_batch`, `d_test_norms`, `d_y_pred_batch` theo dung lượng đỉnh (tương tự `v1`/`v2`) thay vì `cudaMalloc`/`cudaFree` mỗi lần `predict()`, đồng thời thay `cudaDeviceSynchronize()` cuối mỗi batch bằng `2` CUDA streams luân phiên + pinned host memory. Điều này có thể cắt bỏ phần lớn `~3.87–11.22 ms` overhead đã quan sát trên Regime A/D.
2. **Thay `insert_topk_scratch` $O(k)$ trong `v2` bằng Max-Heap hoặc Warp-Select:** Sửa `kudann_v2_topk_scratch_kernel` từ chèn tuyến tính $O(k)$ sang binary max-heap $O(\log k)$ (như `v1`) hoặc warp-bitonic merge để loại bỏ cú rơi `22.38x` tại `k=63`, đồng thời đặt `K_CAP=16` tối đa trong thanh ghi để giữ số thanh ghi $\le 64$ (tăng occupancy từ `33.3%` lên `50–66.7%`).
3. **Kiến trúc lai `v2 + v3` (2D Register/SMEM Tiled Fused GEMM-KNN — không lưu $D_{\text{mat}}$ ra VRAM):** Dùng phép nhân block-tile ma trận $X_{\text{test\_tile}} \times X_{\text{train\_tile}}^T$ ngay trong shared memory/registers (kiểu FlashAttention / fused tiled matmul) kết hợp duy trì Top-$k$ hợp tác theo từng tile. Cách này vừa đạt hiệu năng tính toán $D$ cao gần `v4`, vừa loại bỏ hoàn toàn lưu lượng đọc/ghi `82.8–1,526 MiB` ma trận khoảng cách tràn `24 MiB` L2 cache.
4. **Mở rộng sang Tensor Core FP16/BF16 (có tùy chọn độ chính xác) & hệ đo khoảng cách tùy chỉnh:** Giao diện `BaseKNN` đã cho phép mở rộng sang Cosine similarity (chuẩn hóa $L_2$ một lần rồi tái sử dụng `v4` SGEMM), Manhattan ($L_1$), hoặc Minkowski trực tiếp trong vòng lặp tile của `v2`/`v3`.
