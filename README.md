# KudaNN — Song song hóa & Tối ưu hóa thuật toán K-Nearest Neighbors trên CUDA

Dự án cài đặt, tái hiện thực nghiệm và nghiên cứu tối ưu hóa hiệu năng trên GPU CUDA cho thuật toán **K-Nearest Neighbors (KNN)**, dựa trên bài báo gốc:

> **Tham chiếu bài báo:** *Paralleled K-Nearest Neighbors Algorithm* — ENSIAS (Mohammed V University in Rabat), mô hình song song PRAM CREW trên GPU CUDA (Listing 3 baseline, bộ dữ liệu chuẩn từ `N = 728..11648` và khảo sát `threads/block = 16..256` tại `N = 7111`).

---

## Mục tiêu & Báo cáo Kết quả Chính

1. **Cài đặt nền (Baseline) & Giao diện Thống nhất:**
   * **Sequential CPU KNN** ([`src/cpu/`](src/cpu/)) bằng C++17 (`bubble` và `partial_sort`) + **KudaNN CUDA Baseline** ([`src/cuda_baseline/`](src/cuda_baseline/)) bám sát Listing 3 của bài báo gốc.
   * Đóng gói sau giao diện [`BaseKNN`](src/common/interface.py) thống nhất. *(Lưu ý phạm vi: tham số `metric` hiện hỗ trợ `"euclidean"` — hoặc khoảng cách bình phương tương đương thứ tự trên các kernel tối ưu GPU; kiến trúc `BaseKNN` đã sẵn sàng mở rộng cho Cosine, Manhattan, DTW…)*
2. **Tái hiện thực nghiệm bài báo ([Báo cáo Giai đoạn 2](reports/paper_reproduction/README.md)):**
   * Kiểm chứng đối chiếu `100%` parity với `scikit-learn` trên Iris và tập dữ liệu tổng hợp (`125` test cases tự động).
   * Tái hiện đầy đủ các thí nghiệm scaling `728..11648` (`256` tpb) và thread-block sweep `16..256` trên `N = 7111`.
3. **Phân tích điểm nghẽn & Tối ưu hóa CUDA chuyên sâu ([Báo cáo Giai đoạn 3](reports/cuda_optimization/README.md)):**
   * Nghiên cứu Ablation (`W3 → W1 → W2`) và phát triển **4 biến thể tối ưu độc lập** (`v1_no_malloc_topk`, `v2_shared_mem_tiling`, `v3_2d_parallel_distance`, `v4_gemm_distance` với bộ đệm persistent + mean-centering).
   * Đánh giá xen kẽ `15` lượt lặp với phép đo **`wall_e2e`** (cùng ranh giới thời gian Python `predict()` với `sklearn` ở cả `n_jobs=1` và `n_jobs=-1`) kèm `Median`, `IQR` và `Min`.

### Tóm tắt Kết quả Kiểm chứng trên RTX 4050 (`sm_89`, `wall_e2e`)

| Chế độ thử nghiệm | Cấu hình | Biến thể nhanh nhất | `wall_e2e` Median (ms) | Tăng tốc vs `sklearn (n_jobs=1)` | Tham chiếu |
| :--- | :--- | :--- | :---: | :---: | :--- |
| **Iris** | `N=150`, `D=4`, `k=3` | **`cpu (partial_sort)`** | `0.0877` | **`8.33x`** *(tránh overhead GPU)* | [`opt_regime_a_iris.json`](benchmarks/results/opt_regime_a_iris.json) |
| **Paper Scaling** | `N=11648`, `D=5`, `k=3` | **`cuda_opt_v3`** | `1.7218` | **`11.21x`** *(`34,485x` e2e vs `cuda_baseline`\*)* | [`opt_regime_a_paper_scaling.json`](benchmarks/results/opt_regime_a_paper_scaling.json) |
| **High-Dimension** | `N=11648`, `D=128`, `k=3` | **`cuda_opt_v4`** (`cuBLAS` + cache) | `3.8578` | **`15.88x`** *(`16.36x` vs `n_jobs=-1`)* | [`opt_regime_b_dim_sweep.json`](benchmarks/results/opt_regime_b_dim_sweep.json) |
| **Large-$k$ Sweep** | `N=7111`, `D=5`, `k=63` | **`cuda_opt_v4`** | `2.9426` | **`8.46x`** *(`9.84x` vs `n_jobs=-1`)* | [`opt_regime_c_k_sweep.json`](benchmarks/results/opt_regime_c_k_sweep.json) |
| **Large-$N$ (6 GiB VRAM)** | `N=50000`, `D=16`, `k=5` | **`cuda_opt_v2`** (`3.24 MiB` VRAM) | `20.8498` | **`13.17x`** *(`99.5x` vs `cpu partial_sort`)* | [`opt_regime_d_large_n.json`](benchmarks/results/opt_regime_d_large_n.json) |

*\*Ghi chú Ablation: Thực nghiệm tách biến ([`opt_ablation_w1_w2_w3.json`](benchmarks/results/opt_ablation_w1_w2_w3.json)) chứng minh `2,183x`–`5,897x` mức tăng tốc so với `cuda_baseline` đến từ việc thay Bubble Sort $O(N^2)$ bằng Max-Heap $O(N \log k)$ (`W2`), trong khi tăng tốc GPU thuần túy được đo trung thực so với `sklearn (brute)`.*

---

## Cấu trúc thư mục

```text
KudaNN/
├── README.md                       # Tài liệu giới thiệu dự án
├── LICENSE                         # Giấy phép MIT License
├── AGENTS.md                       # Quy tắc làm việc & điều phối AI agents
├── pyproject.toml                  # Cấu hình project & pytest (addopts mặc định CPU)
├── requirements.txt                # Thư viện Python (NumPy, scikit-learn, Matplotlib, Pytest...)
├── requirements-lock.txt           # Danh sách gói cố định phiên bản (.venv lock) để tái lập môi trường
├── requirements-cuda.txt           # Bộ CUDA 13.3 toolchain cài gọn trong .venv (nvcc, cuBLAS...)
├── src/
│   ├── common/                     # BaseKNN, tạo dữ liệu, registry, build CUDA tự nhận diện arch + flock
│   ├── cpu/                        # KNN tuần tự trên CPU (C++17)
│   ├── cuda_baseline/              # KudaNN nền bám sát Listing 3 của bài báo gốc
│   └── cuda_opt/                   # 4 biến thể tối ưu hóa CUDA độc lập (v1..v4)
├── benchmarks/                     # Bộ benchmark tái sử dụng, ablation, script vẽ biểu đồ & CSV/JSON
├── tests/                          # 125 kiểm thử đúng đắn & đối chiếu scikit-learn (tự skip GPU nếu thiếu)
└── reports/
    ├── paper_reproduction/         # Báo cáo & biểu đồ tái hiện bài báo gốc
    └── cuda_optimization/          # Báo cáo phân tích điểm nghẽn, ablation & so sánh 4 biến thể CUDA
```

---

## Yêu cầu môi trường & Cài đặt

Dự án được kiểm thử trên **Ubuntu (WSL2)** với GPU **NVIDIA GeForce RTX 4050 Laptop GPU** (`6141 MiB VRAM`, kiến trúc `sm_89`, CUDA `13.3`).

### 1. Tạo môi trường ảo Python và cài thư viện

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
# Hoặc dùng phiên bản khóa chặt để tái lập chính xác môi trường đã kiểm chứng:
# pip install -r requirements-lock.txt
```

### 2. Cài đặt CUDA Toolkit (`nvcc` & `cuBLAS`)

Bạn có thể chọn **một trong hai** cách sau:

* **Cách 1 — Cài gọn trong `.venv` (không cần `sudo`):**
  ```bash
  pip install -r requirements-cuda.txt
  ```
* **Cách 2 — Cài trực tiếp lên hệ thống Ubuntu:**
  ```bash
  sudo apt update && sudo apt install -y cuda-toolkit
  ```

Module [`src/common/cuda_build.py`](src/common/cuda_build.py) tự động phát hiện kiến trúc GPU qua `detect_cuda_arch()` (có thể ghi đè qua biến môi trường `KUDANN_CUDA_ARCH`, mặc định `sm_89`), kiểm tra hash tệp nguồn qua `.buildmeta` và biên dịch an toàn đa tiến trình bằng `fcntl.flock` + thay thế nguyên tử `.so`.

---

## Chạy kiểm thử & Benchmark

### Kiểm thử đúng đắn

```bash
source .venv/bin/activate
# Mặc định kiểm tra CPU và tự động bỏ qua test GPU nếu máy không có GPU:
pytest tests/ -v

# Bắt buộc đầy đủ toàn bộ 6 backend (125 test cases):
pytest tests/ -v \
  --require-backend=cpu \
  --require-backend=cuda_baseline \
  --require-backend=cuda_opt_v1_no_malloc_topk \
  --require-backend=cuda_opt_v2_shared_mem_tiling \
  --require-backend=cuda_opt_v3_2d_parallel_distance \
  --require-backend=cuda_opt_v4_gemm_distance
```

### Chạy Benchmark & Ablation

```bash
# Chạy nhanh kiểm tra smoke:
python -m benchmarks.opt_suite --smoke --output-dir /tmp/kudann_smoke
python -m benchmarks.ablation --smoke --output-dir /tmp/kudann_ablation_smoke

# Chạy đầy đủ benchmark xen kẽ 15 lượt + ablation + xuất biểu đồ:
python -m benchmarks.ablation
python -m benchmarks.opt_suite
python -m benchmarks.opt_plots
```

---

## Giấy phép

Phát hành theo giấy phép **MIT License** — xem chi tiết tại [`LICENSE`](LICENSE).
