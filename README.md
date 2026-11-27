# KudaNN — Song song hóa & Tối ưu hóa thuật toán K-Nearest Neighbors trên CUDA

Dự án cài đặt, tái hiện thực nghiệm và nghiên cứu tối ưu hóa hiệu năng trên GPU CUDA cho thuật toán **K-Nearest Neighbors (KNN)**, dựa trên bài báo gốc *Paralleled K-Nearest Neighbors Algorithm* (ENSIAS – University Mohamed V, mô hình PRAM CREW trên CUDA).

---

## Mục tiêu dự án

1. **Cài đặt thuật toán nền (Baseline):**
   * Xây dựng **KNN tuần tự trên CPU** (`src/cpu/`) và **KudaNN trên CUDA/GPU** sát với bài báo gốc (`src/cuda_baseline/`).
   * Đóng gói sau một giao diện Python thống nhất (`src/common/`) giúp dễ dàng mở rộng thêm các độ đo khoảng cách khác (như DTW, Manhattan, Cosine…) và so sánh các biến thể tối ưu.
2. **Tái hiện kết quả bài báo & Bộ benchmark tái sử dụng:**
   * Kiểm chứng tính chính xác giữa CPU KNN, KudaNN và `scikit-learn` trên bộ dữ liệu **Iris** cũng như các tập dữ liệu tổng hợp.
   * Tái hiện đầy đủ các thực nghiệm trong bài báo gốc (`benchmarks/`): so sánh CPU vs GPU theo kích thước mẫu (`728, 2912, 3751, 5824, 7111, 11648` ở `256` threads/block) và khảo sát cấu hình số threads/block (`16, 32, 64, 128, 256` trên `7111` mẫu).
   * Đối chiếu biểu đồ, tốc độ tăng tốc ($T_{\text{seq}} / T_{\text{cuda}}$) và kết luận với bài báo gốc (`reports/paper_reproduction/`).
3. **Phân tích điểm nghẽn & Tối ưu hóa KudaNN trên CUDA (Trọng tâm chính):**
   * Phân tích nguyên nhân gây nút thắt cổ chai ở kernel gốc (`malloc`/`free` trong kernel, Bubble Sort $O(N^2)$, tính `sqrtf` dư thừa, truy cập bộ nhớ toàn cục chưa coalesced, mức song song hóa 1 thread/điểm test).
   * Thiết kế, cài đặt các biến thể tối ưu độc lập (`src/cuda_opt/`), benchmark công bằng (tách riêng thời gian kernel và end-to-end H2D + kernel + D2H) và giải thích chi tiết lý do tăng tốc hoặc suy giảm hiệu năng (`reports/cuda_optimization/`).

---

## Cấu trúc thư mục

```text
KudaNN/
├── README.md                       # Tài liệu giới thiệu dự án
├── AGENTS.md                       # Quy tắc làm việc & điều phối AI agents
├── pyproject.toml                  # Cấu hình project & pytest
├── requirements.txt                # Thư viện Python (NumPy, scikit-learn, Matplotlib, Pytest...)
├── requirements-cuda.txt           # Bộ CUDA 13.3 toolchain cài gọn trong .venv (nvcc, cuBLAS...)
├── src/
│   ├── common/                     # Giao diện BaseKNN thống nhất, bộ tạo dữ liệu, registry, helper build CUDA
│   ├── cpu/                        # KNN tuần tự trên CPU
│   ├── cuda_baseline/              # KudaNN nền bám sát Listing 3 của bài báo gốc
│   └── cuda_opt/                   # Các biến thể tối ưu hóa CUDA độc lập
├── benchmarks/                     # Bộ benchmark tái sử dụng, script vẽ biểu đồ & kết quả CSV/JSON
├── tests/                          # Bộ kiểm thử tính đúng đắn & đối chiếu với scikit-learn
└── reports/
    ├── paper_reproduction/         # Báo cáo & biểu đồ tái hiện bài báo gốc
    └── cuda_optimization/          # Báo cáo phân tích điểm nghẽn & so sánh các hướng tối ưu CUDA
```

---

## Yêu cầu môi trường & Cài đặt

Dự án được kiểm thử trên **Ubuntu (WSL2)** với GPU **NVIDIA GeForce RTX 4050 Laptop GPU** (`6 GiB VRAM`, kiến trúc `sm_89`, CUDA driver `13.3`).

### 1. Tạo môi trường ảo Python và cài thư viện

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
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

Module `src/common/cuda_build.py` sẽ tự động tìm `nvcc`, thư viện `libcudart` và `libcublas` từ hệ thống hoặc từ `.venv`. Có thể ghi đè kiến trúc GPU mục tiêu qua biến môi trường `KUDANN_CUDA_ARCH` (mặc định `sm_89`).

---

## Chạy kiểm thử nhanh

```bash
source .venv/bin/activate
pytest tests/ -v
```

Để yêu cầu kiểm thử bắt buộc có sẵn các backend cụ thể (ví dụ `cpu` và `cuda_baseline`):

```bash
pytest tests/ -v --require-backend=cpu --require-backend=cuda_baseline
```
