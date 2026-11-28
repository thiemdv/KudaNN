"""Paper-faithful CUDA KudaNN baseline (Listing 3) wrapper."""

from __future__ import annotations

import ctypes
from pathlib import Path
from typing import Any

import numpy as np

from src.common.cuda_build import compile_cuda_shared_lib
from src.common.interface import BaseKNN, TimingBreakdown

_LANE_DIR = Path(__file__).resolve().parent
_CU_SOURCE = _LANE_DIR / "knn.cu"
_SO_OUTPUT = _LANE_DIR / "libkudann_baseline.so"

_LIB_CACHE: ctypes.CDLL | None = None


def build_cuda_baseline(force: bool = False) -> Path:
    """Compile `src/cuda_baseline/knn.cu` into `libkudann_baseline.so`."""
    global _LIB_CACHE
    so_path = compile_cuda_shared_lib(
        cu_sources=[_CU_SOURCE],
        output_so=_SO_OUTPUT,
        arch=None,
        link_cublas=False,
        force=force,
    )
    if force:
        _LIB_CACHE = None
    return so_path


def _load_baseline_lib() -> ctypes.CDLL:
    """Build (if needed) and load the compiled CUDA baseline shared library."""
    global _LIB_CACHE
    if _LIB_CACHE is not None:
        return _LIB_CACHE

    so_path = build_cuda_baseline(force=False)
    lib = ctypes.CDLL(str(so_path))
    func = lib.kudann_baseline_predict
    func.argtypes = [
        ctypes.POINTER(ctypes.c_float),   # x_train
        ctypes.POINTER(ctypes.c_int32),   # y_train
        ctypes.POINTER(ctypes.c_float),   # x_test
        ctypes.POINTER(ctypes.c_int32),   # y_pred_out
        ctypes.c_int,                     # n_train
        ctypes.c_int,                     # n_test
        ctypes.c_int,                     # n_features
        ctypes.c_int,                     # n_classes
        ctypes.c_int,                     # k
        ctypes.c_int,                     # threads_per_block
        ctypes.POINTER(ctypes.c_double),  # h2d_time_s
        ctypes.POINTER(ctypes.c_double),  # kernel_time_s
        ctypes.POINTER(ctypes.c_double),  # d2h_time_s
        ctypes.POINTER(ctypes.c_double),  # end_to_end_time_s
        ctypes.c_char_p,                  # err_buf
        ctypes.c_int,                     # err_buf_len
    ]
    func.restype = ctypes.c_int
    _LIB_CACHE = lib
    return lib


class CudaBaselineKNN(BaseKNN):
    """Paper-faithful CUDA KudaNN baseline (Listing 3: 1-thread-per-query, malloc/free, Bubble Sort)."""

    backend_name: str = "cuda_baseline"

    def __init__(
        self,
        k: int = 3,
        metric: str = "euclidean",
        threads_per_block: int = 256,
        **kwargs: Any,
    ) -> None:
        super().__init__(k=k, metric=metric, threads_per_block=threads_per_block, **kwargs)
        if self.metric != "euclidean":
            raise ValueError(
                f"CudaBaselineKNN only supports metric='euclidean', got '{self.metric}'"
            )
        if self.threads_per_block > 1024:
            raise ValueError(
                f"threads_per_block must be <= 1024 for CUDA, got {self.threads_per_block}"
            )

    def _predict_encoded(
        self, X_test: np.ndarray
    ) -> tuple[np.ndarray, TimingBreakdown, dict[str, Any]]:
        if self.metric != "euclidean":
            raise ValueError(
                f"CudaBaselineKNN only supports metric='euclidean', got '{self.metric}'"
            )
        assert self.X_train_ is not None and self.y_train_encoded_ is not None

        X_tr = np.ascontiguousarray(self.X_train_, dtype=np.float32)
        y_tr = np.ascontiguousarray(self.y_train_encoded_, dtype=np.int32)
        X_te = np.ascontiguousarray(X_test, dtype=np.float32)

        n_train = int(X_tr.shape[0])
        n_test = int(X_te.shape[0])
        n_features = int(X_tr.shape[1])
        n_classes = int(self.n_classes_)

        y_pred = np.empty(n_test, dtype=np.int32)

        h2d_s = ctypes.c_double(0.0)
        kernel_s = ctypes.c_double(0.0)
        d2h_s = ctypes.c_double(0.0)
        e2e_s = ctypes.c_double(0.0)
        err_buf = ctypes.create_string_buffer(1024)

        lib = _load_baseline_lib()
        rc = lib.kudann_baseline_predict(
            X_tr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            y_tr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            X_te.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            y_pred.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            n_train,
            n_test,
            n_features,
            n_classes,
            self.k,
            self.threads_per_block,
            ctypes.byref(h2d_s),
            ctypes.byref(kernel_s),
            ctypes.byref(d2h_s),
            ctypes.byref(e2e_s),
            err_buf,
            len(err_buf),
        )
        if rc != 0:
            msg = err_buf.value.decode("utf-8", errors="replace") or f"unknown CUDA error ({rc})"
            raise RuntimeError(f"CUDA baseline prediction failed (code {rc}): {msg}")

        timing = TimingBreakdown(
            h2d_time_s=float(h2d_s.value),
            kernel_time_s=float(kernel_s.value),
            d2h_time_s=float(d2h_s.value),
            end_to_end_time_s=float(e2e_s.value),
        )
        grid_size = (n_test + self.threads_per_block - 1) // self.threads_per_block
        meta: dict[str, Any] = {
            "grid_size": grid_size,
            "block_size": self.threads_per_block,
        }
        return y_pred, timing, meta


KNN_CLASS = CudaBaselineKNN
