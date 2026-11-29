"""CUDA KudaNN Optimization v1: No device malloc/free, no sqrtf, Top-k max-heap."""

from __future__ import annotations

import ctypes
from pathlib import Path
from typing import Any

import numpy as np

from src.common.cuda_build import compile_cuda_shared_lib
from src.common.interface import BaseKNN, TimingBreakdown

_LANE_DIR = Path(__file__).resolve().parent
_CU_SOURCE = _LANE_DIR / "knn.cu"
_SO_OUTPUT = _LANE_DIR / "libkudann_opt_v1.so"

_LIB_CACHE: ctypes.CDLL | None = None


def build_cuda_opt_v1(force: bool = False) -> Path:
    """Compile `src/cuda_opt/v1_no_malloc_topk/knn.cu` into `libkudann_opt_v1.so`."""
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


def _load_opt_v1_lib() -> ctypes.CDLL:
    """Build (if needed) and load the compiled CUDA opt-v1 shared library."""
    global _LIB_CACHE
    if _LIB_CACHE is not None:
        return _LIB_CACHE

    so_path = build_cuda_opt_v1(force=False)
    lib = ctypes.CDLL(str(so_path))

    create_fn = lib.kudann_opt_v1_create
    create_fn.argtypes = [
        ctypes.POINTER(ctypes.c_float),   # x_train
        ctypes.POINTER(ctypes.c_int32),   # y_train
        ctypes.c_int,                     # n_train
        ctypes.c_int,                     # n_features
        ctypes.c_int,                     # n_classes
        ctypes.POINTER(ctypes.c_void_p),  # out_handle
        ctypes.POINTER(ctypes.c_double),  # fit_h2d_time_s
        ctypes.c_char_p,                  # err_buf
        ctypes.c_int,                     # err_buf_len
    ]
    create_fn.restype = ctypes.c_int

    predict_fn = lib.kudann_opt_v1_predict
    predict_fn.argtypes = [
        ctypes.c_void_p,                  # handle_ptr
        ctypes.POINTER(ctypes.c_float),   # x_test
        ctypes.POINTER(ctypes.c_int32),   # y_pred_out
        ctypes.c_int,                     # n_test
        ctypes.c_int,                     # k
        ctypes.c_int,                     # threads_per_block
        ctypes.POINTER(ctypes.c_double),  # h2d_time_s
        ctypes.POINTER(ctypes.c_double),  # kernel_time_s
        ctypes.POINTER(ctypes.c_double),  # d2h_time_s
        ctypes.POINTER(ctypes.c_double),  # end_to_end_time_s
        ctypes.c_char_p,                  # err_buf
        ctypes.c_int,                     # err_buf_len
    ]
    predict_fn.restype = ctypes.c_int

    destroy_fn = lib.kudann_opt_v1_destroy
    destroy_fn.argtypes = [ctypes.c_void_p]
    destroy_fn.restype = ctypes.c_int

    _LIB_CACHE = lib
    return lib


class CudaOptV1KNN(BaseKNN):
    """CUDA KudaNN v1: zero in-kernel malloc, squared Euclidean, per-thread Top-k max-heap."""

    backend_name: str = "cuda_opt_v1_no_malloc_topk"

    def __init__(
        self,
        k: int = 3,
        metric: str = "euclidean",
        threads_per_block: int = 256,
        **kwargs: Any,
    ) -> None:
        self._handle: ctypes.c_void_p | None = None
        self._lib: ctypes.CDLL | None = None
        self._fit_h2d_time_s: float = 0.0
        super().__init__(k=k, metric=metric, threads_per_block=threads_per_block, **kwargs)
        if self.metric != "euclidean":
            raise ValueError(
                f"CudaOptV1KNN only supports metric='euclidean', got '{self.metric}'"
            )
        if not (1 <= self.threads_per_block <= 1024):
            raise ValueError(
                f"threads_per_block must be in [1, 1024] for CUDA, got {self.threads_per_block}"
            )

    def _on_fit(self, X_train: np.ndarray, y_train_encoded: np.ndarray) -> None:
        self.close()

        X_tr = np.ascontiguousarray(X_train, dtype=np.float32)
        y_tr = np.ascontiguousarray(y_train_encoded, dtype=np.int32)
        n_train = int(X_tr.shape[0])
        n_features = int(X_tr.shape[1])
        n_classes = int(self.n_classes_)

        lib = _load_opt_v1_lib()
        self._lib = lib

        handle_ptr = ctypes.c_void_p()
        fit_h2d_s = ctypes.c_double(0.0)
        err_buf = ctypes.create_string_buffer(1024)

        rc = lib.kudann_opt_v1_create(
            X_tr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            y_tr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            n_train,
            n_features,
            n_classes,
            ctypes.byref(handle_ptr),
            ctypes.byref(fit_h2d_s),
            err_buf,
            len(err_buf),
        )
        if rc != 0:
            msg = err_buf.value.decode("utf-8", errors="replace") or f"unknown CUDA error ({rc})"
            raise RuntimeError(f"CUDA opt-v1 device upload failed (code {rc}): {msg}")

        self._handle = handle_ptr
        self._fit_h2d_time_s = float(fit_h2d_s.value)

    def _predict_encoded(
        self, X_test: np.ndarray
    ) -> tuple[np.ndarray, TimingBreakdown, dict[str, Any]]:
        if self.metric != "euclidean":
            raise ValueError(
                f"CudaOptV1KNN only supports metric='euclidean', got '{self.metric}'"
            )
        assert self.X_train_ is not None and self.y_train_encoded_ is not None

        if self._handle is None or not self._handle.value:
            self._on_fit(self.X_train_, self.y_train_encoded_)
        assert self._handle is not None and self._handle.value

        X_te = np.ascontiguousarray(X_test, dtype=np.float32)
        n_test = int(X_te.shape[0])
        y_pred = np.empty(n_test, dtype=np.int32)

        h2d_s = ctypes.c_double(0.0)
        kernel_s = ctypes.c_double(0.0)
        d2h_s = ctypes.c_double(0.0)
        e2e_s = ctypes.c_double(0.0)
        err_buf = ctypes.create_string_buffer(1024)

        lib = self._lib if self._lib is not None else _load_opt_v1_lib()
        rc = lib.kudann_opt_v1_predict(
            self._handle,
            X_te.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            y_pred.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            n_test,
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
            raise RuntimeError(f"CUDA opt-v1 prediction failed (code {rc}): {msg}")

        timing = TimingBreakdown(
            h2d_time_s=float(h2d_s.value),
            kernel_time_s=float(kernel_s.value),
            d2h_time_s=float(d2h_s.value),
            end_to_end_time_s=float(e2e_s.value),
        )
        grid_size = (n_test + self.threads_per_block - 1) // self.threads_per_block
        if self.k == 1:
            topk_path = "k1_register"
        elif self.k <= 32:
            topk_path = "fast_heap_k32"
        else:
            topk_path = "global_scratch_heap"

        meta: dict[str, Any] = {
            "grid_size": grid_size,
            "block_size": self.threads_per_block,
            "fit_h2d_time_s": self._fit_h2d_time_s,
            "topk_path": topk_path,
        }
        return y_pred, timing, meta

    def close(self) -> None:
        """Release any persistent device buffers owned by this instance idempotently."""
        handle = getattr(self, "_handle", None)
        if handle is not None and handle.value:
            self._handle = None
            lib = getattr(self, "_lib", None)
            if lib is not None:
                lib.kudann_opt_v1_destroy(handle)

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass


KNN_CLASS = CudaOptV1KNN
