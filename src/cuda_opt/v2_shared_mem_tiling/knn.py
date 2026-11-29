"""CUDA optimization v2: Coalesced transposed layout + shared-memory tiling + fused Top-k."""

from __future__ import annotations

import ctypes
from pathlib import Path
from typing import Any

import numpy as np

from src.common.cuda_build import compile_cuda_shared_lib
from src.common.interface import BaseKNN, TimingBreakdown

_LANE_DIR = Path(__file__).resolve().parent
_CU_SOURCE = _LANE_DIR / "knn.cu"
_SO_OUTPUT = _LANE_DIR / "libkudann_v2_shared_mem_tiling.so"

_LIB_CACHE: ctypes.CDLL | None = None


def build_cuda_opt_v2(force: bool = False) -> Path:
    """Compile `src/cuda_opt/v2_shared_mem_tiling/knn.cu` into a shared library."""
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


def _load_v2_lib() -> ctypes.CDLL:
    """Build (if needed) and load the compiled CUDA v2 shared library."""
    global _LIB_CACHE
    if _LIB_CACHE is not None:
        return _LIB_CACHE

    so_path = build_cuda_opt_v2(force=False)
    lib = ctypes.CDLL(str(so_path))

    lib.kudann_v2_fit.argtypes = [
        ctypes.POINTER(ctypes.c_void_p),  # ctx_handle
        ctypes.POINTER(ctypes.c_float),   # x_train
        ctypes.POINTER(ctypes.c_int32),   # y_train
        ctypes.c_int,                     # n_train
        ctypes.c_int,                     # n_features
        ctypes.c_int,                     # n_classes
        ctypes.c_char_p,                  # err_buf
        ctypes.c_int,                     # err_buf_len
    ]
    lib.kudann_v2_fit.restype = ctypes.c_int

    lib.kudann_v2_predict.argtypes = [
        ctypes.c_void_p,                  # ctx_ptr
        ctypes.POINTER(ctypes.c_float),   # x_test
        ctypes.POINTER(ctypes.c_int32),   # y_pred_out
        ctypes.c_int,                     # n_test
        ctypes.c_int,                     # k
        ctypes.c_int,                     # threads_per_block
        ctypes.POINTER(ctypes.c_int),     # tile_n_out
        ctypes.POINTER(ctypes.c_int),     # used_smem_out
        ctypes.POINTER(ctypes.c_double),  # h2d_time_s
        ctypes.POINTER(ctypes.c_double),  # kernel_time_s
        ctypes.POINTER(ctypes.c_double),  # d2h_time_s
        ctypes.POINTER(ctypes.c_double),  # end_to_end_time_s
        ctypes.c_char_p,                  # err_buf
        ctypes.c_int,                     # err_buf_len
    ]
    lib.kudann_v2_predict.restype = ctypes.c_int

    lib.kudann_v2_destroy.argtypes = [ctypes.c_void_p]
    lib.kudann_v2_destroy.restype = None

    _LIB_CACHE = lib
    return lib


class CudaOptV2SharedMemTilingKNN(BaseKNN):
    """Fused CUDA KNN using transposed `[D, N]` coalesced layout and shared-memory tiling."""

    backend_name: str = "cuda_opt_v2_shared_mem_tiling"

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
                f"CudaOptV2SharedMemTilingKNN only supports metric='euclidean', got '{self.metric}'"
            )
        if not (1 <= self.threads_per_block <= 1024):
            raise ValueError(
                f"threads_per_block must satisfy 1 <= threads_per_block <= 1024, "
                f"got {self.threads_per_block}"
            )
        self._ctx_ptr: ctypes.c_void_p | None = None
        self._lib: ctypes.CDLL | None = None

    def _upload_training_cache(
        self, X_train: np.ndarray, y_train_encoded: np.ndarray
    ) -> None:
        X_tr = np.ascontiguousarray(X_train, dtype=np.float32)
        y_tr = np.ascontiguousarray(y_train_encoded, dtype=np.int32)

        lib = _load_v2_lib()
        self._lib = lib

        ctx_handle = (
            ctypes.c_void_p(self._ctx_ptr.value)
            if self._ctx_ptr is not None
            else ctypes.c_void_p(None)
        )
        err_buf = ctypes.create_string_buffer(1024)

        rc = lib.kudann_v2_fit(
            ctypes.byref(ctx_handle),
            X_tr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            y_tr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            int(X_tr.shape[0]),
            int(X_tr.shape[1]),
            int(self.n_classes_),
            err_buf,
            len(err_buf),
        )
        self._ctx_ptr = ctx_handle if ctx_handle.value else None
        if rc != 0:
            msg = err_buf.value.decode("utf-8", errors="replace") or f"unknown CUDA error ({rc})"
            raise RuntimeError(f"CUDA v2 training upload failed (code {rc}): {msg}")

    def _on_fit(self, X_train: np.ndarray, y_train_encoded: np.ndarray) -> None:
        self._upload_training_cache(X_train, y_train_encoded)

    def _predict_encoded(
        self, X_test: np.ndarray
    ) -> tuple[np.ndarray, TimingBreakdown, dict[str, Any]]:
        if self.metric != "euclidean":
            raise ValueError(
                f"CudaOptV2SharedMemTilingKNN only supports metric='euclidean', got '{self.metric}'"
            )
        assert self.X_train_ is not None and self.y_train_encoded_ is not None

        if self._ctx_ptr is None or not self._ctx_ptr.value:
            self._upload_training_cache(self.X_train_, self.y_train_encoded_)

        X_te = np.ascontiguousarray(X_test, dtype=np.float32)
        n_test = int(X_te.shape[0])
        y_pred = np.empty(n_test, dtype=np.int32)

        tile_n_c = ctypes.c_int(0)
        used_smem_c = ctypes.c_int(0)
        h2d_s = ctypes.c_double(0.0)
        kernel_s = ctypes.c_double(0.0)
        d2h_s = ctypes.c_double(0.0)
        e2e_s = ctypes.c_double(0.0)
        err_buf = ctypes.create_string_buffer(1024)

        lib = self._lib if self._lib is not None else _load_v2_lib()
        rc = lib.kudann_v2_predict(
            self._ctx_ptr,
            X_te.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            y_pred.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            n_test,
            self.k,
            self.threads_per_block,
            ctypes.byref(tile_n_c),
            ctypes.byref(used_smem_c),
            ctypes.byref(h2d_s),
            ctypes.byref(kernel_s),
            ctypes.byref(d2h_s),
            ctypes.byref(e2e_s),
            err_buf,
            len(err_buf),
        )
        if rc != 0:
            msg = err_buf.value.decode("utf-8", errors="replace") or f"unknown CUDA error ({rc})"
            raise RuntimeError(f"CUDA v2 prediction failed (code {rc}): {msg}")

        timing = TimingBreakdown(
            h2d_time_s=float(h2d_s.value),
            kernel_time_s=float(kernel_s.value),
            d2h_time_s=float(d2h_s.value),
            end_to_end_time_s=float(e2e_s.value),
        )
        grid_size = (n_test + self.threads_per_block - 1) // self.threads_per_block
        tile_n = int(tile_n_c.value)
        meta: dict[str, Any] = {
            "grid_size": grid_size,
            "block_size": self.threads_per_block,
            "tile_n": tile_n,
            "shared_memory_bytes": int(used_smem_c.value),
            "used_shared_memory_tiling": tile_n > 0,
            "topk_mode": "register" if self.k <= 32 else "global_scratch",
        }
        return y_pred, timing, meta

    def close(self) -> None:
        """Release all persistent device buffers owned by this instance (idempotent)."""
        ctx = getattr(self, "_ctx_ptr", None)
        lib = getattr(self, "_lib", None)
        if ctx is not None and ctx.value:
            if lib is not None:
                lib.kudann_v2_destroy(ctx)
        self._ctx_ptr = None

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass


KNN_CLASS = CudaOptV2SharedMemTilingKNN
