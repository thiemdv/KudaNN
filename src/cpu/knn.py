"""Sequential C++ CPU KNN implementation matching paper Algorithm 1."""

from __future__ import annotations

import ctypes
import shutil
import subprocess
from pathlib import Path
from typing import Any

import numpy as np

from src.common.interface import BaseKNN, TimingBreakdown

_LANE_DIR = Path(__file__).resolve().parent
_CPP_SOURCE = _LANE_DIR / "knn.cpp"
_SO_OUTPUT = _LANE_DIR / "libknn_cpu.so"

_LIB_CACHE: ctypes.CDLL | None = None

_SORT_ALGOS: dict[str, int] = {
    "bubble": 0,
    "partial_sort": 1,
}


def build_cpu_knn(force: bool = False) -> Path:
    """Compile `src/cpu/knn.cpp` into `src/cpu/libknn_cpu.so` using `g++`."""
    global _LIB_CACHE
    src_path = _CPP_SOURCE.resolve()
    out_path = _SO_OUTPUT.resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)

    if not force and out_path.exists():
        if src_path.stat().st_mtime <= out_path.stat().st_mtime:
            return out_path

    gpp = shutil.which("g++")
    if gpp is None:
        raise FileNotFoundError(
            "Could not locate `g++`. Install g++ to build the CPU KNN shared library."
        )

    cmd = [
        gpp,
        "-O3",
        "-shared",
        "-fPIC",
        "-Wall",
        "-Wextra",
        "-std=c++17",
        str(src_path),
        "-o",
        str(out_path),
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(
            f"g++ compilation failed (exit {result.returncode}):\n"
            f"CMD: {' '.join(cmd)}\n"
            f"STDOUT:\n{result.stdout}\n"
            f"STDERR:\n{result.stderr}"
        )

    if force:
        _LIB_CACHE = None
    return out_path


def _load_cpu_lib() -> ctypes.CDLL:
    """Build (if needed) and load the compiled CPU KNN shared library."""
    global _LIB_CACHE
    if _LIB_CACHE is not None:
        return _LIB_CACHE

    so_path = build_cpu_knn(force=False)
    lib = ctypes.CDLL(str(so_path))
    func = lib.knn_cpu_predict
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
        ctypes.c_int,                     # sort_algo_id
        ctypes.POINTER(ctypes.c_double),  # kernel_time_s
        ctypes.POINTER(ctypes.c_double),  # end_to_end_time_s
        ctypes.c_char_p,                  # err_buf
        ctypes.c_int,                     # err_buf_len
    ]
    func.restype = ctypes.c_int
    _LIB_CACHE = lib
    return lib


class CPUKNN(BaseKNN):
    """Sequential single-threaded C++ CPU KNN implementing Algorithm 1."""

    backend_name: str = "cpu"

    def __init__(
        self,
        k: int = 3,
        metric: str = "euclidean",
        threads_per_block: int = 256,
        sort_algo: str = "bubble",
        **kwargs: Any,
    ) -> None:
        super().__init__(
            k=k,
            metric=metric,
            threads_per_block=threads_per_block,
            sort_algo=sort_algo,
            **kwargs,
        )
        if self.metric != "euclidean":
            raise ValueError(
                f"CPUKNN only supports metric='euclidean', got '{self.metric}'"
            )
        normalized_sort = str(sort_algo).lower()
        if normalized_sort not in _SORT_ALGOS:
            supported = ", ".join(sorted(_SORT_ALGOS))
            raise ValueError(
                f"Unsupported sort_algo '{sort_algo}'. Supported: {supported}"
            )
        self.sort_algo: str = normalized_sort

    def _predict_encoded(
        self, X_test: np.ndarray
    ) -> tuple[np.ndarray, TimingBreakdown, dict[str, Any]]:
        if self.metric != "euclidean":
            raise ValueError(
                f"CPUKNN only supports metric='euclidean', got '{self.metric}'"
            )
        if self.sort_algo not in _SORT_ALGOS:
            supported = ", ".join(sorted(_SORT_ALGOS))
            raise ValueError(
                f"Unsupported sort_algo '{self.sort_algo}'. Supported: {supported}"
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
        kernel_s = ctypes.c_double(0.0)
        e2e_s = ctypes.c_double(0.0)
        err_buf = ctypes.create_string_buffer(1024)

        lib = _load_cpu_lib()
        rc = lib.knn_cpu_predict(
            X_tr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            y_tr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            X_te.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            y_pred.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            n_train,
            n_test,
            n_features,
            n_classes,
            self.k,
            _SORT_ALGOS[self.sort_algo],
            ctypes.byref(kernel_s),
            ctypes.byref(e2e_s),
            err_buf,
            len(err_buf),
        )
        if rc != 0:
            msg = err_buf.value.decode("utf-8", errors="replace") or f"unknown error ({rc})"
            raise RuntimeError(f"CPU C++ KNN prediction failed (code {rc}): {msg}")

        timing = TimingBreakdown(
            h2d_time_s=0.0,
            kernel_time_s=float(kernel_s.value),
            d2h_time_s=0.0,
            end_to_end_time_s=float(e2e_s.value),
        )
        meta: dict[str, Any] = {
            "algorithm": "sequential_cpu_cpp_algorithm_1",
            "sort_algo": self.sort_algo,
            "metric_impl": self.metric,
        }
        return y_pred, timing, meta

    def close(self) -> None:
        """No-op for CPU backend; fitted state remains usable after context exit."""


KNN_CLASS = CPUKNN
