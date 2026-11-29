"""Unified KNN interface shared across baseline, benchmarks, metrics, and CUDA optimizations.

Public signatures in this module are shared across all backends and benchmark runners.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

import numpy as np


@dataclass(frozen=True)
class TimingBreakdown:
    """Structured wall-clock / CUDA-event timing breakdown in seconds."""

    h2d_time_s: float = 0.0
    kernel_time_s: float = 0.0
    d2h_time_s: float = 0.0
    end_to_end_time_s: float = 0.0

    def to_dict(self) -> dict[str, float]:
        return {
            "h2d_time_s": float(self.h2d_time_s),
            "kernel_time_s": float(self.kernel_time_s),
            "d2h_time_s": float(self.d2h_time_s),
            "end_to_end_time_s": float(self.end_to_end_time_s),
        }


@dataclass(frozen=True)
class PredictResult:
    """Prediction outputs, timing breakdown, and execution metadata."""

    predictions: np.ndarray
    timing: TimingBreakdown
    metadata: dict[str, Any] = field(default_factory=dict)


def validate_knn_inputs(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray | None = None,
    k: int = 3,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    """Validate and normalize KNN arrays to C-contiguous float32 / 1D labels."""
    X_tr = np.ascontiguousarray(np.asarray(X_train, dtype=np.float32))
    y_tr = np.asarray(y_train)

    if X_tr.ndim != 2 or X_tr.shape[0] == 0 or X_tr.shape[1] == 0:
        raise ValueError(f"X_train must be a non-empty 2D array, got shape {X_tr.shape}")
    if not np.all(np.isfinite(X_tr)):
        raise ValueError("X_train contains NaN or Inf values.")
    if y_tr.ndim != 1 or y_tr.shape[0] != X_tr.shape[0]:
        raise ValueError(
            f"y_train must be 1D with length matching X_train ({X_tr.shape[0]}), got shape {y_tr.shape}"
        )
    if not isinstance(k, (int, np.integer)) or k < 1 or k > X_tr.shape[0]:
        raise ValueError(f"k must satisfy 1 <= k <= n_train ({X_tr.shape[0]}), got {k}")

    X_te: np.ndarray | None = None
    if X_test is not None:
        X_te = np.ascontiguousarray(np.asarray(X_test, dtype=np.float32))
        if X_te.ndim != 2 or X_te.shape[0] == 0:
            raise ValueError(f"X_test must be a non-empty 2D array, got shape {X_te.shape}")
        if X_te.shape[1] != X_tr.shape[1]:
            raise ValueError(
                f"Feature mismatch: X_train has {X_tr.shape[1]} features, X_test has {X_te.shape[1]}"
            )
        if not np.all(np.isfinite(X_te)):
            raise ValueError("X_test contains NaN or Inf values.")

    return X_tr, y_tr, X_te


class BaseKNN(ABC):
    """Unified base class for CPU KNN, CUDA baseline, distance metric extensions, and CUDA optimizations.

    Tie-breaking specification:
    - Distances are evaluated in float32 (matching CUDA `float` in KudaNN Listing 3).
    - Majority vote over the k nearest neighbors breaks equal vote counts by selecting
      the smallest encoded class index (matching sorted `classes_` order and sklearn uniform weights).
    """

    backend_name: str = "base"

    def __init__(
        self,
        k: int = 3,
        metric: str = "euclidean",
        threads_per_block: int = 256,
        **kwargs: Any,
    ) -> None:
        if not isinstance(k, (int, np.integer)) or int(k) < 1:
            raise ValueError(f"k must be a positive integer, got {k}")
        if not isinstance(threads_per_block, (int, np.integer)) or int(threads_per_block) < 1:
            raise ValueError(f"threads_per_block must be >= 1, got {threads_per_block}")
        self.k: int = int(k)
        self.metric: str = str(metric).lower()
        self.threads_per_block: int = int(threads_per_block)
        self.extra_params: dict[str, Any] = dict(kwargs)

        self._is_fitted: bool = False
        self.X_train_: np.ndarray | None = None
        self.y_train_encoded_: np.ndarray | None = None
        self.classes_: np.ndarray | None = None
        self.n_features_: int = 0
        self.n_classes_: int = 0

    def fit(self, X_train: np.ndarray, y_train: np.ndarray) -> "BaseKNN":
        """Store training data, encode class labels to 0..C-1 int32, and call backend hook."""
        X_tr, y_tr, _ = validate_knn_inputs(X_train, y_train, X_test=None, k=self.k)
        classes, encoded = np.unique(y_tr, return_inverse=True)

        self.X_train_ = X_tr
        self.classes_ = classes
        self.y_train_encoded_ = np.ascontiguousarray(encoded, dtype=np.int32)
        self.n_features_ = int(X_tr.shape[1])
        self.n_classes_ = int(classes.shape[0])
        self._is_fitted = True

        self._on_fit(self.X_train_, self.y_train_encoded_)
        return self

    def _on_fit(self, X_train: np.ndarray, y_train_encoded: np.ndarray) -> None:
        """Optional hook for GPU backends that pre-upload training data."""

    def predict(self, X_test: np.ndarray) -> np.ndarray:
        """Return predicted class labels with original label dtype."""
        return self.predict_with_timing(X_test).predictions

    def predict_with_timing(self, X_test: np.ndarray) -> PredictResult:
        """Predict labels and return structured timing breakdown and metadata."""
        if not self._is_fitted or self.X_train_ is None or self.y_train_encoded_ is None or self.classes_ is None:
            raise RuntimeError("Model must be fitted before calling predict().")

        _, _, X_te = validate_knn_inputs(self.X_train_, self.y_train_encoded_, X_test=X_test, k=self.k)
        assert X_te is not None

        encoded_preds, timing, extra_meta = self._predict_encoded(X_te)
        encoded_preds = np.asarray(encoded_preds, dtype=np.int32)
        if encoded_preds.shape != (X_te.shape[0],):
            raise RuntimeError(
                f"Backend '{self.backend_name}' returned predictions with shape "
                f"{encoded_preds.shape}, expected ({X_te.shape[0]},)"
            )
        if np.any((encoded_preds < 0) | (encoded_preds >= self.n_classes_)):
            raise RuntimeError(
                f"Backend '{self.backend_name}' returned out-of-range class indices "
                f"for n_classes={self.n_classes_}"
            )

        decoded = self.classes_[encoded_preds]
        metadata: dict[str, Any] = {
            "backend": self.backend_name,
            "k": self.k,
            "metric": self.metric,
            "threads_per_block": self.threads_per_block,
            "n_train": int(self.X_train_.shape[0]),
            "n_test": int(X_te.shape[0]),
            "n_features": self.n_features_,
            "n_classes": self.n_classes_,
        }
        metadata.update(extra_meta)
        return PredictResult(predictions=decoded, timing=timing, metadata=metadata)

    @abstractmethod
    def _predict_encoded(
        self, X_test: np.ndarray
    ) -> tuple[np.ndarray, TimingBreakdown, dict[str, Any]]:
        """Run backend inference on float32 X_test and return (encoded_int32_preds, timing, metadata)."""

    def score(self, X_test: np.ndarray, y_test: np.ndarray) -> float:
        """Compute classification accuracy."""
        y_true = np.asarray(y_test)
        y_pred = self.predict(X_test)
        if y_true.shape != y_pred.shape:
            raise ValueError(f"y_test shape {y_true.shape} != y_pred shape {y_pred.shape}")
        return float(np.mean(y_pred == y_true))

    def warmup(self, X_test: np.ndarray | None = None) -> None:
        """Warm up GPU context/kernels using a tiny slice before timed benchmarks."""
        if not self._is_fitted or self.X_train_ is None:
            raise RuntimeError("Model must be fitted before calling warmup().")
        probe = self.X_train_[: min(8, self.X_train_.shape[0])] if X_test is None else np.asarray(X_test[: min(8, len(X_test))], dtype=np.float32)
        self.predict_with_timing(probe)

    def close(self) -> None:
        """Release any persistent device buffers owned by this instance."""

    def __enter__(self) -> "BaseKNN":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()
