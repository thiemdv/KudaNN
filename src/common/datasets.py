"""Deterministic dataset utilities shared across baseline, benchmarking, and optimization experiments."""

from __future__ import annotations

import numpy as np
from sklearn.datasets import load_iris, make_classification
from sklearn.model_selection import train_test_split

# Sample sizes from KudaNN___HPC.pdf (Fig. 4 & Fig. 5)
PAPER_SAMPLE_SIZES: tuple[int, ...] = (728, 2912, 3751, 5824, 7111, 11648)

# Thread-per-block configurations from KudaNN___HPC.pdf (Section III-C.3 & Fig. 6)
PAPER_THREAD_CONFIGS: tuple[int, ...] = (16, 32, 64, 128, 256)
PAPER_THREAD_SWEEP_SIZE: int = 7111


def load_iris_split(
    test_size: float = 0.2,
    random_state: int = 42,
    stratify: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Load the Iris dataset as C-contiguous float32 features and int32 labels."""
    iris = load_iris()
    X = np.ascontiguousarray(iris.data, dtype=np.float32)
    y = np.ascontiguousarray(iris.target, dtype=np.int32)
    strat = y if stratify else None
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=strat
    )
    return (
        np.ascontiguousarray(X_train, dtype=np.float32),
        np.ascontiguousarray(X_test, dtype=np.float32),
        np.ascontiguousarray(y_train, dtype=np.int32),
        np.ascontiguousarray(y_test, dtype=np.int32),
    )


def make_paper_synthetic_dataset(
    n_samples: int,
    n_features: int = 5,
    n_classes: int = 3,
    test_ratio: float = 0.2,
    random_state: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Generate a deterministic float32 classification dataset for paper scaling benchmarks."""
    if n_samples < 10:
        raise ValueError(f"n_samples must be >= 10, got {n_samples}")
    n_informative = max(2, min(n_features, max(2, n_classes)))
    X, y = make_classification(
        n_samples=n_samples,
        n_features=n_features,
        n_informative=n_informative,
        n_redundant=0,
        n_repeated=0,
        n_classes=n_classes,
        n_clusters_per_class=1,
        class_sep=1.5,
        random_state=random_state,
    )
    X = np.ascontiguousarray(X, dtype=np.float32)
    y = np.ascontiguousarray(y, dtype=np.int32)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_ratio, random_state=random_state, stratify=y
    )
    return (
        np.ascontiguousarray(X_train, dtype=np.float32),
        np.ascontiguousarray(X_test, dtype=np.float32),
        np.ascontiguousarray(y_train, dtype=np.int32),
        np.ascontiguousarray(y_test, dtype=np.int32),
    )
