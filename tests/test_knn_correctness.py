"""Protected correctness and regression test suite for KudaNN.

RULES (from AGENTS.md):
- Workers MUST NOT delete, skip, or weaken assertions in this file.
- Every discovered backend (CPU KNN, CUDA baseline, and CUDA optimization variants)
  must match sklearn.neighbors.KNeighborsClassifier on Iris and synthetic edge cases.
"""

from __future__ import annotations

import numpy as np
import pytest
from sklearn.neighbors import KNeighborsClassifier

from src.common import (
    PAPER_SAMPLE_SIZES,
    PAPER_THREAD_CONFIGS,
    BaseKNN,
    PredictResult,
    TimingBreakdown,
    discover_backends,
    get_backend,
    load_iris_split,
    make_paper_synthetic_dataset,
    validate_knn_inputs,
)


def _discovered_backend_names() -> list[str]:
    return sorted(discover_backends().keys())


# ---------------------------------------------------------------------------
# 1. Frozen Common Contract Tests (always run, including Phase 0)
# ---------------------------------------------------------------------------


def test_paper_constants_match_reference() -> None:
    assert PAPER_SAMPLE_SIZES == (728, 2912, 3751, 5824, 7111, 11648)
    assert PAPER_THREAD_CONFIGS == (16, 32, 64, 128, 256)


def test_iris_and_synthetic_datasets_are_deterministic_float32() -> None:
    X_tr1, X_te1, y_tr1, y_te1 = load_iris_split(random_state=42)
    X_tr2, X_te2, y_tr2, y_te2 = load_iris_split(random_state=42)
    assert X_tr1.dtype == np.float32 and X_te1.dtype == np.float32
    assert np.array_equal(X_tr1, X_tr2)
    assert np.array_equal(y_te1, y_te2)
    assert X_tr1.shape[0] + X_te1.shape[0] == 150

    sX_tr, sX_te, sy_tr, sy_te = make_paper_synthetic_dataset(728, n_features=5, n_classes=3, random_state=42)
    assert sX_tr.dtype == np.float32 and sX_te.dtype == np.float32
    assert sX_tr.shape[0] + sX_te.shape[0] == 728
    assert sX_tr.shape[1] == 5


def test_input_validation_rejects_invalid_inputs() -> None:
    X = np.ones((10, 4), dtype=np.float32)
    y = np.zeros(10, dtype=np.int32)
    with pytest.raises(ValueError):
        validate_knn_inputs(X, y, k=0)
    with pytest.raises(ValueError):
        validate_knn_inputs(X, y, k=11)
    with pytest.raises(ValueError):
        validate_knn_inputs(X, y[:9], k=3)
    with pytest.raises(ValueError):
        validate_knn_inputs(X, y, X_test=np.ones((5, 3), dtype=np.float32), k=3)


def test_required_backends_are_registered(request: pytest.FixtureRequest) -> None:
    required = request.config.getoption("--require-backend")
    available = set(_discovered_backend_names())
    missing = [name for name in required if name not in available]
    assert not missing, f"Required backends missing: {missing}. Available: {sorted(available)}"


# ---------------------------------------------------------------------------
# 2. Backend Parity & Edge-Case Tests (automatically run on every backend)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("backend_name", _discovered_backend_names())
@pytest.mark.parametrize("k", [1, 3, 5, 7])
def test_iris_parity_with_sklearn(backend_name: str, k: int) -> None:
    X_train, X_test, y_train, y_test = load_iris_split(test_size=0.2, random_state=42)

    ref = KNeighborsClassifier(n_neighbors=k, metric="euclidean", algorithm="brute")
    ref.fit(X_train, y_train)
    ref_preds = ref.predict(X_test)

    cls = get_backend(backend_name)
    with cls(k=k, threads_per_block=256) as model:
        assert isinstance(model, BaseKNN)
        model.fit(X_train, y_train)
        result = model.predict_with_timing(X_test)

    assert isinstance(result, PredictResult)
    assert isinstance(result.timing, TimingBreakdown)
    assert np.array_equal(result.predictions, ref_preds), (
        f"Iris mismatch for backend={backend_name}, k={k}: "
        f"diff indices={np.where(result.predictions != ref_preds)[0]}"
    )
    assert result.timing.end_to_end_time_s >= 0.0
    assert result.timing.kernel_time_s >= 0.0
    assert model.score(X_test, y_test) == pytest.approx(float(np.mean(ref_preds == y_test)))


@pytest.mark.parametrize("backend_name", _discovered_backend_names())
@pytest.mark.parametrize(
    "n_train,n_test,n_features,n_classes,k,threads_per_block",
    [
        (50, 5, 4, 3, 3, 256),       # N_test < blockDim.x
        (120, 17, 5, 3, 5, 16),      # Non-divisible by 16
        (300, 257, 8, 4, 3, 256),    # Just over 1 block (256 + 1)
        (400, 129, 16, 5, 1, 64),    # k = 1, higher D
        (600, 150, 32, 6, 9, 32),    # High D, 32 threads/block (paper optimum)
        (500, 100, 5, 2, 15, 128),   # Binary classification, larger k
    ],
)
def test_synthetic_edge_cases_parity(
    backend_name: str,
    n_train: int,
    n_test: int,
    n_features: int,
    n_classes: int,
    k: int,
    threads_per_block: int,
) -> None:
    rng = np.random.default_rng(12345 + n_train + n_test + k)
    X_train = rng.standard_normal((n_train, n_features)).astype(np.float32)
    y_train = rng.integers(0, n_classes, size=n_train, dtype=np.int32)
    X_test = rng.standard_normal((n_test, n_features)).astype(np.float32)

    ref = KNeighborsClassifier(n_neighbors=k, metric="euclidean", algorithm="brute")
    ref.fit(X_train, y_train)
    ref_preds = ref.predict(X_test)

    cls = get_backend(backend_name)
    with cls(k=k, threads_per_block=threads_per_block) as model:
        model.fit(X_train, y_train)
        result = model.predict_with_timing(X_test)

    assert np.array_equal(result.predictions, ref_preds), (
        f"Parity failure for {backend_name} "
        f"(N_train={n_train}, N_test={n_test}, D={n_features}, C={n_classes}, k={k}, tpb={threads_per_block})"
    )


@pytest.mark.parametrize("backend_name", _discovered_backend_names())
def test_non_contiguous_class_labels_and_thread_invariance(backend_name: str) -> None:
    rng = np.random.default_rng(999)
    X_train = rng.standard_normal((200, 6)).astype(np.float32)
    label_map = np.array([10, 42, 100], dtype=np.int32)
    y_train = label_map[rng.integers(0, 3, size=200)]
    X_test = rng.standard_normal((77, 6)).astype(np.float32)

    ref = KNeighborsClassifier(n_neighbors=5, metric="euclidean", algorithm="brute")
    ref.fit(X_train, y_train)
    ref_preds = ref.predict(X_test)

    cls = get_backend(backend_name)
    for tpb in PAPER_THREAD_CONFIGS:
        with cls(k=5, threads_per_block=tpb) as model:
            model.fit(X_train, y_train)
            preds = model.predict(X_test)
        assert np.array_equal(preds, ref_preds), f"Mismatch at threads_per_block={tpb} for {backend_name}"
