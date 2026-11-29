"""Correctness, edge-case, and numerical parity test suite for KudaNN.

Every discovered backend (CPU KNN, CUDA baseline, and CUDA optimization variants)
must match sklearn.neighbors.KNeighborsClassifier on Iris, large-k, high-D,
duplicate-tie, and large-offset datasets.
"""

from __future__ import annotations

import shutil
import subprocess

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


def _has_cuda_gpu() -> bool:
    nvidia_smi = shutil.which("nvidia-smi")
    if nvidia_smi is None:
        return False
    try:
        res = subprocess.run(
            [nvidia_smi, "-L"],
            capture_output=True,
            text=True,
            timeout=3,
        )
        return res.returncode == 0 and "GPU " in res.stdout
    except Exception:
        return False


_CUDA_AVAILABLE = _has_cuda_gpu()


def _skip_if_no_gpu(backend_name: str, request: pytest.FixtureRequest) -> None:
    if backend_name.startswith("cuda_") and not _CUDA_AVAILABLE:
        required = set(request.config.getoption("--require-backend"))
        if backend_name not in required:
            pytest.skip(f"CUDA GPU not available; skipping {backend_name}")


# ---------------------------------------------------------------------------
# 1. Common Contract & Input Validation Tests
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


def test_input_validation_rejects_non_finite() -> None:
    X = np.ones((10, 4), dtype=np.float32)
    y = np.zeros(10, dtype=np.int32)

    X_nan = X.copy()
    X_nan[3, 2] = np.nan
    with pytest.raises(ValueError, match="NaN or Inf"):
        validate_knn_inputs(X_nan, y, k=3)

    X_inf = X.copy()
    X_inf[0, 0] = np.inf
    with pytest.raises(ValueError, match="NaN or Inf"):
        validate_knn_inputs(X_inf, y, k=3)

    X_test_nan = np.ones((4, 4), dtype=np.float32)
    X_test_nan[2, 1] = -np.inf
    with pytest.raises(ValueError, match="NaN or Inf"):
        validate_knn_inputs(X, y, X_test=X_test_nan, k=3)


def test_required_backends_are_registered(request: pytest.FixtureRequest) -> None:
    required = request.config.getoption("--require-backend")
    available = set(_discovered_backend_names())
    missing = [name for name in required if name not in available]
    assert not missing, f"Required backends missing: {missing}. Available: {sorted(available)}"


# ---------------------------------------------------------------------------
# 2. Backend Parity & Edge-Case Tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("backend_name", _discovered_backend_names())
@pytest.mark.parametrize("k", [1, 3, 5, 7])
def test_iris_parity_with_sklearn(backend_name: str, k: int, request: pytest.FixtureRequest) -> None:
    _skip_if_no_gpu(backend_name, request)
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
        (120, 25, 8, 4, 32, 128),    # k = 32 (v1/v2 register cap boundary)
        (120, 25, 8, 4, 65, 256),    # k = 65 > 64 (v1/v2 scratch, v3 multi-pass, v4 large_k kernel)
        (30, 10, 6, 3, 30, 64),      # k == n_train
        (80, 1, 10, 4, 5, 256),      # Single query (n_test == 1)
        (150, 30, 6, 70, 5, 128),    # n_classes > 64 (exercises fallback vote paths)
        (100, 20, 400, 4, 5, 128),   # D > 383 (exercises v2 no-smem fallback)
        (80, 16, 2100, 4, 5, 128),   # D > 2048 (exercises v3 global query fallback)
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
    request: pytest.FixtureRequest,
) -> None:
    _skip_if_no_gpu(backend_name, request)
    rng = np.random.default_rng(12345 + n_train + n_test + n_features + n_classes + k)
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
def test_duplicate_points_tie_breaking_parity(backend_name: str, request: pytest.FixtureRequest) -> None:
    """Exact duplicate points yield tied distances and must break ties deterministically by smallest train index."""
    _skip_if_no_gpu(backend_name, request)
    X_train = np.array(
        [
            [0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0],
            [1.0, 1.0, 1.0, 1.0],
            [1.0, 1.0, 1.0, 1.0],
            [2.0, 2.0, 2.0, 2.0],
            [2.0, 2.0, 2.0, 2.0],
            [2.0, 2.0, 2.0, 2.0],
        ],
        dtype=np.float32,
    )
    y_train = np.array([2, 1, 2, 0, 1, 0, 2, 1], dtype=np.int32)
    X_test = np.array(
        [
            [0.0, 0.0, 0.0, 0.0],
            [1.0, 1.0, 1.0, 1.0],
            [2.0, 2.0, 2.0, 2.0],
        ],
        dtype=np.float32,
    )

    # Exact deterministic ground truth using smallest-train-index tie-break and smallest-class vote tie-break
    for k in (1, 2, 3, 5):
        expected = []
        for row in X_test:
            dists = np.sum((X_train - row) ** 2, axis=1)
            order = sorted(range(len(X_train)), key=lambda idx: (float(dists[idx]), idx))
            counts = np.bincount(y_train[order[:k]], minlength=3)
            expected.append(int(np.argmax(counts)))
        expected_arr = np.asarray(expected, dtype=np.int32)

        cls = get_backend(backend_name)
        with cls(k=k, threads_per_block=32) as model:
            model.fit(X_train, y_train)
            preds = model.predict(X_test)
        assert np.array_equal(preds, expected_arr), (
            f"Duplicate tie-break mismatch for {backend_name}, k={k}: got {preds}, expected {expected_arr}"
        )

    # Also verify exact sklearn parity when the k-th distance boundary is unambiguous (k=2 on this set)
    ref = KNeighborsClassifier(n_neighbors=2, metric="euclidean", algorithm="brute").fit(X_train, y_train)
    with get_backend(backend_name)(k=2, threads_per_block=32) as model:
        model.fit(X_train, y_train)
        assert np.array_equal(model.predict(X_test), ref.predict(X_test))


@pytest.mark.parametrize("backend_name", _discovered_backend_names())
def test_large_offset_numerical_stability_parity(backend_name: str, request: pytest.FixtureRequest) -> None:
    """Large constant feature offset (+1e4) checks resistance against catastrophic cancellation."""
    _skip_if_no_gpu(backend_name, request)
    rng = np.random.default_rng(777)
    offset = np.float32(10000.0)
    X_train = (rng.standard_normal((240, 16)).astype(np.float32) * 0.5) + offset
    y_train = rng.integers(0, 4, size=240, dtype=np.int32)
    X_test = (rng.standard_normal((64, 16)).astype(np.float32) * 0.5) + offset

    ref = KNeighborsClassifier(n_neighbors=5, metric="euclidean", algorithm="brute")
    ref.fit(X_train, y_train)
    ref_preds = ref.predict(X_test)

    cls = get_backend(backend_name)
    with cls(k=5, threads_per_block=128) as model:
        model.fit(X_train, y_train)
        preds = model.predict(X_test)

    assert np.array_equal(preds, ref_preds), (
        f"Large-offset stability mismatch for {backend_name}: "
        f"diff={int(np.sum(preds != ref_preds))}/{len(ref_preds)}"
    )


@pytest.mark.parametrize("backend_name", _discovered_backend_names())
def test_non_contiguous_class_labels_and_thread_invariance(
    backend_name: str, request: pytest.FixtureRequest
) -> None:
    _skip_if_no_gpu(backend_name, request)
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
