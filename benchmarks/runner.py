"""Reusable benchmark runner for KudaNN paper reproduction and optimization comparisons."""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import platform
import re
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np
import sklearn
from sklearn.neighbors import KNeighborsClassifier

from src.common import (
    PAPER_SAMPLE_SIZES,
    PAPER_THREAD_CONFIGS,
    PAPER_THREAD_SWEEP_SIZE,
    BaseKNN,
    PredictResult,
    find_cuda_toolchain,
    get_backend,
    load_iris_split,
    make_paper_synthetic_dataset,
)

DEFAULT_RESULTS_DIR = Path(__file__).resolve().parent / "results"
SMOKE_SAMPLE_SIZES: tuple[int, ...] = (120, 300)
SMOKE_THREAD_SWEEP_SIZE: int = 300

CSV_FIELDNAMES: tuple[str, ...] = (
    "experiment",
    "dataset",
    "backend",
    "label",
    "n_samples",
    "n_train",
    "n_test",
    "n_features",
    "n_classes",
    "k",
    "metric",
    "threads_per_block",
    "blocks",
    "sort_algo",
    "warmup_runs",
    "repeats",
    "accuracy",
    "parity_vs_sklearn",
    "mismatches_vs_sklearn",
    "parity_vs_cpu",
    "mismatches_vs_cpu",
    "fit_time_s",
    "kernel_median_s",
    "kernel_mean_s",
    "kernel_std_s",
    "kernel_min_s",
    "kernel_max_s",
    "e2e_median_s",
    "e2e_mean_s",
    "e2e_std_s",
    "e2e_min_s",
    "e2e_max_s",
    "h2d_median_s",
    "h2d_mean_s",
    "h2d_std_s",
    "h2d_min_s",
    "d2h_median_s",
    "d2h_mean_s",
    "d2h_std_s",
    "d2h_min_s",
    "acc_vs_cpu_kernel_median",
    "acc_vs_cpu_kernel_mean",
    "acc_vs_cpu_e2e_median",
    "acc_vs_cpu_e2e_mean",
    "gpu_name",
    "cuda_arch",
    "seed",
    "timestamp_utc",
)


def _run_cmd_capture(cmd: list[str]) -> str | None:
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=10)
    except (OSError, subprocess.SubprocessError):
        return None
    if proc.returncode != 0:
        return None
    out = proc.stdout.strip()
    return out or None


def _get_cpu_model() -> str:
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.is_file():
        for line in cpuinfo.read_text(encoding="utf-8", errors="replace").splitlines():
            if line.lower().startswith("model name"):
                _, _, val = line.partition(":")
                cleaned = val.strip()
                if cleaned:
                    return cleaned
    return platform.processor() or platform.machine() or "unknown"


def collect_system_metadata(
    *,
    seed: int = 42,
    k: int = 3,
    n_features: int | None = None,
    n_classes: int | None = None,
) -> dict[str, Any]:
    """Collect hardware, CUDA toolchain, and software environment metadata."""
    gpu_name = "unknown"
    gpu_driver = "unknown"
    gpu_memory = "unknown"
    smi_out = _run_cmd_capture(
        [
            "nvidia-smi",
            "--query-gpu=name,driver_version,memory.total",
            "--format=csv,noheader",
        ]
    )
    if smi_out:
        first_line = smi_out.splitlines()[0]
        parts = [p.strip() for p in first_line.split(",")]
        if len(parts) >= 1 and parts[0]:
            gpu_name = parts[0]
        if len(parts) >= 2 and parts[1]:
            gpu_driver = parts[1]
        if len(parts) >= 3 and parts[2]:
            gpu_memory = parts[2]

    nvcc_path = "unknown"
    nvcc_version = "unknown"
    try:
        tc = find_cuda_toolchain()
        nvcc_path = str(tc["nvcc"])
        ver_out = _run_cmd_capture([nvcc_path, "--version"])
        if ver_out:
            match = re.search(r"release\s+([0-9.]+),\s*V([0-9.]+)", ver_out)
            if match:
                nvcc_version = f"CUDA {match.group(1)} (V{match.group(2)})"
            else:
                nvcc_version = ver_out.splitlines()[-1].strip()
    except FileNotFoundError:
        pass

    import os as _os
    _os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")
    import matplotlib

    return {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "gpu_name": gpu_name,
        "gpu_driver_version": gpu_driver,
        "gpu_memory_total": gpu_memory,
        "cuda_nvcc_path": nvcc_path,
        "cuda_nvcc_version": nvcc_version,
        "cuda_arch": os.environ.get("KUDANN_CUDA_ARCH", "sm_89"),
        "cpu_model": _get_cpu_model(),
        "cpu_logical_cores": os.cpu_count() or 0,
        "os": platform.platform(),
        "python_version": platform.python_version(),
        "numpy_version": np.__version__,
        "sklearn_version": sklearn.__version__,
        "matplotlib_version": matplotlib.__version__,
        "seed": seed,
        "k": k,
        "n_features": n_features,
        "n_classes": n_classes,
    }


def compute_timing_stats(values: Sequence[float]) -> dict[str, float]:
    """Compute median, mean, sample std, IQR (q75-q25), min, and max for a timing series."""
    if not values:
        raise ValueError("Cannot compute timing stats on an empty sequence.")
    arr = np.asarray(values, dtype=np.float64)
    ddof = 1 if arr.size > 1 else 0
    q25 = float(np.percentile(arr, 25))
    q75 = float(np.percentile(arr, 75))
    return {
        "median": float(np.median(arr)),
        "mean": float(np.mean(arr)),
        "std": float(np.std(arr, ddof=ddof)),
        "q25": q25,
        "q75": q75,
        "iqr": float(q75 - q25),
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
    }


def _adaptive_repeats(backend_name: str, n_samples: int, smoke: bool) -> int:
    if smoke:
        return 2
    if backend_name == "cpu":
        if n_samples <= 1000:
            return 5
        if n_samples <= 4000:
            return 3
        return 1
    if n_samples <= 1000:
        return 5
    return 3


def benchmark_sklearn_reference(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray | None = None,
    *,
    k: int = 3,
    repeats: int = 5,
    warmup_runs: int = 1,
    n_jobs: int = 1,
    label: str | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Run scikit-learn brute-force Euclidean KNN as correctness and CPU reference."""
    model = KNeighborsClassifier(n_neighbors=k, metric="euclidean", algorithm="brute", n_jobs=n_jobs)
    t_fit_start = time.perf_counter()
    model.fit(X_train, y_train)
    fit_time_s = time.perf_counter() - t_fit_start

    probe = X_test[: min(8, len(X_test))]
    for _ in range(max(1, warmup_runs)):
        model.predict(probe)

    e2e_samples: list[float] = []
    preds: np.ndarray | None = None
    for _ in range(repeats):
        t0 = time.perf_counter()
        preds = np.asarray(model.predict(X_test), dtype=np.int32)
        e2e_samples.append(time.perf_counter() - t0)

    assert preds is not None
    accuracy = float(np.mean(preds == y_test)) if y_test is not None else None
    e2e_stats = compute_timing_stats(e2e_samples)
    zero_stats = compute_timing_stats([0.0] * repeats)
    backend_id = "sklearn_brute" if n_jobs == 1 else "sklearn_brute_mt"
    default_label = "sklearn (brute)" if n_jobs == 1 else f"sklearn (brute, n_jobs={n_jobs})"

    record: dict[str, Any] = {
        "backend": backend_id,
        "label": label or default_label,
        "k": int(k),
        "metric": "euclidean",
        "threads_per_block": 1,
        "blocks": 1,
        "sort_algo": "sklearn_argpartition",
        "n_train": int(X_train.shape[0]),
        "n_test": int(X_test.shape[0]),
        "n_features": int(X_train.shape[1]),
        "n_classes": int(len(np.unique(y_train))),
        "warmup_runs": int(warmup_runs),
        "repeats": int(repeats),
        "accuracy": accuracy,
        "parity_vs_sklearn": True,
        "mismatches_vs_sklearn": 0,
        "parity_vs_cpu": None,
        "mismatches_vs_cpu": None,
        "fit_time_s": float(fit_time_s),
        "timing": {
            "kernel_time_s": e2e_stats,
            "end_to_end_time_s": e2e_stats,
            "wall_e2e_time_s": e2e_stats,
            "h2d_time_s": zero_stats,
            "d2h_time_s": zero_stats,
        },
        "raw_repeats": {
            "kernel_time_s": list(e2e_samples),
            "end_to_end_time_s": list(e2e_samples),
            "wall_e2e_time_s": list(e2e_samples),
            "h2d_time_s": [0.0] * repeats,
            "d2h_time_s": [0.0] * repeats,
        },
        "backend_metadata": {
            "algorithm": "sklearn.neighbors.KNeighborsClassifier(algorithm='brute')",
            "n_jobs": int(n_jobs),
        },
    }
    return preds, record


def benchmark_backend(
    backend: BaseKNN | Callable[[], BaseKNN],
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray | None = None,
    *,
    warmup_runs: int = 2,
    repeats: int = 5,
    reference_preds: np.ndarray | None = None,
    cpu_preds: np.ndarray | None = None,
    label: str | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Benchmark any BaseKNN implementation (CPU, CUDA baseline, DTW, or CUDA optimization).

    Accepts either an instantiated `BaseKNN` or a zero-arg factory returning one.
    """
    if warmup_runs < 1:
        raise ValueError(f"warmup_runs must be >= 1 for GPU/CPU cache warmup, got {warmup_runs}")
    if repeats < 1:
        raise ValueError(f"repeats must be >= 1, got {repeats}")

    owns_model = not isinstance(backend, BaseKNN)
    model = backend() if owns_model else backend
    if not isinstance(model, BaseKNN):
        raise TypeError(f"Expected BaseKNN instance or factory, got {type(model)}")

    try:
        t_fit_start = time.perf_counter()
        model.fit(X_train, y_train)
        fit_time_s = time.perf_counter() - t_fit_start

        for _ in range(warmup_runs):
            model.warmup(X_test)

        h2d_runs: list[float] = []
        kernel_runs: list[float] = []
        d2h_runs: list[float] = []
        e2e_runs: list[float] = []
        wall_runs: list[float] = []
        last_result: PredictResult | None = None

        for _ in range(repeats):
            t_wall0 = time.perf_counter()
            res = model.predict_with_timing(X_test)
            wall_elapsed = time.perf_counter() - t_wall0
            if last_result is not None and not np.array_equal(res.predictions, last_result.predictions):
                raise RuntimeError(
                    f"Non-deterministic predictions across repeats for backend={model.backend_name}"
                )
            last_result = res
            h2d_runs.append(float(res.timing.h2d_time_s))
            kernel_runs.append(float(res.timing.kernel_time_s))
            d2h_runs.append(float(res.timing.d2h_time_s))
            e2e_runs.append(float(res.timing.end_to_end_time_s))
            wall_runs.append(float(wall_elapsed))

        assert last_result is not None
        preds = np.asarray(last_result.predictions)
        accuracy = float(np.mean(preds == y_test)) if y_test is not None else None

        parity_vs_sklearn: bool | None = None
        mismatches_vs_sklearn: int | None = None
        if reference_preds is not None:
            mismatches_vs_sklearn = int(np.sum(preds != reference_preds))
            parity_vs_sklearn = mismatches_vs_sklearn == 0

        parity_vs_cpu: bool | None = None
        mismatches_vs_cpu: int | None = None
        if cpu_preds is not None:
            mismatches_vs_cpu = int(np.sum(preds != cpu_preds))
            parity_vs_cpu = mismatches_vs_cpu == 0

        n_test = int(X_test.shape[0])
        tpb = int(model.threads_per_block)
        blocks = int(last_result.metadata.get("grid_size", math.ceil(n_test / tpb)))
        sort_algo = str(
            last_result.metadata.get(
                "sort_algo",
                model.extra_params.get("sort_algo", "bubble" if model.backend_name in ("cpu", "cuda_baseline") else ""),
            )
        )

        record: dict[str, Any] = {
            "backend": model.backend_name,
            "label": label or model.backend_name,
            "k": int(model.k),
            "metric": model.metric,
            "threads_per_block": tpb,
            "blocks": blocks,
            "sort_algo": sort_algo,
            "n_train": int(X_train.shape[0]),
            "n_test": n_test,
            "n_features": int(X_train.shape[1]),
            "n_classes": int(model.n_classes_),
            "warmup_runs": int(warmup_runs),
            "repeats": int(repeats),
            "accuracy": accuracy,
            "parity_vs_sklearn": parity_vs_sklearn,
            "mismatches_vs_sklearn": mismatches_vs_sklearn,
            "parity_vs_cpu": parity_vs_cpu,
            "mismatches_vs_cpu": mismatches_vs_cpu,
            "fit_time_s": float(fit_time_s),
            "timing": {
                "kernel_time_s": compute_timing_stats(kernel_runs),
                "end_to_end_time_s": compute_timing_stats(e2e_runs),
                "wall_e2e_time_s": compute_timing_stats(wall_runs),
                "h2d_time_s": compute_timing_stats(h2d_runs),
                "d2h_time_s": compute_timing_stats(d2h_runs),
            },
            "raw_repeats": {
                "kernel_time_s": kernel_runs,
                "end_to_end_time_s": e2e_runs,
                "wall_e2e_time_s": wall_runs,
                "h2d_time_s": h2d_runs,
                "d2h_time_s": d2h_runs,
            },
            "backend_metadata": dict(last_result.metadata),
        }
        return preds, record
    finally:
        if owns_model:
            model.close()


def _record_to_csv_row(
    record: dict[str, Any],
    *,
    experiment: str,
    dataset: str,
    n_samples: int,
    metadata: dict[str, Any],
) -> dict[str, Any]:
    timing = record["timing"]
    acc = record.get("acceleration_vs_cpu", {}) or {}
    return {
        "experiment": experiment,
        "dataset": dataset,
        "backend": record["backend"],
        "label": record.get("label", record["backend"]),
        "n_samples": n_samples,
        "n_train": record["n_train"],
        "n_test": record["n_test"],
        "n_features": record["n_features"],
        "n_classes": record["n_classes"],
        "k": record["k"],
        "metric": record["metric"],
        "threads_per_block": record["threads_per_block"],
        "blocks": record["blocks"],
        "sort_algo": record.get("sort_algo", ""),
        "warmup_runs": record["warmup_runs"],
        "repeats": record["repeats"],
        "accuracy": "" if record["accuracy"] is None else f"{record['accuracy']:.6f}",
        "parity_vs_sklearn": "" if record["parity_vs_sklearn"] is None else record["parity_vs_sklearn"],
        "mismatches_vs_sklearn": "" if record["mismatches_vs_sklearn"] is None else record["mismatches_vs_sklearn"],
        "parity_vs_cpu": "" if record["parity_vs_cpu"] is None else record["parity_vs_cpu"],
        "mismatches_vs_cpu": "" if record["mismatches_vs_cpu"] is None else record["mismatches_vs_cpu"],
        "fit_time_s": f"{record['fit_time_s']:.9f}",
        "kernel_median_s": f"{timing['kernel_time_s']['median']:.9f}",
        "kernel_mean_s": f"{timing['kernel_time_s']['mean']:.9f}",
        "kernel_std_s": f"{timing['kernel_time_s']['std']:.9f}",
        "kernel_min_s": f"{timing['kernel_time_s']['min']:.9f}",
        "kernel_max_s": f"{timing['kernel_time_s']['max']:.9f}",
        "e2e_median_s": f"{timing['end_to_end_time_s']['median']:.9f}",
        "e2e_mean_s": f"{timing['end_to_end_time_s']['mean']:.9f}",
        "e2e_std_s": f"{timing['end_to_end_time_s']['std']:.9f}",
        "e2e_min_s": f"{timing['end_to_end_time_s']['min']:.9f}",
        "e2e_max_s": f"{timing['end_to_end_time_s']['max']:.9f}",
        "h2d_median_s": f"{timing['h2d_time_s']['median']:.9f}",
        "h2d_mean_s": f"{timing['h2d_time_s']['mean']:.9f}",
        "h2d_std_s": f"{timing['h2d_time_s']['std']:.9f}",
        "h2d_min_s": f"{timing['h2d_time_s']['min']:.9f}",
        "d2h_median_s": f"{timing['d2h_time_s']['median']:.9f}",
        "d2h_mean_s": f"{timing['d2h_time_s']['mean']:.9f}",
        "d2h_std_s": f"{timing['d2h_time_s']['std']:.9f}",
        "d2h_min_s": f"{timing['d2h_time_s']['min']:.9f}",
        "acc_vs_cpu_kernel_median": "" if "kernel_median" not in acc else f"{acc['kernel_median']:.6f}",
        "acc_vs_cpu_kernel_mean": "" if "kernel_mean" not in acc else f"{acc['kernel_mean']:.6f}",
        "acc_vs_cpu_e2e_median": "" if "e2e_median" not in acc else f"{acc['e2e_median']:.6f}",
        "acc_vs_cpu_e2e_mean": "" if "e2e_mean" not in acc else f"{acc['e2e_mean']:.6f}",
        "gpu_name": metadata.get("gpu_name", ""),
        "cuda_arch": metadata.get("cuda_arch", ""),
        "seed": metadata.get("seed", ""),
        "timestamp_utc": metadata.get("timestamp_utc", ""),
    }


def _flush_results(
    json_path: Path,
    csv_path: Path,
    payload: dict[str, Any],
    csv_rows: list[dict[str, Any]],
) -> None:
    """Write JSON and CSV atomically (via temp file + rename) for crash-safe incremental progress."""
    json_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_json = json_path.with_suffix(".json.tmp")
    tmp_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    tmp_json.replace(json_path)

    tmp_csv = csv_path.with_suffix(".csv.tmp")
    with tmp_csv.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=CSV_FIELDNAMES)
        writer.writeheader()
        writer.writerows(csv_rows)
        fh.flush()
    tmp_csv.replace(csv_path)


def run_experiment_1_iris(
    *,
    output_dir: Path = DEFAULT_RESULTS_DIR,
    run_timestamp: str | None = None,
    k: int = 3,
    threads_per_block: int = 256,
    seed: int = 42,
    smoke: bool = False,
    backends: Sequence[str] = ("cpu", "cuda_baseline"),
) -> dict[str, Any]:
    """Experiment 1: Iris correctness, parity vs sklearn/CPU, and timing."""
    ts = run_timestamp or datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    X_train, X_test, y_train, y_test = load_iris_split(test_size=0.2, random_state=seed, stratify=True)
    n_samples = int(X_train.shape[0] + X_test.shape[0])

    metadata = collect_system_metadata(
        seed=seed,
        k=k,
        n_features=int(X_train.shape[1]),
        n_classes=int(len(np.unique(y_train))),
    )
    metadata["experiment"] = "exp1_iris"
    metadata["threads_per_block"] = threads_per_block
    metadata["smoke"] = smoke

    repeats = 2 if smoke else 5
    warmup_runs = 1 if smoke else 2

    ref_preds, ref_record = benchmark_sklearn_reference(
        X_train, y_train, X_test, y_test, k=k, repeats=repeats, warmup_runs=1
    )
    records: list[dict[str, Any]] = [ref_record]
    cpu_preds: np.ndarray | None = None

    for backend_name in backends:
        cls = get_backend(backend_name)
        kwargs: dict[str, Any] = {"k": k, "threads_per_block": threads_per_block}
        if backend_name == "cpu":
            kwargs["sort_algo"] = "bubble"
        preds, rec = benchmark_backend(
            lambda c=cls, kw=kwargs: c(**kw),
            X_train,
            y_train,
            X_test,
            y_test,
            warmup_runs=warmup_runs,
            repeats=repeats,
            reference_preds=ref_preds,
            cpu_preds=cpu_preds,
        )
        if backend_name == "cpu":
            cpu_preds = preds
            rec["parity_vs_cpu"] = True
            rec["mismatches_vs_cpu"] = 0
        records.append(rec)

    csv_rows = [
        _record_to_csv_row(
            rec, experiment="exp1_iris", dataset="iris", n_samples=n_samples, metadata=metadata
        )
        for rec in records
    ]

    json_path = Path(output_dir) / f"exp1_iris_{ts}.json"
    csv_path = Path(output_dir) / f"exp1_iris_{ts}.csv"
    payload = {
        "experiment": "exp1_iris",
        "metadata": metadata,
        "records": records,
    }
    _flush_results(json_path, csv_path, payload, csv_rows)

    for rec in records:
        t_k = rec["timing"]["kernel_time_s"]["median"]
        t_e = rec["timing"]["end_to_end_time_s"]["median"]
        print(
            f"[Exp 1 Iris] backend={rec['backend']} acc={rec['accuracy']:.4f} "
            f"parity_sklearn={rec['parity_vs_sklearn']} parity_cpu={rec['parity_vs_cpu']} "
            f"kernel_med={t_k:.6f}s e2e_med={t_e:.6f}s",
            flush=True,
        )

    return {"json_path": str(json_path), "csv_path": str(csv_path), "payload": payload}


def run_experiment_2_scaling(
    *,
    output_dir: Path = DEFAULT_RESULTS_DIR,
    run_timestamp: str | None = None,
    sample_sizes: Sequence[int] | None = None,
    k: int = 3,
    n_features: int = 5,
    n_classes: int = 3,
    test_ratio: float = 0.2,
    threads_per_block: int = 256,
    seed: int = 42,
    smoke: bool = False,
    gpu_backends: Sequence[str] = ("cuda_baseline",),
) -> dict[str, Any]:
    """Experiment 2: CPU (bubble sort) vs CUDA scaling across paper dataset sizes."""
    ts = run_timestamp or datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    sizes = tuple(sample_sizes) if sample_sizes is not None else (SMOKE_SAMPLE_SIZES if smoke else PAPER_SAMPLE_SIZES)

    metadata = collect_system_metadata(seed=seed, k=k, n_features=n_features, n_classes=n_classes)
    metadata["experiment"] = "exp2_scaling"
    metadata["sample_sizes"] = list(sizes)
    metadata["threads_per_block"] = threads_per_block
    metadata["test_ratio"] = test_ratio
    metadata["smoke"] = smoke

    json_path = Path(output_dir) / f"exp2_scaling_{ts}.json"
    csv_path = Path(output_dir) / f"exp2_scaling_{ts}.csv"

    records: list[dict[str, Any]] = []
    csv_rows: list[dict[str, Any]] = []
    cpu_cls = get_backend("cpu")

    for n_samples in sizes:
        X_train, X_test, y_train, y_test = make_paper_synthetic_dataset(
            n_samples=n_samples,
            n_features=n_features,
            n_classes=n_classes,
            test_ratio=test_ratio,
            random_state=seed,
        )

        ref_preds, ref_rec = benchmark_sklearn_reference(
            X_train, y_train, X_test, y_test, k=k, repeats=2 if smoke else 5, warmup_runs=1
        )
        ref_rec["n_samples"] = int(n_samples)
        records.append(ref_rec)
        csv_rows.append(
            _record_to_csv_row(
                ref_rec,
                experiment="exp2_scaling",
                dataset=f"synthetic_{n_samples}",
                n_samples=int(n_samples),
                metadata=metadata,
            )
        )

        cpu_repeats = _adaptive_repeats("cpu", n_samples, smoke)
        cpu_warmup = 1
        cpu_preds, cpu_rec = benchmark_backend(
            lambda: cpu_cls(k=k, sort_algo="bubble", threads_per_block=threads_per_block),
            X_train,
            y_train,
            X_test,
            y_test,
            warmup_runs=cpu_warmup,
            repeats=cpu_repeats,
            reference_preds=ref_preds,
        )
        cpu_rec["n_samples"] = int(n_samples)
        cpu_rec["parity_vs_cpu"] = True
        cpu_rec["mismatches_vs_cpu"] = 0
        records.append(cpu_rec)
        csv_rows.append(
            _record_to_csv_row(
                cpu_rec,
                experiment="exp2_scaling",
                dataset=f"synthetic_{n_samples}",
                n_samples=int(n_samples),
                metadata=metadata,
            )
        )

        cpu_kernel_med = cpu_rec["timing"]["kernel_time_s"]["median"]
        cpu_kernel_mean = cpu_rec["timing"]["kernel_time_s"]["mean"]
        cpu_e2e_med = cpu_rec["timing"]["end_to_end_time_s"]["median"]
        cpu_e2e_mean = cpu_rec["timing"]["end_to_end_time_s"]["mean"]

        for gpu_name in gpu_backends:
            gpu_cls = get_backend(gpu_name)
            gpu_repeats = _adaptive_repeats(gpu_name, n_samples, smoke)
            gpu_warmup = 1 if smoke else 2
            _, gpu_rec = benchmark_backend(
                lambda c=gpu_cls: c(k=k, threads_per_block=threads_per_block),
                X_train,
                y_train,
                X_test,
                y_test,
                warmup_runs=gpu_warmup,
                repeats=gpu_repeats,
                reference_preds=ref_preds,
                cpu_preds=cpu_preds,
            )
            gpu_kernel_med = gpu_rec["timing"]["kernel_time_s"]["median"]
            gpu_kernel_mean = gpu_rec["timing"]["kernel_time_s"]["mean"]
            gpu_e2e_med = gpu_rec["timing"]["end_to_end_time_s"]["median"]
            gpu_e2e_mean = gpu_rec["timing"]["end_to_end_time_s"]["mean"]

            gpu_rec["n_samples"] = int(n_samples)
            gpu_rec["acceleration_vs_cpu"] = {
                "kernel_median": cpu_kernel_med / gpu_kernel_med if gpu_kernel_med > 0 else float("inf"),
                "kernel_mean": cpu_kernel_mean / gpu_kernel_mean if gpu_kernel_mean > 0 else float("inf"),
                "e2e_median": cpu_e2e_med / gpu_e2e_med if gpu_e2e_med > 0 else float("inf"),
                "e2e_mean": cpu_e2e_mean / gpu_e2e_mean if gpu_e2e_mean > 0 else float("inf"),
            }
            records.append(gpu_rec)
            csv_rows.append(
                _record_to_csv_row(
                    gpu_rec,
                    experiment="exp2_scaling",
                    dataset=f"synthetic_{n_samples}",
                    n_samples=int(n_samples),
                    metadata=metadata,
                )
            )
            print(
                f"[Exp 2 Scaling] N={n_samples} (train={gpu_rec['n_train']}, test={gpu_rec['n_test']}) | "
                f"cpu_e2e={cpu_e2e_med:.5f}s | {gpu_name} kernel={gpu_kernel_med:.5f}s "
                f"e2e={gpu_e2e_med:.5f}s | acc_kernel={gpu_rec['acceleration_vs_cpu']['kernel_median']:.2f}x "
                f"acc_e2e={gpu_rec['acceleration_vs_cpu']['e2e_median']:.2f}x | "
                f"parity_cpu={gpu_rec['parity_vs_cpu']} parity_sklearn={gpu_rec['parity_vs_sklearn']}",
                flush=True,
            )

        payload = {
            "experiment": "exp2_scaling",
            "metadata": metadata,
            "records": records,
        }
        _flush_results(json_path, csv_path, payload, csv_rows)

    return {"json_path": str(json_path), "csv_path": str(csv_path), "payload": payload}


def run_experiment_3_thread_sweep(
    *,
    output_dir: Path = DEFAULT_RESULTS_DIR,
    run_timestamp: str | None = None,
    n_samples: int | None = None,
    thread_configs: Sequence[int] = PAPER_THREAD_CONFIGS,
    k: int = 3,
    n_features: int = 5,
    n_classes: int = 3,
    test_ratio: float = 0.2,
    seed: int = 42,
    smoke: bool = False,
    gpu_backends: Sequence[str] = ("cuda_baseline",),
) -> dict[str, Any]:
    """Experiment 3: CUDA threads-per-block sweep on fixed N=7111 dataset."""
    ts = run_timestamp or datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    target_n = n_samples if n_samples is not None else (SMOKE_THREAD_SWEEP_SIZE if smoke else PAPER_THREAD_SWEEP_SIZE)

    X_train, X_test, y_train, y_test = make_paper_synthetic_dataset(
        n_samples=target_n,
        n_features=n_features,
        n_classes=n_classes,
        test_ratio=test_ratio,
        random_state=seed,
    )

    metadata = collect_system_metadata(seed=seed, k=k, n_features=n_features, n_classes=n_classes)
    metadata["experiment"] = "exp3_thread_sweep"
    metadata["n_samples"] = int(target_n)
    metadata["thread_configs"] = [int(t) for t in thread_configs]
    metadata["test_ratio"] = test_ratio
    metadata["smoke"] = smoke

    ref_preds, _ = benchmark_sklearn_reference(
        X_train, y_train, X_test, y_test, k=k, repeats=2 if smoke else 3, warmup_runs=1
    )

    json_path = Path(output_dir) / f"exp3_thread_sweep_{ts}.json"
    csv_path = Path(output_dir) / f"exp3_thread_sweep_{ts}.csv"

    records: list[dict[str, Any]] = []
    csv_rows: list[dict[str, Any]] = []
    repeats = 2 if smoke else 3
    warmup_runs = 1 if smoke else 2

    for gpu_name in gpu_backends:
        gpu_cls = get_backend(gpu_name)
        for tpb in thread_configs:
            _, rec = benchmark_backend(
                lambda c=gpu_cls, t=int(tpb): c(k=k, threads_per_block=t),
                X_train,
                y_train,
                X_test,
                y_test,
                warmup_runs=warmup_runs,
                repeats=repeats,
                reference_preds=ref_preds,
            )
            rec["n_samples"] = int(target_n)
            records.append(rec)
            csv_rows.append(
                _record_to_csv_row(
                    rec,
                    experiment="exp3_thread_sweep",
                    dataset=f"synthetic_{target_n}",
                    n_samples=int(target_n),
                    metadata=metadata,
                )
            )
            print(
                f"[Exp 3 Sweep] backend={gpu_name} N={target_n} tpb={tpb} blocks={rec['blocks']} | "
                f"kernel_med={rec['timing']['kernel_time_s']['median']:.5f}s "
                f"e2e_med={rec['timing']['end_to_end_time_s']['median']:.5f}s | "
                f"parity_sklearn={rec['parity_vs_sklearn']}",
                flush=True,
            )

            payload = {
                "experiment": "exp3_thread_sweep",
                "metadata": metadata,
                "records": records,
            }
            _flush_results(json_path, csv_path, payload, csv_rows)

    return {"json_path": str(json_path), "csv_path": str(csv_path), "payload": payload}


def run_all_experiments(
    *,
    experiments: Sequence[str] = ("exp1", "exp2", "exp3"),
    output_dir: Path = DEFAULT_RESULTS_DIR,
    smoke: bool = False,
    seed: int = 42,
    k: int = 3,
    generate_plots: bool = True,
) -> dict[str, Any]:
    """Execute selected paper reproduction experiments and optionally generate PNG figures."""
    run_ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    outputs: dict[str, Any] = {}
    exp_set = {e.lower() for e in experiments}

    if "exp1" in exp_set:
        outputs["exp1"] = run_experiment_1_iris(
            output_dir=out_dir, run_timestamp=run_ts, k=k, seed=seed, smoke=smoke
        )
    if "exp2" in exp_set:
        outputs["exp2"] = run_experiment_2_scaling(
            output_dir=out_dir, run_timestamp=run_ts, k=k, seed=seed, smoke=smoke
        )
    if "exp3" in exp_set:
        outputs["exp3"] = run_experiment_3_thread_sweep(
            output_dir=out_dir, run_timestamp=run_ts, k=k, seed=seed, smoke=smoke
        )

    if generate_plots and ("exp2" in exp_set or "exp3" in exp_set):
        from benchmarks.plots import generate_all_figures

        outputs["figures"] = generate_all_figures(
            results_dir=out_dir,
            figures_dir=out_dir / "figures",
            exp2_json=outputs["exp2"]["json_path"] if "exp2" in outputs else None,
            exp3_json=outputs["exp3"]["json_path"] if "exp3" in outputs else None,
        )

    return outputs


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="KudaNN reusable benchmark runner for paper reproduction & CUDA variants."
    )
    parser.add_argument(
        "--experiments",
        nargs="+",
        choices=("exp1", "exp2", "exp3", "all"),
        default=["all"],
        help="Which experiments to run (default: all).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_RESULTS_DIR,
        help=f"Directory for raw JSON/CSV results and figures (default: {DEFAULT_RESULTS_DIR}).",
    )
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="Run a fast end-to-end smoke check on small synthetic sizes.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for dataset splits and synthetic generation (default: 42).",
    )
    parser.add_argument(
        "--k",
        type=int,
        default=3,
        help="Number of nearest neighbors k (default: 3).",
    )
    parser.add_argument(
        "--no-plots",
        action="store_true",
        help="Skip Matplotlib PNG generation after running experiments.",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    exps = ("exp1", "exp2", "exp3") if "all" in args.experiments else tuple(args.experiments)
    outputs = run_all_experiments(
        experiments=exps,
        output_dir=args.output_dir,
        smoke=args.smoke,
        seed=args.seed,
        k=args.k,
        generate_plots=not args.no_plots,
    )
    print(
        json.dumps(
            {
                key: (
                    {"json": val["json_path"], "csv": val["csv_path"]}
                    if isinstance(val, dict) and "json_path" in val
                    else val
                )
                for key, val in outputs.items()
            },
            indent=2,
        ),
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
