"""Ablation study isolating W3 (sqrtf), W1 (device malloc/free), and W2 (Bubble Sort) on CUDA."""

from __future__ import annotations

import os

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import argparse
import csv
import ctypes
import json
from pathlib import Path
from typing import Any, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.neighbors import KNeighborsClassifier

from benchmarks.runner import DEFAULT_RESULTS_DIR, collect_system_metadata, compute_timing_stats
from src.common import compile_cuda_shared_lib, make_paper_synthetic_dataset

_DIR = Path(__file__).resolve().parent
_CU_SRC = _DIR / "ablation_kernels.cu"
_SO_OUT = _DIR / "libkudann_ablation.so"
_LIB_CACHE: ctypes.CDLL | None = None

ABLATION_STEPS: tuple[tuple[int, str, str, str], ...] = (
    (0, "A0_baseline", "A0: Baseline (malloc + sqrtf + Bubble)", "Baseline (Listing 3)"),
    (1, "A1_no_sqrtf", "A1: -W3 (no sqrtf)", "Remove sqrtf() [W3]"),
    (2, "A2_no_malloc", "A2: -W3 -W1 (prealloc global buf)", "Remove in-kernel malloc/free [W1]"),
    (3, "A3_topk_heap", "A3: -W3 -W1 -W2 (local Max-Heap Top-k)", "Replace Bubble Sort with Top-k [W2]"),
)


def _load_ablation_lib(force: bool = False) -> ctypes.CDLL:
    global _LIB_CACHE
    if _LIB_CACHE is not None and not force:
        return _LIB_CACHE
    so_path = compile_cuda_shared_lib([_CU_SRC], _SO_OUT, force=force)
    lib = ctypes.CDLL(str(so_path))
    fn = lib.kudann_ablation_run
    fn.argtypes = [
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.c_char_p,
        ctypes.c_int,
    ]
    fn.restype = ctypes.c_int
    _LIB_CACHE = lib
    return lib


def _run_once(
    lib: ctypes.CDLL,
    variant_id: int,
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_te: np.ndarray,
    n_classes: int,
    k: int,
    tpb: int,
) -> tuple[np.ndarray, dict[str, float]]:
    n_train, n_features = X_tr.shape
    n_test = X_te.shape[0]
    y_pred = np.empty(n_test, dtype=np.int32)
    h2d_s = ctypes.c_double(0.0)
    kernel_s = ctypes.c_double(0.0)
    d2h_s = ctypes.c_double(0.0)
    e2e_s = ctypes.c_double(0.0)
    err_buf = ctypes.create_string_buffer(1024)

    rc = lib.kudann_ablation_run(
        variant_id,
        X_tr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        y_tr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        X_te.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        y_pred.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        int(n_train),
        int(n_test),
        int(n_features),
        int(n_classes),
        int(k),
        int(tpb),
        ctypes.byref(h2d_s),
        ctypes.byref(kernel_s),
        ctypes.byref(d2h_s),
        ctypes.byref(e2e_s),
        err_buf,
        len(err_buf),
    )
    if rc != 0:
        msg = err_buf.value.decode("utf-8", errors="replace")
        raise RuntimeError(f"Ablation run failed (variant={variant_id}, rc={rc}): {msg}")
    return y_pred, {
        "h2d": float(h2d_s.value),
        "kernel": float(kernel_s.value),
        "d2h": float(d2h_s.value),
        "e2e": float(e2e_s.value),
    }


def plot_ablation_figure(json_path: Path, output_path: Path) -> Path:
    payload = json.loads(json_path.read_text(encoding="utf-8"))
    records = payload["records"]
    sizes = sorted({int(r["n_samples"]) for r in records})

    plt.rcParams.update(
        {
            "figure.dpi": 150,
            "savefig.dpi": 300,
            "font.size": 9.5,
            "axes.titlesize": 11,
            "axes.titleweight": "bold",
            "axes.grid": True,
            "grid.alpha": 0.3,
            "grid.linestyle": "--",
        }
    )

    fig, (ax_lat, ax_step) = plt.subplots(1, 2, figsize=(14.0, 5.0))
    colors = ["#dc2626", "#f97316", "#2563eb", "#16a34a"]
    short_names = ["A0\nBaseline", "A1\n-W3 (no sqrtf)", "A2\n-W1 (no malloc)", "A3\n-W2 (Top-k heap)"]

    # Use largest size for bar breakdown, and grouped bars if multiple sizes
    width = 0.34 if len(sizes) > 1 else 0.52
    xs = np.arange(len(ABLATION_STEPS))
    for s_idx, n_s in enumerate(sizes):
        sub = {r["step_id"]: r for r in records if int(r["n_samples"]) == n_s}
        vals = [sub[step[1]]["timing"]["kernel_time_s"]["median"] * 1e3 for step in ABLATION_STEPS]
        offset = (s_idx - (len(sizes) - 1) / 2.0) * width
        bars = ax_lat.bar(
            xs + offset,
            vals,
            width=width * 0.92,
            label=f"N={n_s}",
            alpha=0.88 if s_idx == len(sizes) - 1 else 0.55,
            color=[colors[i] for i in range(len(ABLATION_STEPS))] if len(sizes) == 1 else None,
        )
        for bar, v in zip(bars, vals):
            ax_lat.text(
                bar.get_x() + bar.get_width() / 2.0,
                v * 1.15,
                f"{v:.2f}ms" if v < 100 else f"{v:.0f}ms",
                ha="center",
                va="bottom",
                fontsize=7.8,
                fontweight="bold",
            )

    ax_lat.set_yscale("log")
    ax_lat.set_xticks(xs)
    ax_lat.set_xticklabels(short_names)
    ax_lat.set_ylabel("Kernel Latency (ms, log10 scale)")
    ax_lat.set_title("Ablation Kernel Latency Across W3, W1, W2 Removal")
    if len(sizes) > 1:
        ax_lat.legend()

    # Right panel: Incremental step-over-step speedup at the largest N
    largest_n = sizes[-1]
    sub = {r["step_id"]: r for r in records if int(r["n_samples"]) == largest_n}
    t0 = sub["A0_baseline"]["timing"]["kernel_time_s"]["median"]
    t1 = sub["A1_no_sqrtf"]["timing"]["kernel_time_s"]["median"]
    t2 = sub["A2_no_malloc"]["timing"]["kernel_time_s"]["median"]
    t3 = sub["A3_topk_heap"]["timing"]["kernel_time_s"]["median"]
    inc_labels = ["A0 -> A1\n(Drop sqrtf [W3])", "A1 -> A2\n(Drop malloc [W1])", "A2 -> A3\n(Top-k Heap [W2])"]
    inc_speedups = [t0 / t1, t1 / t2, t2 / t3]
    inc_colors = ["#f97316", "#2563eb", "#16a34a"]

    bars2 = ax_step.bar(np.arange(3), inc_speedups, color=inc_colors, width=0.52)
    ax_step.set_yscale("log")
    ax_step.set_xticks(np.arange(3))
    ax_step.set_xticklabels(inc_labels)
    ax_step.set_ylabel("Incremental Step Speedup (x, log scale)")
    ax_step.set_title(f"Incremental Gain per Weakness Removed (N={largest_n}, k=3)")
    ax_step.axhline(1.0, color="#6b7280", linestyle=":", linewidth=1.1)
    for bar, sp in zip(bars2, inc_speedups):
        ax_step.text(
            bar.get_x() + bar.get_width() / 2.0,
            sp * 1.18,
            f"{sp:.2f}x" if sp < 100 else f"{sp:,.0f}x",
            ha="center",
            va="bottom",
            fontsize=8.8,
            fontweight="bold",
        )
    ax_step.set_ylim(0.5, max(inc_speedups) * 3.0)

    fig.suptitle(
        "CUDA Baseline Bottleneck Ablation (W3 -> W1 -> W2, D=5, k=3, tpb=256, RTX 4050)",
        fontsize=12,
        fontweight="bold",
        y=1.01,
    )
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)
    return output_path


def run_ablation(
    *,
    output_dir: Path = DEFAULT_RESULTS_DIR,
    sample_sizes: Sequence[int] | None = None,
    n_features: int = 5,
    n_classes: int = 3,
    k: int = 3,
    threads_per_block: int = 256,
    seed: int = 42,
    smoke: bool = False,
) -> dict[str, Any]:
    lib = _load_ablation_lib(force=False)
    sizes = tuple(sample_sizes) if sample_sizes is not None else ((120, 300) if smoke else (2912, 7111))

    meta = collect_system_metadata(seed=seed, k=k, n_features=n_features, n_classes=n_classes)
    meta.update({"threads_per_block": threads_per_block, "smoke": smoke, "sizes": list(sizes)})

    records: list[dict[str, Any]] = []
    csv_rows: list[dict[str, Any]] = []

    for n_samples in sizes:
        X_tr, X_te, y_tr, y_te = make_paper_synthetic_dataset(
            n_samples=int(n_samples),
            n_features=n_features,
            n_classes=n_classes,
            test_ratio=0.2,
            random_state=seed,
        )
        sk_preds = KNeighborsClassifier(n_neighbors=k, metric="euclidean", algorithm="brute").fit(X_tr, y_tr).predict(X_te)
        repeats = 2 if (smoke or n_samples >= 7000) else 3

        # Warmup A0 first so CUDA malloc heap size is set once for the context
        probe_tr = X_tr[: min(32, len(X_tr))]
        probe_y = y_tr[: min(32, len(y_tr))]
        probe_te = X_te[: min(8, len(X_te))]
        _run_once(lib, 0, probe_tr, probe_y, probe_te, n_classes, k, threads_per_block)

        by_step_runs: dict[int, dict[str, list[float]]] = {
            vid: {"h2d": [], "kernel": [], "d2h": [], "e2e": []} for vid, *_ in ABLATION_STEPS
        }
        last_preds: dict[int, np.ndarray] = {}

        # Interleaved round-robin across A0..A3
        for vid, *_ in ABLATION_STEPS:
            _run_once(lib, vid, X_tr, y_tr, X_te, n_classes, k, threads_per_block)

        for r_idx in range(repeats):
            order = list(ABLATION_STEPS) if (r_idx % 2 == 0) else list(reversed(ABLATION_STEPS))
            for vid, *_ in order:
                preds, t = _run_once(lib, vid, X_tr, y_tr, X_te, n_classes, k, threads_per_block)
                last_preds[vid] = preds
                for key in ("h2d", "kernel", "d2h", "e2e"):
                    by_step_runs[vid][key].append(t[key])

        a0_med = float(np.median(by_step_runs[0]["kernel"]))
        prev_med = a0_med
        for vid, step_id, label, desc in ABLATION_STEPS:
            mismatches = int(np.sum(last_preds[vid] != sk_preds))
            if mismatches != 0:
                raise RuntimeError(f"Ablation parity failure at {step_id}, N={n_samples}: mismatches={mismatches}")
            k_stats = compute_timing_stats(by_step_runs[vid]["kernel"])
            e_stats = compute_timing_stats(by_step_runs[vid]["e2e"])
            h2d_stats = compute_timing_stats(by_step_runs[vid]["h2d"])
            d2h_stats = compute_timing_stats(by_step_runs[vid]["d2h"])
            cur_med = k_stats["median"]
            cum_sp = a0_med / cur_med
            inc_sp = prev_med / cur_med
            prev_med = cur_med

            rec = {
                "step_id": step_id,
                "variant_id": vid,
                "label": label,
                "description": desc,
                "n_samples": int(n_samples),
                "n_train": int(len(X_tr)),
                "n_test": int(len(X_te)),
                "n_features": n_features,
                "k": k,
                "threads_per_block": threads_per_block,
                "repeats": repeats,
                "mismatches_vs_sklearn": mismatches,
                "cumulative_kernel_speedup_vs_a0": cum_sp,
                "incremental_kernel_speedup_vs_prev": inc_sp,
                "timing": {
                    "kernel_time_s": k_stats,
                    "end_to_end_time_s": e_stats,
                    "h2d_time_s": h2d_stats,
                    "d2h_time_s": d2h_stats,
                },
                "raw_repeats": by_step_runs[vid],
            }
            records.append(rec)
            csv_rows.append(
                {
                    "n_samples": n_samples,
                    "n_train": len(X_tr),
                    "n_test": len(X_te),
                    "step_id": step_id,
                    "label": label,
                    "repeats": repeats,
                    "mismatches_vs_sklearn": mismatches,
                    "kernel_median_ms": f"{k_stats['median'] * 1e3:.4f}",
                    "kernel_iqr_ms": f"{k_stats['iqr'] * 1e3:.4f}",
                    "kernel_min_ms": f"{k_stats['min'] * 1e3:.4f}",
                    "e2e_median_ms": f"{e_stats['median'] * 1e3:.4f}",
                    "cumulative_speedup_vs_a0": f"{cum_sp:.4f}",
                    "incremental_speedup_vs_prev": f"{inc_sp:.4f}",
                }
            )
            print(
                f"[ablation N={n_samples}] {step_id:<14s} | kernel={cur_med*1e3:9.3f}ms "
                f"e2e={e_stats['median']*1e3:9.3f}ms | cum={cum_sp:8.2f}x inc={inc_sp:7.2f}x | mismatch=0",
                flush=True,
            )

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "opt_ablation_w1_w2_w3.json"
    csv_path = out_dir / "opt_ablation_w1_w2_w3.csv"

    json_path.write_text(json.dumps({"metadata": meta, "records": records}, indent=2), encoding="utf-8")
    with csv_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(csv_rows[0].keys()))
        writer.writeheader()
        writer.writerows(csv_rows)

    fig_path = plot_ablation_figure(json_path, out_dir / "figures" / "opt_fig5_ablation_w1_w2_w3.png")
    return {"json": str(json_path), "csv": str(csv_path), "figure": str(fig_path)}


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run CUDA W3 -> W1 -> W2 bottleneck ablation.")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_RESULTS_DIR)
    args = parser.parse_args(argv)
    res = run_ablation(output_dir=args.output_dir, smoke=args.smoke)
    print(json.dumps(res, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
