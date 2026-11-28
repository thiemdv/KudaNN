"""Publication-quality Matplotlib plotting directly from saved benchmark JSON/CSV artifacts.

No numeric benchmark results are hardcoded in this module; every figure loads values
directly from saved files produced by `benchmarks.runner`.
"""

from __future__ import annotations

import os

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import argparse
import json
from pathlib import Path
from typing import Any, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

DEFAULT_RESULTS_DIR = Path(__file__).resolve().parent / "results"
DEFAULT_FIGURES_DIR = DEFAULT_RESULTS_DIR / "figures"


def _find_latest_json(results_dir: Path, prefix: str) -> Path | None:
    candidates = sorted(results_dir.glob(f"{prefix}_*.json"), key=lambda p: p.stat().st_mtime)
    if not candidates:
        return None
    return candidates[-1]


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _apply_style() -> None:
    plt.rcParams.update(
        {
            "figure.dpi": 150,
            "savefig.dpi": 300,
            "font.size": 10,
            "axes.titlesize": 11.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 10,
            "legend.fontsize": 9,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "axes.grid": True,
            "grid.alpha": 0.3,
            "grid.linestyle": "--",
        }
    )


def plot_cpu_vs_cuda_scaling(
    exp2_json: str | Path,
    output_path: str | Path,
) -> Path:
    """Generate Paper Fig. 4 reproduction: CPU vs CUDA execution time scaling."""
    _apply_style()
    payload = _load_json(Path(exp2_json))
    records = payload["records"]
    meta = payload.get("metadata", {})

    cpu_recs = sorted(
        [r for r in records if r["backend"] == "cpu"],
        key=lambda r: r["n_samples"],
    )
    cuda_recs = sorted(
        [r for r in records if r["backend"] == "cuda_baseline"],
        key=lambda r: r["n_samples"],
    )
    if not cpu_recs or not cuda_recs:
        raise ValueError(f"Expected both 'cpu' and 'cuda_baseline' records in {exp2_json}")

    n_cpu = [r["n_samples"] for r in cpu_recs]
    t_cpu = [r["timing"]["end_to_end_time_s"]["median"] for r in cpu_recs]

    n_cuda = [r["n_samples"] for r in cuda_recs]
    t_cuda_kernel = [r["timing"]["kernel_time_s"]["median"] for r in cuda_recs]
    t_cuda_e2e = [r["timing"]["end_to_end_time_s"]["median"] for r in cuda_recs]

    fig, (ax_lin, ax_log) = plt.subplots(1, 2, figsize=(12.5, 4.8))

    # Left panel: Linear scale matching Paper Fig. 4
    ax_lin.plot(n_cpu, t_cpu, marker="o", linewidth=2.0, color="#1f77b4", label="CPU Sequential (Bubble Sort)")
    ax_lin.plot(n_cuda, t_cuda_e2e, marker="s", linewidth=2.0, color="#d62728", label="CUDA Baseline (End-to-End)")
    ax_lin.plot(
        n_cuda,
        t_cuda_kernel,
        marker="^",
        linewidth=1.8,
        linestyle="--",
        color="#2ca02c",
        label="CUDA Baseline (Kernel-only)",
    )
    ax_lin.set_title("Linear Scale (Paper Fig. 4 Comparison)")
    ax_lin.set_xlabel("Dataset Size (N samples)")
    ax_lin.set_ylabel("Execution Time (s)")
    ax_lin.set_xticks(n_cpu)
    ax_lin.tick_params(axis="x", rotation=25)
    ax_lin.legend(loc="upper left")

    # Right panel: Log10 Y-scale to inspect CUDA kernel vs end-to-end separation
    ax_log.plot(n_cpu, t_cpu, marker="o", linewidth=2.0, color="#1f77b4", label="CPU Sequential (Bubble Sort)")
    ax_log.plot(n_cuda, t_cuda_e2e, marker="s", linewidth=2.0, color="#d62728", label="CUDA Baseline (End-to-End)")
    ax_log.plot(
        n_cuda,
        t_cuda_kernel,
        marker="^",
        linewidth=1.8,
        linestyle="--",
        color="#2ca02c",
        label="CUDA Baseline (Kernel-only)",
    )
    ax_log.set_yscale("log")
    ax_log.set_title("Log10 Scale (Kernel vs End-to-End)")
    ax_log.set_xlabel("Dataset Size (N samples)")
    ax_log.set_ylabel("Execution Time (s, log scale)")
    ax_log.set_xticks(n_cpu)
    ax_log.tick_params(axis="x", rotation=25)
    ax_log.legend(loc="upper left")

    gpu_label = meta.get("gpu_name", "GPU")
    tpb = meta.get("threads_per_block", 256)
    fig.suptitle(
        f"CPU vs CUDA Baseline Execution Time Scaling (tpb={tpb}, k={meta.get('k', 3)}, {gpu_label})",
        fontsize=12.5,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_acceleration_vs_size(
    exp2_json: str | Path,
    output_path: str | Path,
) -> Path:
    """Generate Paper Fig. 5 reproduction: Acceleration (T_seq / T_cuda) vs dataset size."""
    _apply_style()
    payload = _load_json(Path(exp2_json))
    records = payload["records"]
    meta = payload.get("metadata", {})

    cuda_recs = sorted(
        [r for r in records if r["backend"] == "cuda_baseline"],
        key=lambda r: r["n_samples"],
    )
    if not cuda_recs:
        raise ValueError(f"Expected 'cuda_baseline' records in {exp2_json}")

    n_vals = [r["n_samples"] for r in cuda_recs]
    acc_kernel = [r["acceleration_vs_cpu"]["kernel_median"] for r in cuda_recs]
    acc_e2e = [r["acceleration_vs_cpu"]["e2e_median"] for r in cuda_recs]

    fig, ax = plt.subplots(figsize=(7.6, 4.8))
    ax.plot(
        n_vals,
        acc_kernel,
        marker="o",
        linewidth=2.2,
        color="#2ca02c",
        label="Acceleration (Kernel-only: $T_{\\mathrm{seq}} / T_{\\mathrm{kernel}}$)",
    )
    ax.plot(
        n_vals,
        acc_e2e,
        marker="s",
        linewidth=2.0,
        linestyle="--",
        color="#ff7f0e",
        label="Acceleration (End-to-End: $T_{\\mathrm{seq}} / T_{\\mathrm{e2e}}$)",
    )

    for x_val, y_k, y_e in zip(n_vals, acc_kernel, acc_e2e):
        ax.annotate(
            f"{y_k:.1f}x",
            xy=(x_val, y_k),
            xytext=(0, 7),
            textcoords="offset points",
            ha="center",
            fontsize=8,
            color="#1b6e1b",
        )
        if abs(y_k - y_e) / max(y_k, 1e-9) > 0.08:
            ax.annotate(
                f"{y_e:.1f}x",
                xy=(x_val, y_e),
                xytext=(0, -12),
                textcoords="offset points",
                ha="center",
                fontsize=8,
                color="#b35900",
            )

    gpu_label = meta.get("gpu_name", "GPU")
    ax.set_title(f"CUDA Acceleration vs Dataset Size (Paper Fig. 5, {gpu_label})")
    ax.set_xlabel("Dataset Size (N samples)")
    ax.set_ylabel("Acceleration ($T_{\\mathrm{seq}} / T_{\\mathrm{cuda}}$)")
    ax.set_xticks(n_vals)
    ax.tick_params(axis="x", rotation=20)
    ax.set_ylim(bottom=0, top=max(acc_kernel) * 1.15 if acc_kernel else 1.0)
    ax.legend(loc="upper left")
    fig.tight_layout()

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_thread_sweep(
    exp3_json: str | Path,
    output_path: str | Path,
) -> Path:
    """Generate Paper Fig. 6 reproduction: CUDA execution time vs threads/block."""
    _apply_style()
    payload = _load_json(Path(exp3_json))
    records = sorted(payload["records"], key=lambda r: r["threads_per_block"])
    meta = payload.get("metadata", {})
    if not records:
        raise ValueError(f"No records found in {exp3_json}")

    tpbs = [r["threads_per_block"] for r in records]
    x_pos = np.arange(len(tpbs))
    kernel_med = [r["timing"]["kernel_time_s"]["median"] for r in records]
    kernel_std = [r["timing"]["kernel_time_s"]["std"] for r in records]
    e2e_med = [r["timing"]["end_to_end_time_s"]["median"] for r in records]
    e2e_std = [r["timing"]["end_to_end_time_s"]["std"] for r in records]

    best_idx = int(np.argmin(kernel_med))
    best_tpb = tpbs[best_idx]
    best_val = kernel_med[best_idx]

    fig, ax = plt.subplots(figsize=(7.6, 4.8))
    ax.errorbar(
        x_pos,
        kernel_med,
        yerr=kernel_std,
        marker="o",
        linewidth=2.2,
        capsize=4,
        color="#2ca02c",
        label="Kernel-only Time (median $\\pm$ std)",
    )
    ax.errorbar(
        x_pos,
        e2e_med,
        yerr=e2e_std,
        marker="s",
        linewidth=2.0,
        linestyle="--",
        capsize=4,
        color="#d62728",
        label="End-to-End Time (median $\\pm$ std)",
    )

    ax.scatter(
        [x_pos[best_idx]],
        [best_val],
        s=110,
        facecolors="none",
        edgecolors="#111111",
        linewidths=1.8,
        zorder=5,
        label=f"Fastest Kernel ({best_tpb} tpb: {best_val:.4f}s)",
    )

    for idx, (xp, kv, kstd, ev) in enumerate(zip(x_pos, kernel_med, kernel_std, e2e_med)):
        y_anchor = kv - kstd if idx == best_idx else kv + kstd
        ax.annotate(
            f"{kv:.4f}s",
            xy=(xp, y_anchor),
            xytext=(0, -14 if idx == best_idx else 6),
            textcoords="offset points",
            ha="center",
            fontsize=8,
            color="#1b6e1b",
        )
        if abs(ev - kv) / max(kv, 1e-9) > 0.03:
            ax.annotate(
                f"{ev:.4f}s",
                xy=(xp, ev),
                xytext=(0, 8),
                textcoords="offset points",
                ha="center",
                fontsize=8,
                color="#991b1b",
            )

    n_samples = meta.get("n_samples", records[0].get("n_samples", 7111))
    gpu_label = meta.get("gpu_name", "GPU")
    ax.set_title(f"CUDA Baseline Execution Time vs Threads/Block (N={n_samples}, Paper Fig. 6, {gpu_label})")
    ax.set_xlabel("Threads per Block")
    ax.set_ylabel("Execution Time (s)")
    ax.set_xticks(x_pos)
    ax.set_xticklabels([str(t) for t in tpbs])
    y_min_val = min(k - s for k, s in zip(kernel_med, kernel_std))
    y_max_val = max(e + s for e, s in zip(e2e_med, e2e_std))
    span = max(y_max_val - y_min_val, 1e-3)
    ax.set_ylim(y_min_val - 0.14 * span, y_max_val + 0.14 * span)
    ax.legend(loc="best")
    fig.tight_layout()

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def generate_all_figures(
    *,
    results_dir: str | Path = DEFAULT_RESULTS_DIR,
    figures_dir: str | Path | None = None,
    exp2_json: str | Path | None = None,
    exp3_json: str | Path | None = None,
) -> dict[str, str]:
    """Generate Paper Fig. 4, Fig. 5, and Fig. 6 PNG charts from saved benchmark JSON files."""
    res_dir = Path(results_dir)
    fig_dir = Path(figures_dir) if figures_dir is not None else res_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    outputs: dict[str, str] = {}

    exp2_path = Path(exp2_json) if exp2_json is not None else _find_latest_json(res_dir, "exp2_scaling")
    if exp2_path is not None and exp2_path.exists():
        outputs["exp2_source"] = str(exp2_path)
        outputs["fig4_cpu_vs_cuda_scaling"] = str(
            plot_cpu_vs_cuda_scaling(exp2_path, fig_dir / "fig4_cpu_vs_cuda_scaling.png")
        )
        outputs["fig5_acceleration_vs_size"] = str(
            plot_acceleration_vs_size(exp2_path, fig_dir / "fig5_acceleration_vs_size.png")
        )

    exp3_path = Path(exp3_json) if exp3_json is not None else _find_latest_json(res_dir, "exp3_thread_sweep")
    if exp3_path is not None and exp3_path.exists():
        outputs["exp3_source"] = str(exp3_path)
        outputs["fig6_cuda_threads_sweep"] = str(
            plot_thread_sweep(exp3_path, fig_dir / "fig6_cuda_threads_sweep.png")
        )

    if not outputs:
        raise FileNotFoundError(
            f"No saved 'exp2_scaling_*.json' or 'exp3_thread_sweep_*.json' artifacts found in {res_dir}."
        )

    return outputs


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate Matplotlib figures from saved KudaNN benchmark JSON/CSV artifacts."
    )
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=DEFAULT_RESULTS_DIR,
        help=f"Directory containing saved JSON artifacts (default: {DEFAULT_RESULTS_DIR}).",
    )
    parser.add_argument(
        "--figures-dir",
        type=Path,
        default=None,
        help="Output directory for PNG charts (default: <results-dir>/figures).",
    )
    parser.add_argument("--exp2-json", type=Path, default=None, help="Explicit exp2_scaling_*.json path.")
    parser.add_argument("--exp3-json", type=Path, default=None, help="Explicit exp3_thread_sweep_*.json path.")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    outputs = generate_all_figures(
        results_dir=args.results_dir,
        figures_dir=args.figures_dir,
        exp2_json=args.exp2_json,
        exp3_json=args.exp3_json,
    )
    print(json.dumps(outputs, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
