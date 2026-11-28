"""Reusable benchmarking and plotting package for KudaNN."""

from __future__ import annotations

from typing import Any

_RUNNER_EXPORTS = {
    "benchmark_backend",
    "benchmark_sklearn_reference",
    "collect_system_metadata",
    "compute_timing_stats",
    "run_all_experiments",
    "run_experiment_1_iris",
    "run_experiment_2_scaling",
    "run_experiment_3_thread_sweep",
}

_PLOTS_EXPORTS = {
    "generate_all_figures",
    "plot_acceleration_vs_size",
    "plot_cpu_vs_cuda_scaling",
    "plot_thread_sweep",
}

__all__ = sorted(_RUNNER_EXPORTS | _PLOTS_EXPORTS)


def __getattr__(name: str) -> Any:
    if name in _RUNNER_EXPORTS:
        from benchmarks import runner

        return getattr(runner, name)
    if name in _PLOTS_EXPORTS:
        from benchmarks import plots

        return getattr(plots, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
