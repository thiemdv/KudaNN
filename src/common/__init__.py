"""Frozen public interface, datasets, and backend discovery for KudaNN."""

from .cuda_build import compile_cuda_shared_lib, detect_cuda_arch, find_cuda_toolchain
from .datasets import (
    PAPER_SAMPLE_SIZES,
    PAPER_THREAD_CONFIGS,
    PAPER_THREAD_SWEEP_SIZE,
    load_iris_split,
    make_paper_synthetic_dataset,
)
from .interface import BaseKNN, PredictResult, TimingBreakdown, validate_knn_inputs
from .registry import discover_backends, get_backend, list_backends, register_backend

__all__ = [
    "BaseKNN",
    "PredictResult",
    "TimingBreakdown",
    "validate_knn_inputs",
    "PAPER_SAMPLE_SIZES",
    "PAPER_THREAD_CONFIGS",
    "PAPER_THREAD_SWEEP_SIZE",
    "load_iris_split",
    "make_paper_synthetic_dataset",
    "register_backend",
    "get_backend",
    "list_backends",
    "discover_backends",
    "find_cuda_toolchain",
    "detect_cuda_arch",
    "compile_cuda_shared_lib",
]
