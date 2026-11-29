"""Stage 3C Optimization Benchmark Suite for KudaNN.

Evaluates all 4 CUDA optimization variants (v1..v4) alongside `sklearn (brute)`
and `cpu (sort_algo="partial_sort")`, cross-referencing saved Stage 2 artifacts
for `cpu (bubble)` and `cuda_baseline` without re-running slow Bubble Sort.

Generates structured JSON/CSV outputs for 4 experimental regimes plus real
`nvcc --ptxas-options=-v` kernel resource reports and GPU hardware properties.
"""

from __future__ import annotations

import argparse
import csv
import ctypes
import json
import os
import re
import shutil
import subprocess
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from benchmarks.runner import (
    DEFAULT_RESULTS_DIR,
    collect_system_metadata,
    compute_timing_stats,
)
from sklearn.neighbors import KNeighborsClassifier
from src.common import (
    PAPER_SAMPLE_SIZES,
    find_cuda_toolchain,
    get_backend,
    load_iris_split,
    make_paper_synthetic_dataset,
)
from src.common.cuda_build import _resolve_lib_flag

REPO_ROOT = Path(__file__).resolve().parent.parent
STAGE2_EXP1_JSON = DEFAULT_RESULTS_DIR / "exp1_iris_20261128_081754.json"
STAGE2_EXP2_JSON = DEFAULT_RESULTS_DIR / "exp2_scaling_20261128_081754.json"

OPT_BACKENDS: tuple[tuple[str, str, dict[str, Any]], ...] = (
    ("cpu", "cpu (partial_sort)", {"sort_algo": "partial_sort"}),
    ("cuda_opt_v1_no_malloc_topk", "cuda_opt_v1", {}),
    ("cuda_opt_v2_shared_mem_tiling", "cuda_opt_v2", {}),
    ("cuda_opt_v3_2d_parallel_distance", "cuda_opt_v3", {}),
    ("cuda_opt_v4_gemm_distance", "cuda_opt_v4", {}),
)

PTXAS_TARGETS: tuple[tuple[str, Path, bool], ...] = (
    ("cuda_baseline", REPO_ROOT / "src" / "cuda_baseline" / "knn.cu", False),
    ("cuda_opt_v1_no_malloc_topk", REPO_ROOT / "src" / "cuda_opt" / "v1_no_malloc_topk" / "knn.cu", False),
    ("cuda_opt_v2_shared_mem_tiling", REPO_ROOT / "src" / "cuda_opt" / "v2_shared_mem_tiling" / "knn.cu", False),
    ("cuda_opt_v3_2d_parallel_distance", REPO_ROOT / "src" / "cuda_opt" / "v3_2d_parallel_distance" / "knn.cu", False),
    ("cuda_opt_v4_gemm_distance", REPO_ROOT / "src" / "cuda_opt" / "v4_gemm_distance" / "knn.cu", True),
)

REGIME_A_SIZES: tuple[int, ...] = PAPER_SAMPLE_SIZES
REGIME_B_DIMS: tuple[int, ...] = (5, 16, 32, 64, 128)
REGIME_C_KS: tuple[int, ...] = (1, 3, 7, 15, 31, 63)
REGIME_D_SIZES: tuple[int, ...] = (11648, 25000, 50000)

SMOKE_REGIME_A_SIZES: tuple[int, ...] = (120, 300)
SMOKE_REGIME_B_DIMS: tuple[int, ...] = (5, 16)
SMOKE_REGIME_B_N: int = 300
SMOKE_REGIME_C_KS: tuple[int, ...] = (1, 7)
SMOKE_REGIME_C_N: int = 300
SMOKE_REGIME_D_SIZES: tuple[int, ...] = (300, 600)

OPT_CSV_FIELDNAMES: tuple[str, ...] = (
    "regime",
    "dataset",
    "source",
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
    "kernel_iqr_s",
    "kernel_min_s",
    "kernel_max_s",
    "h2d_median_s",
    "h2d_mean_s",
    "h2d_std_s",
    "h2d_min_s",
    "h2d_max_s",
    "d2h_median_s",
    "d2h_mean_s",
    "d2h_std_s",
    "d2h_min_s",
    "d2h_max_s",
    "e2e_median_s",
    "e2e_mean_s",
    "e2e_std_s",
    "e2e_iqr_s",
    "e2e_min_s",
    "e2e_max_s",
    "wall_e2e_median_s",
    "wall_e2e_mean_s",
    "wall_e2e_std_s",
    "wall_e2e_iqr_s",
    "wall_e2e_min_s",
    "wall_e2e_max_s",
    "speedup_vs_cuda_baseline_kernel_median",
    "speedup_vs_cuda_baseline_kernel_mean",
    "speedup_vs_cuda_baseline_e2e_median",
    "speedup_vs_cuda_baseline_e2e_mean",
    "speedup_vs_sklearn_kernel_median",
    "speedup_vs_sklearn_e2e_median",
    "speedup_vs_sklearn_wall_e2e_median",
    "speedup_vs_sklearn_mt_e2e_median",
    "speedup_vs_sklearn_mt_wall_e2e_median",
    "speedup_vs_cpu_partial_kernel_median",
    "speedup_vs_cpu_partial_e2e_median",
    "estimated_peak_vram_mb",
    "unbatched_dist_matrix_mb",
    "cuda_free_vram_mb",
    "v4_batch_size",
    "v4_num_batches",
    "vram_safe",
    "gpu_name",
    "cuda_arch",
    "seed",
    "timestamp_utc",
)

_CUDART_CACHE: ctypes.CDLL | None = None


def _load_cudart() -> ctypes.CDLL | None:
    global _CUDART_CACHE
    if _CUDART_CACHE is not None:
        return _CUDART_CACHE
    try:
        tc = find_cuda_toolchain()
        lib_dirs: list[str] = tc["lib_dirs"]  # type: ignore[assignment]
        for d in lib_dirs:
            for cand in sorted(Path(d).glob("libcudart.so*")):
                try:
                    lib = ctypes.CDLL(str(cand))
                    lib.cudaMemGetInfo.argtypes = [
                        ctypes.POINTER(ctypes.c_size_t),
                        ctypes.POINTER(ctypes.c_size_t),
                    ]
                    lib.cudaMemGetInfo.restype = ctypes.c_int
                    _CUDART_CACHE = lib
                    return lib
                except OSError:
                    continue
    except Exception:
        return None
    return None


def query_cuda_mem_info() -> dict[str, Any]:
    """Query real device free/total VRAM via libcudart cudaMemGetInfo."""
    lib = _load_cudart()
    if lib is not None:
        free_b = ctypes.c_size_t(0)
        total_b = ctypes.c_size_t(0)
        rc = lib.cudaMemGetInfo(ctypes.byref(free_b), ctypes.byref(total_b))
        if rc == 0:
            return {
                "free_bytes": int(free_b.value),
                "total_bytes": int(total_b.value),
                "free_mb": float(free_b.value) / (1024.0 * 1024.0),
                "total_mb": float(total_b.value) / (1024.0 * 1024.0),
            }
    return {
        "free_bytes": None,
        "total_bytes": None,
        "free_mb": None,
        "total_mb": None,
    }


def collect_gpu_hardware_properties() -> dict[str, Any]:
    """Compile and run a tiny temporary CUDA probe in /tmp to query real GPU properties."""
    props: dict[str, Any] = {}
    probe_src = r"""
#include <cuda_runtime.h>
#include <cstdio>
int main() {
    int dev = 0;
    cudaDeviceProp p{};
    if (cudaGetDeviceProperties(&p, dev) != cudaSuccess) return 1;
    size_t free_b = 0, total_b = 0;
    cudaMemGetInfo(&free_b, &total_b);
    int mem_clk_khz = 0, sm_clk_khz = 0;
    cudaDeviceGetAttribute(&mem_clk_khz, cudaDevAttrMemoryClockRate, dev);
    cudaDeviceGetAttribute(&sm_clk_khz, cudaDevAttrClockRate, dev);
    printf(
        "{\"device_name\":\"%s\",\"compute_capability\":\"%d.%d\",\"sm_count\":%d,"
        "\"l2_cache_bytes\":%d,\"memory_bus_width_bits\":%d,\"memory_clock_khz\":%d,"
        "\"gpu_clock_khz\":%d,\"total_global_mem_bytes\":%zu,\"free_global_mem_bytes\":%zu,"
        "\"shared_mem_per_block_bytes\":%zu,\"shared_mem_per_sm_bytes\":%zu,"
        "\"regs_per_block\":%d,\"regs_per_sm\":%d,\"max_threads_per_block\":%d,"
        "\"max_threads_per_sm\":%d,\"warp_size\":%d}\n",
        p.name, p.major, p.minor, p.multiProcessorCount, p.l2CacheSize,
        p.memoryBusWidth, mem_clk_khz, sm_clk_khz, p.totalGlobalMem, free_b,
        p.sharedMemPerBlock, p.sharedMemPerMultiprocessor, p.regsPerBlock,
        p.regsPerMultiprocessor, p.maxThreadsPerBlock,
        p.maxThreadsPerMultiProcessor, p.warpSize
    );
    return 0;
}
"""
    try:
        tc = find_cuda_toolchain()
        lib_dirs: list[str] = tc["lib_dirs"]  # type: ignore[assignment]
        env = os.environ.copy()
        bin_dirs: list[str] = tc["bin_dirs"]  # type: ignore[assignment]
        if bin_dirs:
            env["PATH"] = os.pathsep.join(bin_dirs + [env.get("PATH", "")])

        with tempfile.TemporaryDirectory(prefix="kudann_gpu_probe_", dir="/tmp") as td:
            cu_path = Path(td) / "probe.cu"
            exe_path = Path(td) / "probe"
            cu_path.write_text(probe_src, encoding="utf-8")
            cmd = [str(tc["nvcc"]), "-O2", str(cu_path), "-o", str(exe_path)]
            for inc in tc["include_dirs"]:  # type: ignore[union-attr]
                cmd.append(f"-I{inc}")
            for ld in lib_dirs:
                cmd.extend([f"-L{ld}", "-Xlinker", f"-rpath,{ld}"])
            cmd.append(_resolve_lib_flag(lib_dirs, "cudart"))
            comp = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=30)
            if comp.returncode == 0:
                run = subprocess.run([str(exe_path)], env=env, capture_output=True, text=True, timeout=15)
                if run.returncode == 0 and run.stdout.strip():
                    props = json.loads(run.stdout.strip())
    except Exception as exc:
        props = {"probe_error": str(exc)}

    try:
        smi = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=name,driver_version,memory.total,clocks.max.mem,clocks.max.sm",
                "--format=csv,noheader",
            ],
            capture_output=True,
            text=True,
            timeout=10,
        )
        if smi.returncode == 0 and smi.stdout.strip():
            parts = [p.strip() for p in smi.stdout.splitlines()[0].split(",")]
            if len(parts) >= 5:
                props["nvidia_smi_max_mem_clock"] = parts[3]
                props["nvidia_smi_max_sm_clock"] = parts[4]
    except Exception:
        pass

    if "l2_cache_bytes" in props:
        props["l2_cache_mb"] = round(props["l2_cache_bytes"] / (1024.0 * 1024.0), 2)
    if "total_global_mem_bytes" in props:
        props["total_global_mem_mib"] = round(props["total_global_mem_bytes"] / (1024.0 * 1024.0), 2)
    if "memory_bus_width_bits" in props and "memory_clock_khz" in props:
        # GDDR6 effective double data rate: 2 * mem_clk * (bus_width / 8)
        bw_gbs = (2.0 * props["memory_clock_khz"] * 1e3 * (props["memory_bus_width_bits"] / 8.0)) / 1e9
        props["theoretical_mem_bandwidth_gbs"] = round(bw_gbs, 2)

    return props


def collect_opt_metadata(
    *,
    regime: str,
    seed: int = 42,
    k: int = 3,
    n_features: int | None = None,
    n_classes: int | None = None,
    gpu_props: dict[str, Any] | None = None,
) -> dict[str, Any]:
    meta = collect_system_metadata(
        seed=seed, k=k, n_features=n_features, n_classes=n_classes
    )
    meta["regime"] = regime
    meta["gpu_properties"] = gpu_props if gpu_props is not None else collect_gpu_hardware_properties()
    return meta


def _demangle_cpp(name: str, cppfilt_bin: str | None) -> str:
    if not cppfilt_bin:
        return name
    try:
        proc = subprocess.run([cppfilt_bin, name], capture_output=True, text=True, timeout=5)
        if proc.returncode == 0 and proc.stdout.strip():
            return proc.stdout.strip()
    except Exception:
        pass
    return name


def parse_ptxas_stderr(stderr_text: str, *, arch: str = "sm_89") -> dict[str, Any]:
    """Parse `nvcc --ptxas-options=-v` stderr into structured per-kernel resource dicts."""
    cppfilt_bin = shutil.which("c++filt")
    kernels: list[dict[str, Any]] = []
    current: dict[str, Any] | None = None
    global_gmem_bytes = 0
    global_cmem: dict[str, int] = {}

    entry_re = re.compile(r"Compiling entry function '([^']+)' for '([^']+)'")
    func_props_re = re.compile(r"Function properties for (\S+)")
    stack_spill_re = re.compile(
        r"(\d+)\s+bytes stack frame,\s+(\d+)\s+bytes spill stores,\s+(\d+)\s+bytes spill loads"
    )
    used_re = re.compile(r"Used\s+(\d+)\s+registers,\s+used\s+(\d+)\s+barriers")
    cum_stack_re = re.compile(r"(\d+)\s+bytes cumulative stack size")
    smem_re = re.compile(r"(\d+)\s+bytes smem")
    cmem_re = re.compile(r"(\d+)\s+bytes\s+(cmem\[\d+\])")
    gmem_re = re.compile(r"(\d+)\s+bytes gmem")
    ctime_re = re.compile(r"Compile time\s*=\s*([0-9.]+)\s*ms")

    for raw_line in stderr_text.splitlines():
        line = raw_line.strip()
        if not line:
            continue

        m_entry = entry_re.search(line)
        if m_entry:
            if current is not None:
                kernels.append(current)
            mangled = m_entry.group(1)
            current = {
                "mangled_name": mangled,
                "demangled_name": _demangle_cpp(mangled, cppfilt_bin),
                "arch": m_entry.group(2),
                "registers": 0,
                "barriers": 0,
                "stack_frame_bytes": 0,
                "cumulative_stack_bytes": 0,
                "spill_stores_bytes": 0,
                "spill_loads_bytes": 0,
                "smem_bytes": 0,
                "cmem_bytes": {},
                "compile_time_ms": None,
            }
            continue

        if current is None:
            m_g = gmem_re.search(line)
            if m_g:
                global_gmem_bytes = int(m_g.group(1))
            for val_s, bank in cmem_re.findall(line):
                global_cmem[bank] = int(val_s)
            continue

        if func_props_re.search(line):
            continue

        m_ss = stack_spill_re.search(line)
        if m_ss:
            current["stack_frame_bytes"] = int(m_ss.group(1))
            current["spill_stores_bytes"] = int(m_ss.group(2))
            current["spill_loads_bytes"] = int(m_ss.group(3))
            continue

        m_used = used_re.search(line)
        if m_used:
            current["registers"] = int(m_used.group(1))
            current["barriers"] = int(m_used.group(2))
            m_cum = cum_stack_re.search(line)
            if m_cum:
                current["cumulative_stack_bytes"] = int(m_cum.group(1))
            m_sm = smem_re.search(line)
            if m_sm:
                current["smem_bytes"] = int(m_sm.group(1))
            for val_s, bank in cmem_re.findall(line):
                current["cmem_bytes"][bank] = int(val_s)
            continue

        m_ct = ctime_re.search(line)
        if m_ct:
            current["compile_time_ms"] = float(m_ct.group(1))
            continue

    if current is not None:
        kernels.append(current)

    summary = {
        "kernel_count": len(kernels),
        "max_registers": max((k["registers"] for k in kernels), default=0),
        "min_registers": min((k["registers"] for k in kernels), default=0),
        "max_stack_frame_bytes": max((k["stack_frame_bytes"] for k in kernels), default=0),
        "max_spill_stores_bytes": max((k["spill_stores_bytes"] for k in kernels), default=0),
        "max_spill_loads_bytes": max((k["spill_loads_bytes"] for k in kernels), default=0),
        "any_spills": any(
            k["spill_stores_bytes"] > 0 or k["spill_loads_bytes"] > 0 for k in kernels
        ),
        "max_smem_bytes": max((k["smem_bytes"] for k in kernels), default=0),
        "global_gmem_bytes": global_gmem_bytes,
        "global_cmem_bytes": global_cmem,
        "arch": arch,
    }
    return {"kernels": kernels, "summary": summary}


def capture_ptxas_resources(
    *,
    output_dir: Path = DEFAULT_RESULTS_DIR,
    arch: str | None = None,
    gpu_props: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Compile baseline + v1..v4 into /tmp with `--ptxas-options=-v` and save JSON."""
    tc = find_cuda_toolchain()
    target_arch = arch or os.environ.get("KUDANN_CUDA_ARCH", "sm_89")
    lib_dirs: list[str] = tc["lib_dirs"]  # type: ignore[assignment]
    env = os.environ.copy()
    bin_dirs: list[str] = tc["bin_dirs"]  # type: ignore[assignment]
    if bin_dirs:
        env["PATH"] = os.pathsep.join(bin_dirs + [env.get("PATH", "")])

    variants: dict[str, Any] = {}
    with tempfile.TemporaryDirectory(prefix="kudann_ptxas_", dir="/tmp") as td:
        td_path = Path(td)
        for backend_name, cu_path, link_cublas in PTXAS_TARGETS:
            out_so = td_path / f"{backend_name}.so"
            cmd: list[str] = [
                str(tc["nvcc"]),
                "-O3",
                f"-arch={target_arch}",
                "--ptxas-options=-v",
                "--shared",
                "-Xcompiler",
                "-fPIC",
            ]
            for inc in tc["include_dirs"]:  # type: ignore[union-attr]
                cmd.append(f"-I{inc}")
            for ld in lib_dirs:
                cmd.extend([f"-L{ld}", "-Xlinker", f"-rpath,{ld}"])
            cmd.extend([str(cu_path), "-o", str(out_so), _resolve_lib_flag(lib_dirs, "cudart")])
            if link_cublas:
                cmd.append(_resolve_lib_flag(lib_dirs, "cublas"))

            proc = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=60)
            if proc.returncode != 0:
                raise RuntimeError(
                    f"ptxas capture failed for {backend_name} (exit {proc.returncode}):\n"
                    f"STDERR:\n{proc.stderr}\nSTDOUT:\n{proc.stdout}"
                )

            parsed = parse_ptxas_stderr(proc.stderr, arch=target_arch)
            variants[backend_name] = {
                "backend": backend_name,
                "source_file": str(cu_path.relative_to(REPO_ROOT)),
                "arch": target_arch,
                "link_cublas": link_cublas,
                "kernels": parsed["kernels"],
                "summary": parsed["summary"],
                "raw_ptxas_stderr": proc.stderr.strip(),
            }
            s = parsed["summary"]
            print(
                f"[PTXAS] {backend_name}: kernels={s['kernel_count']} "
                f"regs=[{s['min_registers']}..{s['max_registers']}] "
                f"max_stack={s['max_stack_frame_bytes']}B "
                f"max_smem={s['max_smem_bytes']}B spills={s['any_spills']}",
                flush=True,
            )

    meta = collect_opt_metadata(regime="ptxas_resources", gpu_props=gpu_props)
    payload = {
        "experiment": "opt_ptxas_resources",
        "metadata": meta,
        "variants": variants,
    }
    out_path = Path(output_dir) / "opt_ptxas_resources.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(".json.tmp")
    tmp_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    tmp_path.replace(out_path)
    return {"json_path": str(out_path), "payload": payload}


def _load_stage2_references() -> dict[tuple[str, int, int, int, int, str], dict[str, Any]]:
    """Load saved Stage 2 records for `cpu` (bubble) and `cuda_baseline`."""
    refs: dict[tuple[str, int, int, int, int, str], dict[str, Any]] = {}

    if STAGE2_EXP1_JSON.is_file():
        p1 = json.loads(STAGE2_EXP1_JSON.read_text(encoding="utf-8"))
        m1 = p1.get("metadata", {})
        tpb = int(m1.get("threads_per_block", 256))
        for rec in p1.get("records", []):
            if rec["backend"] in ("cpu", "cuda_baseline"):
                rec_copy = dict(rec)
                rec_copy["dataset"] = "iris"
                rec_copy["n_samples"] = int(rec["n_train"]) + int(rec["n_test"])
                rec_copy["source"] = "stage2_reference"
                rec_copy["reference_file"] = str(STAGE2_EXP1_JSON.relative_to(REPO_ROOT))
                if rec["backend"] == "cpu":
                    rec_copy["label"] = "cpu (bubble, Stage 2)"
                else:
                    rec_copy["label"] = "cuda_baseline (Stage 2)"
                key = (
                    "iris",
                    int(rec_copy["n_samples"]),
                    int(rec["n_features"]),
                    int(rec["k"]),
                    tpb,
                    str(rec["backend"]),
                )
                refs[key] = rec_copy

    if STAGE2_EXP2_JSON.is_file():
        p2 = json.loads(STAGE2_EXP2_JSON.read_text(encoding="utf-8"))
        m2 = p2.get("metadata", {})
        tpb = int(m2.get("threads_per_block", 256))
        for rec in p2.get("records", []):
            if rec["backend"] in ("cpu", "cuda_baseline"):
                rec_copy = dict(rec)
                n_s = int(rec["n_samples"])
                rec_copy["dataset"] = f"synthetic_{n_s}"
                rec_copy["source"] = "stage2_reference"
                rec_copy["reference_file"] = str(STAGE2_EXP2_JSON.relative_to(REPO_ROOT))
                if rec["backend"] == "cpu":
                    rec_copy["label"] = "cpu (bubble, Stage 2)"
                else:
                    rec_copy["label"] = "cuda_baseline (Stage 2)"
                key = (
                    f"synthetic_{n_s}",
                    n_s,
                    int(rec["n_features"]),
                    int(rec["k"]),
                    tpb,
                    str(rec["backend"]),
                )
                refs[key] = rec_copy

    return refs


def _safe_ratio(numerator: float | None, denominator: float | None) -> float | None:
    if numerator is None or denominator is None or denominator <= 0.0:
        return None
    return float(numerator / denominator)


def _compute_speedups(
    rec: dict[str, Any],
    *,
    baseline_rec: dict[str, Any] | None,
    sklearn_rec: dict[str, Any] | None,
    sklearn_mt_rec: dict[str, Any] | None,
    cpu_partial_rec: dict[str, Any] | None,
) -> None:
    t = rec["timing"]
    k_med = t["kernel_time_s"]["median"]
    k_mean = t["kernel_time_s"]["mean"]
    e_med = t["end_to_end_time_s"]["median"]
    e_mean = t["end_to_end_time_s"]["mean"]
    w_med = (t.get("wall_e2e_time_s") or t["end_to_end_time_s"])["median"]

    if baseline_rec is not None:
        bt = baseline_rec["timing"]
        rec["speedup_vs_cuda_baseline"] = {
            "kernel_median": _safe_ratio(bt["kernel_time_s"]["median"], k_med),
            "kernel_mean": _safe_ratio(bt["kernel_time_s"]["mean"], k_mean),
            "e2e_median": _safe_ratio(bt["end_to_end_time_s"]["median"], e_med),
            "e2e_mean": _safe_ratio(bt["end_to_end_time_s"]["mean"], e_mean),
        }
    else:
        rec["speedup_vs_cuda_baseline"] = None

    if sklearn_rec is not None:
        st = sklearn_rec["timing"]
        sw_med = (st.get("wall_e2e_time_s") or st["end_to_end_time_s"])["median"]
        rec["speedup_vs_sklearn"] = {
            "kernel_median": _safe_ratio(st["end_to_end_time_s"]["median"], k_med),
            "kernel_mean": _safe_ratio(st["end_to_end_time_s"]["mean"], k_mean),
            "e2e_median": _safe_ratio(st["end_to_end_time_s"]["median"], e_med),
            "e2e_mean": _safe_ratio(st["end_to_end_time_s"]["mean"], e_mean),
            "wall_e2e_median": _safe_ratio(sw_med, w_med),
        }
    else:
        rec["speedup_vs_sklearn"] = None

    if sklearn_mt_rec is not None:
        smt = sklearn_mt_rec["timing"]
        smw_med = (smt.get("wall_e2e_time_s") or smt["end_to_end_time_s"])["median"]
        rec["speedup_vs_sklearn_mt"] = {
            "kernel_median": _safe_ratio(smt["end_to_end_time_s"]["median"], k_med),
            "e2e_median": _safe_ratio(smt["end_to_end_time_s"]["median"], e_med),
            "wall_e2e_median": _safe_ratio(smw_med, w_med),
        }
    else:
        rec["speedup_vs_sklearn_mt"] = None

    if cpu_partial_rec is not None:
        ct = cpu_partial_rec["timing"]
        rec["speedup_vs_cpu_partial"] = {
            "kernel_median": _safe_ratio(ct["kernel_time_s"]["median"], k_med),
            "kernel_mean": _safe_ratio(ct["kernel_time_s"]["mean"], k_mean),
            "e2e_median": _safe_ratio(ct["end_to_end_time_s"]["median"], e_med),
            "e2e_mean": _safe_ratio(ct["end_to_end_time_s"]["mean"], e_mean),
        }
    else:
        rec["speedup_vs_cpu_partial"] = None


def _estimate_vram_safety(
    backend_name: str,
    *,
    n_train: int,
    n_test: int,
    n_features: int,
    n_classes: int,
    k: int,
    backend_metadata: dict[str, Any],
    free_mem_bytes: int | None,
    total_mem_bytes: int | None,
) -> dict[str, Any]:
    """Compute analytical VRAM footprint and safety flags against 6 GiB RTX 4050."""
    unbatched_dist_bytes = n_test * n_train * 4
    base_io_bytes = (n_train * n_features * 4) + (n_train * 4) + (n_test * n_features * 4) + (n_test * 4)

    if backend_name in ("sklearn_brute", "sklearn_brute_mt", "cpu"):
        est_bytes = 0
    elif backend_name == "cuda_opt_v1_no_malloc_topk":
        scratch = (n_test * k * 8) if k > 32 else 0
        est_bytes = base_io_bytes + scratch
    elif backend_name == "cuda_opt_v2_shared_mem_tiling":
        # Stores transposed X_train + y_train + X_test + y_pred + optional scratch
        scratch = (n_test * k * 8 + n_test * n_classes * 4) if k > 32 else 0
        est_bytes = base_io_bytes + scratch
    elif backend_name == "cuda_opt_v3_2d_parallel_distance":
        est_bytes = base_io_bytes
    elif backend_name == "cuda_opt_v4_gemm_distance":
        batch_cap = int(backend_metadata.get("batch_size") or n_test)
        train_norms = n_train * 4
        batch_bufs = batch_cap * (n_train * 4 + n_features * 4 + 4 + 4)
        est_bytes = (n_train * n_features * 4) + (n_train * 4) + train_norms + batch_bufs
    else:
        est_bytes = base_io_bytes

    cap_6gib = 6 * 1024 * 1024 * 1024
    limit_bytes = free_mem_bytes if free_mem_bytes is not None else cap_6gib
    vram_safe = est_bytes < int(0.85 * limit_bytes)

    return {
        "estimated_peak_vram_bytes": int(est_bytes),
        "estimated_peak_vram_mb": round(est_bytes / (1024.0 * 1024.0), 3),
        "unbatched_dist_matrix_bytes": int(unbatched_dist_bytes),
        "unbatched_dist_matrix_mb": round(unbatched_dist_bytes / (1024.0 * 1024.0), 3),
        "cuda_free_vram_bytes": free_mem_bytes,
        "cuda_free_vram_mb": round(free_mem_bytes / (1024.0 * 1024.0), 2) if free_mem_bytes is not None else None,
        "cuda_total_vram_bytes": total_mem_bytes,
        "cuda_total_vram_mb": round(total_mem_bytes / (1024.0 * 1024.0), 2) if total_mem_bytes is not None else None,
        "v4_batch_size": backend_metadata.get("batch_size"),
        "v4_num_batches": backend_metadata.get("num_batches"),
        "vram_safe_under_6gib": bool(vram_safe),
    }


def _record_to_opt_csv_row(
    rec: dict[str, Any],
    *,
    regime: str,
    metadata: dict[str, Any],
) -> dict[str, Any]:
    timing = rec["timing"]
    sp_base = rec.get("speedup_vs_cuda_baseline") or {}
    sp_sk = rec.get("speedup_vs_sklearn") or {}
    sp_sk_mt = rec.get("speedup_vs_sklearn_mt") or {}
    sp_cpu = rec.get("speedup_vs_cpu_partial") or {}
    vram = rec.get("vram_safety") or {}
    wall_t = timing.get("wall_e2e_time_s") or timing["end_to_end_time_s"]

    def _fmt_opt(val: Any, fmt: str = ".6f") -> str:
        if val is None:
            return ""
        return format(val, fmt)

    return {
        "regime": regime,
        "dataset": rec.get("dataset", ""),
        "source": rec.get("source", "measured"),
        "backend": rec["backend"],
        "label": rec.get("label", rec["backend"]),
        "n_samples": rec.get("n_samples", int(rec["n_train"]) + int(rec["n_test"])),
        "n_train": rec["n_train"],
        "n_test": rec["n_test"],
        "n_features": rec["n_features"],
        "n_classes": rec["n_classes"],
        "k": rec["k"],
        "metric": rec.get("metric", "euclidean"),
        "threads_per_block": rec["threads_per_block"],
        "blocks": rec["blocks"],
        "sort_algo": rec.get("sort_algo", ""),
        "warmup_runs": rec["warmup_runs"],
        "repeats": rec["repeats"],
        "accuracy": _fmt_opt(rec.get("accuracy"), ".6f"),
        "parity_vs_sklearn": "" if rec.get("parity_vs_sklearn") is None else rec["parity_vs_sklearn"],
        "mismatches_vs_sklearn": "" if rec.get("mismatches_vs_sklearn") is None else rec["mismatches_vs_sklearn"],
        "parity_vs_cpu": "" if rec.get("parity_vs_cpu") is None else rec["parity_vs_cpu"],
        "mismatches_vs_cpu": "" if rec.get("mismatches_vs_cpu") is None else rec["mismatches_vs_cpu"],
        "fit_time_s": f"{rec['fit_time_s']:.9f}",
        "kernel_median_s": f"{timing['kernel_time_s']['median']:.9f}",
        "kernel_mean_s": f"{timing['kernel_time_s']['mean']:.9f}",
        "kernel_std_s": f"{timing['kernel_time_s']['std']:.9f}",
        "kernel_iqr_s": f"{timing['kernel_time_s'].get('iqr', 0.0):.9f}",
        "kernel_min_s": f"{timing['kernel_time_s']['min']:.9f}",
        "kernel_max_s": f"{timing['kernel_time_s']['max']:.9f}",
        "h2d_median_s": f"{timing['h2d_time_s']['median']:.9f}",
        "h2d_mean_s": f"{timing['h2d_time_s']['mean']:.9f}",
        "h2d_std_s": f"{timing['h2d_time_s']['std']:.9f}",
        "h2d_min_s": f"{timing['h2d_time_s']['min']:.9f}",
        "h2d_max_s": f"{timing['h2d_time_s']['max']:.9f}",
        "d2h_median_s": f"{timing['d2h_time_s']['median']:.9f}",
        "d2h_mean_s": f"{timing['d2h_time_s']['mean']:.9f}",
        "d2h_std_s": f"{timing['d2h_time_s']['std']:.9f}",
        "d2h_min_s": f"{timing['d2h_time_s']['min']:.9f}",
        "d2h_max_s": f"{timing['d2h_time_s']['max']:.9f}",
        "e2e_median_s": f"{timing['end_to_end_time_s']['median']:.9f}",
        "e2e_mean_s": f"{timing['end_to_end_time_s']['mean']:.9f}",
        "e2e_std_s": f"{timing['end_to_end_time_s']['std']:.9f}",
        "e2e_iqr_s": f"{timing['end_to_end_time_s'].get('iqr', 0.0):.9f}",
        "e2e_min_s": f"{timing['end_to_end_time_s']['min']:.9f}",
        "e2e_max_s": f"{timing['end_to_end_time_s']['max']:.9f}",
        "wall_e2e_median_s": f"{wall_t['median']:.9f}",
        "wall_e2e_mean_s": f"{wall_t['mean']:.9f}",
        "wall_e2e_std_s": f"{wall_t['std']:.9f}",
        "wall_e2e_iqr_s": f"{wall_t.get('iqr', 0.0):.9f}",
        "wall_e2e_min_s": f"{wall_t['min']:.9f}",
        "wall_e2e_max_s": f"{wall_t['max']:.9f}",
        "speedup_vs_cuda_baseline_kernel_median": _fmt_opt(sp_base.get("kernel_median"), ".4f"),
        "speedup_vs_cuda_baseline_kernel_mean": _fmt_opt(sp_base.get("kernel_mean"), ".4f"),
        "speedup_vs_cuda_baseline_e2e_median": _fmt_opt(sp_base.get("e2e_median"), ".4f"),
        "speedup_vs_cuda_baseline_e2e_mean": _fmt_opt(sp_base.get("e2e_mean"), ".4f"),
        "speedup_vs_sklearn_kernel_median": _fmt_opt(sp_sk.get("kernel_median"), ".4f"),
        "speedup_vs_sklearn_e2e_median": _fmt_opt(sp_sk.get("e2e_median"), ".4f"),
        "speedup_vs_sklearn_wall_e2e_median": _fmt_opt(sp_sk.get("wall_e2e_median"), ".4f"),
        "speedup_vs_sklearn_mt_e2e_median": _fmt_opt(sp_sk_mt.get("e2e_median"), ".4f"),
        "speedup_vs_sklearn_mt_wall_e2e_median": _fmt_opt(sp_sk_mt.get("wall_e2e_median"), ".4f"),
        "speedup_vs_cpu_partial_kernel_median": _fmt_opt(sp_cpu.get("kernel_median"), ".4f"),
        "speedup_vs_cpu_partial_e2e_median": _fmt_opt(sp_cpu.get("e2e_median"), ".4f"),
        "estimated_peak_vram_mb": _fmt_opt(vram.get("estimated_peak_vram_mb"), ".3f"),
        "unbatched_dist_matrix_mb": _fmt_opt(vram.get("unbatched_dist_matrix_mb"), ".3f"),
        "cuda_free_vram_mb": _fmt_opt(vram.get("cuda_free_vram_mb"), ".2f"),
        "v4_batch_size": "" if vram.get("v4_batch_size") is None else vram["v4_batch_size"],
        "v4_num_batches": "" if vram.get("v4_num_batches") is None else vram["v4_num_batches"],
        "vram_safe": "" if "vram_safe_under_6gib" not in vram else vram["vram_safe_under_6gib"],
        "gpu_name": metadata.get("gpu_name", ""),
        "cuda_arch": metadata.get("cuda_arch", ""),
        "seed": metadata.get("seed", ""),
        "timestamp_utc": metadata.get("timestamp_utc", ""),
    }


def _flush_opt_results(
    json_path: Path,
    csv_path: Path,
    payload: dict[str, Any],
    csv_rows: list[dict[str, Any]],
) -> None:
    json_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_json = json_path.with_suffix(".json.tmp")
    tmp_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    tmp_json.replace(json_path)

    tmp_csv = csv_path.with_suffix(".csv.tmp")
    with tmp_csv.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=OPT_CSV_FIELDNAMES)
        writer.writeheader()
        writer.writerows(csv_rows)
        fh.flush()
    tmp_csv.replace(csv_path)


def _evaluate_dataset_point(
    *,
    regime: str,
    dataset_name: str,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    k: int,
    threads_per_block: int,
    warmup_runs: int,
    repeats: int,
    stage2_refs: dict[tuple[str, int, int, int, int, str], dict[str, Any]],
    check_vram: bool = False,
) -> list[dict[str, Any]]:
    """Run interleaved round-robin timing across sklearn (1t & mt), cpu (partial_sort), and v1..v4."""
    import math
    import time

    n_train = int(X_train.shape[0])
    n_test = int(X_test.shape[0])
    n_samples = n_train + n_test
    n_features = int(X_train.shape[1])
    n_classes = int(len(np.unique(y_train)))

    ref_key_base = (dataset_name, n_samples, n_features, k, threads_per_block, "cuda_baseline")
    ref_key_cpu = (dataset_name, n_samples, n_features, k, threads_per_block, "cpu")
    cuda_base_ref = stage2_refs.get(ref_key_base)
    cpu_bubble_ref = stage2_refs.get(ref_key_cpu)

    # Contestants list: (key, backend_id, label, is_sklearn, n_jobs, model_factory)
    contestants_spec: list[dict[str, Any]] = [
        {
            "key": "sklearn_brute",
            "backend": "sklearn_brute",
            "label": "sklearn (brute, n_jobs=1)",
            "kind": "sklearn",
            "n_jobs": 1,
            "target_repeats": repeats,
        },
        {
            "key": "sklearn_brute_mt",
            "backend": "sklearn_brute_mt",
            "label": "sklearn (brute, n_jobs=-1)",
            "kind": "sklearn",
            "n_jobs": -1,
            "target_repeats": repeats,
        },
    ]
    for backend_name, label, extra_kw in OPT_BACKENDS:
        cpu_cap = min(repeats, 5) if (backend_name == "cpu" and n_samples >= 20000) else repeats
        contestants_spec.append(
            {
                "key": backend_name,
                "backend": backend_name,
                "label": label,
                "kind": "baseknn",
                "cls": get_backend(backend_name),
                "extra_kw": extra_kw,
                "target_repeats": cpu_cap,
            }
        )

    fitted_objs: dict[str, Any] = {}
    fit_times: dict[str, float] = {}
    vram_snapshots: dict[str, dict[str, Any]] = {}
    runs: dict[str, dict[str, list[float]]] = {
        c["key"]: {"h2d": [], "kernel": [], "d2h": [], "e2e": [], "wall": []}
        for c in contestants_spec
    }
    last_preds: dict[str, np.ndarray] = {}
    last_meta: dict[str, dict[str, Any]] = {}

    try:
        # 1. Fit & Warmup each contestant on full X_test (so cached buffers like v4's workspace allocate during warmup)
        for c in contestants_spec:
            key = c["key"]
            if c["kind"] == "sklearn":
                sk = KNeighborsClassifier(
                    n_neighbors=k,
                    metric="euclidean",
                    algorithm="brute",
                    n_jobs=c["n_jobs"],
                )
                t0 = time.perf_counter()
                sk.fit(X_train, y_train)
                fit_times[key] = time.perf_counter() - t0
                for _ in range(max(1, min(warmup_runs, 2))):
                    sk.predict(X_test)
                fitted_objs[key] = sk
            else:
                model = c["cls"](k=k, threads_per_block=threads_per_block, **c["extra_kw"])
                fitted_objs[key] = model
                t0 = time.perf_counter()
                model.fit(X_train, y_train)
                fit_times[key] = time.perf_counter() - t0
                for _ in range(max(1, warmup_runs)):
                    model.predict_with_timing(X_test)

        # 2. Interleaved round-robin execution (alternating direction on even/odd rounds)
        for r_idx in range(repeats):
            ordered = contestants_spec if (r_idx % 2 == 0) else list(reversed(contestants_spec))
            for c in ordered:
                if r_idx >= c["target_repeats"]:
                    continue
                key = c["key"]
                obj = fitted_objs[key]
                if c["kind"] == "sklearn":
                    t_w0 = time.perf_counter()
                    preds = np.asarray(obj.predict(X_test), dtype=np.int32)
                    w_s = time.perf_counter() - t_w0
                    if key in last_preds and not np.array_equal(preds, last_preds[key]):
                        raise RuntimeError(f"Non-deterministic predictions for {key}")
                    last_preds[key] = preds
                    runs[key]["h2d"].append(0.0)
                    runs[key]["kernel"].append(w_s)
                    runs[key]["d2h"].append(0.0)
                    runs[key]["e2e"].append(w_s)
                    runs[key]["wall"].append(w_s)
                else:
                    mem_before = query_cuda_mem_info() if check_vram else {"free_bytes": None, "total_bytes": None}
                    t_w0 = time.perf_counter()
                    res = obj.predict_with_timing(X_test)
                    w_s = time.perf_counter() - t_w0
                    mem_after = query_cuda_mem_info() if check_vram else {"free_bytes": None, "total_bytes": None}
                    preds = np.asarray(res.predictions, dtype=np.int32)
                    if key in last_preds and not np.array_equal(preds, last_preds[key]):
                        raise RuntimeError(f"Non-deterministic predictions across repeats for {key}")
                    last_preds[key] = preds
                    last_meta[key] = dict(res.metadata)
                    runs[key]["h2d"].append(float(res.timing.h2d_time_s))
                    runs[key]["kernel"].append(float(res.timing.kernel_time_s))
                    runs[key]["d2h"].append(float(res.timing.d2h_time_s))
                    runs[key]["e2e"].append(float(res.timing.end_to_end_time_s))
                    runs[key]["wall"].append(float(w_s))
                    if check_vram:
                        vram_snapshots[key] = {
                            "free": mem_after["free_bytes"] or mem_before["free_bytes"],
                            "total": mem_after["total_bytes"] or mem_before["total_bytes"],
                        }
    finally:
        for c in contestants_spec:
            if c["kind"] == "baseknn" and c["key"] in fitted_objs:
                try:
                    fitted_objs[c["key"]].close()
                except Exception:
                    pass

    sk_preds = last_preds["sklearn_brute"]
    cpu_partial_preds = last_preds["cpu"]

    point_records: list[dict[str, Any]] = []
    sk_rec: dict[str, Any] | None = None
    sk_mt_rec: dict[str, Any] | None = None
    cpu_partial_rec: dict[str, Any] | None = None

    for c in contestants_spec:
        key = c["key"]
        preds = last_preds[key]
        r_dict = runs[key]
        rep_count = len(r_dict["e2e"])
        accuracy = float(np.mean(preds == y_test))
        mm_sk = int(np.sum(preds != sk_preds))
        mm_cpu = int(np.sum(preds != cpu_partial_preds))

        timing_block = {
            "kernel_time_s": compute_timing_stats(r_dict["kernel"]),
            "end_to_end_time_s": compute_timing_stats(r_dict["e2e"]),
            "wall_e2e_time_s": compute_timing_stats(r_dict["wall"]),
            "h2d_time_s": compute_timing_stats(r_dict["h2d"]),
            "d2h_time_s": compute_timing_stats(r_dict["d2h"]),
        }
        raw_block = {
            "kernel_time_s": r_dict["kernel"],
            "end_to_end_time_s": r_dict["e2e"],
            "wall_e2e_time_s": r_dict["wall"],
            "h2d_time_s": r_dict["h2d"],
            "d2h_time_s": r_dict["d2h"],
        }

        if c["kind"] == "sklearn":
            rec: dict[str, Any] = {
                "backend": c["backend"],
                "label": c["label"],
                "dataset": dataset_name,
                "source": "measured",
                "k": int(k),
                "metric": "euclidean",
                "threads_per_block": 1,
                "blocks": 1,
                "sort_algo": "sklearn_argpartition",
                "n_samples": n_samples,
                "n_train": n_train,
                "n_test": n_test,
                "n_features": n_features,
                "n_classes": n_classes,
                "warmup_runs": max(1, min(warmup_runs, 2)),
                "repeats": rep_count,
                "accuracy": accuracy,
                "parity_vs_sklearn": mm_sk == 0,
                "mismatches_vs_sklearn": mm_sk,
                "parity_vs_cpu": mm_cpu == 0,
                "mismatches_vs_cpu": mm_cpu,
                "fit_time_s": float(fit_times[key]),
                "timing": timing_block,
                "raw_repeats": raw_block,
                "backend_metadata": {
                    "algorithm": "sklearn.neighbors.KNeighborsClassifier(algorithm='brute')",
                    "n_jobs": int(c["n_jobs"]),
                },
            }
            if c["n_jobs"] == 1:
                sk_rec = rec
            else:
                sk_mt_rec = rec
        else:
            bmeta = last_meta[key]
            blocks = int(bmeta.get("grid_size", math.ceil(n_test / threads_per_block)))
            sort_algo = str(bmeta.get("sort_algo", c["extra_kw"].get("sort_algo", "")))
            rec = {
                "backend": c["backend"],
                "label": c["label"],
                "dataset": dataset_name,
                "source": "measured",
                "k": int(k),
                "metric": "euclidean",
                "threads_per_block": int(threads_per_block),
                "blocks": blocks,
                "sort_algo": sort_algo,
                "n_samples": n_samples,
                "n_train": n_train,
                "n_test": n_test,
                "n_features": n_features,
                "n_classes": n_classes,
                "warmup_runs": int(warmup_runs),
                "repeats": rep_count,
                "accuracy": accuracy,
                "parity_vs_sklearn": mm_sk == 0,
                "mismatches_vs_sklearn": mm_sk,
                "parity_vs_cpu": mm_cpu == 0,
                "mismatches_vs_cpu": mm_cpu,
                "fit_time_s": float(fit_times[key]),
                "timing": timing_block,
                "raw_repeats": raw_block,
                "backend_metadata": bmeta,
            }
            if c["backend"] == "cpu":
                cpu_partial_rec = rec

        if check_vram:
            snap = vram_snapshots.get(key, {"free": None, "total": None})
            rec["vram_safety"] = _estimate_vram_safety(
                c["backend"],
                n_train=n_train,
                n_test=n_test,
                n_features=n_features,
                n_classes=n_classes,
                k=k,
                backend_metadata=rec.get("backend_metadata", {}),
                free_mem_bytes=snap["free"],
                total_mem_bytes=snap["total"],
            )

        point_records.append(rec)

    ref_records_to_append: list[dict[str, Any]] = []
    if cpu_bubble_ref is not None:
        ref_records_to_append.append(dict(cpu_bubble_ref))
    if cuda_base_ref is not None:
        ref_records_to_append.append(dict(cuda_base_ref))

    all_records = point_records + ref_records_to_append
    for rec in all_records:
        _compute_speedups(
            rec,
            baseline_rec=cuda_base_ref,
            sklearn_rec=sk_rec,
            sklearn_mt_rec=sk_mt_rec,
            cpu_partial_rec=cpu_partial_rec,
        )

    for rec in point_records:
        t_k = rec["timing"]["kernel_time_s"]["median"]
        t_e = rec["timing"]["end_to_end_time_s"]["median"]
        t_w = rec["timing"]["wall_e2e_time_s"]["median"]
        sp_s = (rec.get("speedup_vs_sklearn") or {}).get("wall_e2e_median")
        sp_m = (rec.get("speedup_vs_sklearn_mt") or {}).get("wall_e2e_median")
        sp_s_str = f"{sp_s:.2f}x" if sp_s is not None else "n/a"
        sp_m_str = f"{sp_m:.2f}x" if sp_m is not None else "n/a"
        print(
            f"[{regime}] {dataset_name} (N={n_samples}, D={n_features}, k={k}) "
            f"{rec['label']:<26s} | kern={t_k*1e3:7.3f}ms e2e={t_e*1e3:7.3f}ms wall={t_w*1e3:7.3f}ms | "
            f"vs_sk1={sp_s_str:>6s} vs_skMT={sp_m_str:>6s} | mm={rec['mismatches_vs_sklearn']}",
            flush=True,
        )

    return all_records


def run_regime_a_paper_scaling(
    *,
    output_dir: Path = DEFAULT_RESULTS_DIR,
    k: int = 3,
    n_features: int = 5,
    n_classes: int = 3,
    test_ratio: float = 0.2,
    threads_per_block: int = 256,
    seed: int = 42,
    warmup_runs: int = 2,
    repeats: int = 5,
    smoke: bool = False,
    stage2_refs: dict[tuple[str, int, int, int, int, str], dict[str, Any]] | None = None,
    gpu_props: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Regime A: Iris (N=150, D=4, k=3) + Paper Scaling N in [728..11648] (D=5, k=3)."""
    refs = stage2_refs if stage2_refs is not None else _load_stage2_references()
    sizes = SMOKE_REGIME_A_SIZES if smoke else REGIME_A_SIZES

    # 1. Iris
    X_tr_i, X_te_i, y_tr_i, y_te_i = load_iris_split(
        test_size=test_ratio, random_state=seed, stratify=True
    )
    iris_records = _evaluate_dataset_point(
        regime="regime_a_iris",
        dataset_name="iris",
        X_train=X_tr_i,
        y_train=y_tr_i,
        X_test=X_te_i,
        y_test=y_te_i,
        k=k,
        threads_per_block=threads_per_block,
        warmup_runs=warmup_runs,
        repeats=repeats,
        stage2_refs=refs,
        check_vram=False,
    )
    iris_meta = collect_opt_metadata(
        regime="regime_a_iris",
        seed=seed,
        k=k,
        n_features=int(X_tr_i.shape[1]),
        n_classes=int(len(np.unique(y_tr_i))),
        gpu_props=gpu_props,
    )
    iris_meta.update(
        {
            "threads_per_block": threads_per_block,
            "test_ratio": test_ratio,
            "smoke": smoke,
            "stage2_reference_files": [
                str(STAGE2_EXP1_JSON.relative_to(REPO_ROOT)),
                str(STAGE2_EXP2_JSON.relative_to(REPO_ROOT)),
            ],
        }
    )
    iris_json = Path(output_dir) / "opt_regime_a_iris.json"
    iris_csv = Path(output_dir) / "opt_regime_a_iris.csv"
    iris_payload = {"regime": "regime_a_iris", "metadata": iris_meta, "records": iris_records}
    iris_rows = [_record_to_opt_csv_row(r, regime="regime_a_iris", metadata=iris_meta) for r in iris_records]
    _flush_opt_results(iris_json, iris_csv, iris_payload, iris_rows)

    # 2. Paper Scaling (also includes Iris rows clearly tagged with dataset="iris")
    scaling_meta = collect_opt_metadata(
        regime="regime_a_paper_scaling",
        seed=seed,
        k=k,
        n_features=n_features,
        n_classes=n_classes,
        gpu_props=gpu_props,
    )
    scaling_meta.update(
        {
            "sample_sizes": list(sizes),
            "includes_iris": True,
            "threads_per_block": threads_per_block,
            "test_ratio": test_ratio,
            "smoke": smoke,
            "stage2_reference_files": [
                str(STAGE2_EXP1_JSON.relative_to(REPO_ROOT)),
                str(STAGE2_EXP2_JSON.relative_to(REPO_ROOT)),
            ],
        }
    )

    all_records: list[dict[str, Any]] = list(iris_records)
    csv_rows: list[dict[str, Any]] = [
        _record_to_opt_csv_row(r, regime="regime_a_paper_scaling", metadata=scaling_meta)
        for r in iris_records
    ]

    scaling_json = Path(output_dir) / "opt_regime_a_paper_scaling.json"
    scaling_csv = Path(output_dir) / "opt_regime_a_paper_scaling.csv"

    for n_samples in sizes:
        X_tr, X_te, y_tr, y_te = make_paper_synthetic_dataset(
            n_samples=n_samples,
            n_features=n_features,
            n_classes=n_classes,
            test_ratio=test_ratio,
            random_state=seed,
        )
        pt_recs = _evaluate_dataset_point(
            regime="regime_a_paper_scaling",
            dataset_name=f"synthetic_{n_samples}",
            X_train=X_tr,
            y_train=y_tr,
            X_test=X_te,
            y_test=y_te,
            k=k,
            threads_per_block=threads_per_block,
            warmup_runs=warmup_runs,
            repeats=repeats,
            stage2_refs=refs,
            check_vram=False,
        )
        all_records.extend(pt_recs)
        csv_rows.extend(
            _record_to_opt_csv_row(r, regime="regime_a_paper_scaling", metadata=scaling_meta)
            for r in pt_recs
        )
        payload = {
            "regime": "regime_a_paper_scaling",
            "metadata": scaling_meta,
            "records": all_records,
        }
        _flush_opt_results(scaling_json, scaling_csv, payload, csv_rows)

    return {
        "iris_json_path": str(iris_json),
        "iris_csv_path": str(iris_csv),
        "json_path": str(scaling_json),
        "csv_path": str(scaling_csv),
        "payload": payload,
    }


def run_regime_b_dim_sweep(
    *,
    output_dir: Path = DEFAULT_RESULTS_DIR,
    n_samples: int | None = None,
    dims: Sequence[int] | None = None,
    k: int = 3,
    n_classes: int = 3,
    test_ratio: float = 0.2,
    threads_per_block: int = 256,
    seed: int = 42,
    warmup_runs: int = 2,
    repeats: int = 5,
    smoke: bool = False,
    stage2_refs: dict[tuple[str, int, int, int, int, str], dict[str, Any]] | None = None,
    gpu_props: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Regime B: Dimensionality Sweep D in [5, 16, 32, 64, 128] at N=11648, k=3."""
    refs = stage2_refs if stage2_refs is not None else _load_stage2_references()
    target_n = n_samples if n_samples is not None else (SMOKE_REGIME_B_N if smoke else 11648)
    target_dims = tuple(dims) if dims is not None else (SMOKE_REGIME_B_DIMS if smoke else REGIME_B_DIMS)

    meta = collect_opt_metadata(
        regime="regime_b_dim_sweep",
        seed=seed,
        k=k,
        n_features=None,
        n_classes=n_classes,
        gpu_props=gpu_props,
    )
    meta.update(
        {
            "n_samples": int(target_n),
            "dimensions": [int(d) for d in target_dims],
            "threads_per_block": threads_per_block,
            "test_ratio": test_ratio,
            "smoke": smoke,
        }
    )

    json_path = Path(output_dir) / "opt_regime_b_dim_sweep.json"
    csv_path = Path(output_dir) / "opt_regime_b_dim_sweep.csv"
    all_records: list[dict[str, Any]] = []
    csv_rows: list[dict[str, Any]] = []

    for d in target_dims:
        X_tr, X_te, y_tr, y_te = make_paper_synthetic_dataset(
            n_samples=target_n,
            n_features=int(d),
            n_classes=n_classes,
            test_ratio=test_ratio,
            random_state=seed,
        )
        pt_recs = _evaluate_dataset_point(
            regime="regime_b_dim_sweep",
            dataset_name=f"synthetic_{target_n}_d{d}",
            X_train=X_tr,
            y_train=y_tr,
            X_test=X_te,
            y_test=y_te,
            k=k,
            threads_per_block=threads_per_block,
            warmup_runs=warmup_runs,
            repeats=repeats,
            stage2_refs=refs,
            check_vram=False,
        )
        # Attach Stage 2 D=5 baseline ratio if target_n==11648 & d==5
        if d == 5 and target_n == 11648:
            base_ref = refs.get((f"synthetic_{target_n}", target_n, 5, k, threads_per_block, "cuda_baseline"))
            if base_ref is not None:
                sk1_rec = next((r for r in pt_recs if r["backend"] == "sklearn_brute"), None)
                skmt_rec = next((r for r in pt_recs if r["backend"] == "sklearn_brute_mt"), None)
                cpu_rec = next((r for r in pt_recs if r["backend"] == "cpu"), None)
                for rec in pt_recs:
                    _compute_speedups(
                        rec,
                        baseline_rec=base_ref,
                        sklearn_rec=sk1_rec,
                        sklearn_mt_rec=skmt_rec,
                        cpu_partial_rec=cpu_rec,
                    )
        all_records.extend(pt_recs)
        csv_rows.extend(
            _record_to_opt_csv_row(r, regime="regime_b_dim_sweep", metadata=meta)
            for r in pt_recs
        )
        payload = {"regime": "regime_b_dim_sweep", "metadata": meta, "records": all_records}
        _flush_opt_results(json_path, csv_path, payload, csv_rows)

    return {"json_path": str(json_path), "csv_path": str(csv_path), "payload": payload}


def run_regime_c_k_sweep(
    *,
    output_dir: Path = DEFAULT_RESULTS_DIR,
    n_samples: int | None = None,
    k_values: Sequence[int] | None = None,
    n_features: int = 5,
    n_classes: int = 3,
    test_ratio: float = 0.2,
    threads_per_block: int = 256,
    seed: int = 42,
    warmup_runs: int = 2,
    repeats: int = 5,
    smoke: bool = False,
    stage2_refs: dict[tuple[str, int, int, int, int, str], dict[str, Any]] | None = None,
    gpu_props: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Regime C: k-Value Sweep k in [1, 3, 7, 15, 31, 63] at N=7111, D=5."""
    refs = stage2_refs if stage2_refs is not None else _load_stage2_references()
    target_n = n_samples if n_samples is not None else (SMOKE_REGIME_C_N if smoke else 7111)
    target_ks = tuple(k_values) if k_values is not None else (SMOKE_REGIME_C_KS if smoke else REGIME_C_KS)

    X_tr, X_te, y_tr, y_te = make_paper_synthetic_dataset(
        n_samples=target_n,
        n_features=n_features,
        n_classes=n_classes,
        test_ratio=test_ratio,
        random_state=seed,
    )

    meta = collect_opt_metadata(
        regime="regime_c_k_sweep",
        seed=seed,
        k=target_ks[0],
        n_features=n_features,
        n_classes=n_classes,
        gpu_props=gpu_props,
    )
    meta.update(
        {
            "n_samples": int(target_n),
            "k_values": [int(kv) for kv in target_ks],
            "threads_per_block": threads_per_block,
            "test_ratio": test_ratio,
            "smoke": smoke,
        }
    )

    json_path = Path(output_dir) / "opt_regime_c_k_sweep.json"
    csv_path = Path(output_dir) / "opt_regime_c_k_sweep.csv"
    all_records: list[dict[str, Any]] = []
    csv_rows: list[dict[str, Any]] = []

    for kv in target_ks:
        pt_recs = _evaluate_dataset_point(
            regime="regime_c_k_sweep",
            dataset_name=f"synthetic_{target_n}",
            X_train=X_tr,
            y_train=y_tr,
            X_test=X_te,
            y_test=y_te,
            k=int(kv),
            threads_per_block=threads_per_block,
            warmup_runs=warmup_runs,
            repeats=repeats,
            stage2_refs=refs,
            check_vram=False,
        )
        all_records.extend(pt_recs)
        csv_rows.extend(
            _record_to_opt_csv_row(r, regime="regime_c_k_sweep", metadata=meta)
            for r in pt_recs
        )
        payload = {"regime": "regime_c_k_sweep", "metadata": meta, "records": all_records}
        _flush_opt_results(json_path, csv_path, payload, csv_rows)

    return {"json_path": str(json_path), "csv_path": str(csv_path), "payload": payload}


def run_regime_d_large_n(
    *,
    output_dir: Path = DEFAULT_RESULTS_DIR,
    sample_sizes: Sequence[int] | None = None,
    n_features: int = 16,
    k: int = 5,
    n_classes: int = 3,
    test_ratio: float = 0.2,
    threads_per_block: int = 256,
    seed: int = 42,
    warmup_runs: int = 2,
    repeats: int = 5,
    smoke: bool = False,
    stage2_refs: dict[tuple[str, int, int, int, int, str], dict[str, Any]] | None = None,
    gpu_props: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Regime D: Beyond-Paper Large-N Scaling N in [11648, 25000, 50000] at D=16, k=5."""
    refs = stage2_refs if stage2_refs is not None else _load_stage2_references()
    sizes = tuple(sample_sizes) if sample_sizes is not None else (SMOKE_REGIME_D_SIZES if smoke else REGIME_D_SIZES)

    meta = collect_opt_metadata(
        regime="regime_d_large_n",
        seed=seed,
        k=k,
        n_features=n_features,
        n_classes=n_classes,
        gpu_props=gpu_props,
    )
    meta.update(
        {
            "sample_sizes": [int(s) for s in sizes],
            "threads_per_block": threads_per_block,
            "test_ratio": test_ratio,
            "smoke": smoke,
            "vram_limit_check": "RTX 4050 6 GiB (6141 MiB); v4 caps distance workspace at 256 MiB via query batching",
        }
    )

    json_path = Path(output_dir) / "opt_regime_d_large_n.json"
    csv_path = Path(output_dir) / "opt_regime_d_large_n.csv"
    all_records: list[dict[str, Any]] = []
    csv_rows: list[dict[str, Any]] = []

    for n_samples in sizes:
        X_tr, X_te, y_tr, y_te = make_paper_synthetic_dataset(
            n_samples=int(n_samples),
            n_features=n_features,
            n_classes=n_classes,
            test_ratio=test_ratio,
            random_state=seed,
        )
        pt_recs = _evaluate_dataset_point(
            regime="regime_d_large_n",
            dataset_name=f"synthetic_{n_samples}",
            X_train=X_tr,
            y_train=y_tr,
            X_test=X_te,
            y_test=y_te,
            k=k,
            threads_per_block=threads_per_block,
            warmup_runs=warmup_runs,
            repeats=repeats,
            stage2_refs=refs,
            check_vram=True,
        )
        all_records.extend(pt_recs)
        csv_rows.extend(
            _record_to_opt_csv_row(r, regime="regime_d_large_n", metadata=meta)
            for r in pt_recs
        )
        payload = {"regime": "regime_d_large_n", "metadata": meta, "records": all_records}
        _flush_opt_results(json_path, csv_path, payload, csv_rows)

    return {"json_path": str(json_path), "csv_path": str(csv_path), "payload": payload}


def _normalize_regimes(raw_regimes: Sequence[str]) -> set[str]:
    norm: set[str] = set()
    for item in raw_regimes:
        key = item.strip().lower()
        if key == "all":
            return {"a", "b", "c", "d"}
        if key in ("a", "regime_a"):
            norm.add("a")
        elif key in ("b", "regime_b"):
            norm.add("b")
        elif key in ("c", "regime_c"):
            norm.add("c")
        elif key in ("d", "regime_d"):
            norm.add("d")
        else:
            raise ValueError(f"Unknown regime '{item}'. Expected a, b, c, d, or all.")
    return norm


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="KudaNN Stage 3C Optimization Benchmark Suite (v1..v4 + cpu partial_sort + sklearn)."
    )
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="Run a fast smoke test on tiny dataset sizes.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_RESULTS_DIR,
        help=f"Output directory for JSON/CSV artifacts (default: {DEFAULT_RESULTS_DIR}).",
    )
    parser.add_argument(
        "--regimes",
        nargs="+",
        default=["all"],
        choices=("a", "b", "c", "d", "regime_a", "regime_b", "regime_c", "regime_d", "all"),
        help="Which experimental regimes to run (default: all).",
    )
    parser.add_argument(
        "--repeats",
        type=int,
        default=None,
        help="Timed interleaved repeats per configuration (default: 15 full, 2 smoke).",
    )
    parser.add_argument(
        "--warmup-runs",
        type=int,
        default=None,
        help="Warmup runs before timing (default: 3 full, 1 smoke).",
    )
    parser.add_argument(
        "--skip-ptxas",
        action="store_true",
        help="Skip `nvcc --ptxas-options=-v` kernel resource capture.",
    )
    parser.add_argument(
        "--skip-plots",
        action="store_true",
        help="Skip generating Matplotlib PNG charts.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Deterministic dataset seed (default: 42).",
    )
    parser.add_argument(
        "--threads-per-block",
        type=int,
        default=256,
        help="CUDA threads per block (default: 256).",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    regimes = _normalize_regimes(args.regimes)
    repeats = args.repeats if args.repeats is not None else (2 if args.smoke else 15)
    warmup_runs = args.warmup_runs if args.warmup_runs is not None else (1 if args.smoke else 3)

    gpu_props = collect_gpu_hardware_properties()
    stage2_refs = _load_stage2_references()
    summary: dict[str, Any] = {}

    if not args.skip_ptxas:
        ptx_res = capture_ptxas_resources(output_dir=out_dir, gpu_props=gpu_props)
        summary["ptxas"] = ptx_res["json_path"]

    if "a" in regimes:
        res_a = run_regime_a_paper_scaling(
            output_dir=out_dir,
            threads_per_block=args.threads_per_block,
            seed=args.seed,
            warmup_runs=warmup_runs,
            repeats=repeats,
            smoke=args.smoke,
            stage2_refs=stage2_refs,
            gpu_props=gpu_props,
        )
        summary["regime_a_iris"] = {"json": res_a["iris_json_path"], "csv": res_a["iris_csv_path"]}
        summary["regime_a_paper_scaling"] = {"json": res_a["json_path"], "csv": res_a["csv_path"]}

    if "b" in regimes:
        res_b = run_regime_b_dim_sweep(
            output_dir=out_dir,
            threads_per_block=args.threads_per_block,
            seed=args.seed,
            warmup_runs=warmup_runs,
            repeats=repeats,
            smoke=args.smoke,
            stage2_refs=stage2_refs,
            gpu_props=gpu_props,
        )
        summary["regime_b_dim_sweep"] = {"json": res_b["json_path"], "csv": res_b["csv_path"]}

    if "c" in regimes:
        res_c = run_regime_c_k_sweep(
            output_dir=out_dir,
            threads_per_block=args.threads_per_block,
            seed=args.seed,
            warmup_runs=warmup_runs,
            repeats=repeats,
            smoke=args.smoke,
            stage2_refs=stage2_refs,
            gpu_props=gpu_props,
        )
        summary["regime_c_k_sweep"] = {"json": res_c["json_path"], "csv": res_c["csv_path"]}

    if "d" in regimes:
        res_d = run_regime_d_large_n(
            output_dir=out_dir,
            threads_per_block=args.threads_per_block,
            seed=args.seed,
            warmup_runs=warmup_runs,
            repeats=repeats,
            smoke=args.smoke,
            stage2_refs=stage2_refs,
            gpu_props=gpu_props,
        )
        summary["regime_d_large_n"] = {"json": res_d["json_path"], "csv": res_d["csv_path"]}

    if not args.skip_plots:
        from benchmarks.opt_plots import generate_opt_figures

        summary["figures"] = generate_opt_figures(
            results_dir=out_dir,
            figures_dir=out_dir / "figures",
        )

    print(json.dumps(summary, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
