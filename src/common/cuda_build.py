"""Reproducible CUDA compilation helper for baseline and optimization kernel lanes.

Automatically resolves `nvcc`, CUDA headers (including CCCL), and shared library
directories from either a system CUDA Toolkit installation or the project's
`.venv` (`nvidia-cuda-nvcc` / `nvidia-cuda-runtime` / `nvidia-cublas` wheels).
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path


def _venv_nvidia_roots() -> list[Path]:
    """Return installed NVIDIA CUDA wheel roots inside the active Python environment."""
    roots: list[Path] = []
    seen: set[Path] = set()
    for base in [Path(sys.prefix), Path(__file__).resolve().parents[2] / ".venv"]:
        if not base.exists():
            continue
        for site_pkg in base.glob("lib/python*/site-packages/nvidia"):
            if site_pkg.is_dir():
                for child in sorted(site_pkg.iterdir()):
                    resolved = child.resolve()
                    if resolved.is_dir() and resolved not in seen:
                        seen.add(resolved)
                        roots.append(resolved)
    return roots


def find_cuda_toolchain() -> dict[str, object]:
    """Locate nvcc, include dirs, and library dirs."""
    nvcc = shutil.which("nvcc")
    include_dirs: list[Path] = []
    lib_dirs: list[Path] = []

    # 1. Check standard system CUDA paths
    for sys_cuda in [Path("/usr/local/cuda"), Path("/usr")]:
        cand = sys_cuda / "bin" / "nvcc"
        if nvcc is None and cand.is_file():
            nvcc = str(cand)
        inc = sys_cuda / "include"
        if (inc / "cuda_runtime.h").is_file():
            include_dirs.append(inc)
        for lib_name in ("lib64", "lib", "lib/x86_64-linux-gnu"):
            ld = sys_cuda / lib_name
            if ld.is_dir() and (any(ld.glob("libcudart.so*")) or any(ld.glob("libcudart_static.a"))):
                lib_dirs.append(ld)

    # 2. Check Python venv NVIDIA CUDA wheels (e.g., nvidia/cu13/* or nvidia/cuda_nvcc/*)
    for root in _venv_nvidia_roots():
        cand = root / "bin" / "nvcc"
        if nvcc is None and cand.is_file():
            nvcc = str(cand)
        inc = root / "include"
        if inc.is_dir():
            include_dirs.append(inc)
            cccl_inc = inc / "cccl"
            if cccl_inc.is_dir():
                include_dirs.append(cccl_inc)
        for lib_name in ("lib", "lib64"):
            ld = root / lib_name
            if ld.is_dir():
                lib_dirs.append(ld)

    if nvcc is None:
        raise FileNotFoundError(
            "Could not locate `nvcc`. Install CUDA Toolkit (`sudo apt install cuda-toolkit`) "
            "or install `nvidia-cuda-nvcc` inside `.venv`."
        )

    # Deduplicate preserving order
    def _dedup(paths: list[Path]) -> list[str]:
        out: list[str] = []
        seen: set[str] = set()
        for p in paths:
            s = str(p.resolve())
            if s not in seen:
                seen.add(s)
                out.append(s)
        return out

    nvvm_dirs = [str((root / "nvvm").resolve()) for root in _venv_nvidia_roots() if (root / "nvvm").is_dir()]
    bin_dirs = [str((root / "bin").resolve()) for root in _venv_nvidia_roots() if (root / "bin").is_dir()]

    return {
        "nvcc": nvcc,
        "include_dirs": _dedup(include_dirs),
        "lib_dirs": _dedup(lib_dirs),
        "bin_dirs": _dedup([Path(d) for d in bin_dirs]),
        "nvvm_dirs": _dedup([Path(d) for d in nvvm_dirs]),
    }


def _resolve_lib_flag(lib_dirs: list[str], base_name: str) -> str:
    """Resolve `-l<name>` or `-l:<versioned.so>` for wheel-based CUDA installations."""
    for d in lib_dirs:
        p = Path(d)
        if (p / f"lib{base_name}.so").exists() or (p / f"lib{base_name}.a").exists():
            return f"-l{base_name}"
    for d in lib_dirs:
        p = Path(d)
        matches = sorted(p.glob(f"lib{base_name}.so.*"))
        if matches:
            return f"-l:{matches[0].name}"
    return f"-l{base_name}"


def compile_cuda_shared_lib(
    cu_sources: list[str | Path],
    output_so: str | Path,
    arch: str | None = None,
    link_cublas: bool = False,
    extra_flags: list[str] | None = None,
    force: bool = False,
) -> Path:
    """Compile one or more `.cu` sources into a shared library `.so` for ctypes loading."""
    sources = [Path(s).resolve() for s in cu_sources]
    out_path = Path(output_so).resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)

    if not force and out_path.exists():
        out_mtime = out_path.stat().st_mtime
        if all(src.stat().st_mtime <= out_mtime for src in sources):
            return out_path

    tc = find_cuda_toolchain()
    target_arch = arch or os.environ.get("KUDANN_CUDA_ARCH", "sm_89")
    lib_dirs: list[str] = tc["lib_dirs"]  # type: ignore[assignment]

    cmd: list[str] = [
        str(tc["nvcc"]),
        "-O3",
        f"-arch={target_arch}",
        "--shared",
        "-Xcompiler",
        "-fPIC",
    ]
    for inc in tc["include_dirs"]:  # type: ignore[union-attr]
        cmd.append(f"-I{inc}")
    for ld in lib_dirs:
        cmd.append(f"-L{ld}")
        cmd.extend(["-Xlinker", f"-rpath,{ld}"])

    if extra_flags:
        cmd.extend(extra_flags)

    cmd.extend(str(s) for s in sources)
    cmd.extend(["-o", str(out_path), _resolve_lib_flag(lib_dirs, "cudart")])
    if link_cublas:
        cmd.append(_resolve_lib_flag(lib_dirs, "cublas"))

    env = os.environ.copy()
    bin_dirs: list[str] = tc["bin_dirs"]  # type: ignore[assignment]
    if bin_dirs:
        env["PATH"] = os.pathsep.join(bin_dirs + [env.get("PATH", "")])

    result = subprocess.run(cmd, env=env, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(
            f"nvcc compilation failed (exit {result.returncode}):\n"
            f"CMD: {' '.join(cmd)}\n"
            f"STDOUT:\n{result.stdout}\n"
            f"STDERR:\n{result.stderr}"
        )
    return out_path
