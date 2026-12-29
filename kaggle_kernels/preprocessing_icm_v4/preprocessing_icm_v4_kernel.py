#!/usr/bin/env python3
"""
Standalone Kaggle CLI GPU Kernel Script for PreprocessingICM (Lu et al., IEEE TCSVT Dec. 2024)
under the exact `tscope-v4` matched-data, matched-codec protocol.

Push via Kaggle CLI:
    kaggle kernels push -p kaggle_kernels/preprocessing_icm_v4

Self-contained bootstrap:
  1. Verifies GPU / ffmpeg / required Python packages (`scipy`, `ultralytics`, `pycocotools`).
  2. Clones `https://github.com/wagur1/tscope-v4.git` for shared base utilities (`HybridX265STE`,
     `FrozenFPNDetectorTeacher`, `RealVCMVideoDataset`, `eval_multidomain_suite`, `eval_reports`).
  3. Materializes the embedded `models/preprocessing_icm.py` and `scripts/run_preprocessing_icm_v4.py`
     files directly into the cloned repository (with SHA-256 verification) so this kernel executes
     100% standalone on Kaggle even before new files are pushed to GitHub.
  4. Auto-discovers mounted Kaggle datasets (`/kaggle/input/<slug>` and `/kaggle/input/datasets/...`),
     auto-downloads DAVIS-2017 & RWTH KITTI-MOTS RLE annotations, trains PreprocessingICM + QAL with
     checkpoint saving/resume + time-budget guard, and evaluates all T-SCOPE v4 benchmarks.
"""
from __future__ import annotations

import base64
import hashlib
import os
import shutil
import subprocess
import sys
import zlib
from pathlib import Path
from typing import Dict, List


REPO_CLONE_URL = "https://github.com/wagur1/tscope-v4.git"
DEFAULT_WORK_REPO = Path("/tmp/tscope-v4")
DEFAULT_OUT_DIR = Path("/kaggle/working/preprocessing_icm_v4")
DEFAULT_CACHE_DIR = Path("/tmp/vcm_preproc_icm_cache")


# Exact zlib+base64 embedded payloads for newly authored files (SHA-256 verified before execution)
EMBEDDED_FILES: Dict[str, Dict[str, str]] = {
    "models/preprocessing_icm.py": {
        "sha256": "1370860c30f5a93c1632fc80fdb1743488fbedba6e4374fd18e874ecf4cd3523",
        "zlib_b64": (
            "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"
            "xM0="
        ),
    },
    "scripts/run_preprocessing_icm_v4.py": {
        "sha256": "95ae0688e46a622c6bf53cbbc5a4c3709f455b35bbcc8013bf7ff05702a6f6af",
        "zlib_b64": (
            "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"
        ),
    },
}


def decode_embedded_file(rel_path: str) -> bytes:
    """Decodes and SHA-256 verifies a single embedded source file."""
    spec = EMBEDDED_FILES[rel_path]
    raw = zlib.decompress(base64.b64decode(spec["zlib_b64"].encode("ascii")))
    actual_sha = hashlib.sha256(raw).hexdigest()
    if actual_sha != spec["sha256"]:
        raise RuntimeError(
            f"Embedded payload checksum mismatch for {rel_path}: expected {spec['sha256']}, got {actual_sha}"
        )
    return raw


def materialize_embedded_files(repo_dir: Path) -> List[Path]:
    """Writes all embedded PreprocessingICM modules into `repo_dir` with SHA-256 verification."""
    written: List[Path] = []
    for rel_path in EMBEDDED_FILES:
        dst = repo_dir / rel_path
        dst.parent.mkdir(parents=True, exist_ok=True)
        raw = decode_embedded_file(rel_path)
        dst.write_bytes(raw)
        written.append(dst)
        print(f"[Bootstrap] Materialized {rel_path} ({len(raw):,} bytes, sha256={EMBEDDED_FILES[rel_path]['sha256'][:12]})", flush=True)
    return written


def ensure_system_dependencies() -> None:
    """Ensures `ffmpeg`/`ffprobe` and required Python libraries are available on Kaggle."""
    if shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None:
        print("[Bootstrap] Installing ffmpeg via apt-get ...", flush=True)
        subprocess.run(["apt-get", "update", "-qq"], check=False)
        subprocess.run(["apt-get", "install", "-y", "-qq", "ffmpeg"], check=True)

    pip_pkgs: List[str] = []
    for mod_name, pkg_name in (
        ("scipy", "scipy"),
        ("ultralytics", "ultralytics"),
        ("pycocotools", "pycocotools"),
    ):
        try:
            __import__(mod_name)
        except Exception:
            pip_pkgs.append(pkg_name)
    if pip_pkgs:
        print(f"[Bootstrap] Installing Python packages: {pip_pkgs} ...", flush=True)
        subprocess.run(
            [sys.executable, "-m", "pip", "install", "--quiet", "--no-input", *pip_pkgs],
            check=False,
        )


def patch_cloned_repo_for_py311(repo_dir: Path) -> bool:
    """
    Idempotently patches PEP 701 nested double-quoted f-strings in `vcm_datasets/vcm_video_datasets.py`
    so cloned `wagur1/tscope-v4` runs cleanly on Kaggle Python 3.10 / 3.11 runtimes (commit 16e8f74).
    """
    ds_file = repo_dir / "vcm_datasets" / "vcm_video_datasets.py"
    if not ds_file.is_file():
        return False
    src = ds_file.read_text(encoding="utf-8")
    patched = src.replace('_NON_DIGIT_RE.sub("", path.stem)', "_NON_DIGIT_RE.sub('', path.stem)")
    if patched != src:
        ds_file.write_text(patched, encoding="utf-8")
        print("[Bootstrap] Applied Python 3.10/3.11 f-string compatibility patch to vcm_video_datasets.py", flush=True)
        return True
    return False


def prepare_repo(repo_dir: Path) -> Path:
    """Clones `wagur1/tscope-v4` (if needed), applies Py3.11 compat patch, and overlays embedded files."""
    override_dir = os.environ.get("TSCOPE_REPO_DIR", "").strip()
    if override_dir and Path(override_dir).is_dir():
        target = Path(override_dir).resolve()
        print(f"[Bootstrap] Using TSCOPE_REPO_DIR={target}", flush=True)
        patch_cloned_repo_for_py311(target)
        materialize_embedded_files(target)
        return target

    if not (repo_dir / "video_codecs" / "hybrid_x265_ste.py").is_file():
        if repo_dir.exists():
            shutil.rmtree(repo_dir)
        print(f"[Bootstrap] Cloning {REPO_CLONE_URL} -> {repo_dir} ...", flush=True)
        subprocess.run(["git", "clone", "--depth", "1", REPO_CLONE_URL, str(repo_dir)], check=True)

    patch_cloned_repo_for_py311(repo_dir)
    materialize_embedded_files(repo_dir)
    return repo_dir


def build_runner_command(repo_dir: Path, out_dir: Path, cache_dir: Path) -> List[str]:
    """Constructs the `scripts/run_preprocessing_icm_v4.py` CLI invocation from defaults + env overrides."""
    mode = os.environ.get("PREPROC_ICM_MODE", "both").strip()
    epochs = os.environ.get("PREPROC_ICM_EPOCHS", "16").strip()
    clips_per_epoch = os.environ.get("PREPROC_ICM_CLIPS_PER_EPOCH", "1600").strip()
    ste_start_epoch = os.environ.get("PREPROC_ICM_STE_START_EPOCH", "7").strip()
    batch_size = os.environ.get("PREPROC_ICM_BATCH_SIZE", "4").strip()
    lr = os.environ.get("PREPROC_ICM_LR", "2e-4").strip()
    max_train_hours = os.environ.get("PREPROC_ICM_MAX_TRAIN_HOURS", "6.5").strip()
    datasets = os.environ.get(
        "PREPROC_ICM_DATASETS",
        "mot17 mot20 visdrone kitti_val kitti_mots davis ua_detrac",
    ).split()
    codecs = os.environ.get("PREPROC_ICM_CODECS", "x265_ldp").split()
    smoke_mode = os.environ.get("PREPROC_ICM_SMOKE", "0").strip() == "1"

    cmd = [
        sys.executable,
        str(repo_dir / "scripts" / "run_preprocessing_icm_v4.py"),
        "--mode", mode,
        "--out_dir", str(out_dir),
        "--cache_dir", str(cache_dir),
        "--auto_discover_datasets",
        "--search_roots", "/kaggle/input", str(cache_dir),
        "--auto_download_davis",
        "--auto_download_mots_gt",
        "--enable_x265_ste",
        "--x265_preset", "ultrafast",
        "--epochs", "1" if smoke_mode else epochs,
        "--clips_per_epoch", "8" if smoke_mode else clips_per_epoch,
        "--ste_start_epoch", "1" if smoke_mode else ste_start_epoch,
        "--batch_size", "2" if smoke_mode else batch_size,
        "--lr", lr,
        "--ema_decay", "0.999",
        "--max_train_hours", max_train_hours,
        "--resume",
        "--resume_search_dirs", str(out_dir), "/kaggle/input",
        "--datasets", *datasets,
        "--codecs", *codecs,
    ]
    if smoke_mode:
        cmd.extend(["--max_clips", "2", "--fast_complexity", "--allow_synthetic_smoke"])
    return cmd


def main() -> None:
    os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    try:
        import torch

        gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
        print(f"[Bootstrap] PyTorch={torch.__version__}, CUDA={torch.cuda.is_available()}, Device={gpu_name}", flush=True)
    except Exception as exc:
        print(f"[Bootstrap] PyTorch probe warning: {exc}", flush=True)

    ensure_system_dependencies()
    repo_dir = prepare_repo(DEFAULT_WORK_REPO)

    out_dir = Path(os.environ.get("PREPROC_ICM_OUT_DIR", str(DEFAULT_OUT_DIR)))
    cache_dir = Path(os.environ.get("PREPROC_ICM_CACHE_DIR", str(DEFAULT_CACHE_DIR)))
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True)

    env = os.environ.copy()
    env["PYTHONPATH"] = str(repo_dir) + os.pathsep + env.get("PYTHONPATH", "")
    env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

    cmd = build_runner_command(repo_dir, out_dir, cache_dir)
    print("[Bootstrap] Launching:", " ".join(cmd), flush=True)
    subprocess.run(cmd, cwd=str(repo_dir), env=env, check=True)

    print("\n=== PreprocessingICM v4 Output Artifacts ===", flush=True)
    for p in sorted(out_dir.rglob("*")):
        if p.is_file():
            print(f"  {p.relative_to(out_dir)} ({p.stat().st_size:,} bytes)", flush=True)


if __name__ == "__main__":
    main()
