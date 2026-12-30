#!/usr/bin/env python3
"""
Download, normalize, and verify the MPEG-VCM **SFU-HW-Objects-v1** dataset
(18 HEVC CTC sequences across Classes A--E + COCO-style YOLO `.txt` / COCO `.json` annotations).

Typical usage on Google Colab or local workstation:
  1. Download official annotations from Mendeley Data and verify layout:
       python scripts/prepare_sfu_hw_dataset.py --target_dir /content/datasets/sfu_hw --download_labels
  2. Ingest raw `.yuv` / `.y4m` / archive files from Drive or local folders + optional Kaggle Class B:
       python scripts/prepare_sfu_hw_dataset.py --target_dir /content/datasets/sfu_hw \
           --yuv_source_dirs /content/drive/MyDrive/raw_hevc_yuv --extract_archives --download_kaggle_hevc_b
  3. Verify all 18 sequences before running evaluation:
       python scripts/prepare_sfu_hw_dataset.py --target_dir /content/datasets/sfu_hw --verify_only --strict_all_18
"""
import argparse
import bz2
import gzip
import json
import os
import shutil
import subprocess
import sys
import tarfile
import urllib.request
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from vcm_datasets.vcm_video_datasets import (
    SFU_HW_EXPECTED_FRAMES,
    SFU_HW_SEQUENCES,
    RealVCMVideoDataset,
    infer_sfu_sequence_info,
    parse_yolo_label_with_classes,
)

MENDELEY_DATASET_ID = "hwm673bv4m"
MENDELEY_VERSION = 2
MENDELEY_FILES_API = f"https://data.mendeley.com/public-api/datasets/{MENDELEY_DATASET_ID}/files?folder_id=root&version={MENDELEY_VERSION}"
MENDELEY_PAGE_URL = f"https://data.mendeley.com/datasets/{MENDELEY_DATASET_ID}/{MENDELEY_VERSION}"
FRDR_DOI_URL = "https://doi.org/10.25314/7d8efc0a-3943-4738-b7a5-72badb04d765"
KAGGLE_HEVC_B_SLUG = "minhngt02/hevc-b"

M59143_JSON_BASE = "https://raw.githubusercontent.com/InterDigitalInc/CompressAI-Vision/main/data/mpeg-fcm/SFUHW/sfu-annotations-from-m59143"
HF_HEVC_YUV_BASE = "https://huggingface.co/datasets/sjcalan/HEVC/resolve/main"

# Official MPEG-VCM m59143 SFU-HW-Objects-v1 subset (14 sequences across Classes A--D):
# canonical_name -> (class, hf_yuv_relpath, m59143_json_name, width, height, fps, frame_skip, num_frames)
SFU_M59143_SPECS: Dict[str, Tuple[str, str, str, int, int, int, int, int]] = {
    "Traffic": ("A", "ClassA/Traffic_2560x1600_30_crop.yuv", "Traffic_2560x1600_30_val.json", 2560, 1600, 30, 117, 33),
    "Kimono": ("B", "ClassB/Kimono1_1920x1080_24.yuv", "Kimono_1920x1080_24_val.json", 1920, 1080, 24, 207, 33),
    "ParkScene": ("B", "ClassB/ParkScene_1920x1080_24.yuv", "ParkScene_1920x1080_24_val.json", 1920, 1080, 24, 207, 33),
    "Cactus": ("B", "ClassB/Cactus_1920x1080_50.yuv", "Cactus_1920x1080_50_val.json", 1920, 1080, 50, 403, 97),
    "BasketballDrive": ("B", "ClassB/BasketballDrive_1920x1080_50.yuv", "BasketballDrive_1920x1080_50_val.json", 1920, 1080, 50, 403, 97),
    "BQTerrace": ("B", "ClassB/BQTerrace_1920x1080_60.yuv", "BQTerrace_1920x1080_60_val.json", 1920, 1080, 60, 471, 129),
    "BasketballDrill": ("C", "ClassC/BasketballDrill_832x480_50.yuv", "BasketballDrill_832x480_50_val.json", 832, 480, 50, 403, 97),
    "BQMall": ("C", "ClassC/BQMall_832x480_60.yuv", "BQMall_832x480_60_val.json", 832, 480, 60, 471, 129),
    "PartyScene": ("C", "ClassC/PartyScene_832x480_50.yuv", "PartyScene_832x480_50_val.json", 832, 480, 50, 403, 97),
    "RaceHorsesC": ("C", "ClassC/RaceHorses_832x480_30.yuv", "RaceHorses_832x480_30_val.json", 832, 480, 30, 235, 65),
    "BasketballPass": ("D", "ClassD/BasketballPass_416x240_50.yuv", "BasketballPass_416x240_50_val.json", 416, 240, 50, 403, 97),
    "BQSquare": ("D", "ClassD/BQSquare_416x240_60.yuv", "BQSquare_416x240_60_val.json", 416, 240, 60, 471, 129),
    "BlowingBubbles": ("D", "ClassD/BlowingBubbles_416x240_50.yuv", "BlowingBubbles_416x240_50_val.json", 416, 240, 50, 403, 97),
    "RaceHorses": ("D", "ClassD/RaceHorses_416x240_30.yuv", "RaceHorses_416x240_30_val.json", 416, 240, 30, 235, 65),
}

_ARCHIVE_SUFFIXES = (".zip", ".tar", ".tar.gz", ".tgz", ".tar.bz2", ".tbz2", ".gz", ".bz2")


def _extract_single_archive(archive_path: Path, dest_dir: Path) -> List[Path]:
    """Extracts zip/tar/gz/bz2 archive safely into `dest_dir` and returns extracted paths."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    name_low = archive_path.name.lower()
    extracted: List[Path] = []
    if name_low.endswith(".zip"):
        with zipfile.ZipFile(archive_path, "r") as zf:
            zf.extractall(dest_dir)
            extracted.extend(dest_dir / n for n in zf.namelist())
    elif name_low.endswith((".tar", ".tar.gz", ".tgz", ".tar.bz2", ".tbz2")):
        with tarfile.open(archive_path, "r:*") as tf:
            tf.extractall(dest_dir)
            extracted.extend(dest_dir / m.name for m in tf.getmembers())
    elif name_low.endswith(".gz"):
        out_p = dest_dir / archive_path.name[:-3]
        if not out_p.exists():
            with gzip.open(archive_path, "rb") as src, open(out_p, "wb") as dst:
                shutil.copyfileobj(src, dst)
        extracted.append(out_p)
    elif name_low.endswith(".bz2"):
        out_p = dest_dir / archive_path.name[:-4]
        if not out_p.exists():
            with bz2.open(archive_path, "rb") as src, open(out_p, "wb") as dst:
                shutil.copyfileobj(src, dst)
        extracted.append(out_p)
    return extracted


def _extract_nested_zips(root_dir: Path, max_depth: int = 2) -> None:
    """Extracts nested `.zip` archives commonly bundled inside SFU-HW-Objects-v1 downloads."""
    seen = set()
    for _ in range(max_depth):
        zips = [p for p in sorted(root_dir.rglob("*.zip")) if p.resolve() not in seen]
        if not zips:
            break
        for zp in zips:
            seen.add(zp.resolve())
            sub_dest = zp.parent / zp.stem
            if sub_dest.is_dir() and any(sub_dest.iterdir()):
                continue
            print(f"[Labels] Extracting nested archive: {zp.name} -> {sub_dest}", flush=True)
            try:
                _extract_single_archive(zp, sub_dest)
            except Exception as exc:
                print(f"[Warning] Failed to extract nested archive {zp}: {exc}", flush=True)


def download_sfu_labels_mendeley(labels_dir: Path, timeout: int = 60) -> bool:
    """Attempts to download SFU-HW-Objects-v1 annotations via Mendeley Data v2 public API."""
    labels_dir.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(
        MENDELEY_FILES_API,
        headers={"User-Agent": "Mozilla/5.0 (compatible; T-SCOPE-SFU-Prep/1.0)", "Accept": "application/json"},
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
    except Exception as exc:
        print(f"[Warning] Mendeley API request failed: {exc}", flush=True)
        print(f"  Manual download (Mendeley Data): {MENDELEY_PAGE_URL}", flush=True)
        print(f"  Manual download (FRDR mirror):   {FRDR_DOI_URL}", flush=True)
        return False

    files = payload if isinstance(payload, list) else payload.get("files", payload.get("data", []))
    if not files:
        print("[Warning] Mendeley API returned 0 files.", flush=True)
        print(f"  Manual download (Mendeley Data): {MENDELEY_PAGE_URL}", flush=True)
        print(f"  Manual download (FRDR mirror):   {FRDR_DOI_URL}", flush=True)
        return False

    downloaded_any = False
    for ent in files:
        fname = str(ent.get("filename") or ent.get("name") or "").strip()
        dl_url = ""
        if isinstance(ent.get("content_details"), dict):
            dl_url = str(ent["content_details"].get("download_url") or "")
        if not dl_url:
            dl_url = str(ent.get("download_url") or ent.get("url") or "")
        if not fname or not dl_url:
            continue
        dst_file = labels_dir / fname
        if not dst_file.is_file() or dst_file.stat().st_size == 0:
            print(f"[Labels] Downloading {fname}...", flush=True)
            dl_req = urllib.request.Request(dl_url, headers={"User-Agent": "Mozilla/5.0"})
            try:
                with urllib.request.urlopen(dl_req, timeout=max(timeout, 180)) as resp, open(dst_file, "wb") as out_f:
                    shutil.copyfileobj(resp, out_f)
            except Exception as exc:
                print(f"[Warning] Failed downloading {fname}: {exc} (Mendeley public-files may return Cloudflare 403; use --download_m59143 or browser download)", flush=True)
                continue
        downloaded_any = True
        if dst_file.name.lower().endswith(_ARCHIVE_SUFFIXES):
            print(f"[Labels] Extracting {dst_file.name} -> {labels_dir}", flush=True)
            try:
                _extract_single_archive(dst_file, labels_dir)
            except Exception as exc:
                print(f"[Warning] Failed extracting {dst_file.name}: {exc}", flush=True)

    if downloaded_any:
        _extract_nested_zips(labels_dir, max_depth=2)
        return True

    print(f"  Manual download (Mendeley Data): {MENDELEY_PAGE_URL}", flush=True)
    print(f"  Manual download (FRDR mirror):   {FRDR_DOI_URL}", flush=True)
    return False


def _download_range_slice(
    url: str,
    dst_path: Path,
    start_byte: int,
    end_byte: int,
    retries: int = 3,
    timeout: int = 120,
) -> None:
    """Downloads exact HTTP byte range `[start_byte, end_byte]` atomically with urllib + curl fallback."""
    expected_bytes = end_byte - start_byte + 1
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    if dst_path.is_file() and dst_path.stat().st_size == expected_bytes:
        print(f"[m59143 YUV] Already ready: {dst_path.name} ({expected_bytes / 1e6:.2f} MB)", flush=True)
        return

    tmp_path = dst_path.with_suffix(dst_path.suffix + ".tmp")
    last_err: Optional[Exception] = None
    for attempt in range(1, retries + 1):
        try:
            tmp_path.unlink(missing_ok=True)
            req = urllib.request.Request(
                url,
                headers={"User-Agent": "Mozilla/5.0", "Range": f"bytes={start_byte}-{end_byte}"},
            )
            written = 0
            last_report = 0
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                status = getattr(resp, "status", resp.getcode())
                if status != 206:
                    raise RuntimeError(f"Expected HTTP 206 Partial Content, got {status}")
                with open(tmp_path, "wb") as out_f:
                    while True:
                        chunk = resp.read(4 * 1024 * 1024)
                        if not chunk:
                            break
                        out_f.write(chunk)
                        written += len(chunk)
                        if written - last_report >= 64 * 1024 * 1024 or written == expected_bytes:
                            pct = 100.0 * written / max(1, expected_bytes)
                            print(f"  {dst_path.name}: {written / 1e6:.1f}/{expected_bytes / 1e6:.1f} MB ({pct:.0f}%)", flush=True)
                            last_report = written
            if written != expected_bytes:
                raise RuntimeError(f"Incomplete range download for {dst_path.name}: {written} != {expected_bytes}")
            tmp_path.replace(dst_path)
            return
        except Exception as exc:
            last_err = exc
            print(f"[Warning] urllib Range attempt {attempt}/{retries} failed for {dst_path.name}: {exc}", flush=True)

    # Fallback via curl.exe / curl if urllib redirect stripped Range header
    curl_bin = shutil.which("curl.exe") or shutil.which("curl")
    if curl_bin:
        try:
            tmp_path.unlink(missing_ok=True)
            print(f"[m59143 YUV] Retrying {dst_path.name} with {curl_bin} -r {start_byte}-{end_byte}...", flush=True)
            res = subprocess.run(
                [curl_bin, "-fSL", "--retry", "3", "-r", f"{start_byte}-{end_byte}", "-o", str(tmp_path), url],
                check=False,
            )
            if res.returncode == 0 and tmp_path.is_file() and tmp_path.stat().st_size == expected_bytes:
                tmp_path.replace(dst_path)
                return
            last_err = RuntimeError(f"curl exit={res.returncode}, size={tmp_path.stat().st_size if tmp_path.exists() else 0}")
        except Exception as exc:
            last_err = exc
    tmp_path.unlink(missing_ok=True)
    raise RuntimeError(f"Failed downloading {dst_path.name} from {url}: {last_err}")


def download_m59143_dataset(
    yuv_root: Path,
    label_root: Path,
    classes: Optional[Sequence[str]] = None,
) -> None:
    """
    Downloads the official MPEG-VCM m59143 SFU-HW-Objects-v1 benchmark (14 sequences, Classes A--D):
      - Official COCO JSON annotations from InterDigitalInc/CompressAI-Vision
      - Exact `[frame_skip : frame_skip + num_frames]` raw YUV420p slices from HuggingFace `sjcalan/HEVC`
    """
    allowed = (
        {str(c).strip().upper().replace("CLASS", "").strip(" _") for c in classes if str(c).strip()}
        if classes
        else {"A", "B", "C", "D"}
    )
    selected = [(k, v) for k, v in SFU_M59143_SPECS.items() if v[0] in allowed]
    total_mb = sum((w * h * 3 // 2) * nf for _, (_, _, _, w, h, _, _, nf) in selected) / 1e6
    print(f"[m59143] Fetching {len(selected)} sequences ({total_mb:.1f} MB total YUV slices)...", flush=True)

    for cname, (hcls, hf_rel, json_name, w, h, fps, fskip, nf) in selected:
        lbl_dst = label_root / f"Class{hcls}" / f"{cname}.json"
        lbl_dst.parent.mkdir(parents=True, exist_ok=True)
        if not (lbl_dst.is_file() and lbl_dst.stat().st_size > 100):
            jurl = f"{M59143_JSON_BASE}/{json_name}"
            print(f"[m59143 JSON] Downloading {json_name} -> {lbl_dst}", flush=True)
            req = urllib.request.Request(jurl, headers={"User-Agent": "Mozilla/5.0"})
            raw_txt = urllib.request.urlopen(req, timeout=60).read().decode("utf-8")
            parsed = json.loads(raw_txt)
            if "images" not in parsed or "annotations" not in parsed:
                raise RuntimeError(f"Invalid COCO JSON downloaded from {jurl}")
            tmp_j = lbl_dst.with_suffix(".json.tmp")
            tmp_j.write_text(raw_txt, encoding="utf-8")
            tmp_j.replace(lbl_dst)
        else:
            print(f"[m59143 JSON] Already ready: {lbl_dst.name}", flush=True)

        frame_bytes = (w * h * 3) // 2
        start_b = fskip * frame_bytes
        end_b = (fskip + nf) * frame_bytes - 1
        yuv_dst = yuv_root / f"Class{hcls}" / f"{cname}_{w}x{h}_{fps}.yuv"
        yuv_url = f"{HF_HEVC_YUV_BASE}/{hf_rel}"
        print(f"[m59143 YUV] Fetching {cname} frames [{fskip}..{fskip + nf - 1}] ({(end_b - start_b + 1) / 1e6:.1f} MB)", flush=True)
        _download_range_slice(yuv_url, yuv_dst, start_b, end_b)


def download_kaggle_hevc_class_b(yuv_staging_dir: Path) -> bool:
    """Optionally pulls Class B HEVC YUV sequences from Kaggle (`minhngt02/hevc-b`)."""
    if shutil.which("kaggle") is None:
        print("[Warning] 'kaggle' CLI not found; skip --download_kaggle_hevc_b.", flush=True)
        return False
    yuv_staging_dir.mkdir(parents=True, exist_ok=True)
    cmd = [
        "kaggle", "datasets", "download", "-d", KAGGLE_HEVC_B_SLUG,
        "-p", str(yuv_staging_dir), "--unzip",
    ]
    print(f"[Kaggle] Running: {' '.join(cmd)}", flush=True)
    res = subprocess.run(cmd, check=False)
    if res.returncode != 0:
        print(f"[Warning] Kaggle download failed (exit {res.returncode}). Check ~/.kaggle/kaggle.json.", flush=True)
        return False
    return True


def _place_file(src: Path, dst: Path, link_mode: str) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() or dst.is_symlink():
        return
    if link_mode == "copy":
        shutil.copy2(src, dst)
        return
    try:
        os.symlink(src.resolve(), dst)
    except OSError:
        shutil.copy2(src, dst)


def ingest_and_canonicalize_yuvs(
    source_dirs: List[Path],
    yuv_root: Path,
    extract_archives: bool = False,
    link_mode: str = "symlink",
) -> int:
    """Scans `source_dirs` for `.yuv`, `.y4m`, and optional archives; normalizes into `yuv/Class{A..E}/`."""
    yuv_root.mkdir(parents=True, exist_ok=True)
    archive_stage = yuv_root / "_extracted"
    scan_dirs = [d for d in source_dirs if d.exists()]

    if extract_archives:
        for sdir in list(scan_dirs):
            for p in sorted(sdir.rglob("*")):
                if not p.is_file():
                    continue
                if p.name.lower().endswith(_ARCHIVE_SUFFIXES):
                    out_sub = archive_stage / p.name.replace(".", "_")
                    if not out_sub.is_dir() or not any(out_sub.iterdir()):
                        print(f"[YUV] Extracting archive {p} -> {out_sub}", flush=True)
                        try:
                            _extract_single_archive(p, out_sub)
                        except Exception as exc:
                            print(f"[Warning] Failed extracting {p}: {exc}", flush=True)
        if archive_stage.is_dir():
            scan_dirs.append(archive_stage)

    if link_mode == "in_place":
        return 0

    placed = 0
    for sdir in scan_dirs:
        files = sorted(p for p in sdir.rglob("*") if p.is_file() and p.suffix.lower() in (".yuv", ".y4m"))
        for fpath in files:
            canonical_name, hevc_cls, w, h, fps = infer_sfu_sequence_info(fpath)
            if canonical_name not in SFU_HW_SEQUENCES or hevc_cls not in ("A", "B", "C", "D", "E"):
                continue
            dst_name = f"{canonical_name}_{w}x{h}_{fps}.yuv"
            dst_path = yuv_root / f"Class{hevc_cls}" / dst_name
            if dst_path.exists() or dst_path.is_symlink():
                continue
            if fpath.suffix.lower() == ".y4m":
                if shutil.which("ffmpeg") is None:
                    print(f"[Warning] ffmpeg missing; cannot convert {fpath}", flush=True)
                    continue
                dst_path.parent.mkdir(parents=True, exist_ok=True)
                print(f"[YUV] Converting {fpath.name} -> {dst_path}", flush=True)
                res = subprocess.run(
                    ["ffmpeg", "-y", "-loglevel", "error", "-i", str(fpath), "-f", "rawvideo", "-pix_fmt", "yuv420p", str(dst_path)],
                    check=False,
                )
                if res.returncode != 0:
                    print(f"[Warning] ffmpeg conversion failed for {fpath}", flush=True)
                    continue
            else:
                _place_file(fpath, dst_path, link_mode=link_mode)
            placed += 1
    return placed


def verify_sfu_dataset(
    yuv_root: Path,
    label_root: Optional[Path],
    gop_len: int = 32,
) -> Dict[str, Any]:
    """
    Verifies all 18 canonical SFU-HW-Objects-v1 sequences for raw YUV frame integrity,
    label resolution, GT box counts, active COCO classes, and RaceHorses C/D isolation.
    """
    helper_ds = RealVCMVideoDataset(
        data_root=str(yuv_root) if yuv_root.exists() else "",
        shard_id=0,
        num_shards=1,
        clip_len=gop_len,
        stride=gop_len,
        img_size=(384, 640),
        is_train=False,
        sfu_label_root=str(label_root) if (label_root and label_root.exists()) else None,
        dataset_filter="sfu_hw",
        strict_sfu_labels=False,
    )

    by_canonical: Dict[str, Dict[str, Any]] = {}
    if yuv_root.exists():
        for yp in sorted(yuv_root.rglob("*.yuv")):
            cname, hcls, w, h, fps = infer_sfu_sequence_info(yp)
            if cname in SFU_HW_SEQUENCES and cname not in by_canonical:
                by_canonical[cname] = {"path": yp, "class": hcls, "w": w, "h": h, "fps": fps}

    rows: List[Dict[str, Any]] = []
    label_src_by_seq: Dict[str, str] = {}
    ok_count = 0

    for cname, (exp_w, exp_h, exp_fps, hcls) in SFU_HW_SEQUENCES.items():
        exp_frames = SFU_HW_EXPECTED_FRAMES[cname]
        info = by_canonical.get(cname)
        if info is None:
            rows.append({
                "sequence": cname,
                "class": hcls,
                "status": "MISSING_YUV",
                "expected_hw": f"{exp_w}x{exp_h}",
                "expected_frames": exp_frames,
                "actual_frames": 0,
                "gop32_clips": 0,
                "label_format": "none",
                "label_source": "",
                "annotated_frames": 0,
                "total_gt_boxes": 0,
                "active_classes": 0,
            })
            continue

        yp: Path = info["path"]
        w, h = int(info["w"]), int(info["h"])
        frame_bytes = (w * h * 3) // 2
        fsize = yp.stat().st_size
        actual_frames = fsize // max(1, frame_bytes)
        exact_multiple = (fsize % max(1, frame_bytes) == 0) and fsize > 0
        gop_clips = actual_frames // gop_len

        txt_idx, json_recs, lbl_src = helper_ds._resolve_sfu_sequence_labels(
            yuv_path=yp,
            canonical_name=cname,
            hevc_class=hcls,
            orig_stem=yp.stem,
            expected_hw=(h, w),
        )

        lbl_fmt = "none"
        ann_frames = 0
        total_boxes = 0
        cls_set = set()
        if json_recs is not None:
            lbl_fmt = "coco_json"
            ann_frames = len(json_recs)
            for recs in json_recs.values():
                total_boxes += len(recs)
                for r in recs:
                    cls_set.add(int(r[5]))
        elif txt_idx is not None:
            lbl_fmt = "yolo_txt"
            ann_frames = len(txt_idx)
            for tp in txt_idx.values():
                recs = parse_yolo_label_with_classes(tp, w, h)
                total_boxes += len(recs)
                for r in recs:
                    cls_set.add(int(r[5]))

        if lbl_src:
            label_src_by_seq[cname] = str(Path(lbl_src).resolve())

        if not exact_multiple or (w, h) != (exp_w, exp_h) or actual_frames < gop_len:
            status = "SIZE_MISMATCH"
        elif lbl_fmt == "none":
            status = "MISSING_LABELS"
        else:
            status = "OK"
            ok_count += 1

        rows.append({
            "sequence": cname,
            "class": hcls,
            "status": status,
            "expected_hw": f"{exp_w}x{exp_h}",
            "actual_hw": f"{w}x{h}",
            "yuv_path": str(yp),
            "expected_frames": exp_frames,
            "actual_frames": actual_frames,
            "exact_frame_bytes": exact_multiple,
            "gop32_clips": gop_clips,
            "label_format": lbl_fmt,
            "label_source": lbl_src or "",
            "annotated_frames": ann_frames,
            "total_gt_boxes": total_boxes,
            "active_classes": len(cls_set),
        })

    # Explicit collision guard for RaceHorses Class C vs Class D
    if "RaceHorsesC" in label_src_by_seq and "RaceHorses" in label_src_by_seq:
        if label_src_by_seq["RaceHorsesC"] == label_src_by_seq["RaceHorses"]:
            raise RuntimeError(
                f"RaceHorses Class C and Class D resolved to the SAME label source: {label_src_by_seq['RaceHorsesC']}"
            )

    return {
        "yuv_root": str(yuv_root),
        "label_root": str(label_root) if label_root else "",
        "gop_len": int(gop_len),
        "total_expected_sequences": len(SFU_HW_SEQUENCES),
        "ok_sequences": ok_count,
        "total_gop32_clips": sum(int(r["gop32_clips"]) for r in rows if r["status"] == "OK"),
        "sequences": rows,
    }


def _print_verification_table(manifest: Dict[str, Any]) -> None:
    hdr = f"{'Seq':<16} {'Cls':<4} {'Res':<10} {'Frames':<10} {'GOP32':<6} {'Fmt':<10} {'Boxes':<7} {'C':<3} {'Status'}"
    print("\n" + hdr)
    print("-" * len(hdr))
    for r in manifest["sequences"]:
        fr_txt = f"{r['actual_frames']}/{r['expected_frames']}"
        print(
            f"{r['sequence']:<16} {r['class']:<4} {r.get('actual_hw', r['expected_hw']):<10} "
            f"{fr_txt:<10} {r['gop32_clips']:<6} {r['label_format']:<10} {r['total_gt_boxes']:<7} "
            f"{r['active_classes']:<3} {r['status']}"
        )
    print(
        f"\nSummary: {manifest['ok_sequences']}/{manifest['total_expected_sequences']} sequences OK "
        f"({manifest['total_gop32_clips']} complete GOP={manifest['gop_len']} clips)."
    )
    missing_lbl = [r["sequence"] for r in manifest["sequences"] if r["status"] == "MISSING_LABELS"]
    missing_yuv = [r["sequence"] for r in manifest["sequences"] if r["status"] == "MISSING_YUV"]
    if missing_lbl:
        print(f"\n[Action] Missing labels for: {', '.join(missing_lbl)}")
        print(f"  1) Mendeley Data: {MENDELEY_PAGE_URL}")
        print(f"  2) FRDR mirror:   {FRDR_DOI_URL}")
    if missing_yuv:
        print(f"\n[Action] Missing raw YUV sequences for: {', '.join(missing_yuv)}")
        print(f"  - Class B quick fetch via Kaggle: --download_kaggle_hevc_b ({KAGGLE_HEVC_B_SLUG})")
        print("  - All 18 HEVC CTC sequences (Classes A--E): ITU-T JCT-VC archive / university mirrors (place in Drive & pass --yuv_source_dirs).")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Prepare, canonicalize & verify SFU-HW-Objects-v1 (18 sequences, Classes A--E)")
    p.add_argument("--target_dir", type=str, required=True, help="Root output directory (creates yuv/ and labels/)")
    p.add_argument("--yuv_root", type=str, default="", help="Override YUV directory (defaults to <target_dir>/yuv)")
    p.add_argument("--label_root", type=str, default="", help="Override label directory (defaults to <target_dir>/labels)")
    p.add_argument("--download_labels", action="store_true", help="Attempt download from Mendeley Data public API")
    p.add_argument("--download_m59143", action="store_true", help="Download official MPEG-VCM m59143 subset (14 seqs, Classes A--D, ~1.7 GB YUV slices + COCO JSONs)")
    p.add_argument("--m59143_classes", nargs="+", default=["A", "B", "C", "D"], help="Classes to fetch with --download_m59143")
    p.add_argument("--labels_zip", type=str, default="", help="Extract a manually downloaded SFU-HW-Objects-v1 zip")
    p.add_argument("--yuv_source_dirs", nargs="*", default=[], help="Source folders containing raw .yuv/.y4m or archives")
    p.add_argument("--extract_archives", action="store_true", help="Extract zip/tar/gz/bz2 archives in --yuv_source_dirs")
    p.add_argument("--download_kaggle_hevc_b", action="store_true", help="Fetch Class B sequences via Kaggle minhngt02/hevc-b")
    p.add_argument("--link_mode", choices=["symlink", "copy", "in_place"], default="symlink")
    p.add_argument("--gop_len", type=int, default=32)
    p.add_argument("--verify_only", action="store_true")
    p.add_argument("--strict_all_18", action="store_true", help="Exit non-zero if fewer than 18/18 sequences pass OK")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    target = Path(args.target_dir)
    yuv_root = Path(args.yuv_root) if args.yuv_root else (target / "yuv")
    label_root = Path(args.label_root) if args.label_root else (target / "labels")
    target.mkdir(parents=True, exist_ok=True)

    if not args.verify_only:
        if args.download_m59143:
            download_m59143_dataset(yuv_root=yuv_root, label_root=label_root, classes=args.m59143_classes)
        if args.labels_zip:
            zp = Path(args.labels_zip)
            if not zp.is_file():
                raise FileNotFoundError(f"--labels_zip not found: {zp}")
            print(f"[Labels] Extracting {zp} -> {label_root}", flush=True)
            _extract_single_archive(zp, label_root)
            _extract_nested_zips(label_root, max_depth=2)
        elif args.download_labels:
            download_sfu_labels_mendeley(label_root)

        source_dirs = [Path(d) for d in args.yuv_source_dirs if d]
        if args.download_kaggle_hevc_b:
            k_stage = target / "_kaggle_hevc_b"
            if download_kaggle_hevc_class_b(k_stage):
                source_dirs.append(k_stage)

        if source_dirs and args.link_mode != "in_place":
            n_placed = ingest_and_canonicalize_yuvs(
                source_dirs=source_dirs,
                yuv_root=yuv_root,
                extract_archives=bool(args.extract_archives),
                link_mode=args.link_mode,
            )
            print(f"[YUV] Canonicalized {n_placed} sequence file(s) into {yuv_root}", flush=True)
        elif source_dirs and args.link_mode == "in_place" and not args.yuv_root:
            yuv_root = source_dirs[0]

    manifest = verify_sfu_dataset(yuv_root=yuv_root, label_root=label_root, gop_len=args.gop_len)
    manifest_path = target / "sfu_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    _print_verification_table(manifest)
    print(f"[Manifest] Wrote {manifest_path}", flush=True)

    if args.strict_all_18 and manifest["ok_sequences"] < manifest["total_expected_sequences"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
