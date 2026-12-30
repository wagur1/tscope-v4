import json
import re
_NON_DIGIT_RE = re.compile(r"\D")
_TRAILING_INT_RE = re.compile(r"(\d+)$")
_RES_RE = re.compile(r"(\d+)x(\d+)", re.IGNORECASE)
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset
from PIL import Image


# Official MPEG-VCM / HEVC CTC 18 sequences in SFU-HW-Objects-v1 (Choi & Bajic)
SFU_HW_SEQUENCES: Dict[str, Tuple[int, int, int, str]] = {
    # SeqName: (Width, Height, FPS, Class)
    "Traffic": (2560, 1600, 30, "A"),
    "PeopleOnStreet": (2560, 1600, 30, "A"),
    "Kimono": (1920, 1080, 24, "B"),
    "ParkScene": (1920, 1080, 24, "B"),
    "Cactus": (1920, 1080, 50, "B"),
    "BasketballDrive": (1920, 1080, 50, "B"),
    "BQTerrace": (1920, 1080, 60, "B"),
    "BasketballDrill": (832, 480, 50, "C"),
    "BQMall": (832, 480, 60, "C"),
    "PartyScene": (832, 480, 50, "C"),
    "RaceHorsesC": (832, 480, 30, "C"),
    "BasketballPass": (416, 240, 50, "D"),
    "BQSquare": (416, 240, 60, "D"),
    "BlowingBubbles": (416, 240, 50, "D"),
    "RaceHorses": (416, 240, 30, "D"),
    "FourPeople": (1280, 720, 60, "E"),
    "Johnny": (1280, 720, 60, "E"),
    "KristenAndSara": (1280, 720, 60, "E"),
}

# Expected full frame counts for the 18 standard HEVC CTC / SFU-HW-Objects-v1 sequences
SFU_HW_EXPECTED_FRAMES: Dict[str, int] = {
    "Traffic": 150,
    "PeopleOnStreet": 150,
    "Kimono": 240,
    "ParkScene": 240,
    "Cactus": 500,
    "BasketballDrive": 500,
    "BQTerrace": 600,
    "BasketballDrill": 500,
    "BQMall": 600,
    "PartyScene": 500,
    "RaceHorsesC": 300,
    "BasketballPass": 500,
    "BQSquare": 600,
    "BlowingBubbles": 500,
    "RaceHorses": 300,
    "FourPeople": 600,
    "Johnny": 600,
    "KristenAndSara": 600,
}

# Standard 80-class YOLO 0-based index -> Torchvision 91-class COCO 1-based category ID
YOLO80_TO_COCO91: List[int] = [
    1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 14, 15, 16, 17, 18, 19, 20, 21,
    22, 23, 24, 25, 27, 28, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42,
    43, 44, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61,
    62, 63, 64, 65, 67, 70, 72, 73, 74, 75, 76, 77, 78, 79, 80, 81, 82, 84,
    85, 86, 87, 88, 89, 90,
]

# Standard 80 COCO class names in YOLO 0..79 order
COCO80_NAMES: Tuple[str, ...] = (
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck",
    "boat", "traffic light", "fire hydrant", "stop sign", "parking meter", "bench",
    "bird", "cat", "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra",
    "giraffe", "backpack", "umbrella", "handbag", "tie", "suitcase", "frisbee",
    "skis", "snowboard", "sports ball", "kite", "baseball bat", "baseball glove",
    "skateboard", "surfboard", "tennis racket", "bottle", "wine glass", "cup",
    "fork", "knife", "spoon", "bowl", "banana", "apple", "sandwich", "orange",
    "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair", "couch",
    "potted plant", "bed", "dining table", "toilet", "tv", "laptop", "mouse",
    "remote", "keyboard", "cell phone", "microwave", "oven", "toaster", "sink",
    "refrigerator", "book", "clock", "vase", "scissors", "teddy bear", "hair drier",
    "toothbrush",
)


def _norm_coco_name(name: str) -> str:
    return re.sub(r"[\s_-]+", " ", str(name).strip().lower())


COCO_NAME_TO_COCO91: Dict[str, int] = {
    **{_norm_coco_name(n): cid for n, cid in zip(COCO80_NAMES, YOLO80_TO_COCO91)},
    "motorbike": 4,
    "aeroplane": 5,
    "sofa": 63,
    "tvmonitor": 62,
    "pottedplant": 64,
    "diningtable": 67,
    "cellphone": 77,
    "hair dryer": 89,
    "hairdryer": 89,
    "trafficlight": 10,
    "firehydrant": 13,
    "stopsign": 14,
    "parkingmeter": 15,
    "sportsball": 37,
    "baseballbat": 39,
    "baseballglove": 40,
    "tennisracket": 43,
    "wineglass": 46,
    "hotdog": 58,
    "teddybear": 88,
}

_COCO91_ID_SET = set(YOLO80_TO_COCO91)
_SFU_PREFIX_TO_CANONICAL: Dict[str, str] = {
    "traffic": "Traffic",
    "peopleonstreet": "PeopleOnStreet",
    "kimono1": "Kimono",
    "kimono": "Kimono",
    "parkscene": "ParkScene",
    "cactus": "Cactus",
    "basketballdrive": "BasketballDrive",
    "bqterrace": "BQTerrace",
    "basketballdrill": "BasketballDrill",
    "bqmall": "BQMall",
    "partyscene": "PartyScene",
    "racehorsesc": "RaceHorsesC",
    "basketballpass": "BasketballPass",
    "bqsquare": "BQSquare",
    "blowingbubbles": "BlowingBubbles",
    "racehorsesd": "RaceHorses",
    "racehorses": "RaceHorses",
    "fourpeople": "FourPeople",
    "johnny": "Johnny",
    "kristenandsara": "KristenAndSara",
}
_SFU_SKIP_TXT_STEMS = frozenset({"readme", "classes", "names", "notes", "license", "info"})


def _sfu_class_hint_from_path(path_str: str) -> Optional[str]:
    low = path_str.replace("\\", "/").lower()
    if re.search(r"(?:^|/)(?:class[ _]?c|c)(?:/|$)", low):
        return "C"
    if re.search(r"(?:^|/)(?:class[ _]?d|d)(?:/|$)", low):
        return "D"
    if re.search(r"(?:^|/)(?:class[ _]?a|a)(?:/|$)", low):
        return "A"
    if re.search(r"(?:^|/)(?:class[ _]?b|b)(?:/|$)", low):
        return "B"
    if re.search(r"(?:^|/)(?:class[ _]?e|e)(?:/|$)", low):
        return "E"
    return None


def infer_sfu_sequence_info(
    name_or_path: Union[str, Path],
    width: Optional[int] = None,
    height: Optional[int] = None,
) -> Tuple[str, str, int, int, int]:
    """
    Infers `(canonical_name, hevc_class, width, height, fps)` for any SFU-HW-Objects-v1 /
    HEVC CTC sequence filename or path, disambiguating `RaceHorses` (Class C 832x480 vs
    Class D 416x240) and normalizing aliases (`Kimono1`, `BasketBallDrill`, `*_crop`).
    """
    p = Path(name_or_path)
    stem = p.stem if p.suffix else p.name
    path_str = str(name_or_path)

    res_match = _RES_RE.search(stem)
    parsed_w = int(width) if width is not None else (int(res_match.group(1)) if res_match else None)
    parsed_h = int(height) if height is not None else (int(res_match.group(2)) if res_match else None)

    prefix_raw = stem.split("_")[0]
    prefix_key = re.sub(r"[^a-z0-9]", "", prefix_raw.lower())

    canonical: Optional[str] = None
    if prefix_key.startswith("racehorses"):
        hint = _sfu_class_hint_from_path(path_str)
        if parsed_w == 832 or parsed_h == 480 or prefix_key == "racehorsesc" or hint == "C":
            canonical = "RaceHorsesC"
        elif parsed_w == 416 or parsed_h == 240 or prefix_key == "racehorsesd" or hint == "D":
            canonical = "RaceHorses"
        else:
            canonical = "RaceHorses"
    elif prefix_key in _SFU_PREFIX_TO_CANONICAL:
        canonical = _SFU_PREFIX_TO_CANONICAL[prefix_key]
    else:
        for key, cname in sorted(_SFU_PREFIX_TO_CANONICAL.items(), key=lambda kv: -len(kv[0])):
            if prefix_key.startswith(key):
                if key == "racehorses":
                    hint = _sfu_class_hint_from_path(path_str)
                    if parsed_w == 832 or parsed_h == 480 or hint == "C":
                        canonical = "RaceHorsesC"
                    else:
                        canonical = "RaceHorses"
                else:
                    canonical = cname
                break

    if canonical is not None and canonical in SFU_HW_SEQUENCES:
        def_w, def_h, def_fps, hevc_cls = SFU_HW_SEQUENCES[canonical]
        out_w = parsed_w if parsed_w is not None else def_w
        out_h = parsed_h if parsed_h is not None else def_h
        fps_m = re.search(r"_\d+x\d+_(\d+)", stem, re.IGNORECASE)
        out_fps = int(fps_m.group(1)) if fps_m else def_fps
        return canonical, hevc_cls, out_w, out_h, out_fps

    out_w = parsed_w if parsed_w is not None else 416
    out_h = parsed_h if parsed_h is not None else 240
    fps_m = re.search(r"_\d+x\d+_(\d+)", stem, re.IGNORECASE)
    out_fps = int(fps_m.group(1)) if fps_m else 30
    hint = _sfu_class_hint_from_path(path_str)
    hevc_cls = hint if hint in ("A", "B", "C", "D", "E") else "UNKNOWN"
    return prefix_raw, hevc_cls, out_w, out_h, out_fps


def _sfu_sequence_aliases(canonical_name: str, orig_stem: str) -> List[str]:
    base_aliases: Dict[str, List[str]] = {
        "Kimono": ["Kimono", "Kimono1"],
        "RaceHorsesC": ["RaceHorsesC", "RaceHorses_832x480_30", "RaceHorses"],
        "RaceHorses": ["RaceHorsesD", "RaceHorses_416x240_30", "RaceHorses"],
    }
    raw_list = [orig_stem, *base_aliases.get(canonical_name, [canonical_name])]
    orig_prefix = orig_stem.split("_")[0]
    if orig_prefix:
        raw_list.append(orig_prefix)
    seen = set()
    out: List[str] = []
    for item in raw_list:
        k = item.lower()
        if item and k not in seen:
            seen.add(k)
            out.append(item)
    return out


def _index_sfu_txt_dir(txt_dir: Path, expected_hw: Optional[Tuple[int, int]] = None) -> Optional[Dict[int, Path]]:
    if not txt_dir.is_dir():
        return None
    raw_map: Dict[int, Path] = {}
    for p in sorted(txt_dir.iterdir()):
        if not p.is_file() or p.suffix.lower() != ".txt":
            continue
        stem_low = p.stem.lower()
        if stem_low in _SFU_SKIP_TXT_STEMS:
            continue
        if expected_hw is not None:
            rm = _RES_RE.search(p.stem)
            if rm is not None and (int(rm.group(1)), int(rm.group(2))) != (expected_hw[1], expected_hw[0]):
                return None
        m = _TRAILING_INT_RE.search(p.stem)
        if m is None:
            continue
        f_idx = int(m.group(1))
        if f_idx not in raw_map:
            raw_map[f_idx] = p
    if not raw_map:
        return None
    offset = 1 if (min(raw_map.keys()) == 1 and 0 not in raw_map) else 0
    return {k - offset: v for k, v in sorted(raw_map.items())}


def parse_sfu_coco_json_annotations(
    json_path: Path,
) -> Dict[int, List[Tuple[float, float, float, float, int, int]]]:
    """
    Parses a COCO-format JSON annotation file for an SFU-HW-Objects-v1 sequence into
    `{0_based_frame_idx: [(x1, y1, x2, y2, ann_id, coco91_cls), ...]}`.
    """
    data = json.loads(json_path.read_text(encoding="utf-8"))
    cat_map: Dict[int, int] = {}
    for cat in data.get("categories", []):
        raw_cid = int(cat.get("id", -1))
        name_norm = _norm_coco_name(cat.get("name", ""))
        if name_norm in COCO_NAME_TO_COCO91:
            cat_map[raw_cid] = COCO_NAME_TO_COCO91[name_norm]
        elif raw_cid in _COCO91_ID_SET:
            cat_map[raw_cid] = raw_cid
        elif 0 <= raw_cid < len(YOLO80_TO_COCO91):
            cat_map[raw_cid] = YOLO80_TO_COCO91[raw_cid]

    img_raw_frame: Dict[int, int] = {}
    for img in data.get("images", []):
        img_id = int(img["id"])
        raw_idx: Optional[int] = None
        if "frame_id" in img and img["frame_id"] is not None:
            raw_idx = int(img["frame_id"])
        else:
            fname = str(img.get("file_name", ""))
            m = _TRAILING_INT_RE.search(Path(fname).stem)
            if m is not None:
                raw_idx = int(m.group(1))
        if raw_idx is None:
            raw_idx = img_id
        img_raw_frame[img_id] = raw_idx

    offset = 1 if (img_raw_frame and min(img_raw_frame.values()) == 1 and 0 not in img_raw_frame.values()) else 0
    out: Dict[int, List[Tuple[float, float, float, float, int, int]]] = {
        idx - offset: [] for idx in img_raw_frame.values()
    }
    for row_i, ann in enumerate(data.get("annotations", [])):
        if ann.get("iscrowd", 0) == 1:
            continue
        img_id = int(ann.get("image_id", -1))
        if img_id not in img_raw_frame:
            continue
        bbox = ann.get("bbox", [])
        if len(bbox) < 4:
            continue
        x, y, bw, bh = float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3])
        if bw <= 0.0 or bh <= 0.0:
            continue
        raw_cid = int(ann.get("category_id", -1))
        if raw_cid in cat_map:
            coco_cls = cat_map[raw_cid]
        elif raw_cid in _COCO91_ID_SET:
            coco_cls = raw_cid
        elif 0 <= raw_cid < len(YOLO80_TO_COCO91):
            coco_cls = YOLO80_TO_COCO91[raw_cid]
        else:
            continue
        ann_id = int(ann.get("id", row_i + 1))
        f_idx = img_raw_frame[img_id] - offset
        out.setdefault(f_idx, []).append((x, y, x + bw, y + bh, ann_id, coco_cls))
    return out

# KITTI Multi-Object Tracking string labels -> Torchvision COCO 1-based category IDs
KITTI_TYPE_TO_COCO91: Dict[str, int] = {
    "Pedestrian": 1,
    "Person_sitting": 1,
    "Person": 1,
    "Cyclist": 2,
    "Car": 3,
    "Van": 3,
    "Truck": 8,
    "Tram": 7,
}

# Disjoint official KITTI-MOTS CVPR 2019 Train vs Val sequences (0% sequence overlap)
KITTI_TRAIN_SEQS: Tuple[str, ...] = (
    "0000", "0001", "0003", "0004", "0005", "0009",
    "0011", "0012", "0015", "0017", "0019", "0020",
)
KITTI_VAL_SEQS: Tuple[str, ...] = (
    "0002", "0006", "0007", "0008", "0010", "0013", "0014", "0016", "0018",
)

# VisDrone2019-VID categories -> Torchvision COCO 1-based category IDs
VISDRONE_CAT_TO_COCO91: Dict[int, int] = {
    1: 1,   # pedestrian -> person
    2: 1,   # people -> person
    3: 2,   # bicycle -> bicycle
    4: 3,   # car -> car
    5: 3,   # van -> car
    6: 8,   # truck -> truck
    7: 2,   # tricycle -> bicycle (nearest 2/3-wheeler in COCO)
    8: 2,   # awning-tricycle -> bicycle
    9: 6,   # bus -> bus
    10: 4,  # motor -> motorcycle
}

# UA-DETRAC vehicle_type -> Torchvision COCO 1-based category IDs
UA_DETRAC_TYPE_TO_COCO91: Dict[str, int] = {
    "car": 3,
    "van": 3,
    "bus": 6,
    "others": 8,
}


def get_shard_slice(items: List[Any], shard_id: int, num_shards: int) -> List[Any]:
    """Deterministically partitions items across `num_shards` workers."""
    if not (0 <= shard_id < num_shards):
        raise ValueError(f"shard_id={shard_id} must be in [0, {num_shards - 1}]")
    return [item for idx, item in enumerate(items) if idx % num_shards == shard_id]


def parse_mot_gt_with_tracks(
    gt_path: Path,
) -> Tuple[
    Dict[int, List[Tuple[float, float, float, float, int, int]]],
    Dict[int, List[Tuple[float, float, float, float]]],
]:
    """
    Parses MOT17 / MOT20 ground-truth file `gt/gt.txt` following official MOTChallenge protocol,
    preserving per-instance `track_id` for MOTA / IDF1 / HOTA tracking evaluation (`F11` fix).
    Format per line: `frame_id, track_id, x, y, w, h, mark, class_id, visibility`
      - Active pedestrian targets: `mark == 1 and class_id == 1` -> `(x1, y1, x2, y2, track_id, 1)`.
      - Ignore / distractor regions: `mark == 0 or class_id in (2, 7, 8, 12)` -> `(x1, y1, x2, y2)`.
    """
    active_records: Dict[int, List[Tuple[float, float, float, float, int, int]]] = {}
    ignore_boxes: Dict[int, List[Tuple[float, float, float, float]]] = {}
    if not gt_path.exists():
        return active_records, ignore_boxes

    with open(gt_path, "r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split(",")
            if len(parts) < 6:
                continue
            frame_id = int(float(parts[0]))
            track_id = int(float(parts[1]))
            x, y, w, h = float(parts[2]), float(parts[3]), float(parts[4]), float(parts[5])
            if w <= 1.0 or h <= 1.0:
                continue
            if len(parts) >= 8:
                mark = int(float(parts[6]))
                cls_id = int(float(parts[7]))
                if mark == 1 and cls_id == 1:
                    active_records.setdefault(frame_id, []).append(
                        (x, y, x + w, y + h, track_id, 1)
                    )
                elif mark == 0 or cls_id in (2, 7, 8, 12):
                    ignore_boxes.setdefault(frame_id, []).append((x, y, x + w, y + h))
            else:
                active_records.setdefault(frame_id, []).append(
                    (x, y, x + w, y + h, track_id, 1)
                )
    return active_records, ignore_boxes


def parse_mot_gt_file(
    gt_path: Path,
) -> Tuple[
    Dict[int, List[Tuple[float, float, float, float]]],
    Dict[int, List[Tuple[float, float, float, float]]],
]:
    """Backward-compatible wrapper returning `(active_boxes_by_frame, ignore_boxes_by_frame)`."""
    active_records, ignore_boxes = parse_mot_gt_with_tracks(gt_path)
    active_boxes = {
        fid: [(r[0], r[1], r[2], r[3]) for r in rows]
        for fid, rows in active_records.items()
    }
    return active_boxes, ignore_boxes


def parse_kitti_tracking_label_file(
    label_path: Path,
) -> Tuple[
    Dict[int, List[Tuple[float, float, float, float, int, int]]],
    Dict[int, List[Tuple[float, float, float, float]]],
]:
    """
    Parses KITTI Multi-Object Tracking `label_02/<seq>.txt` (`leducnhuan/kitti-tracking`):
      `frame track_id type truncated occluded alpha x1 y1 x2 y2 ...` (0-based `frame`).
    """
    active_records: Dict[int, List[Tuple[float, float, float, float, int, int]]] = {}
    ignore_boxes: Dict[int, List[Tuple[float, float, float, float]]] = {}
    if not label_path.exists():
        return active_records, ignore_boxes

    with open(label_path, "r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) < 10:
                continue
            frame_idx = int(parts[0])
            track_id = int(parts[1])
            obj_type = parts[2]
            x1, y1, x2, y2 = float(parts[6]), float(parts[7]), float(parts[8]), float(parts[9])
            if (x2 - x1) <= 1.0 or (y2 - y1) <= 1.0:
                continue
            if obj_type in KITTI_TYPE_TO_COCO91:
                coco_cls = KITTI_TYPE_TO_COCO91[obj_type]
                active_records.setdefault(frame_idx, []).append(
                    (x1, y1, x2, y2, track_id, coco_cls)
                )
            elif obj_type in ("DontCare", "Misc"):
                ignore_boxes.setdefault(frame_idx, []).append((x1, y1, x2, y2))
    return active_records, ignore_boxes


def parse_yolo_label_with_classes(
    txt_path: Path, width: int, height: int
) -> List[Tuple[float, float, float, float, int, int]]:
    """
    Parses SFU-HW-Objects-v1 YOLO format label file (`class_id cx cy w h` space- or comma-separated),
    auto-detecting normalized [0, 1] vs pixel-space `[cx, cy, w, h]` coordinates, and mapping
    0-indexed YOLO COCO class IDs to 1-based Torchvision COCO category IDs.
    """
    records: List[Tuple[float, float, float, float, int, int]] = []
    if not txt_path.exists():
        return records
    with open(txt_path, "r", encoding="utf-8") as f:
        for row_idx, line in enumerate(f):
            stripped = line.strip()
            if not stripped:
                continue
            parts = [p for p in re.split(r"[\s,]+", stripped) if p]
            if len(parts) < 5:
                continue
            yolo_cls = int(float(parts[0]))
            coco_cls = (
                YOLO80_TO_COCO91[yolo_cls]
                if 0 <= yolo_cls < len(YOLO80_TO_COCO91)
                else max(1, yolo_cls + 1)
            )
            v1, v2, v3, v4 = float(parts[1]), float(parts[2]), float(parts[3]), float(parts[4])
            if max(abs(v1), abs(v2), abs(v3), abs(v4)) <= 1.5:
                cx, cy, bw, bh = v1 * width, v2 * height, v3 * width, v4 * height
            else:
                cx, cy, bw, bh = v1, v2, v3, v4
            x1, y1 = max(0.0, cx - 0.5 * bw), max(0.0, cy - 0.5 * bh)
            x2, y2 = min(float(width), cx + 0.5 * bw), min(float(height), cy + 0.5 * bh)
            if x2 > x1 and y2 > y1:
                records.append((x1, y1, x2, y2, row_idx + 1, coco_cls))
    return records


def parse_yolo_label_file(
    txt_path: Path, width: int, height: int
) -> List[Tuple[float, float, float, float]]:
    """Backward-compatible box-only wrapper for `parse_yolo_label_with_classes`."""
    return [
        (r[0], r[1], r[2], r[3])
        for r in parse_yolo_label_with_classes(txt_path, width, height)
    ]


def parse_visdrone_vid_gt_file(
    gt_path: Path,
) -> Tuple[
    Dict[int, List[Tuple[float, float, float, float, int, int]]],
    Dict[int, List[Tuple[float, float, float, float]]],
]:
    """
    Parses VisDrone2019-VID annotation file:
      `<frame_index>,<target_id>,<bbox_left>,<bbox_top>,<bbox_width>,<bbox_height>,<score>,<object_category>,<truncation>,<occlusion>`
    Categories 0 (ignored) and 11 (others) or `score == 0` go to `ignore_boxes`;
    valid object categories map via `VISDRONE_CAT_TO_COCO91`.
    """
    active_records: Dict[int, List[Tuple[float, float, float, float, int, int]]] = {}
    ignore_boxes: Dict[int, List[Tuple[float, float, float, float]]] = {}
    if not gt_path.exists():
        return active_records, ignore_boxes

    with open(gt_path, "r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split(",")
            if len(parts) < 8:
                continue
            frame_id = int(float(parts[0]))
            track_id = int(float(parts[1]))
            x, y, w, h = float(parts[2]), float(parts[3]), float(parts[4]), float(parts[5])
            if w <= 1.0 or h <= 1.0:
                continue
            score = int(float(parts[6]))
            cat = int(float(parts[7]))
            if score == 0 or cat in (0, 11):
                ignore_boxes.setdefault(frame_id, []).append((x, y, x + w, y + h))
            elif cat in VISDRONE_CAT_TO_COCO91:
                coco_cls = VISDRONE_CAT_TO_COCO91[cat]
                active_records.setdefault(frame_id, []).append(
                    (x, y, x + w, y + h, max(1, track_id), coco_cls)
                )
    return active_records, ignore_boxes


def parse_ua_detrac_xml_file(
    xml_path: Path,
) -> Tuple[
    Dict[int, List[Tuple[float, float, float, float, int, int]]],
    List[Tuple[float, float, float, float]],
]:
    """
    Parses UA-DETRAC XML annotation `<seq>.xml` into:
      - `active_records`: `{frame_num: [(x1, y1, x2, y2, track_id, coco_cls), ...]}` (1-based `frame_num`)
      - `static_ignore_boxes`: list of scene `<ignored_region>` XYXY boxes.
    """
    active_records: Dict[int, List[Tuple[float, float, float, float, int, int]]] = {}
    static_ignores: List[Tuple[float, float, float, float]] = []
    if not xml_path.exists():
        return active_records, static_ignores

    tree = ET.parse(xml_path)
    root = tree.getroot()

    ig_elem = root.find("ignored_region")
    if ig_elem is not None:
        for box_el in ig_elem.findall("box"):
            l = float(box_el.attrib.get("left", 0.0))
            t = float(box_el.attrib.get("top", 0.0))
            w = float(box_el.attrib.get("width", 0.0))
            h = float(box_el.attrib.get("height", 0.0))
            if w > 1.0 and h > 1.0:
                static_ignores.append((l, t, l + w, t + h))

    for frame_el in root.findall("frame"):
        frame_num = int(float(frame_el.attrib.get("num", 0)))
        if frame_num <= 0:
            continue
        tgt_list = frame_el.find("target_list")
        if tgt_list is None:
            continue
        for tgt_el in tgt_list.findall("target"):
            tid = int(float(tgt_el.attrib.get("id", 0)))
            box_el = tgt_el.find("box")
            if box_el is None:
                continue
            l = float(box_el.attrib.get("left", 0.0))
            t = float(box_el.attrib.get("top", 0.0))
            w = float(box_el.attrib.get("width", 0.0))
            h = float(box_el.attrib.get("height", 0.0))
            if w <= 1.0 or h <= 1.0:
                continue
            attr_el = tgt_el.find("attribute")
            vtype = str(attr_el.attrib.get("vehicle_type", "car")).strip().lower() if attr_el is not None else "car"
            coco_cls = UA_DETRAC_TYPE_TO_COCO91.get(vtype, 3)
            active_records.setdefault(frame_num, []).append(
                (l, t, l + w, t + h, max(1, tid), coco_cls)
            )
    return active_records, static_ignores


def parse_davis_mask_png(
    mask_path: Path,
    context_pad: int = 16,
) -> Tuple[torch.Tensor, torch.Tensor, List[Tuple[float, float, float, float, int, int]]]:
    """
    Loads a DAVIS-2017 indexed PNG mask (`0=background`, `1..K=object instances`),
    returning `(m_attn [1,H,W], m_det [1,H,W], instance_records [(x1,y1,x2,y2,inst_id,1), ...])`.
    """
    arr = np.array(Image.open(mask_path))
    if arr.ndim == 3:
        arr = arr[..., 0]
    h, w = arr.shape[:2]
    fg = (arr > 0).astype(np.float32)
    m_attn = torch.from_numpy(fg).unsqueeze(0)
    k = 2 * int(context_pad) + 1
    m_det = F.max_pool2d(m_attn.unsqueeze(0), kernel_size=k, stride=1, padding=int(context_pad))[0]

    records: List[Tuple[float, float, float, float, int, int]] = []
    for inst_id in np.unique(arr):
        iid = int(inst_id)
        if iid <= 0:
            continue
        ys, xs = np.where(arr == iid)
        if len(ys) < 4:
            continue
        x1, y1 = float(xs.min()), float(ys.min())
        x2, y2 = float(xs.max() + 1), float(ys.max() + 1)
        if (x2 - x1) >= 2.0 and (y2 - y1) >= 2.0:
            records.append((x1, y1, x2, y2, iid, 1))
    return m_attn, m_det, records


def parse_kitti_mots_mask_png(
    mask_path: Path,
) -> Tuple[torch.Tensor, torch.Tensor, List[Tuple[float, float, float, float, int, int]]]:
    """
    Loads a KITTI-MOTS 16-bit PNG instance mask (`val // 1000 in {1: car, 2: ped}`, `10000: ignore`).
    Returns `(fg_mask [1,H,W], ignore_mask [1,H,W], records [(x1,y1,x2,y2,tid,coco_cls), ...])`.
    """
    arr = np.array(Image.open(mask_path), dtype=np.int32)
    cls_map = arr // 1000
    fg_arr = np.isin(cls_map, (1, 2)).astype(np.float32)
    ig_arr = (arr == 10000).astype(np.float32)
    mots_to_coco = {1: 3, 2: 1}
    records: List[Tuple[float, float, float, float, int, int]] = []
    for uid in np.unique(arr):
        u = int(uid)
        c_mots = u // 1000
        if u <= 0 or u == 10000 or c_mots not in mots_to_coco:
            continue
        ys, xs = np.where(arr == u)
        if len(ys) < 4:
            continue
        x1, y1 = float(xs.min()), float(ys.min())
        x2, y2 = float(xs.max() + 1), float(ys.max() + 1)
        if (x2 - x1) >= 2.0 and (y2 - y1) >= 2.0:
            records.append((x1, y1, x2, y2, u % 1000 + 1, mots_to_coco[c_mots]))
    return torch.from_numpy(fg_arr).unsqueeze(0), torch.from_numpy(ig_arr).unsqueeze(0), records


def _decode_rle_str_binary(rle_str: str, height: int, width: int) -> np.ndarray:
    """Decodes COCO compressed RLE string to bool `[H, W]` with pure-Python varint fallback."""
    try:
        from pycocotools import mask as coco_mask  # type: ignore

        return coco_mask.decode({"size": [int(height), int(width)], "counts": rle_str.encode("ascii")}).astype(bool)
    except Exception:
        s = rle_str.encode("ascii")
        n, i, cnts = len(s), 0, []
        while i < n:
            x, k, more = 0, 0, 1
            while more:
                c = s[i] - 48
                x |= (c & 0x1F) << (5 * k)
                more = c & 0x20
                i += 1
                k += 1
                if not more and (c & 0x10):
                    x |= -1 << (5 * k)
            if len(cnts) > 2:
                x += cnts[-2]
            cnts.append(int(x))
        tot = int(height) * int(width)
        flat = np.zeros(tot, dtype=np.uint8)
        pos, val = 0, 0
        for c in cnts:
            end = min(tot, pos + c)
            if val == 1 and end > pos:
                flat[pos:end] = 1
            pos = end
            val ^= 1
            if pos >= tot:
                break
        return flat.reshape((int(height), int(width)), order="F").astype(bool)


def parse_kitti_mots_rle_txt_file(txt_path: Path) -> Dict[int, List[Tuple[int, int, str]]]:
    """
    Parses official RWTH KITTI-MOTS `instances_txt/<seq>.txt` RLE file (`frame tid cls h w rle`),
    returning `{frame_idx: [(orig_h, orig_w, rle_str), ...]}` for active classes `cls in {1: car, 2: ped}`.
    """
    per_frame: Dict[int, List[Tuple[int, int, str]]] = {}
    if not txt_path.is_file():
        return per_frame
    with open(txt_path, "r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split(maxsplit=5)
            if len(parts) < 6:
                continue
            f_idx = int(parts[0])
            cls_id = int(parts[2])
            if cls_id not in (1, 2):
                continue
            h, w, rle_str = int(parts[3]), int(parts[4]), parts[5].strip()
            per_frame.setdefault(f_idx, []).append((h, w, rle_str))
    return per_frame


def decode_kitti_mots_rle_union(
    entries: List[Tuple[int, int, str]],
    target_h: int,
    target_w: int,
) -> Optional[torch.Tensor]:
    """Decodes and unions all instance RLE masks for a single KITTI-MOTS frame into `[1, target_h, target_w]`."""
    if not entries:
        return None
    union_mask: Optional[np.ndarray] = None
    for oh, ow, rle_str in entries:
        m = _decode_rle_str_binary(rle_str, oh, ow)
        if union_mask is None:
            union_mask = m
        elif m.shape == union_mask.shape:
            union_mask |= m
    if union_mask is None:
        return None
    t_m = torch.from_numpy(union_mask.astype(np.float32))[None, None]
    if t_m.shape[-2:] != (target_h, target_w):
        t_m = F.interpolate(t_m, size=(target_h, target_w), mode="nearest")
    return t_m[0]


def boxes_to_masks(
    boxes: Sequence[Sequence[float]],
    height: int,
    width: int,
    context_pad: int = 16,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Constructs spatial masks `M_attn` and `M_det` from bounding boxes:
      - `M_attn`: Tight object mask `[1, H, W]`
      - `M_det` : Expanded detector context mask `[1, H, W]` (`M_bg = 1 - M_det`)
    """
    m_attn = torch.zeros((1, height, width), dtype=torch.float32)
    m_det = torch.zeros((1, height, width), dtype=torch.float32)

    for box in boxes:
        x1, y1, x2, y2 = float(box[0]), float(box[1]), float(box[2]), float(box[3])
        ix1 = max(0, min(width - 1, int(round(x1))))
        iy1 = max(0, min(height - 1, int(round(y1))))
        ix2 = max(ix1 + 1, min(width, int(round(x2))))
        iy2 = max(iy1 + 1, min(height, int(round(y2))))
        m_attn[0, iy1:iy2, ix1:ix2] = 1.0

        dx1 = max(0, ix1 - context_pad)
        dy1 = max(0, iy1 - context_pad)
        dx2 = min(width, ix2 + context_pad)
        dy2 = min(height, iy2 + context_pad)
        m_det[0, dy1:dy2, dx1:dx2] = 1.0

    return m_attn, m_det


def read_raw_yuv420_frame(
    yuv_path: Path, width: int, height: int, frame_idx: int
) -> torch.Tensor:
    """
    Reads a single frame from an uncompressed 8-bit YUV 4:2:0 planar (`.yuv`) file
    (standard MPEG-VCM / SFU-HW-Objects-v1 format) and converts to RGB tensor `[3, H, W]` in `[0, 1]`.
    """
    y_size = width * height
    uv_size = (width // 2) * (height // 2)
    frame_bytes = y_size + 2 * uv_size

    with open(yuv_path, "rb") as f:
        f.seek(frame_idx * frame_bytes)
        raw = f.read(frame_bytes)
        if len(raw) < frame_bytes:
            raise EOFError(f"Frame {frame_idx} out of range in {yuv_path}")

    buf = np.frombuffer(raw, dtype=np.uint8)
    y = buf[:y_size].reshape((height, width)).astype(np.float32)
    u = (
        buf[y_size : y_size + uv_size]
        .reshape((height // 2, width // 2))
        .repeat(2, axis=0)
        .repeat(2, axis=1)
        .astype(np.float32)
    )
    v = (
        buf[y_size + uv_size :]
        .reshape((height // 2, width // 2))
        .repeat(2, axis=0)
        .repeat(2, axis=1)
        .astype(np.float32)
    )

    y_val = y - 16.0
    u_val = u - 128.0
    v_val = v - 128.0

    r = 1.164 * y_val + 1.596 * v_val
    g = 1.164 * y_val - 0.392 * u_val - 0.813 * v_val
    b = 1.164 * y_val + 2.017 * u_val

    rgb = np.stack([r, g, b], axis=0) / 255.0
    rgb = np.clip(rgb, 0.0, 1.0)
    return torch.from_numpy(rgb.astype(np.float32))


# Disjoint Train / Validation / Held-Out Test Split on MOT17
MOT17_TRAIN_PREFIXES = ("MOT17-02", "MOT17-04", "MOT17-05", "MOT17-10")
MOT17_VAL_PREFIXES = ("MOT17-09",)
MOT17_TEST_PREFIXES = ("MOT17-11", "MOT17-13")


def normalize_img_size(
    img_size: Union[int, Tuple[int, int], List[int]] = (384, 640),
    img_h: Optional[int] = None,
    img_w: Optional[int] = None,
) -> Tuple[int, int]:
    """
    Resolves `(target_h, target_w)` divisible by 16 (and 32 for `(384, 640)`):
      - `img_h` & `img_w` take precedence if provided.
      - `img_size=(384, 640)` preserves native 16:9 widescreen aspect ratio (`F11` fix).
      - `img_size=512` (scalar `int`) remains 100% backward-compatible as `(512, 512)`.
    """
    if img_h is not None and img_w is not None:
        raw_h, raw_w = int(img_h), int(img_w)
    elif isinstance(img_size, (tuple, list)) and len(img_size) == 2:
        raw_h, raw_w = int(img_size[0]), int(img_size[1])
    elif isinstance(img_size, int):
        raw_h, raw_w = int(img_size), int(img_size)
    else:
        raise ValueError(f"Unsupported img_size={img_size!r}; expected int or (H, W) tuple.")
    th = max(16, (raw_h // 16) * 16)
    tw = max(16, (raw_w // 16) * 16)
    return th, tw


class RealVCMVideoDataset(Dataset):
    """
    Unified Sharded Video Dataset (`tscope-v3`, `F05`, `F11`, `F25` fixes):
      - Supports **MOT17**, **MOT20** (`ismailelbouknify/mot-20`), **KITTI Multi-Object Tracking**
        (`leducnhuan/kitti-tracking`), and **SFU-HW-Objects-v1 / HEVC Class B** (`minhngt02/hevc-b`).
      - Supports aspect-preserving 16:9 widescreen resize `img_size=(384, 640)` (`--img_h 384 --img_w 640`)
        with independent `(sx, sy)` box scaling and backward-compatible scalar `int` support.
      - Supports `clip_len=32, stride=32` contiguous GOP=32 evaluation clips (`1,632` frames = `51` clips
        across `MOT17-11` and `MOT17-13`).
      - Returns aligned `gt_boxes` `[T, max_boxes, 4]`, `gt_track_ids` `[T, max_boxes]`, and
        `gt_classes` `[T, max_boxes]` (`-1` padded) for both AP and ByteTrack MOTA/IDF1/HOTA evaluation.
    """

    MAX_BOXES: int = 512

    def __init__(
        self,
        data_root: str,
        shard_id: int = 0,
        num_shards: int = 20,
        clip_len: int = 4,
        stride: int = 4,
        img_size: Union[int, Tuple[int, int], List[int]] = (384, 640),
        is_train: bool = True,
        enforce_disjoint_split: bool = False,
        split: Optional[str] = None,
        img_h: Optional[int] = None,
        img_w: Optional[int] = None,
        sfu_label_root: Optional[str] = None,
        label_root: Optional[str] = None,
        dataset_filter: Optional[str] = None,
        kitti_mots_mask_root: Optional[str] = None,
        truncate_boxes: Optional[bool] = None,
        sfu_classes: Optional[Sequence[str]] = None,
        strict_sfu_labels: bool = False,
    ) -> None:
        super().__init__()
        self.data_root = Path(data_root) if data_root else None
        self.clip_len = int(clip_len)
        self.stride = int(stride)
        self.target_h, self.target_w = normalize_img_size(img_size, img_h=img_h, img_w=img_w)
        self.img_size = (
            self.target_h
            if self.target_h == self.target_w and isinstance(img_size, int) and img_h is None and img_w is None
            else (self.target_h, self.target_w)
        )
        self.is_train = is_train
        self.enforce_disjoint_split = enforce_disjoint_split
        self.split = split if split is not None else ("train" if is_train else "test")
        if self.split not in ("train", "val", "test"):
            raise ValueError(f"split must be train/val/test, got {self.split}")
        eff_lbl = sfu_label_root or label_root
        self.sfu_label_root = Path(eff_lbl) if eff_lbl else None
        self.kitti_mots_mask_root = Path(kitti_mots_mask_root) if kitti_mots_mask_root else None
        self.dataset_filter = dataset_filter.lower().strip() if dataset_filter else None
        self.sfu_classes = (
            {str(c).strip().upper().replace("CLASS", "").strip(" _") for c in sfu_classes if str(c).strip()}
            if sfu_classes
            else None
        )
        self.strict_sfu_labels = bool(strict_sfu_labels)
        if truncate_boxes is None:
            self.truncate_boxes = self.dataset_filter in ("visdrone", "davis", "ua_detrac", "detrac", "sfu", "sfu_hw")
        else:
            self.truncate_boxes = bool(truncate_boxes)

        all_clips = self._discover_clips()
        self.clips = get_shard_slice(all_clips, shard_id, num_shards)

    def _resolve_sfu_label_file(self, yuv_path: Path, seq_stem: str, frame_idx: int) -> Optional[Path]:
        prefix = seq_stem.split("_")[0]
        candidate_dirs: List[Path] = []
        if self.sfu_label_root is not None:
            candidate_dirs.extend(
                [
                    self.sfu_label_root / seq_stem,
                    self.sfu_label_root / prefix,
                    self.sfu_label_root / "labels" / seq_stem,
                    self.sfu_label_root / "labels" / prefix,
                    self.sfu_label_root,
                ]
            )
        candidate_dirs.extend(
            [
                yuv_path.parent / "labels" / seq_stem,
                yuv_path.parent / "labels" / prefix,
                yuv_path.parent / "SFU-HW-Objects-v1" / seq_stem,
                yuv_path.parent / "SFU-HW-Objects-v1" / prefix,
            ]
        )
        name_patterns = (
            f"{seq_stem}_{frame_idx:03d}.txt",
            f"{seq_stem}_{frame_idx:04d}.txt",
            f"{prefix}_{frame_idx:03d}.txt",
            f"{prefix}_{frame_idx:04d}.txt",
            f"{frame_idx:06d}.txt",
            f"{frame_idx:04d}.txt",
        )
        for cdir in candidate_dirs:
            if not cdir.is_dir():
                continue
            for pat in name_patterns:
                cand = cdir / pat
                if cand.is_file():
                    return cand
        return None

    def _resolve_sfu_sequence_labels(
        self,
        yuv_path: Path,
        canonical_name: str,
        hevc_class: str,
        orig_stem: str,
        expected_hw: Tuple[int, int],
    ) -> Tuple[
        Optional[Dict[int, Path]],
        Optional[Dict[int, List[Tuple[float, float, float, float, int, int]]]],
        Optional[str],
    ]:
        """
        Resolves SFU-HW-Objects-v1 labels (per-sequence COCO JSON or per-frame YOLO `.txt` directory)
        with class-qualified lookup first and strict `RaceHorses` Class C/D collision prevention.
        """
        aliases = _sfu_sequence_aliases(canonical_name, orig_stem)
        aliases_low = [a.lower() for a in aliases]
        is_racehorses = canonical_name in ("RaceHorsesC", "RaceHorses")
        opposite_cls = "D" if canonical_name == "RaceHorsesC" else ("C" if canonical_name == "RaceHorses" else None)

        search_roots: List[Path] = []
        seen_roots = set()
        for r in (self.sfu_label_root, yuv_path.parent, yuv_path.parent.parent, self.data_root):
            if r is None or not r.exists():
                continue
            rp = r.resolve()
            if rp not in seen_roots:
                seen_roots.add(rp)
                search_roots.append(r)

        def _base_variants(root: Path) -> List[Path]:
            cands = [root, root / "labels", root / "SFU-HW-Objects-v1"]
            return [c for c in cands if c.is_dir()]

        class_dir_names: List[str] = []
        if hevc_class in ("A", "B", "C", "D", "E"):
            class_dir_names.extend([f"Class{hevc_class}", f"Class_{hevc_class}", f"Class {hevc_class}", hevc_class])
            if hevc_class in ("A", "B"):
                class_dir_names.extend(["ClassAB", "Class_AB", "Class AB"])
        class_dir_names_low = {n.lower() for n in class_dir_names}

        def _is_opposite_class_path(path: Path) -> bool:
            if not (is_racehorses and opposite_cls is not None):
                return False
            for part in path.parts:
                pl = part.lower()
                if pl in (f"class{opposite_cls.lower()}", f"class_{opposite_cls.lower()}", f"class {opposite_cls.lower()}", opposite_cls.lower()):
                    return True
            return False

        def _match_in_dir(parent_dir: Path, allow_generic_racehorses: bool) -> Tuple[
            Optional[Dict[int, Path]],
            Optional[Dict[int, List[Tuple[float, float, float, float, int, int]]]],
            Optional[str],
        ]:
            if not parent_dir.is_dir() or _is_opposite_class_path(parent_dir):
                return None, None, None
            children = list(parent_dir.iterdir())
            child_files_low = {c.name.lower(): c for c in children if c.is_file()}
            child_dirs_low = {c.name.lower(): c for c in children if c.is_dir()}

            for al_low in aliases_low:
                if is_racehorses and (not allow_generic_racehorses) and al_low == "racehorses":
                    continue
                for json_key in (f"{al_low}.json", f"{al_low}_val.json", f"instances_{al_low}.json"):
                    jp = child_files_low.get(json_key)
                    if jp is not None:
                        parsed = parse_sfu_coco_json_annotations(jp)
                        return None, parsed, str(jp)
                dp = child_dirs_low.get(al_low)
                if dp is not None:
                    txt_idx = _index_sfu_txt_dir(dp, expected_hw=expected_hw if (is_racehorses and al_low == "racehorses") else None)
                    if txt_idx:
                        return txt_idx, None, str(dp)
            return None, None, None

        # Tier 1: Class-qualified folders inside each search root
        for root in search_roots:
            for base in _base_variants(root):
                for child in sorted(p for p in base.iterdir() if p.is_dir()):
                    if child.name.lower() in class_dir_names_low:
                        ti, jr, src = _match_in_dir(child, allow_generic_racehorses=True)
                        if ti is not None or jr is not None:
                            return ti, jr, src

        # Tier 2: Direct child match (only allow generic `RaceHorses` if res-tagged filenames match expected_hw)
        for root in search_roots:
            for base in _base_variants(root):
                ti, jr, src = _match_in_dir(base, allow_generic_racehorses=(not is_racehorses))
                if ti is not None or jr is not None:
                    return ti, jr, src
                if is_racehorses:
                    ti, jr, src = _match_in_dir(base, allow_generic_racehorses=True)
                    if ti is not None or jr is not None:
                        if src is not None and Path(src).is_dir() and Path(src).name.lower() == "racehorses":
                            # Only accept unqualified RaceHorses outside ClassC/D when filenames carry matching WxH
                            has_res = any(_RES_RE.search(p.stem) for p in Path(src).glob("*.txt"))
                            if not has_res:
                                continue
                        return ti, jr, src

        # Tier 3: Recursive fallback strictly within self.sfu_label_root (never crossing RaceHorses opposite class)
        if self.sfu_label_root is not None and self.sfu_label_root.is_dir():
            for child in sorted(self.sfu_label_root.rglob("*")):
                if _is_opposite_class_path(child):
                    continue
                clow = child.name.lower()
                if child.is_file() and child.suffix.lower() == ".json":
                    if clow in {f"{a}.json" for a in aliases_low} | {f"{a}_val.json" for a in aliases_low} | {f"instances_{a}.json" for a in aliases_low}:
                        if is_racehorses and child.stem.lower().replace("instances_", "").replace("_val", "") == "racehorses":
                            if _sfu_class_hint_from_path(str(child)) != hevc_class:
                                continue
                        return None, parse_sfu_coco_json_annotations(child), str(child)
                elif child.is_dir() and clow in aliases_low:
                    if is_racehorses and clow == "racehorses":
                        if _sfu_class_hint_from_path(str(child)) != hevc_class:
                            has_matching_res = any(
                                (m := _RES_RE.search(p.stem)) is not None
                                and (int(m.group(1)), int(m.group(2))) == (expected_hw[1], expected_hw[0])
                                for p in child.glob("*.txt")
                            )
                            if not has_matching_res:
                                continue
                    txt_idx = _index_sfu_txt_dir(
                        child,
                        expected_hw=expected_hw if (is_racehorses and clow == "racehorses") else None,
                    )
                    if txt_idx:
                        return txt_idx, None, str(child)

        return None, None, None

    def _discover_clips(self) -> List[Dict[str, Any]]:
        clips: List[Dict[str, Any]] = []
        if not self.data_root or not self.data_root.exists():
            return clips

        allow_mot = self.dataset_filter in (None, "mot", "mot17", "mot20")
        allow_kitti = self.dataset_filter in (None, "kitti")
        allow_sfu = self.dataset_filter in (None, "sfu", "sfu_hw", "hevc", "yuv")
        allow_visdrone = self.dataset_filter in (None, "visdrone")
        allow_davis = self.dataset_filter in (None, "davis")
        allow_detrac = self.dataset_filter in (None, "ua_detrac", "detrac")

        # 1. Discover MOT17 / MOT20 sequences (`img1` + `gt/gt.txt`)
        if allow_mot:
            for img1_dir in sorted(self.data_root.rglob("img1")):
                if not img1_dir.is_dir():
                    continue
                seq_dir = img1_dir.parent
                if any(tag in seq_dir.name for tag in ("-SDP", "-DPM")):
                    continue
                if self.dataset_filter == "mot17" and not seq_dir.name.startswith("MOT17-"):
                    continue
                if self.dataset_filter == "mot20" and not seq_dir.name.startswith("MOT20-"):
                    continue
                if self.enforce_disjoint_split and seq_dir.name.startswith("MOT17-"):
                    allowed = {
                        "train": MOT17_TRAIN_PREFIXES,
                        "val": MOT17_VAL_PREFIXES,
                        "test": MOT17_TEST_PREFIXES,
                    }[self.split]
                    if not any(seq_dir.name.startswith(p) for p in allowed):
                        continue
                gt_path = seq_dir / "gt" / "gt.txt"
                if not gt_path.exists():
                    continue
                gt_records, ignore_map = parse_mot_gt_with_tracks(gt_path)
                frames = sorted(img1_dir.glob("*.jpg")) + sorted(img1_dir.glob("*.png"))
                for start in range(0, len(frames) - self.clip_len + 1, self.stride):
                    clips.append(
                        {
                            "type": "mot_frames",
                            "seq_name": seq_dir.name,
                            "frame_paths": frames[start : start + self.clip_len],
                            "gt_records": gt_records,
                            "ignore_map": ignore_map,
                        }
                    )

        # 2. Discover KITTI Multi-Object Tracking sequences (`image_02/<seq>/*.png` + `label_02/<seq>.txt`)
        if allow_kitti:
            for img02_root in sorted(self.data_root.rglob("image_02")):
                if not img02_root.is_dir():
                    continue
                lbl02_root = img02_root.parent / "label_02"
                if not lbl02_root.is_dir():
                    continue
                for seq_dir in sorted(p for p in img02_root.iterdir() if p.is_dir()):
                    seq_4d = seq_dir.name.zfill(4)
                    if self.enforce_disjoint_split:
                        allowed_k = KITTI_TRAIN_SEQS if self.split == "train" else KITTI_VAL_SEQS
                        if seq_4d not in allowed_k:
                            continue
                    lbl_file = lbl02_root / f"{seq_dir.name}.txt"
                    if not lbl_file.is_file():
                        continue
                    gt_records, ignore_map = parse_kitti_tracking_label_file(lbl_file)
                    mots_seq_dir: Optional[Path] = None
                    mots_rle_map: Optional[Dict[int, List[Tuple[int, int, str]]]] = None
                    if self.kitti_mots_mask_root is not None and self.kitti_mots_mask_root.exists():
                        cand_m = self.kitti_mots_mask_root / seq_4d
                        if not cand_m.is_dir():
                            cand_m = self.kitti_mots_mask_root / seq_dir.name
                        if cand_m.is_dir():
                            mots_seq_dir = cand_m
                        else:
                            cand_txt = next(
                                (p for p in (
                                    self.kitti_mots_mask_root / f"{seq_4d}.txt",
                                    self.kitti_mots_mask_root / f"{seq_dir.name}.txt",
                                ) if p.is_file()),
                                None,
                            )
                            if cand_txt is None:
                                cand_txt = next(self.kitti_mots_mask_root.rglob(f"{seq_4d}.txt"), None)
                            if cand_txt is not None:
                                mots_rle_map = parse_kitti_mots_rle_txt_file(cand_txt)
                    frames = sorted(seq_dir.glob("*.png")) + sorted(seq_dir.glob("*.jpg"))
                    for start in range(0, len(frames) - self.clip_len + 1, self.stride):
                        clips.append(
                            {
                                "type": "kitti_frames",
                                "seq_name": f"KITTI-{seq_dir.name}",
                                "frame_paths": frames[start : start + self.clip_len],
                                "gt_records": gt_records,
                                "ignore_map": ignore_map,
                                "mots_mask_dir": mots_seq_dir,
                                "mots_rle_by_frame": mots_rle_map,
                            }
                        )

        # 3. Discover VisDrone2019-VID sequences (`sequences/<seq>/*.jpg` + `annotations/<seq>.txt`)
        if allow_visdrone:
            for seqs_root in sorted(self.data_root.rglob("sequences")):
                if not seqs_root.is_dir():
                    continue
                ann_root = seqs_root.parent / "annotations"
                if not ann_root.is_dir():
                    continue
                split_tag = " ".join(p.lower() for p in seqs_root.relative_to(self.data_root).parts)
                if self.enforce_disjoint_split:
                    if self.split == "train" and ("val" in split_tag or "test" in split_tag):
                        continue
                    if self.split in ("val", "test") and "train" in split_tag:
                        continue
                for seq_dir in sorted(p for p in seqs_root.iterdir() if p.is_dir()):
                    gt_file = ann_root / f"{seq_dir.name}.txt"
                    if not gt_file.is_file():
                        continue
                    gt_records, ignore_map = parse_visdrone_vid_gt_file(gt_file)
                    frames = sorted(seq_dir.glob("*.jpg")) + sorted(seq_dir.glob("*.png"))
                    for start in range(0, len(frames) - self.clip_len + 1, self.stride):
                        clips.append(
                            {
                                "type": "visdrone_frames",
                                "seq_name": f"VisDrone-{seq_dir.name}",
                                "frame_paths": frames[start : start + self.clip_len],
                                "gt_records": gt_records,
                                "ignore_map": ignore_map,
                            }
                        )

        # 4. Discover DAVIS-2017 sequences (`JPEGImages/<res>/<seq>` + `Annotations/<res>/<seq>`)
        if allow_davis:
            for jpeg_root in sorted(self.data_root.rglob("JPEGImages")):
                if not jpeg_root.is_dir():
                    continue
                davis_base = jpeg_root.parent
                ann_root = davis_base / "Annotations"
                if not ann_root.is_dir():
                    continue
                res_dir = jpeg_root / "480p" if (jpeg_root / "480p").is_dir() else next(
                    (p for p in sorted(jpeg_root.iterdir()) if p.is_dir()), None
                )
                if res_dir is None:
                    continue
                ann_res_dir = ann_root / res_dir.name
                if not ann_res_dir.is_dir():
                    continue
                allowed_davis_seqs: Optional[set] = None
                if self.enforce_disjoint_split:
                    split_txt_name = "train.txt" if self.split == "train" else "val.txt"
                    for candidate_set in (
                        davis_base / "ImageSets" / "2017" / split_txt_name,
                        davis_base / "ImageSets" / "2016" / split_txt_name,
                    ):
                        if candidate_set.is_file():
                            allowed_davis_seqs = {
                                ln.strip() for ln in candidate_set.read_text(encoding="utf-8").splitlines() if ln.strip()
                            }
                            break
                for seq_dir in sorted(p for p in res_dir.iterdir() if p.is_dir()):
                    if allowed_davis_seqs is not None and seq_dir.name not in allowed_davis_seqs:
                        continue
                    mask_dir = ann_res_dir / seq_dir.name
                    if not mask_dir.is_dir():
                        continue
                    frames = sorted(seq_dir.glob("*.jpg")) + sorted(seq_dir.glob("*.png"))
                    if len(frames) < self.clip_len:
                        continue
                    frame_pairs: List[Tuple[Path, Path]] = []
                    for fpath in frames:
                        mpath = mask_dir / f"{fpath.stem}.png"
                        if mpath.is_file():
                            frame_pairs.append((fpath, mpath))
                    if len(frame_pairs) < self.clip_len:
                        continue
                    for start in range(0, len(frame_pairs) - self.clip_len + 1, self.stride):
                        seg = frame_pairs[start : start + self.clip_len]
                        clips.append(
                            {
                                "type": "davis_frames",
                                "seq_name": f"DAVIS-{seq_dir.name}",
                                "frame_paths": [p[0] for p in seg],
                                "mask_paths": [p[1] for p in seg],
                            }
                        )

        # 5. Discover UA-DETRAC sequences (`<seq>/img*.jpg` + matching `<seq>.xml`)
        if allow_detrac:
            xml_by_stem: Dict[str, Path] = {}
            for xml_p in sorted(self.data_root.rglob("*.xml")):
                if xml_p.stem not in xml_by_stem:
                    xml_by_stem[xml_p.stem] = xml_p
            if xml_by_stem:
                for seq_name, xml_path in sorted(xml_by_stem.items()):
                    # Locate matching frame directory anywhere under data_root
                    cand_dirs = [p for p in sorted(self.data_root.rglob(seq_name)) if p.is_dir()]
                    if not cand_dirs:
                        continue
                    seq_dir = cand_dirs[0]
                    frames = sorted(seq_dir.glob("*.jpg")) + sorted(seq_dir.glob("*.png"))
                    if len(frames) < self.clip_len:
                        continue
                    gt_records, static_ignores = parse_ua_detrac_xml_file(xml_path)
                    for start in range(0, len(frames) - self.clip_len + 1, self.stride):
                        clips.append(
                            {
                                "type": "ua_detrac_frames",
                                "seq_name": f"DETRAC-{seq_name}",
                                "frame_paths": frames[start : start + self.clip_len],
                                "gt_records": gt_records,
                                "static_ignores": static_ignores,
                            }
                        )

        # 6. Discover SFU-HW-Objects-v1 / HEVC CTC raw YUV 4:2:0 sequences (`*.yuv`)
        if allow_sfu:
            yuv_files = (
                [self.data_root]
                if self.data_root.is_file() and self.data_root.suffix.lower() == ".yuv"
                else sorted(self.data_root.rglob("*.yuv"))
            )
            for yuv_path in yuv_files:
                canonical_name, hevc_class, w, h, fps = infer_sfu_sequence_info(yuv_path)
                if self.sfu_classes is not None and hevc_class.upper() not in self.sfu_classes:
                    continue
                txt_index, json_records, label_src = self._resolve_sfu_sequence_labels(
                    yuv_path=yuv_path,
                    canonical_name=canonical_name,
                    hevc_class=hevc_class,
                    orig_stem=yuv_path.stem,
                    expected_hw=(h, w),
                )
                if self.strict_sfu_labels and txt_index is None and json_records is None:
                    raise FileNotFoundError(
                        f"Missing SFU-HW-Objects-v1 labels for sequence '{canonical_name}' "
                        f"(Class {hevc_class}, yuv={yuv_path}, sfu_label_root={self.sfu_label_root})."
                    )

                frame_bytes = (w * h * 3) // 2
                num_frames = yuv_path.stat().st_size // max(1, frame_bytes)
                for start in range(0, num_frames - self.clip_len + 1, self.stride):
                    clips.append(
                        {
                            "type": "sfu_yuv",
                            "seq_name": canonical_name,
                            "orig_stem": yuv_path.stem,
                            "sfu_class": hevc_class,
                            "fps": fps,
                            "yuv_path": yuv_path,
                            "width": w,
                            "height": h,
                            "start_frame": start,
                            "sfu_txt_index": txt_index,
                            "sfu_json_records": json_records,
                            "sfu_label_source": label_src,
                        }
                    )

        return clips

    def physical_frame_manifest(self) -> List[str]:
        frames: List[str] = []
        for meta in self._discover_clips():
            if meta["type"] != "mot_frames":
                raise ValueError("Final MOT17 evaluation does not accept non-MOT image sequences")
            sequence = meta["seq_name"].split("-FRCNN")[0]
            if sequence not in ("MOT17-11", "MOT17-13"):
                raise ValueError("Final frame manifest contains a non-held-out sequence")
            frames.extend(
                f"{sequence}/{int(_NON_DIGIT_RE.sub("", path.stem) or '1'):06d}"
                for path in meta["frame_paths"]
            )
        if len(frames) != len(set(frames)):
            raise ValueError("Final frame manifest contains overlapping or duplicate frames")
        return frames

    def sequence_frame_manifest(self) -> List[str]:
        """General non-overlapping frame manifest across any discovered dataset."""
        frames: List[str] = []
        for meta in self._discover_clips():
            if meta["type"] in ("mot_frames", "kitti_frames", "visdrone_frames", "davis_frames", "ua_detrac_frames"):
                seq = meta["seq_name"].split("-FRCNN")[0]
                frames.extend(
                    f"{seq}/{int(_NON_DIGIT_RE.sub("", path.stem) or '0'):06d}"
                    for path in meta["frame_paths"]
                )
            else:
                frames.extend(
                    f"{meta['seq_name']}/{meta['start_frame'] + off:06d}"
                    for off in range(self.clip_len)
                )
        return frames

    def __len__(self) -> int:
        return len(self.clips)

    @classmethod
    def _pack_boxes_tensor(
        cls, boxes_list: List[torch.Tensor], max_boxes: Optional[int] = None, truncate: bool = False
    ) -> torch.Tensor:
        cap = cls.MAX_BOXES if max_boxes is None else max_boxes
        t = len(boxes_list)
        out = torch.full((t, cap, 4), -1.0, dtype=torch.float32)
        for f_idx, b_t in enumerate(boxes_list):
            if b_t.numel() == 0:
                continue
            if b_t.shape[0] > cap and not truncate:
                raise RuntimeError(f"Frame has {b_t.shape[0]} boxes exceeding max_boxes={cap}")
            n = min(cap, int(b_t.shape[0]))
            out[f_idx, :n] = b_t[:n]
        return out

    @classmethod
    def _pack_int_meta_tensor(
        cls, ids_list: List[torch.Tensor], max_boxes: Optional[int] = None, truncate: bool = False
    ) -> torch.Tensor:
        cap = cls.MAX_BOXES if max_boxes is None else max_boxes
        t = len(ids_list)
        out = torch.full((t, cap), -1, dtype=torch.long)
        for f_idx, id_t in enumerate(ids_list):
            if id_t.numel() == 0:
                continue
            if id_t.shape[0] > cap and not truncate:
                raise RuntimeError(f"Frame has {id_t.shape[0]} entries exceeding max_boxes={cap}")
            n = min(cap, int(id_t.shape[0]))
            out[f_idx, :n] = id_t[:n].long()
        return out

    @classmethod
    def _transform_boxes_list(
        cls,
        raw_boxes_per_frame: List[List[Tuple[float, float, float, float]]],
        target: Union[int, Tuple[int, int]],
        sx: float = 1.0,
        sy: float = 1.0,
        x0: float = 0.0,
        y0: float = 0.0,
        truncate: bool = False,
    ) -> torch.Tensor:
        if isinstance(target, int):
            th, tw = target, target
        else:
            th, tw = int(target[0]), int(target[1])
        out_boxes: List[torch.Tensor] = []
        for f_boxes in raw_boxes_per_frame:
            valid = []
            for x1, y1, x2, y2 in f_boxes:
                nx1 = max(0.0, min(float(tw), (x1 - x0) * sx))
                ny1 = max(0.0, min(float(th), (y1 - y0) * sy))
                nx2 = max(0.0, min(float(tw), (x2 - x0) * sx))
                ny2 = max(0.0, min(float(th), (y2 - y0) * sy))
                if (nx2 - nx1) >= 2.0 and (ny2 - ny1) >= 2.0:
                    valid.append([nx1, ny1, nx2, ny2])
            if truncate and len(valid) > cls.MAX_BOXES:
                valid.sort(key=lambda b: (b[2] - b[0]) * (b[3] - b[1]), reverse=True)
                valid = valid[: cls.MAX_BOXES]
            out_boxes.append(
                torch.tensor(valid, dtype=torch.float32)
                if valid
                else torch.zeros((0, 4), dtype=torch.float32)
            )
        return cls._pack_boxes_tensor(out_boxes, truncate=truncate)

    @classmethod
    def _transform_records_list(
        cls,
        raw_records_per_frame: List[List[Tuple[float, float, float, float, int, int]]],
        target_hw: Tuple[int, int],
        sx: float = 1.0,
        sy: float = 1.0,
        x0: float = 0.0,
        y0: float = 0.0,
        truncate: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Jointly transforms `(x1, y1, x2, y2, track_id, cls_id)` into `(gt_boxes, gt_track_ids, gt_classes)`
        with exact 1-to-1 row alignment across `[T, MAX_BOXES]`.
        """
        th, tw = int(target_hw[0]), int(target_hw[1])
        out_boxes: List[torch.Tensor] = []
        out_tracks: List[torch.Tensor] = []
        out_classes: List[torch.Tensor] = []
        for f_recs in raw_records_per_frame:
            rows: List[Tuple[float, List[float], int, int]] = []
            for x1, y1, x2, y2, tid, cid in f_recs:
                nx1 = max(0.0, min(float(tw), (x1 - x0) * sx))
                ny1 = max(0.0, min(float(th), (y1 - y0) * sy))
                nx2 = max(0.0, min(float(tw), (x2 - x0) * sx))
                ny2 = max(0.0, min(float(th), (y2 - y0) * sy))
                if (nx2 - nx1) >= 2.0 and (ny2 - ny1) >= 2.0:
                    rows.append(((nx2 - nx1) * (ny2 - ny1), [nx1, ny1, nx2, ny2], int(tid), int(cid)))
            if truncate and len(rows) > cls.MAX_BOXES:
                rows.sort(key=lambda r: r[0], reverse=True)
                rows = rows[: cls.MAX_BOXES]
            v_boxes = [r[1] for r in rows]
            v_tracks = [r[2] for r in rows]
            v_classes = [r[3] for r in rows]
            out_boxes.append(
                torch.tensor(v_boxes, dtype=torch.float32)
                if v_boxes
                else torch.zeros((0, 4), dtype=torch.float32)
            )
            out_tracks.append(
                torch.tensor(v_tracks, dtype=torch.long)
                if v_tracks
                else torch.zeros((0,), dtype=torch.long)
            )
            out_classes.append(
                torch.tensor(v_classes, dtype=torch.long)
                if v_classes
                else torch.zeros((0,), dtype=torch.long)
            )
        return (
            cls._pack_boxes_tensor(out_boxes, truncate=truncate),
            cls._pack_int_meta_tensor(out_tracks, truncate=truncate),
            cls._pack_int_meta_tensor(out_classes, truncate=truncate),
        )

    def _maybe_eval_resize_frame(
        self,
        img_chw: torch.Tensor,
        ma_1hw: torch.Tensor,
        md_1hw: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Resizes single frame/masks during eval to avoid stacking full-res 4K clips in host RAM."""
        if (not self.is_train) and (img_chw.shape[-2], img_chw.shape[-1]) != (self.target_h, self.target_w):
            th, tw = self.target_h, self.target_w
            img_chw = F.interpolate(
                img_chw.unsqueeze(0), size=(th, tw), mode="bilinear", align_corners=False
            )[0]
            ma_1hw = F.interpolate(ma_1hw.unsqueeze(0), size=(th, tw), mode="nearest")[0]
            md_1hw = F.interpolate(md_1hw.unsqueeze(0), size=(th, tw), mode="nearest")[0]
        return img_chw, ma_1hw, md_1hw

    def _crop_or_resize_clip(
        self,
        video: torch.Tensor,
        m_attn: torch.Tensor,
        m_det: torch.Tensor,
        raw_records_per_frame: List[List[Tuple[float, float, float, float, int, int]]],
        raw_ignore_per_frame: List[List[Tuple[float, float, float, float]]],
        orig_hw: Optional[Tuple[int, int]] = None,
    ) -> Tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
    ]:
        """
        Aspect-preserving `(target_h, target_w)` resize at evaluation (or 50% of train steps),
        and object-centered multi-scale `(target_h, target_w)` crop during the remaining 50% of train steps.
        """
        _, _, h, w = video.shape
        th, tw = self.target_h, self.target_w
        src_h, src_w = orig_hw if orig_hw is not None else (h, w)

        if h < th or w < tw or not self.is_train or torch.rand(1).item() < 0.50:
            if (h, w) != (th, tw):
                v_out = F.interpolate(video, size=(th, tw), mode="bilinear", align_corners=False)
                ma_out = F.interpolate(m_attn, size=(th, tw), mode="nearest")
                md_out = F.interpolate(m_det, size=(th, tw), mode="nearest")
            else:
                v_out, ma_out, md_out = video, m_attn, m_det
            sx, sy = float(tw) / float(src_w), float(th) / float(src_h)
            gt_boxes, gt_tracks, gt_classes = self._transform_records_list(
                raw_records_per_frame, (th, tw), sx=sx, sy=sy, truncate=self.truncate_boxes
            )
            ignore_boxes = self._transform_boxes_list(
                raw_ignore_per_frame, (th, tw), sx=sx, sy=sy, truncate=self.truncate_boxes
            )
            return v_out, ma_out, md_out, gt_boxes, gt_tracks, gt_classes, ignore_boxes

        min_scale = min(1.0, max(float(th) / float(h), float(tw) / float(w), 0.45))
        scale = min_scale + (1.0 - min_scale) * float(torch.rand(1).item())
        rh = max(th, int(round(h * scale)))
        rw = max(tw, int(round(w * scale)))
        if (rh, rw) != (h, w):
            video = F.interpolate(video, size=(rh, rw), mode="bilinear", align_corners=False)
            m_attn = F.interpolate(m_attn, size=(rh, rw), mode="nearest")
            m_det = F.interpolate(m_det, size=(rh, rw), mode="nearest")
        sx, sy = float(rw) / float(w), float(rh) / float(h)

        ys, xs = torch.where(m_attn[0, 0] > 0.5)
        if len(ys) > 0:
            jitter_y = int(torch.randint(-32, 33, (1,)).item())
            jitter_x = int(torch.randint(-32, 33, (1,)).item())
            cy = int(ys.float().mean().item()) + jitter_y
            cx = int(xs.float().mean().item()) + jitter_x
            y0 = max(0, min(rh - th, cy - th // 2))
            x0 = max(0, min(rw - tw, cx - tw // 2))
        else:
            y0 = int(torch.randint(0, rh - th + 1, (1,)).item())
            x0 = int(torch.randint(0, rw - tw + 1, (1,)).item())

        gt_boxes, gt_tracks, gt_classes = self._transform_records_list(
            raw_records_per_frame,
            (th, tw),
            sx=sx,
            sy=sy,
            x0=float(x0) / sx,
            y0=float(y0) / sy,
            truncate=self.truncate_boxes,
        )
        ignore_boxes = self._transform_boxes_list(
            raw_ignore_per_frame,
            (th, tw),
            sx=sx,
            sy=sy,
            x0=float(x0) / sx,
            y0=float(y0) / sy,
            truncate=self.truncate_boxes,
        )
        return (
            video[:, :, y0 : y0 + th, x0 : x0 + tw],
            m_attn[:, :, y0 : y0 + th, x0 : x0 + tw],
            m_det[:, :, y0 : y0 + th, x0 : x0 + tw],
            gt_boxes,
            gt_tracks,
            gt_classes,
            ignore_boxes,
        )

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        meta = self.clips[idx]
        frames_t, mattn_t, mdet_t = [], [], []
        raw_records_per_frame: List[List[Tuple[float, float, float, float, int, int]]] = []
        raw_ignore_per_frame: List[List[Tuple[float, float, float, float]]] = []
        has_annotation_source = False
        orig_h, orig_w = self.target_h, self.target_w

        if meta["type"] == "mot_frames":
            has_annotation_source = True
            gt_records = meta["gt_records"]
            ignore_map = meta.get("ignore_map", {})
            for fpath in meta["frame_paths"]:
                frame_num = int(re.sub(r"\D", "", fpath.stem) or "1")
                img = Image.open(fpath).convert("RGB")
                w, h = img.size
                orig_h, orig_w = h, w
                tensor_img = torch.from_numpy(
                    np.array(img, dtype=np.float32) / 255.0
                ).permute(2, 0, 1)
                recs = gt_records.get(frame_num, [])
                ig_boxes = ignore_map.get(frame_num, [])
                ma, md = boxes_to_masks(recs, h, w, context_pad=16)
                tensor_img, ma, md = self._maybe_eval_resize_frame(tensor_img, ma, md)
                frames_t.append(tensor_img)
                mattn_t.append(ma)
                mdet_t.append(md)
                raw_records_per_frame.append(recs)
                raw_ignore_per_frame.append(ig_boxes)
            frame_ids = [
                f"{meta['seq_name'].split('-FRCNN')[0]}/{int(_NON_DIGIT_RE.sub("", path.stem) or '1'):06d}"
                for path in meta["frame_paths"]
            ]

        elif meta["type"] == "kitti_frames":
            has_annotation_source = True
            gt_records = meta["gt_records"]
            ignore_map = meta.get("ignore_map", {})
            mots_dir: Optional[Path] = meta.get("mots_mask_dir")
            mots_rle_map: Optional[Dict[int, List[Tuple[int, int, str]]]] = meta.get("mots_rle_by_frame")
            for fpath in meta["frame_paths"]:
                frame_num = int(re.sub(r"\D", "", fpath.stem) or "0")
                img = Image.open(fpath).convert("RGB")
                w, h = img.size
                orig_h, orig_w = h, w
                tensor_img = torch.from_numpy(
                    np.array(img, dtype=np.float32) / 255.0
                ).permute(2, 0, 1)
                recs = gt_records.get(frame_num, [])
                ig_boxes = ignore_map.get(frame_num, [])
                ma, md = boxes_to_masks(recs, h, w, context_pad=16)
                mots_fg: Optional[torch.Tensor] = None
                if mots_dir is not None:
                    mask_cand = mots_dir / f"{fpath.stem}.png"
                    if not mask_cand.is_file():
                        mask_cand = mots_dir / f"{frame_num:06d}.png"
                    if mask_cand.is_file():
                        cand_fg, _, _ = parse_kitti_mots_mask_png(mask_cand)
                        if cand_fg.shape[-2:] == (h, w):
                            mots_fg = cand_fg
                elif mots_rle_map is not None and frame_num in mots_rle_map:
                    mots_fg = decode_kitti_mots_rle_union(mots_rle_map[frame_num], h, w)

                if mots_fg is not None:
                    # Exact pixel masks for car/ped unioned with boxes for Cyclist/Truck/Tram
                    non_mots_recs = [r for r in recs if r[5] not in (1, 3)]
                    ma_extra, _ = boxes_to_masks(non_mots_recs, h, w, context_pad=16)
                    ma = torch.maximum(mots_fg, ma_extra)
                    md = F.max_pool2d(ma.unsqueeze(0), kernel_size=33, stride=1, padding=16)[0]
                tensor_img, ma, md = self._maybe_eval_resize_frame(tensor_img, ma, md)
                frames_t.append(tensor_img)
                mattn_t.append(ma)
                mdet_t.append(md)
                raw_records_per_frame.append(recs)
                raw_ignore_per_frame.append(ig_boxes)
            frame_ids = [
                f"{meta['seq_name']}/{int(_NON_DIGIT_RE.sub("", path.stem) or '0'):06d}"
                for path in meta["frame_paths"]
            ]

        elif meta["type"] == "visdrone_frames":
            has_annotation_source = True
            gt_records = meta["gt_records"]
            ignore_map = meta.get("ignore_map", {})
            for fpath in meta["frame_paths"]:
                frame_num = int(re.sub(r"\D", "", fpath.stem) or "1")
                img = Image.open(fpath).convert("RGB")
                w, h = img.size
                orig_h, orig_w = h, w
                tensor_img = torch.from_numpy(
                    np.array(img, dtype=np.float32) / 255.0
                ).permute(2, 0, 1)
                recs = gt_records.get(frame_num, [])
                ig_boxes = ignore_map.get(frame_num, [])
                ma, md = boxes_to_masks(recs, h, w, context_pad=16)
                tensor_img, ma, md = self._maybe_eval_resize_frame(tensor_img, ma, md)
                frames_t.append(tensor_img)
                mattn_t.append(ma)
                mdet_t.append(md)
                raw_records_per_frame.append(recs)
                raw_ignore_per_frame.append(ig_boxes)
            frame_ids = [
                f"{meta['seq_name']}/{int(_NON_DIGIT_RE.sub("", path.stem) or '1'):06d}"
                for path in meta["frame_paths"]
            ]

        elif meta["type"] == "davis_frames":
            has_annotation_source = True
            for fpath, mpath in zip(meta["frame_paths"], meta["mask_paths"]):
                img = Image.open(fpath).convert("RGB")
                w, h = img.size
                orig_h, orig_w = h, w
                tensor_img = torch.from_numpy(
                    np.array(img, dtype=np.float32) / 255.0
                ).permute(2, 0, 1)
                ma, md, recs = parse_davis_mask_png(mpath, context_pad=16)
                tensor_img, ma, md = self._maybe_eval_resize_frame(tensor_img, ma, md)
                frames_t.append(tensor_img)
                mattn_t.append(ma)
                mdet_t.append(md)
                raw_records_per_frame.append(recs)
                raw_ignore_per_frame.append([])
            frame_ids = [
                f"{meta['seq_name']}/{path.stem}" for path in meta["frame_paths"]
            ]

        elif meta["type"] == "ua_detrac_frames":
            has_annotation_source = True
            gt_records = meta["gt_records"]
            static_ignores = meta.get("static_ignores", [])
            for fpath in meta["frame_paths"]:
                frame_num = int(re.sub(r"\D", "", fpath.stem) or "1")
                img = Image.open(fpath).convert("RGB")
                w, h = img.size
                orig_h, orig_w = h, w
                tensor_img = torch.from_numpy(
                    np.array(img, dtype=np.float32) / 255.0
                ).permute(2, 0, 1)
                recs = gt_records.get(frame_num, [])
                ma, md = boxes_to_masks(recs, h, w, context_pad=16)
                tensor_img, ma, md = self._maybe_eval_resize_frame(tensor_img, ma, md)
                frames_t.append(tensor_img)
                mattn_t.append(ma)
                mdet_t.append(md)
                raw_records_per_frame.append(recs)
                raw_ignore_per_frame.append(static_ignores)
            frame_ids = [
                f"{meta['seq_name']}/{int(_NON_DIGIT_RE.sub("", path.stem) or '1'):06d}"
                for path in meta["frame_paths"]
            ]

        elif meta["type"] == "sfu_yuv":
            w, h = meta["width"], meta["height"]
            orig_h, orig_w = h, w
            start_f = meta["start_frame"]
            txt_index: Optional[Dict[int, Path]] = meta.get("sfu_txt_index")
            json_records: Optional[Dict[int, List[Tuple[float, float, float, float, int, int]]]] = meta.get(
                "sfu_json_records"
            )
            if json_records is not None or txt_index is not None:
                has_annotation_source = True
            for offset in range(self.clip_len):
                f_idx = start_f + offset
                tensor_img = read_raw_yuv420_frame(meta["yuv_path"], w, h, f_idx)
                if json_records is not None:
                    recs = json_records.get(f_idx, [])
                elif txt_index is not None:
                    lbl_file = txt_index.get(f_idx)
                    recs = parse_yolo_label_with_classes(lbl_file, w, h) if lbl_file is not None else []
                else:
                    lbl_file = self._resolve_sfu_label_file(
                        meta["yuv_path"], meta.get("orig_stem", meta["seq_name"]), f_idx
                    )
                    if lbl_file is not None:
                        has_annotation_source = True
                        recs = parse_yolo_label_with_classes(lbl_file, w, h)
                    else:
                        recs = []
                ma, md = boxes_to_masks(recs, h, w, context_pad=16)
                tensor_img, ma, md = self._maybe_eval_resize_frame(tensor_img, ma, md)
                frames_t.append(tensor_img)
                mattn_t.append(ma)
                mdet_t.append(md)
                raw_records_per_frame.append(recs)
                raw_ignore_per_frame.append([])
            frame_ids = [
                f"{meta['seq_name']}/{start_f + offset:06d}" for offset in range(self.clip_len)
            ]
        else:
            raise ValueError(f"Unknown clip metadata type: {meta.get('type')}")

        video = torch.stack(frames_t, dim=0)
        m_attn = torch.stack(mattn_t, dim=0)
        m_det = torch.stack(mdet_t, dim=0)

        if not has_annotation_source and m_det.sum() == 0:
            _, _, h_v, w_v = video.shape
            m_attn[:, :, h_v // 4 : 3 * h_v // 4, w_v // 4 : 3 * w_v // 4] = 1.0
            m_det[:, :, h_v // 5 : 4 * h_v // 5, w_v // 5 : 4 * w_v // 5] = 1.0

        video, m_attn, m_det, gt_boxes, gt_track_ids, gt_classes, ignore_boxes = (
            self._crop_or_resize_clip(
                video, m_attn, m_det, raw_records_per_frame, raw_ignore_per_frame, orig_hw=(orig_h, orig_w)
            )
        )
        return {
            "video": video,
            "m_attn": m_attn,
            "m_det": m_det,
            "gt_boxes": gt_boxes,
            "gt_track_ids": gt_track_ids,
            "gt_classes": gt_classes,
            "gt_labels": gt_classes,
            "ignore_boxes": ignore_boxes,
            "clip_id": torch.tensor(idx, dtype=torch.long),
            "seq_name": meta["seq_name"],
            "sfu_class": str(meta.get("sfu_class", "")),
            "frame_ids": frame_ids,
            "orig_size": torch.tensor([orig_h, orig_w], dtype=torch.long),
        }
