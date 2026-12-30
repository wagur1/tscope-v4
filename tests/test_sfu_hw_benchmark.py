"""Comprehensive unit & integration tests for SFU-HW-Objects-v1 benchmark support."""
import json
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence
from unittest.mock import patch

import numpy as np
import torch

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from models.frozen_detector_fpn import COCO91_TO_YOLO80, FrozenFPNDetectorTeacher
from scripts.eval_multidomain_suite import (
    evaluate_sfu_hw_dataset,
    generate_paper_selling_point_tables,
)
from scripts.prepare_sfu_hw_dataset import verify_sfu_dataset
from vcm_datasets.vcm_video_datasets import (
    SFU_HW_EXPECTED_FRAMES,
    SFU_HW_SEQUENCES,
    RealVCMVideoDataset,
    infer_sfu_sequence_info,
    parse_sfu_coco_json_annotations,
    parse_yolo_label_with_classes,
)
from video_codecs.hybrid_x265_ste import HybridX265STE, has_ffmpeg_encoder


def _write_synthetic_yuv420(path: Path, width: int, height: int, num_frames: int, seed: int = 0) -> None:
    """Writes a tiny synthetic 8-bit planar YUV 4:2:0 file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    y_size = width * height
    uv_size = (width // 2) * (height // 2)
    chunks = []
    for f in range(num_frames):
        y = np.full((height, width), 80 + (f * 10) % 100, dtype=np.uint8)
        y = np.clip(y.astype(np.int16) + rng.integers(-6, 7, size=y.shape), 0, 255).astype(np.uint8)
        u = np.full(uv_size, 128, dtype=np.uint8)
        v = np.full(uv_size, 128, dtype=np.uint8)
        chunks.append(y.tobytes() + u.tobytes() + v.tobytes())
    path.write_bytes(b"".join(chunks))


class _FakeDetector:
    def __call__(self, imgs: List[torch.Tensor]) -> List[Dict[str, torch.Tensor]]:
        return [
            {
                "boxes": torch.tensor([[8.0, 8.0, 40.0, 40.0]], dtype=torch.float32),
                "scores": torch.tensor([0.90], dtype=torch.float32),
                "labels": torch.tensor([1], dtype=torch.long),
            }
            for _ in imgs
        ]


class _FakeFPNTeacher:
    """Lightweight stub matching FrozenFPNDetectorTeacher's API without downloading weights."""

    use_yolov8s = True

    def __init__(self) -> None:
        self.detector = _FakeDetector()

    def extract_fast_pyramid(self, flat_imgs: torch.Tensor) -> Dict[str, torch.Tensor]:
        return {"p2": flat_imgs[:, :1]}

    @staticmethod
    def compute_multiclass_dataset_coco_metrics(
        all_gt_boxes: List[torch.Tensor],
        all_gt_classes: List[torch.Tensor],
        all_pred_boxes: List[torch.Tensor],
        all_pred_scores: List[torch.Tensor],
        all_pred_classes: List[torch.Tensor],
        all_ignore_boxes: Optional[List[torch.Tensor]] = None,
        target_classes: Optional[Sequence[int]] = None,
    ) -> Dict[str, Any]:
        return FrozenFPNDetectorTeacher.compute_multiclass_dataset_coco_metrics(
            all_gt_boxes,
            all_gt_classes,
            all_pred_boxes,
            all_pred_scores,
            all_pred_classes,
            all_ignore_boxes=all_ignore_boxes,
            target_classes=target_classes,
        )

    def evaluate_task_accuracy(
        self,
        clean_video: torch.Tensor,
        recon_video: torch.Tensor,
        m_det: torch.Tensor,
        gt_boxes: Optional[torch.Tensor] = None,
        gt_classes: Optional[torch.Tensor] = None,
        target_coco_classes: Optional[Sequence[int]] = None,
        ignore_boxes: Optional[torch.Tensor] = None,
        require_real_detector: bool = False,
        return_raw_detections: bool = False,
        cached_clean_info: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        b, t, _, h, w = clean_video.shape
        # Quality monotonically responds to distortion so BD-BR is well-defined across CRFs
        mse = float(((clean_video - recon_video) ** 2).mean().item())
        rmse = mse ** 0.5
        shift = min(14.0, rmse * 600.0)
        gt_b_list, gt_c_list, ig_list = [], [], []
        pr_b_list, pr_s_list, pr_c_list = [], [], []
        yo_b_list, yo_s_list, yo_c_list = [], [], []
        gt_flat = gt_boxes.view(b * t, -1, 4).detach().cpu()
        gc_flat = gt_classes.view(b * t, -1).detach().cpu()
        for fi in range(b * t):
            valid = gt_flat[fi, :, 0] >= 0.0
            fb = gt_flat[fi][valid]
            fc = gc_flat[fi][valid].long()
            gt_b_list.append(fb)
            gt_c_list.append(fc)
            ig_list.append(torch.zeros((0, 4), dtype=torch.float32))
            if fb.shape[0] > 0:
                # Deterministic box drop/shift tied to mse so AP spans (0, 100) monotonically across CRFs
                rmse_scaled = min(1.0, max(0.0, rmse * 80.0))
                pb = fb.clone()
                if (fi % t) >= max(1, int(round(t * (1.0 - rmse_scaled)))):
                    pb[:, 0] += 30.0
                    pb[:, 2] += 30.0
                else:
                    pb[:, 0] += min(4.0, rmse * 100.0)
                    pb[:, 2] += min(4.0, rmse * 100.0)
                ps = torch.full((fb.shape[0],), max(0.05, 0.95 - (fi % t) * 0.10), dtype=torch.float32)
                pr_b_list.append(pb)
                pr_s_list.append(ps)
                pr_c_list.append(fc.clone())
                yo_b_list.append(pb.clone())
                yo_s_list.append(torch.clamp(ps - 0.02, min=0.05))
                yo_c_list.append(fc.clone())
            else:
                z_b = torch.zeros((0, 4), dtype=torch.float32)
                z_s = torch.zeros((0,), dtype=torch.float32)
                z_c = torch.zeros((0,), dtype=torch.long)
                pr_b_list.append(z_b); pr_s_list.append(z_s); pr_c_list.append(z_c)
                yo_b_list.append(z_b); yo_s_list.append(z_s); yo_c_list.append(z_c)
        return {
            "raw_detections": {
                "gt_boxes": gt_b_list,
                "gt_classes": gt_c_list,
                "ignore_boxes": ig_list,
                "pred_boxes": pr_b_list,
                "pred_scores": pr_s_list,
                "pred_classes": pr_c_list,
                "yolo_pred_boxes": yo_b_list,
                "yolo_pred_scores": yo_s_list,
                "yolo_pred_classes": yo_c_list,
            }
        }


class SFUHWBenchmarkTests(unittest.TestCase):
    def test_sequence_info_and_aliases(self) -> None:
        self.assertEqual(len(COCO91_TO_YOLO80), 80)
        for c91, y80 in (
            (1, 0), (2, 1), (3, 2), (4, 3), (6, 5), (7, 6), (8, 7),
            (9, 8), (15, 13), (19, 17), (31, 26), (37, 32), (47, 41), (62, 56), (64, 58), (88, 77),
        ):
            self.assertEqual(COCO91_TO_YOLO80[c91], y80)
        self.assertEqual(len(SFU_HW_SEQUENCES), 18)
        self.assertEqual(set(SFU_HW_SEQUENCES.keys()), set(SFU_HW_EXPECTED_FRAMES.keys()))
        for cname, (ew, eh, efps, ecls) in SFU_HW_SEQUENCES.items():
            got_name, got_cls, gw, gh, gfps = infer_sfu_sequence_info(f"Class{ecls}/{cname}_{ew}x{eh}_{efps}.yuv")
            self.assertEqual((got_name, got_cls, gw, gh, gfps), (cname, ecls, ew, eh, efps))

        self.assertEqual(infer_sfu_sequence_info("Kimono1_1920x1080_24.yuv"), ("Kimono", "B", 1920, 1080, 24))
        self.assertEqual(infer_sfu_sequence_info("BasketBallDrill_832x480_50.yuv"), ("BasketballDrill", "C", 832, 480, 50))
        self.assertEqual(infer_sfu_sequence_info("Traffic_2560x1600_30_crop.yuv"), ("Traffic", "A", 2560, 1600, 30))
        self.assertEqual(infer_sfu_sequence_info("RaceHorses_832x480_30.yuv"), ("RaceHorsesC", "C", 832, 480, 30))
        self.assertEqual(infer_sfu_sequence_info("RaceHorses_416x240_30.yuv"), ("RaceHorses", "D", 416, 240, 30))
        self.assertEqual(infer_sfu_sequence_info("ClassC/RaceHorses.yuv"), ("RaceHorsesC", "C", 832, 480, 30))
        self.assertEqual(infer_sfu_sequence_info("ClassD/RaceHorses.yuv"), ("RaceHorses", "D", 416, 240, 30))

    def test_loader_multi_format_racehorses_isolation_and_strict_guard(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            yuv_dir = root / "yuv"
            lbl_dir = root / "labels"

            # 1. RaceHorses Class C (832x480) vs Class D (416x240)
            _write_synthetic_yuv420(yuv_dir / "ClassC" / "RaceHorses_832x480_30.yuv", 832, 480, 4, seed=1)
            _write_synthetic_yuv420(yuv_dir / "ClassD" / "RaceHorses_416x240_30.yuv", 416, 240, 4, seed=2)
            # Class C: YOLO 1-based, person (YOLO 0 -> COCO 1) on left half
            c_lbl = lbl_dir / "ClassC" / "RaceHorses"
            c_lbl.mkdir(parents=True)
            for f in range(1, 5):
                (c_lbl / f"{f:05d}.txt").write_text("0 0.25 0.50 0.20 0.40\n", encoding="utf-8")
            # Class D: YOLO 0-based, horse (YOLO 17 -> COCO 19) on right half, frame 2 empty
            d_lbl = lbl_dir / "ClassD" / "RaceHorses"
            d_lbl.mkdir(parents=True)
            for f in range(4):
                txt = "" if f == 2 else "17,0.75,0.50,0.20,0.40\n"
                (d_lbl / f"RaceHorses_416x240_30_{f:03d}.txt").write_text(txt, encoding="utf-8")

            # 2. Kimono1 alias under ClassAB/Kimono + pixel-space txt check
            _write_synthetic_yuv420(yuv_dir / "ClassB" / "Kimono1_1920x1080_24.yuv", 1920, 1080, 4, seed=3)
            k_lbl = lbl_dir / "ClassAB" / "Kimono"
            k_lbl.mkdir(parents=True)
            for f in range(4):
                (k_lbl / f"Kimono_{f:04d}.txt").write_text("0 960 540 200 400\n", encoding="utf-8")

            # 3. Traffic COCO JSON (1-based frame names)
            _write_synthetic_yuv420(yuv_dir / "ClassA" / "Traffic_2560x1600_30_crop.yuv", 2560, 1600, 4, seed=4)
            (lbl_dir / "ClassA").mkdir(parents=True)
            coco_payload = {
                "images": [{"id": i, "file_name": f"Traffic_{i:04d}.png"} for i in range(1, 5)],
                "categories": [{"id": 99, "name": "car"}],
                "annotations": [
                    {"id": 10 + i, "image_id": i, "category_id": 99, "bbox": [640, 400, 320, 240], "iscrowd": 0}
                    for i in range(1, 5)
                ],
            }
            (lbl_dir / "ClassA" / "Traffic.json").write_text(json.dumps(coco_payload), encoding="utf-8")
            parsed_json = parse_sfu_coco_json_annotations(lbl_dir / "ClassA" / "Traffic.json")
            self.assertEqual(parsed_json[0][0][5], 3)  # COCO car == 3

            # Verify pixel-space YOLO parser branch
            px_recs = parse_yolo_label_with_classes(k_lbl / "Kimono_0000.txt", 1920, 1080)
            self.assertAlmostEqual(px_recs[0][0], 860.0)
            self.assertEqual(px_recs[0][5], 1)

            # Verify dataset class filtering + RaceHorses non-collision + unified 64x96 scaling
            ds_c = RealVCMVideoDataset(
                str(yuv_dir), 0, 1, 4, 4, (64, 96), False,
                sfu_label_root=str(lbl_dir), dataset_filter="sfu_hw", sfu_classes=["C"], strict_sfu_labels=True,
            )
            self.assertEqual(len(ds_c), 1)
            sc = ds_c[0]
            self.assertEqual(sc["seq_name"], "RaceHorsesC")
            self.assertEqual(sc["sfu_class"], "C")
            self.assertEqual(int(sc["gt_classes"][0, 0].item()), 1)  # person
            # 0.25 * 96 = 24 center x
            cx_scaled = 0.5 * (float(sc["gt_boxes"][0, 0, 0]) + float(sc["gt_boxes"][0, 0, 2]))
            self.assertAlmostEqual(cx_scaled, 24.0, places=1)

            ds_d = RealVCMVideoDataset(
                str(yuv_dir), 0, 1, 4, 4, (64, 96), False,
                sfu_label_root=str(lbl_dir), dataset_filter="sfu_hw", sfu_classes=["D"], strict_sfu_labels=True,
            )
            self.assertEqual(len(ds_d), 1)
            sd = ds_d[0]
            self.assertEqual(sd["seq_name"], "RaceHorses")
            self.assertEqual(int(sd["gt_classes"][0, 0].item()), 19)  # horse
            self.assertEqual(int((sd["gt_boxes"][2, :, 0] >= 0).sum().item()), 0)  # empty frame 2 valid

            ds_a = RealVCMVideoDataset(
                str(yuv_dir), 0, 1, 4, 4, (64, 96), False,
                sfu_label_root=str(lbl_dir), dataset_filter="sfu_hw", sfu_classes=["A"], strict_sfu_labels=True,
            )
            self.assertEqual(len(ds_a), 1)
            self.assertEqual(int(ds_a[0]["gt_classes"][0, 0].item()), 3)  # car from COCO JSON

            ds_b = RealVCMVideoDataset(
                str(yuv_dir), 0, 1, 4, 4, (64, 96), False,
                sfu_label_root=str(lbl_dir), dataset_filter="sfu_hw", sfu_classes=["B"], strict_sfu_labels=True,
            )
            self.assertEqual(len(ds_b), 1)
            self.assertEqual(ds_b[0]["seq_name"], "Kimono")

            # Strict missing-label guard must raise FileNotFoundError
            _write_synthetic_yuv420(yuv_dir / "ClassE" / "Johnny_1280x720_60.yuv", 1280, 720, 4, seed=5)
            with self.assertRaises(FileNotFoundError):
                RealVCMVideoDataset(
                    str(yuv_dir), 0, 1, 4, 4, (64, 96), False,
                    sfu_label_root=str(lbl_dir), dataset_filter="sfu_hw", sfu_classes=["E"], strict_sfu_labels=True,
                )

            # Verify prep script manifest statuses
            # Add a truncated/bad-size file for BlowingBubbles (Class D)
            (yuv_dir / "ClassD" / "BlowingBubbles_416x240_50.yuv").write_bytes(b"\x00" * 12345)
            man = verify_sfu_dataset(yuv_dir, lbl_dir, gop_len=4)
            by_seq = {r["sequence"]: r for r in man["sequences"]}
            self.assertEqual(by_seq["Traffic"]["status"], "OK")
            self.assertEqual(by_seq["Traffic"]["label_format"], "coco_json")
            self.assertEqual(by_seq["Kimono"]["status"], "OK")
            self.assertEqual(by_seq["RaceHorsesC"]["status"], "OK")
            self.assertEqual(by_seq["RaceHorses"]["status"], "OK")
            self.assertNotEqual(by_seq["RaceHorsesC"]["label_source"], by_seq["RaceHorses"]["label_source"])
            self.assertEqual(by_seq["Johnny"]["status"], "MISSING_LABELS")
            self.assertEqual(by_seq["BlowingBubbles"]["status"], "SIZE_MISMATCH")
            self.assertEqual(by_seq["BQMall"]["status"], "MISSING_YUV")

    def test_evaluate_sfu_hw_caching_and_table_ix(self) -> None:
        if not has_ffmpeg_encoder("libx265"):
            self.skipTest("libx265 not available in ffmpeg")

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            yuv_dir = root / "yuv"
            lbl_dir = root / "labels"
            out_dir = root / "out"
            out_dir.mkdir()

            # Build 2 synthetic classes (C and D) with 2 clips each (clip_len=4 -> 8 frames)
            for seq_name, cls_tag, w, h, seed, ycls in (
                ("BQMall_832x480_60", "C", 832, 480, 10, 0),
                ("BQSquare_416x240_60", "D", 416, 240, 20, 2),
            ):
                _write_synthetic_yuv420(yuv_dir / f"Class{cls_tag}" / f"{seq_name}.yuv", w, h, 8, seed=seed)
                s_lbl = lbl_dir / f"Class{cls_tag}" / seq_name.split("_")[0]
                s_lbl.mkdir(parents=True)
                for f in range(8):
                    (s_lbl / f"{f:04d}.txt").write_text(f"{ycls} 0.40 0.50 0.30 0.40\n", encoding="utf-8")

            codec = HybridX265STE(preset="ultrafast", gop_len=4, use_real_x265_in_forward=False)
            fake_teacher = _FakeFPNTeacher()
            models_reg = {
                "anchor": {"type": "anchor"},
                "v4_resnet18_full": {"type": "mock_full"},
            }

            encode_calls = {"n": 0}
            orig_encode = HybridX265STE.evaluate_real_x265

            def _counting_encode(self_c, video, qp, ctu_qp_offsets=None, **kw):
                encode_calls["n"] += 1
                return orig_encode(self_c, video, qp, ctu_qp_offsets=ctu_qp_offsets, **kw)

            def _fake_entry_encode(entry, video, qp, codec_obj, codec_spec, gop_len, device, roi_boxes_per_frame=None):
                res = codec_obj.evaluate_real_x265(video, qp, ctu_qp_offsets=None, family_id=0, gop_len=gop_len, bframes=0)
                # Ensure strictly monotonic rate & distortion curve across CRFs in this stub test
                res = dict(res)
                scale_by_qp = {27: 4.0, 32: 2.2, 37: 1.2, 42: 0.6}[qp]
                rate_mult = 0.78 if entry["type"] == "mock_full" else 1.0
                noise_by_qp = {27: 0.001, 32: 0.004, 37: 0.007, 42: 0.010}[qp]
                res["video_recon"] = torch.clamp(video + noise_by_qp, 0.0, 1.0)
                res["total_bpp"] = float(res["total_bpp"]) * scale_by_qp * rate_mult
                res["p_frame_bpp"] = float(res["p_frame_bpp"]) * scale_by_qp * rate_mult
                return res

            with patch.object(HybridX265STE, "evaluate_real_x265", _counting_encode), \
                 patch("scripts.eval_multidomain_suite._encode_clip_for_entry", _fake_entry_encode):
                rep1 = evaluate_sfu_hw_dataset(
                    sfu_root=str(yuv_dir),
                    sfu_label_root=str(lbl_dir),
                    sfu_classes=["C", "D"],
                    models_reg=models_reg,
                    codec_name="x265_ldp",
                    codec=codec,
                    fpn_teacher=fake_teacher,  # type: ignore[arg-type]
                    extra_det=None,
                    device=torch.device("cpu"),
                    img_hw=(64, 96),
                    crfs=[27, 32, 37, 42],
                    gop_len=4,
                    out_dir=out_dir,
                    n_boot=100,
                )
                calls_first = encode_calls["n"]
                self.assertEqual(calls_first, 4 * 4 * 2)  # 4 clips * 4 CRFs * 2 methods
                self.assertEqual(rep1["num_clips"], 4)
                self.assertEqual(set(rep1["per_sfu_class"].keys()), {"C", "D"})
                self.assertIn("BQMall", rep1["per_sequence"])
                self.assertIn("BQSquare", rep1["per_sequence"])
                self.assertIn("all_classes", rep1["class_averaged_bdbr"])
                self.assertIn("classes_B_to_E", rep1["class_averaged_bdbr"])
                self.assertIn("bdbr_frcnn_ap50_ci95", rep1["methods"]["v4_resnet18_full"])
                self.assertLess(rep1["methods"]["v4_resnet18_full"]["bdbr_frcnn_ap50"], 0.0)

                # Second call must hit gzip cache -> zero new ffmpeg calls
                rep2 = evaluate_sfu_hw_dataset(
                    sfu_root=str(yuv_dir),
                    sfu_label_root=str(lbl_dir),
                    sfu_classes=["C", "D"],
                    models_reg=models_reg,
                    codec_name="x265_ldp",
                    codec=codec,
                    fpn_teacher=fake_teacher,  # type: ignore[arg-type]
                    extra_det=None,
                    device=torch.device("cpu"),
                    img_hw=(64, 96),
                    crfs=[27, 32, 37, 42],
                    gop_len=4,
                    out_dir=out_dir,
                    n_boot=100,
                )
                self.assertEqual(encode_calls["n"], calls_first)
                self.assertEqual(
                    rep2["methods"]["v4_resnet18_full"]["bdbr_frcnn_ap50"],
                    rep1["methods"]["v4_resnet18_full"]["bdbr_frcnn_ap50"],
                )

            (out_dir / "eval_sfu_hw_x265_ldp.json").write_text(json.dumps(rep2, indent=2), encoding="utf-8")
            generate_paper_selling_point_tables(out_dir)
            md_txt = (out_dir / "PAPER_SELLING_POINTS_REPORT.md").read_text(encoding="utf-8")
            tex_txt = (out_dir / "tables_v4_paper_ready.tex").read_text(encoding="utf-8")
            self.assertIn("Table IX: Zero-Shot MPEG-VCM SFU-HW-Objects-v1 BD-BR", md_txt)
            self.assertIn("Table IX: Zero-Shot MPEG-VCM SFU-HW-Objects-v1 BD-BR", tex_txt)

    def test_colab_sfu_notebook_valid_json(self) -> None:
        nb_path = ROOT_DIR / "notebooks" / "colab_v4_sfu_benchmark.ipynb"
        self.assertTrue(nb_path.is_file())
        nb = json.loads(nb_path.read_text(encoding="utf-8"))
        self.assertGreaterEqual(nb["nbformat"], 4)
        self.assertGreaterEqual(len(nb["cells"]), 6)


if __name__ == "__main__":
    unittest.main()
