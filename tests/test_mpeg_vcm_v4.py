"""Unit and synthetic-video smoke tests for P0 MPEG-VCM v4 baselines and Kaggle CLI kernel."""
from __future__ import annotations

import ast
import importlib.util
import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch
from PIL import Image

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from models.frozen_detector_fpn import FrozenFPNDetectorTeacher
from scripts.eval_multidomain_suite import CODEC_SPECS
from scripts.eval_mpeg_vcm_v4 import (
    DEFAULT_SPATIAL_SCALE_BY_QP,
    _atomic_write_json,
    aggregate_mpeg_vcm_reports,
    apply_deterministic_blur_ema,
    build_oracle_roi_dqp_offsets,
    check_anchor_parity,
    compute_davis_bootstrap_cis,
    compute_det_bootstrap_cis,
    dataset_checkpoint_path,
    discover_v4_datasets,
    encode_clip_for_mpeg_vcm_method,
    encode_mpeg_vcm_spatial_resampling_v4,
    evaluate_det_and_mot_mpeg_vcm,
    extract_clean_frcnn_roi_boxes,
    is_dataset_checkpoint_complete,
    resolve_spatial_resampling_dims,
)
from video_codecs.hybrid_x265_ste import HybridX265STE, has_ffmpeg_encoder


HAS_X265 = has_ffmpeg_encoder("libx265") and (shutil.which("ffprobe") is not None)


class _DeterministicQualitySensitiveMockDetector(torch.nn.Module):
    """
    Lightweight deterministic detector for offline synthetic-video smoke tests.
    Measures local contrast/sharpness of a moving synthetic foreground patch so higher
    bitrates (lower CRF) yield strictly higher detection scores & AP, enabling full
    PCHIP BD-BR, ByteTrack MOT, and paired clip-block bootstrap verification offline.
    """

    def __init__(self, target_boxes: List[List[float]]) -> None:
        super().__init__()
        self.target_boxes = target_boxes
        self._call_idx = 0

    def forward(self, images: List[torch.Tensor]) -> List[Dict[str, torch.Tensor]]:
        outputs: List[Dict[str, torch.Tensor]] = []
        for img in images:
            # High-frequency energy in the image correlates monotonically with compression quality
            dx = (img[:, :, 1:] - img[:, :, :-1]).abs().mean().item()
            dy = (img[:, 1:, :] - img[:, :-1, :]).abs().mean().item()
            hf = min(1.0, max(0.05, (dx + dy) * 8.0))
            boxes = []
            scores = []
            labels = []
            for bi, bx in enumerate(self.target_boxes):
                x1, y1, x2, y2 = bx
                # Slight compression-dependent jitter so IoU varies smoothly with bitrate
                jitter = max(0.0, (1.0 - hf) * 4.5) * (1.0 if bi % 2 == 0 else -1.0)
                bx_pred = [
                    max(0.0, x1 + jitter),
                    max(0.0, y1),
                    max(x1 + 4.0, x2 + jitter),
                    max(y1 + 4.0, y2),
                ]
                sc = min(0.99, max(0.12, 0.35 + 0.60 * hf - 0.08 * bi))
                boxes.append(bx_pred)
                scores.append(sc)
                labels.append(1)
            # Add a low-score background false positive that strengthens on heavy degradation
            boxes.append([2.0, 2.0, 14.0, 14.0])
            scores.append(min(0.90, max(0.05, 0.65 - 0.50 * hf)))
            labels.append(1)
            outputs.append(
                {
                    "boxes": torch.tensor(boxes, dtype=torch.float32),
                    "scores": torch.tensor(scores, dtype=torch.float32),
                    "labels": torch.tensor(labels, dtype=torch.long),
                }
            )
        return outputs


class _SyntheticDetMotDataset:
    """Two-clip synthetic moving-object dataset matching RealVCMVideoDataset sample schema."""

    def __init__(self, num_clips: int = 2, clip_len: int = 4, h: int = 64, w: int = 96) -> None:
        self.num_clips = num_clips
        self.clip_len = clip_len
        self.h = h
        self.w = w
        self.box0 = [20.0, 16.0, 44.0, 44.0]
        self.box1 = [56.0, 20.0, 80.0, 48.0]

    def __len__(self) -> int:
        return self.num_clips

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        g = torch.Generator().manual_seed(4200 + idx)
        t, h, w = self.clip_len, self.h, self.w
        # Textured background + sharp high-contrast foreground patches
        bg = 0.25 + 0.30 * torch.rand((1, 3, h, w), generator=g)
        noise = 0.03 * torch.randn((t, 3, h, w), generator=g)
        video = torch.clamp(bg + noise, 0.0, 1.0)
        m_det = torch.zeros((t, 1, h, w), dtype=torch.float32)

        gt_boxes = torch.full((t, 8, 4), -1.0, dtype=torch.float32)
        gt_classes = torch.full((t, 8), -1, dtype=torch.long)
        gt_track_ids = torch.full((t, 8), -1, dtype=torch.long)
        ignore_boxes = torch.full((t, 4, 4), -1.0, dtype=torch.float32)

        # High-frequency checkerboard inside foreground boxes
        yy, xx = torch.meshgrid(torch.arange(h), torch.arange(w), indexing="ij")
        checker = ((xx + yy) % 2).float()
        for fi in range(t):
            for bi, bx in enumerate((self.box0, self.box1)):
                x1, y1, x2, y2 = [int(v) for v in bx]
                video[fi, 0, y1:y2, x1:x2] = 0.15 + 0.75 * checker[y1:y2, x1:x2]
                video[fi, 1, y1:y2, x1:x2] = 0.85 - 0.65 * checker[y1:y2, x1:x2]
                video[fi, 2, y1:y2, x1:x2] = 0.20 + 0.60 * ((xx[y1:y2, x1:x2] % 3) == 0).float()
                m_det[fi, 0, max(0, y1 - 4) : min(h, y2 + 4), max(0, x1 - 4) : min(w, x2 + 4)] = 1.0
                gt_boxes[fi, bi] = torch.tensor(bx, dtype=torch.float32)
                gt_classes[fi, bi] = 1
                gt_track_ids[fi, bi] = 100 * (idx + 1) + (bi + 1)

        return {
            "seq_name": f"SYNTH-{idx:02d}-FRCNN",
            "frame_ids": [f"SYNTH-{idx:02d}/{fi + 1:06d}" for fi in range(t)],
            "video": video,
            "m_det": m_det,
            "gt_boxes": gt_boxes,
            "gt_classes": gt_classes,
            "gt_track_ids": gt_track_ids,
            "ignore_boxes": ignore_boxes,
        }


class OracleRoiAndResamplingUnitTests(unittest.TestCase):
    def test_oracle_roi_qg_offsets_3x3_halo_and_class_filter(self) -> None:
        # 1. Verify class & score filtering in extract_clean_frcnn_roi_boxes
        dets = [
            {
                "boxes": torch.tensor(
                    [
                        [16.0, 16.0, 32.0, 32.0],  # cls 1, score 0.80 -> keep for [1] & None
                        [48.0, 48.0, 64.0, 64.0],  # cls 3, score 0.90 -> keep for [3] & None, drop for [1]
                        [0.0, 0.0, 10.0, 10.0],    # cls 1, score 0.20 -> drop (<0.35)
                    ]
                ),
                "labels": torch.tensor([1, 3, 1]),
                "scores": torch.tensor([0.80, 0.90, 0.20]),
            }
        ]
        ped_only = extract_clean_frcnn_roi_boxes(dets, allowed_coco=[1], score_thresh=0.35)
        self.assertEqual(ped_only[0].shape[0], 1)
        all_cls = extract_clean_frcnn_roi_boxes(dets, allowed_coco=None, score_thresh=0.35)
        self.assertEqual(all_cls[0].shape[0], 2)

        # 2. Verify exact 16x16 QG grid & 3x3 halo guard on 384x640 (24x40 QGs)
        video_v4 = torch.rand(1, 2, 3, 384, 640)
        # Single box strictly inside QG cell (r=10, c=20) => x in [320,336], y in [160,176]
        single_box = torch.tensor([[322.0, 162.0, 334.0, 174.0]])
        empty_box = torch.zeros((0, 4), dtype=torch.float32)
        dqp, stats = build_oracle_roi_dqp_offsets(
            video_v4,
            [single_box, empty_box],
            qg_size=16,
            bg_dqp=4.0,
            context_pad=0,
        )
        self.assertEqual(tuple(dqp.shape), (1, 2, 24, 40))
        # Frame 0: center cell (10,20) AND all 8 neighbors (9..11, 19..21) must be 0.0 (3x3 halo)
        self.assertEqual(float(dqp[0, 0, 9:12, 19:22].max().item()), 0.0)
        self.assertEqual(int((dqp[0, 0] == 0.0).sum().item()), 9)
        # Outside 3x3 halo must be strictly +4.0
        self.assertEqual(float(dqp[0, 0, 0, 0].item()), 4.0)
        self.assertEqual(float(dqp[0, 0, 8, 20].item()), 4.0)
        self.assertEqual(float(dqp[0, 0, 12, 20].item()), 4.0)
        # Frame 1 (empty detections): entire grid coarsened by +4.0
        self.assertEqual(float(dqp[0, 1].min().item()), 4.0)
        self.assertEqual(float(dqp[0, 1].max().item()), 4.0)
        self.assertEqual(stats["zero_pixel_modification"], 1.0)
        self.assertEqual(stats["total_roi_boxes"], 1.0)

    def test_spatial_resampling_dims_and_deterministic_blur_ema(self) -> None:
        # Check exact 16px-aligned monotonic downscale schedule on 640x384
        expected = {
            27: (320, 544),
            32: (288, 480),
            37: (256, 416),
            42: (208, 352),
        }
        prev_area = 384 * 640
        for qp in (27, 32, 37, 42):
            hs, ws, sc = resolve_spatial_resampling_dims(384, 640, qp)
            self.assertEqual((hs, ws), expected[qp])
            self.assertEqual(hs % 16, 0)
            self.assertEqual(ws % 16, 0)
            self.assertAlmostEqual(sc, DEFAULT_SPATIAL_SCALE_BY_QP[qp], places=5)
            self.assertLess(hs * ws, prev_area)
            prev_area = hs * ws

        # Verify deterministic_blur_ema output bounds, shape, and temporal smoothness
        vid = torch.rand(1, 4, 3, 64, 96)
        out_ema = apply_deterministic_blur_ema(vid)
        self.assertEqual(tuple(out_ema.shape), tuple(vid.shape))
        self.assertGreaterEqual(float(out_ema.min().item()), 0.0)
        self.assertLessEqual(float(out_ema.max().item()), 1.0)
        self.assertTrue(bool(torch.isfinite(out_ema).all().item()))

    @unittest.skipUnless(HAS_X265, "Real libx265/ffprobe required for codec round-trip smoke test")
    def test_real_x265_spatial_resampling_and_addroi_roundtrip(self) -> None:
        codec = HybridX265STE(use_real_x265_in_forward=False, preset="ultrafast", gop_len=4, bframes=0)
        codec_spec = CODEC_SPECS["x265_ldp"]
        g = torch.Generator().manual_seed(77)
        vid = torch.rand((1, 4, 3, 128, 192), generator=g)
        vid_orig_snapshot = vid.clone()

        # 1. Spatial resampling round-trip + original-pixel bpp parity
        sr_out = encode_mpeg_vcm_spatial_resampling_v4(vid, qp=37, codec=codec, codec_spec=codec_spec, gop_len=4)
        self.assertEqual(tuple(sr_out["video_recon"].shape), (1, 4, 3, 128, 192))
        self.assertEqual(sr_out["height"], 128)
        self.assertEqual(sr_out["width"], 192)
        self.assertLess(sr_out["encoded_height"], 128)
        self.assertLess(sr_out["encoded_width"], 192)
        self.assertEqual(sr_out["pix_fmt"], "yuv420p")
        exact_bpp_from_packets = float(sum(sr_out["packet_sizes"]) * 8) / float(4 * 128 * 192)
        self.assertAlmostEqual(float(sr_out["total_bpp"]), exact_bpp_from_packets, places=6)

        # 2. Oracle detector_roi_codec_addroi round-trip with zero pixel modification
        boxes = [torch.tensor([[32.0, 32.0, 64.0, 64.0]]) for _ in range(4)]
        dqp, _ = build_oracle_roi_dqp_offsets(vid, boxes, qg_size=16, bg_dqp=4.0, context_pad=0)
        roi_out = encode_clip_for_mpeg_vcm_method(
            "detector_roi_codec_addroi",
            vid,
            qp=32,
            codec=codec,
            codec_spec=codec_spec,
            gop_len=4,
            roi_dqp=dqp,
        )
        self.assertTrue(torch.equal(vid, vid_orig_snapshot))  # ZERO pixel modification
        self.assertTrue(roi_out["zero_pixel_modification"])
        self.assertEqual(tuple(roi_out["video_recon"].shape), (1, 4, 3, 128, 192))
        self.assertGreater(float(roi_out["total_bpp"]), 0.0)
        self.assertEqual(roi_out["pix_fmt"], "yuv420p")


class SyntheticEvalSchemaResumeAndParityTests(unittest.TestCase):
    @unittest.skipUnless(HAS_X265, "Real libx265/ffprobe required for synthetic end-to-end eval smoke test")
    def test_synthetic_video_end_to_end_bdbr_schema_and_bootstrap(self) -> None:
        ds = _SyntheticDetMotDataset(num_clips=2, clip_len=4, h=64, w=96)
        teacher = FrozenFPNDetectorTeacher(pretrained=False, use_yolov8s=False)
        teacher.detector = _DeterministicQualitySensitiveMockDetector([ds.box0, ds.box1])
        teacher.use_torchvision = True

        codec = HybridX265STE(use_real_x265_in_forward=False, preset="ultrafast", gop_len=4, bframes=0)
        rep = evaluate_det_and_mot_mpeg_vcm(
            dataset_name="mot17",
            dataset=ds,
            allowed_coco=[1],
            methods=[
                "anchor_x265",
                "detector_roi_codec_addroi",
                "mpeg_vcm_spatial_resampling",
                "deterministic_blur_ema",
            ],
            codec_name="x265_ldp",
            codec=codec,
            fpn_teacher=teacher,
            device=torch.device("cpu"),
            crfs=[27, 32, 37, 42],
            gop_len=4,
            run_mot=True,
            max_clips=2,
            bootstrap_resamples=64,
            ref_reports_dir=None,
            require_real_detector=True,
        )

        # Strict RFC-8259 JSON compliance (zero NaN/Inf)
        encoded = json.dumps(rep, allow_nan=False)
        parsed = json.loads(encoded)
        self.assertEqual(parsed["schema_version"], 3)
        self.assertEqual(parsed["suite"], "mpeg_vcm_v4")
        self.assertEqual(parsed["num_clips"], 2)
        self.assertEqual(
            set(parsed["methods"].keys()),
            {
                "anchor_x265",
                "detector_roi_codec_addroi",
                "mpeg_vcm_spatial_resampling",
                "deterministic_blur_ema",
            },
        )
        self.assertEqual(parsed["methods"]["anchor_x265"]["bdbr_frcnn_ap50"], 0.0)
        self.assertEqual(parsed["methods"]["anchor_x265"]["bdbr_p_frcnn_ap50"], 0.0)
        self.assertIn("oracle_roi_diagnostics", parsed["methods"]["detector_roi_codec_addroi"])
        self.assertTrue(parsed["methods"]["detector_roi_codec_addroi"]["oracle_roi_diagnostics"]["zero_pixel_modification"])

        for m_name, m_data in parsed["methods"].items():
            self.assertEqual(set(m_data["per_qp"].keys()), {"27", "32", "37", "42"})
            bpps = [m_data["per_qp"][str(q)]["total_bpp"] for q in (27, 32, 37, 42)]
            self.assertGreater(bpps[0], bpps[-1])  # CRF 27 > CRF 42 bitrate
            for q in ("27", "32", "37", "42"):
                self.assertIn("frcnn_ap50_pct", m_data["per_qp"][q])
                self.assertIn("mota_pct", m_data["per_qp"][q])
                self.assertIn("hota_pct", m_data["per_qp"][q])

    def test_multiclass_and_davis_bootstrap_ci_helpers(self) -> None:
        # 1. DAVIS vectorized clip-block bootstrap CI
        crfs = [27, 32, 37, 42]
        clip_rows: Dict[Any, List[Dict[str, float]]] = {}
        for q_i, q in enumerate(crfs):
            anc_bpp = [0.20, 0.10, 0.05, 0.025][q_i]
            anc_jf = [62.0, 58.0, 52.0, 44.0][q_i]
            clip_rows[("anchor_x265", q)] = [
                {"tot_bits": anc_bpp * 1000.0 * (1.0 + 0.05 * c), "tot_pix": 1000.0, "mr_jf_sum": (anc_jf + c) * 4.0, "mr_jf_cnt": 4.0, "yo_jf_sum": (anc_jf - 1.0 + c) * 4.0, "yo_jf_cnt": 4.0}
                for c in range(4)
            ]
            # Better method: 20% lower bitrate at identical J&F -> BD-BR ~= -20%
            clip_rows[("detector_roi_codec_addroi", q)] = [
                {"tot_bits": 0.80 * anc_bpp * 1000.0 * (1.0 + 0.05 * c), "tot_pix": 1000.0, "mr_jf_sum": (anc_jf + c) * 4.0, "mr_jf_cnt": 4.0, "yo_jf_sum": (anc_jf - 1.0 + c) * 4.0, "yo_jf_cnt": 4.0}
                for c in range(4)
            ]
        d_cis = compute_davis_bootstrap_cis(
            clip_rows,
            method_names=["anchor_x265", "detector_roi_codec_addroi"],
            crfs=crfs,
            n_clips=4,
            bootstrap_resamples=200,
        )
        ci_mr = d_cis["detector_roi_codec_addroi"]["bdbr_maskrcnn_jf_ci95"]
        self.assertEqual(len(ci_mr), 2)
        self.assertAlmostEqual(ci_mr[0], -20.0, delta=0.5)
        self.assertAlmostEqual(ci_mr[1], -20.0, delta=0.5)
        self.assertIn("bdbr_yolov8s_seg_jf_ci95", d_cis["detector_roi_codec_addroi"])

        # 2. Multi-class clip-block bootstrap CI
        per_m_q: Dict[Any, Dict[str, Any]] = {}
        for m_name, rate_mult in (("anchor_x265", 1.0), ("detector_roi_codec_addroi", 0.85)):
            for q_i, q in enumerate(crfs):
                pkt_base = int(round([400, 220, 120, 60][q_i] * rate_mult))
                recs = []
                for c_i in range(3):
                    # Quality drops with CRF so AP has 4 distinct values across CRFs
                    n_tp_cls1 = 4 - q_i
                    n_tp_cls3 = 4 - q_i
                    gt_b = [[10.0 * k, 10.0, 10.0 * k + 8.0, 20.0] for k in range(4)] + [
                        [10.0 * k, 40.0, 10.0 * k + 8.0, 50.0] for k in range(4)
                    ]
                    gt_c = [1, 1, 1, 1, 3, 3, 3, 3]
                    pb = gt_b[:n_tp_cls1] + gt_b[4 : 4 + n_tp_cls3]
                    pc = [1] * n_tp_cls1 + [3] * n_tp_cls3
                    ps = [0.95 - 0.05 * j for j in range(len(pb))]
                    recs.append(
                        {
                            "frame_ids": [f"seq/{c_i}_{f:03d}" for f in range(2)],
                            "height": 64,
                            "width": 64,
                            "packet_sizes": [pkt_base + 5 * c_i, pkt_base + 5 * c_i],
                            "frame_types": ["I", "P"],
                            "raw_detections": {
                                "gt_boxes": [gt_b, gt_b],
                                "gt_classes": [gt_c, gt_c],
                                "ignore_boxes": [[], []],
                                "pred_boxes": [pb, pb],
                                "pred_scores": [ps, ps],
                                "pred_classes": [pc, pc],
                            },
                        }
                    )
                per_m_q[(m_name, q)] = {"clip_records": recs}
        mc_cis = compute_det_bootstrap_cis(
            per_m_q,
            method_names=["anchor_x265", "detector_roi_codec_addroi"],
            allowed_coco=[1, 3],
            crfs=crfs,
            n_clips=3,
            bootstrap_resamples=100,
        )
        mc_ci50 = mc_cis["detector_roi_codec_addroi"]["bdbr_frcnn_ap50_ci95"]
        self.assertEqual(len(mc_ci50), 2)
        self.assertLess(mc_ci50[1], 0.0)

    def test_anchor_parity_incremental_resume_and_latex_aggregation(self) -> None:
        ref_dir = ROOT_DIR / "outputs_v4_multidomain" / "eval_reports"
        mot17_ref_path = ref_dir / "eval_mot17_x265_ldp.json"
        self.assertTrue(mot17_ref_path.is_file(), "Expected v4 reference MOT17 report in repo")
        mot17_ref = json.loads(mot17_ref_path.read_text(encoding="utf-8"))

        # Exact match parity check -> PASS
        matching_eval = {
            "schema_version": 3,
            "dataset": "mot17",
            "codec": "x265_ldp",
            "num_clips": mot17_ref["num_clips"],
            "methods": {
                "anchor_x265": mot17_ref["methods"]["anchor"],
                "detector_roi_codec_addroi": {
                    "per_qp": mot17_ref["methods"]["anchor"]["per_qp"],
                    "bdbr_frcnn_ap50": -11.42,
                    "bdbr_frcnn_ap50_ci95": [-14.2, -8.5],
                    "bdbr_yolov8s_ap50": -10.15,
                    "bdbr_hota": -9.80,
                },
                "mpeg_vcm_spatial_resampling": {
                    "per_qp": mot17_ref["methods"]["anchor"]["per_qp"],
                    "bdbr_frcnn_ap50": 18.75,
                    "bdbr_frcnn_ap50_ci95": [14.1, 23.4],
                    "bdbr_yolov8s_ap50": 21.30,
                    "bdbr_hota": 16.50,
                },
            },
        }
        par_ok = check_anchor_parity(matching_eval, ref_dir, "mot17", "x265_ldp", [27, 32, 37, 42])
        self.assertTrue(par_ok["checked"])
        self.assertTrue(par_ok["passed"])
        self.assertEqual(par_ok["max_diffs"]["total_bpp"], 0.0)
        matching_eval["anchor_parity"] = par_ok

        # Drifted anchor -> FAIL
        drifted = json.loads(json.dumps(matching_eval))
        drifted["methods"]["anchor_x265"]["per_qp"]["32"]["total_bpp"] += 0.05
        par_bad = check_anchor_parity(drifted, ref_dir, "mot17", "x265_ldp", [27, 32, 37, 42])
        self.assertTrue(par_bad["checked"])
        self.assertFalse(par_bad["passed"])

        # Incremental checkpoint resume & aggregation to Markdown + table_mpeg_vcm_v4.tex
        with tempfile.TemporaryDirectory() as td:
            out_dir = Path(td)
            ckpt_p = dataset_checkpoint_path(out_dir, "mot17", "x265_ldp")
            self.assertFalse(
                is_dataset_checkpoint_complete(
                    ckpt_p, ["anchor_x265", "detector_roi_codec_addroi", "mpeg_vcm_spatial_resampling"], [27, 32, 37, 42]
                )
            )
            _atomic_write_json(ckpt_p, matching_eval)
            self.assertTrue(
                is_dataset_checkpoint_complete(
                    ckpt_p, ["anchor_x265", "detector_roi_codec_addroi", "mpeg_vcm_spatial_resampling"], [27, 32, 37, 42]
                )
            )
            # Asking for an extra method that isn't in the checkpoint triggers re-eval (returns False)
            self.assertFalse(
                is_dataset_checkpoint_complete(
                    ckpt_p,
                    ["anchor_x265", "detector_roi_codec_addroi", "mpeg_vcm_spatial_resampling", "deterministic_blur_ema"],
                    [27, 32, 37, 42],
                )
            )
            # Corrupt checkpoint returns False cleanly
            bad_p = dataset_checkpoint_path(out_dir, "mot20", "x265_ldp")
            bad_p.write_text("{corrupt json", encoding="utf-8")
            self.assertFalse(is_dataset_checkpoint_complete(bad_p, ["anchor_x265"], [27, 32, 37, 42]))
            bad_p.unlink()

            summary = aggregate_mpeg_vcm_reports(out_dir, ref_reports_dir=ref_dir, codec_name="x265_ldp")
            self.assertEqual(summary["completed_datasets"], ["mot17"])
            md_path = out_dir / "MPEG_VCM_V4_BENCHMARK_REPORT.md"
            tex_path = out_dir / "table_mpeg_vcm_v4.tex"
            self.assertTrue(md_path.is_file())
            self.assertTrue(tex_path.is_file())
            md_txt = md_path.read_text(encoding="utf-8")
            tex_txt = tex_path.read_text(encoding="utf-8")
            self.assertIn("Detector-ROI addroi (Oracle)", md_txt)
            self.assertIn("MPEG-VCM Spatial Resampling", md_txt)
            self.assertIn("T-SCOPE v4 Full", md_txt)
            self.assertIn(r"\begin{table*}", tex_txt)
            self.assertIn(r"\end{table*}", tex_txt)
            self.assertIn(r"\label{tab:mpeg_vcm_v4_det_mot}", tex_txt)
            self.assertIn(r"\label{tab:mpeg_vcm_v4_instseg}", tex_txt)

    def test_recursive_kaggle_input_dataset_discovery(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            # Mix legacy `/kaggle/input/<slug>` AND newer `/kaggle/input/datasets/<owner>/<slug>` layouts
            (root / "mot17challenge" / "MOT17" / "train" / "MOT17-11-FRCNN" / "img1").mkdir(parents=True)
            (root / "mot17challenge" / "MOT17" / "train" / "MOT17-11-FRCNN" / "gt").mkdir(parents=True)
            (root / "mot17challenge" / "MOT17" / "train" / "MOT17-11-FRCNN" / "gt" / "gt.txt").write_text("", encoding="utf-8")

            (root / "datasets" / "ismailelbouknify" / "mot-20" / "MOT20" / "train" / "MOT20-01" / "img1").mkdir(parents=True)
            (root / "datasets" / "ismailelbouknify" / "mot-20" / "MOT20" / "train" / "MOT20-01" / "gt").mkdir(parents=True)
            (root / "datasets" / "ismailelbouknify" / "mot-20" / "MOT20" / "train" / "MOT20-01" / "gt" / "gt.txt").write_text("", encoding="utf-8")

            (root / "datasets" / "leducnhuan" / "kitti-tracking" / "training" / "image_02").mkdir(parents=True)
            (root / "datasets" / "leducnhuan" / "kitti-tracking" / "training" / "label_02").mkdir(parents=True)

            (root / "visdrone2019-vid" / "VisDrone2019-VID-val" / "sequences").mkdir(parents=True)
            (root / "visdrone2019-vid" / "VisDrone2019-VID-val" / "annotations").mkdir(parents=True)

            (root / "davis_2017" / "DAVIS" / "JPEGImages" / "480p").mkdir(parents=True)
            (root / "davis_2017" / "DAVIS" / "Annotations" / "480p").mkdir(parents=True)

            (root / "ua_detrac" / "DETRAC-Test-Annotations-XML").mkdir(parents=True)
            (root / "ua_detrac" / "Insight-MVT_Annotation_Test" / "MVI_20011").mkdir(parents=True)
            (root / "ua_detrac" / "DETRAC-Test-Annotations-XML" / "MVI_20011.xml").write_text("<sequence/>", encoding="utf-8")

            found = discover_v4_datasets(search_roots=[str(root)])
            self.assertEqual(set(found.keys()), {"mot17", "mot20", "kitti", "visdrone", "davis", "ua_detrac"})
            self.assertIn("val", found["visdrone"].lower())


class KaggleCliKernelPackagingTests(unittest.TestCase):
    def test_kernel_metadata_json_and_standalone_payload_sync(self) -> None:
        kernel_dir = ROOT_DIR / "kaggle_kernels" / "mpeg_vcm_v4"
        meta_path = kernel_dir / "kernel-metadata.json"
        code_path = kernel_dir / "mpeg_vcm_v4_kernel.py"

        self.assertTrue(meta_path.is_file(), f"Missing {meta_path}")
        self.assertTrue(code_path.is_file(), f"Missing {code_path}")

        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        self.assertEqual(meta["id"], "baooo25r/t-scope-v4-mpeg-vcm-baselines")
        self.assertEqual(meta["title"], "T-SCOPE v4 MPEG-VCM Baselines")
        self.assertEqual(meta["code_file"], "mpeg_vcm_v4_kernel.py")
        self.assertEqual(meta["language"], "python")
        self.assertEqual(meta["kernel_type"], "script")
        self.assertIs(meta["is_private"], True)
        self.assertIs(meta["enable_gpu"], True)
        self.assertIs(meta["enable_tpu"], False)
        self.assertIs(meta["enable_internet"], True)
        self.assertEqual(
            meta["dataset_sources"],
            [
                "ahmedsamir1598/mot17challenge",
                "ismailelbouknify/mot-20",
                "leducnhuan/kitti-tracking",
                "huseyincavus/visdrone2019-vid",
            ],
        )
        self.assertEqual(meta["competition_sources"], [])
        self.assertEqual(meta["kernel_sources"], [])
        self.assertEqual(meta["model_sources"], [])

        # Validate Kaggle CLI slugify alignment when kaggle package is installed
        try:
            from kaggle.api.kaggle_api_extended import KaggleApi, slugify

            api = KaggleApi()
            owner, kslug, ver = api.parse_kernel_string(meta["id"])
            self.assertEqual(owner, "baooo25r")
            self.assertIsNone(ver)
            self.assertEqual(kslug.lower(), slugify(meta["title"]))
            for ds_slug in meta["dataset_sources"]:
                api.validate_dataset_string(ds_slug)
        except ImportError:
            pass

        # Validate kernel script AST syntax & byte-for-byte sync with scripts/eval_mpeg_vcm_v4.py
        kernel_src = code_path.read_text(encoding="utf-8")
        ast.parse(kernel_src)

        spec = importlib.util.spec_from_file_location("mpeg_vcm_v4_kernel_mod", str(code_path))
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)

        decoded = mod.decode_embedded_eval_script()
        disk_bytes = (ROOT_DIR / "scripts" / "eval_mpeg_vcm_v4.py").read_bytes()
        self.assertEqual(
            decoded.replace(b"\r\n", b"\n"),
            disk_bytes.replace(b"\r\n", b"\n"),
            "Embedded kernel payload is out of sync with scripts/eval_mpeg_vcm_v4.py!",
        )

        # Verify standalone materialization writes a valid Python script into a clean dir
        with tempfile.TemporaryDirectory() as td:
            mat = mod.materialize_eval_script(Path(td))
            self.assertTrue(mat.is_file())
            ast.parse(mat.read_text(encoding="utf-8"))

            # Verify runtime Python 3.11 f-string compat patcher on a simulated cloned repo
            fake_ds = Path(td) / "vcm_datasets" / "vcm_video_datasets.py"
            fake_ds.parent.mkdir(parents=True, exist_ok=True)
            fake_ds.write_text(
                'x = f"{seq}/{int(_NON_DIGIT_RE.sub("", path.stem) or \'1\'):06d}"\n',
                encoding="utf-8",
            )
            self.assertTrue(mod.patch_cloned_repo_py311_compat(Path(td)))
            ast.parse(fake_ds.read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
