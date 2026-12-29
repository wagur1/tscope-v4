"""
Unit, real-codec integration, and standalone Kaggle notebook contract tests for the faithful
AccMPEG (Du et al., MLSys 2022) multi-domain baseline (`tscope-v4`).
"""
from __future__ import annotations

import ast
import base64
import hashlib
import json
import re
import shutil
import sys
import tempfile
import unittest
import zlib
from pathlib import Path
from typing import Any, Dict, List, Optional

import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from models.accmpeg_model import (
    ACCMPEG_TILE_SIZE,
    HYBRID_ADDROI_MAX_DQP,
    AccModel,
    AccMPEGModel,
    FCN,
    accmpeg_mask_to_abs_qp_matrix,
    accmpeg_mask_to_qp_offsets,
    binarize_accgrad_map,
    compute_accgrad_labels,
    compute_accmpeg_loss,
    dilate_binarize,
    postprocess_mask,
    temporal_smooth_probs,
)
from models.frozen_detector_fpn import FrozenFPNDetectorTeacher
from scripts.eval_accmpeg_v4 import (
    _SyntheticAccMPEGDataset,
    build_arg_parser,
    check_anchor_parity,
    compute_paired_clip_bootstrap_cis,
    discover_v4_dataset_roots,
    evaluate_accmpeg_on_dataset,
    generate_accmpeg_reports,
    main as eval_accmpeg_main,
)
from scripts.experiment_protocol import CRFS, SCHEMA_VERSION
from video_codecs.hybrid_x265_ste import HybridX265STE


class _MockTorchvisionDetector(nn.Module):
    """
    Lightweight differentiable torchvision Faster-RCNN-compatible detector stub with BatchNorm2d
    so tests can verify BOTH `paper_loss_grad` (train mode + frozen BN) and `score_grad` (eval mode)
    through the real detector branch of `compute_accgrad_labels` and `evaluate_accmpeg_on_dataset`
    without downloading 170MB weights.
    """

    def __init__(self) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(3, 8, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(8),
            nn.ReLU(inplace=True),
        )
        self.score_head = nn.Conv2d(8, 1, kernel_size=1)

    def forward(
        self,
        images: List[torch.Tensor],
        targets: Optional[List[Dict[str, torch.Tensor]]] = None,
    ) -> Any:
        x = torch.stack(images, dim=0)
        feat = self.stem(x)
        s_map = torch.sigmoid(self.score_head(feat))  # [B, 1, H/2, W/2]
        if self.training and targets is not None:
            # Differentiable loss strongly sensitive to pixels inside target boxes
            b, _, fh, fw = s_map.shape
            ih, iw = int(x.shape[-2]), int(x.shape[-1])
            losses = []
            for bi in range(b):
                boxes = targets[bi]["boxes"]
                mask = torch.zeros((1, fh, fw), device=x.device, dtype=x.dtype)
                for row in boxes:
                    x1 = max(0, min(fw - 1, int(float(row[0]) * fw / max(1, iw))))
                    y1 = max(0, min(fh - 1, int(float(row[1]) * fh / max(1, ih))))
                    x2 = max(x1 + 1, min(fw, int(float(row[2]) * fw / max(1, iw))))
                    y2 = max(y1 + 1, min(fh, int(float(row[3]) * fh / max(1, ih))))
                    mask[0, y1:y2, x1:x2] = 1.0
                # Maximize target sensitivity inside foreground box
                losses.append(((s_map[bi] - mask).pow(2)).mean())
            total = sum(losses) / float(max(1, len(losses)))
            return {"loss_classifier": total, "loss_box_reg": total * 0.5}

        # Eval mode: emit detections with differentiable scores tied to red-channel brightness
        dets: List[Dict[str, torch.Tensor]] = []
        _, _, ih, iw = x.shape
        for bi in range(x.shape[0]):
            red_excess = x[bi, 0] - 0.5 * (x[bi, 1] + x[bi, 2])
            ys, xs = torch.where(red_excess > 0.25)
            if len(ys) >= 16:
                x1, y1 = float(xs.min()), float(ys.min())
                x2, y2 = float(xs.max() + 1), float(ys.max() + 1)
                # Differentiable score inside detected box
                bx_crop = s_map[bi, 0, int(y1 // 2) : max(int(y1 // 2) + 1, int(y2 // 2)), int(x1 // 2) : max(int(x1 // 2) + 1, int(x2 // 2))]
                sc = (0.5 + 0.45 * bx_crop.mean()).clamp(0.05, 0.99)
                dets.append(
                    {
                        "boxes": torch.tensor([[x1, y1, x2, y2]], device=x.device, dtype=torch.float32),
                        "scores": sc.unsqueeze(0),
                        "labels": torch.tensor([1], device=x.device, dtype=torch.long),
                    }
                )
            else:
                dets.append(
                    {
                        "boxes": torch.zeros((0, 4), device=x.device, dtype=torch.float32),
                        "scores": torch.zeros((0,), device=x.device, dtype=torch.float32),
                        "labels": torch.zeros((0,), device=x.device, dtype=torch.long),
                    }
                )
        return dets


class AccMPEGModelTests(unittest.TestCase):
    def test_accmodel_architecture_shapes_state_dict_and_gmacs(self):
        self.assertIs(AccModel, AccMPEGModel)
        self.assertIs(AccModel, FCN)

        model = AccModel(tile_size=16, freeze_backbone=False)
        model.eval()

        # Verify exact upstream state_dict key counts matching KuntaiDu/AccMPEG checkpoints:
        # 478 tensors in SSD (404 excluding PyTorch 1.x `num_batches_tracked` buffers) and 504 in full AccModel
        ssd_sd = model.model.state_dict()
        self.assertEqual(len(ssd_sd), 478)
        self.assertEqual(len([k for k in ssd_sd if not k.endswith("num_batches_tracked")]), 404)
        self.assertEqual(len(model.state_dict()), 504)
        self.assertEqual(model.process[0].num_features, 3700)
        self.assertEqual(model.process[1].out_channels, 16)
        self.assertEqual(model.process[4].out_channels, 16)
        self.assertEqual(model.process[7].out_channels, 2)

        # Forward at tscope-v4 640x384 -> (24, 40) macroblocks
        x_v4 = torch.rand(2, 3, 384, 640)
        with torch.no_grad():
            y_v4 = model(x_v4)
        self.assertEqual(tuple(y_v4.shape), (2, 2, 24, 40))
        self.assertTrue(bool(torch.isfinite(y_v4).all()))

        # Forward at upstream 720p 1280x720 -> (45, 80) macroblocks
        x_720 = torch.rand(1, 3, 720, 1280)
        with torch.no_grad():
            y_720 = model(x_720)
        self.assertEqual(tuple(y_720.shape), (1, 2, 45, 80))

        # Complexity / GMACs estimation
        gm = model.estimate_gmacs(height=384, width=640)
        self.assertGreater(gm["gmacs_per_frame"], 0.5)
        self.assertGreater(gm["params_millions"], 3.0)
        self.assertLess(gm["params_millions"], 5.0)

        # Verify freeze_backbone blocks backbone gradients while preserving head gradients
        model.train()
        model.set_freeze_backbone(True)
        x_small = torch.rand(2, 3, 128, 128)
        out = model(x_small)
        out.sum().backward()
        self.assertTrue(all(p.grad is None for p in model.model.parameters()))
        self.assertTrue(any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.process.parameters()))

        # Unfreeze and verify differential parameter groups
        model.set_freeze_backbone(False)
        pgs = model.parameter_groups(lr=1e-3, backbone_lr_mult=0.1)
        self.assertEqual(len(pgs), 2)
        self.assertAlmostEqual(pgs[0]["lr"], 1e-3)
        self.assertAlmostEqual(pgs[1]["lr"], 1e-4)

    def test_torchvision_mobilenetv2_topology_alignment(self):
        from torchvision.models import mobilenet_v2

        model = AccModel()
        tv_feats = mobilenet_v2(weights=None).features
        src_layers = [m for m in tv_feats.modules() if isinstance(m, (nn.Conv2d, nn.BatchNorm2d))]
        dst_layers = [m for m in model.model.base_net.modules() if isinstance(m, (nn.Conv2d, nn.BatchNorm2d))]
        self.assertEqual(len(src_layers), len(dst_layers))
        for s_m, d_m in zip(src_layers, dst_layers):
            self.assertIs(type(s_m), type(d_m))
            for k, v in s_m.state_dict().items():
                self.assertEqual(v.shape, d_m.state_dict()[k].shape)

    def test_accgrad_labels_both_modes_and_bn_freeze_invariance(self):
        torch.manual_seed(2026)
        # Create image with a bright red foreground object at [32:96, 32:96]
        hq = torch.full((1, 3, 128, 128), 0.2, dtype=torch.float32)
        hq[0, 0, 32:96, 32:96] = 0.9
        hq[0, 1, 32:96, 32:96] = 0.1
        hq[0, 2, 32:96, 32:96] = 0.1
        gt_boxes = [torch.tensor([[32.0, 32.0, 96.0, 96.0]])]

        # 1. Test offline lightweight pyramid fallback (detector=None)
        teacher_offline = FrozenFPNDetectorTeacher(pretrained=False, use_yolov8s=False)
        for mode in ("paper_loss_grad", "score_grad"):
            res = compute_accgrad_labels(
                hq, teacher_offline, gt_boxes_batch=gt_boxes, mode=mode, tile_size=16, normalize=True
            )
            ag = res["accgrad_map"]
            bt = res["binary_target"]
            self.assertEqual(tuple(ag.shape), (1, 1, 8, 8))
            self.assertEqual(tuple(bt.shape), (1, 1, 8, 8))
            self.assertTrue(bool(((ag >= 0.0) & (ag <= 1.0 + 1e-6)).all()))
            self.assertTrue(bool(((bt == 0.0) | (bt == 1.0)).all()))
            self.assertGreater(float(ag.max().item()), 0.5)

        # 2. Test real detector branch (with BatchNorm2d) for BOTH modes and assert BN stats never mutate!
        teacher_det = FrozenFPNDetectorTeacher(pretrained=False, use_yolov8s=False)
        mock_det = _MockTorchvisionDetector()
        mock_det.eval()
        teacher_det.detector = mock_det
        teacher_det.use_torchvision = True

        bn_layer = mock_det.stem[1]
        rm_before = bn_layer.running_mean.clone()
        rv_before = bn_layer.running_var.clone()
        nbt_before = bn_layer.num_batches_tracked.clone()

        for mode in ("paper_loss_grad", "score_grad"):
            res = compute_accgrad_labels(
                hq, teacher_det, gt_boxes_batch=gt_boxes, mode=mode, tile_size=16, conf_thresh=0.3, normalize=True
            )
            ag = res["accgrad_map"]
            self.assertEqual(tuple(ag.shape), (1, 1, 8, 8))
            self.assertGreater(float(ag.max().item()), 0.5)
            # Detector must remain frozen with zero weight gradients and untouched BN stats
            self.assertFalse(mock_det.training)
            self.assertTrue(all(p.grad is None and not p.requires_grad for p in mock_det.parameters()))
            self.assertTrue(torch.equal(bn_layer.running_mean, rm_before))
            self.assertTrue(torch.equal(bn_layer.running_var, rv_before))
            self.assertTrue(torch.equal(bn_layer.num_batches_tracked, nbt_before))

        # 3. Verify AccModel training loss decreases across optimization steps
        model = AccModel(tile_size=16, freeze_backbone=False)
        model.train()
        opt = torch.optim.AdamW(model.parameters(), lr=5e-3)
        batch_x = torch.cat([hq, torch.flip(hq, dims=[-1])], dim=0)
        target_ag = torch.zeros((2, 1, 8, 8), dtype=torch.float32)
        target_ag[0, 0, 2:6, 2:6] = 0.8
        target_ag[1, 0, 2:6, 2:6] = 0.8

        for loss_mode in ("weighted_ce", "multi_thresh_ce"):
            losses = []
            for _ in range(4):
                logits = model(batch_x)
                loss, stats = compute_accmpeg_loss(logits, target_ag, loss_mode=loss_mode, threshold=0.1, pos_weight=2.0)
                opt.zero_grad()
                loss.backward()
                opt.step()
                losses.append(stats["loss"])
            self.assertLess(losses[-1], losses[0])

    def test_binary_postprocessing_and_addroi_qp_mapping(self):
        # Temporal smoothing: 2 chunks of smooth_frames=4 -> each chunk equals 0.5*(first + last)
        probs = torch.zeros((8, 1, 4, 4), dtype=torch.float32)
        probs[0] = 0.8
        probs[3] = 0.2
        probs[4] = 0.0
        probs[7] = 1.0
        sm = temporal_smooth_probs(probs, smooth_frames=4)
        self.assertTrue(torch.allclose(sm[:4], torch.full((4, 1, 4, 4), 0.5)))
        self.assertTrue(torch.allclose(sm[4:], torch.full((4, 1, 4, 4), 0.5)))

        # Morphological dilation and opening/closing
        speckle = torch.zeros((1, 1, 7, 7), dtype=torch.float32)
        speckle[0, 0, 3, 3] = 1.0
        dil = dilate_binarize(speckle, lower_bound=0.5, kernel_size=3)
        self.assertEqual(int(dil.sum().item()), 9)
        opened = postprocess_mask(speckle, kernel_size=3)
        self.assertEqual(int(opened.sum().item()), 0)

        # Binary 2-level macroblock QP matrix & HybridX265STE addroi mapping
        bin_mask = torch.zeros((1, 2, 24, 40), dtype=torch.float32)
        bin_mask[:, :, 6:14, 10:20] = 1.0

        abs_qp = accmpeg_mask_to_abs_qp_matrix(bin_mask, high_qp=30, low_qp=40)
        self.assertEqual(int(abs_qp[0, 0, 8, 12].item()), 30)
        self.assertEqual(int(abs_qp[0, 0, 0, 0].item()), 40)

        dqp_nonneg = accmpeg_mask_to_qp_offsets(bin_mask, qp_mode="nonneg", bg_delta_qp=10.0)
        self.assertAlmostEqual(float(dqp_nonneg[0, 0, 8, 12].item()), 0.0, places=4)
        # Respects HybridX265STE +0.14*51 = +7.14 cap
        self.assertAlmostEqual(float(dqp_nonneg[0, 0, 0, 0].item()), HYBRID_ADDROI_MAX_DQP, places=4)

        dqp_bidir = accmpeg_mask_to_qp_offsets(bin_mask, qp_mode="bidir_gap10", high_qp=30, low_qp=40)
        self.assertAlmostEqual(float(dqp_bidir[0, 0, 0, 0].item()), 7.14, places=3)
        self.assertAlmostEqual(float(dqp_bidir[0, 0, 8, 12].item()), -2.86, places=3)
        self.assertAlmostEqual(
            float(dqp_bidir[0, 0, 0, 0].item() - dqp_bidir[0, 0, 8, 12].item()), 10.0, places=3
        )

        # Verify HybridX265STE addroi filtergraph generation at 640x384 (qg_size=16)
        vf_args = HybridX265STE._build_addroi_filter_from_offsets(dqp_nonneg[0], 384, 640, qg_size=16)
        self.assertEqual(len(vf_args), 2)
        self.assertEqual(vf_args[0], "-vf")
        self.assertIn("addroi=", vf_args[1])
        self.assertIn("qoffset=0.14000", vf_args[1])

    def test_dataset_auto_discovery_and_anchor_parity_check(self):
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            # Simulate mixed legacy `/kaggle/input/<slug>` and newer `/kaggle/input/datasets/<owner>/<slug>`
            (base / "mot17challenge" / "MOT17" / "train" / "MOT17-11-FRCNN" / "img1").mkdir(parents=True)
            (base / "mot17challenge" / "MOT17" / "train" / "MOT17-11-FRCNN" / "gt").mkdir(parents=True)
            (base / "mot17challenge" / "MOT17" / "train" / "MOT17-11-FRCNN" / "gt" / "gt.txt").write_text("", encoding="utf-8")

            (base / "datasets" / "ismailelbouknify" / "mot-20" / "MOT20" / "train" / "MOT20-01" / "img1").mkdir(parents=True)
            (base / "datasets" / "ismailelbouknify" / "mot-20" / "MOT20" / "train" / "MOT20-01" / "gt").mkdir(parents=True)
            (base / "datasets" / "ismailelbouknify" / "mot-20" / "MOT20" / "train" / "MOT20-01" / "gt" / "gt.txt").write_text("", encoding="utf-8")

            (base / "kitti-tracking" / "training" / "image_02" / "0000").mkdir(parents=True)
            (base / "kitti-tracking" / "training" / "label_02").mkdir(parents=True)

            (base / "visdrone2019-vid" / "VisDrone2019-VID-train" / "sequences").mkdir(parents=True)
            (base / "visdrone2019-vid" / "VisDrone2019-VID-train" / "annotations").mkdir(parents=True)
            (base / "visdrone2019-vid" / "VisDrone2019-VID-val" / "sequences").mkdir(parents=True)
            (base / "visdrone2019-vid" / "VisDrone2019-VID-val" / "annotations").mkdir(parents=True)

            (base / "DAVIS" / "JPEGImages" / "480p").mkdir(parents=True)
            (base / "DAVIS" / "Annotations" / "480p").mkdir(parents=True)

            roots = discover_v4_dataset_roots(search_root=base)
            self.assertIsNotNone(roots["mot17"])
            self.assertIsNotNone(roots["mot20"])
            self.assertIsNotNone(roots["kitti"])
            self.assertEqual(roots["visdrone"], base / "visdrone2019-vid")
            self.assertEqual(roots["davis"], base / "DAVIS")

        # Anchor parity check against real repo reference report
        ref_dir = ROOT / "outputs_v4_multidomain" / "eval_reports"
        ref_mot17 = ref_dir / "eval_mot17_x265_ldp.json"
        if ref_mot17.is_file():
            ref_obj = json.loads(ref_mot17.read_text(encoding="utf-8"))
            pc_pass = check_anchor_parity(ref_obj, ref_dir)
            self.assertTrue(pc_pass["checked"])
            self.assertTrue(pc_pass["passed"])
            self.assertEqual(pc_pass["max_total_bpp_diff"], 0.0)

            bad_obj = json.loads(ref_mot17.read_text(encoding="utf-8"))
            bad_obj["methods"]["anchor"]["per_qp"]["27"]["total_bpp"] += 0.05
            pc_fail = check_anchor_parity(bad_obj, ref_dir)
            self.assertTrue(pc_fail["checked"])
            self.assertFalse(pc_fail["passed"])

    def test_paired_clip_bootstrap_single_and_multiclass(self):
        # Build synthetic 3-clip x 4-CRF records with distinct monotonic RD curves
        def _make_records(rate_scale: float, score_shift: float, multiclass: bool) -> Dict[int, List[Dict[str, Any]]]:
            out: Dict[int, List[Dict[str, Any]]] = {}
            for qi, q in enumerate(CRFS):
                pkt_base = int(round((2400 - qi * 450) * rate_scale))
                recs = []
                for ci in range(3):
                    # 2 GT boxes per frame (class 1 and optionally class 3)
                    gt_b = [[10.0, 10.0, 50.0, 50.0], [70.0, 70.0, 110.0, 110.0]]
                    gt_c = [1, 3] if multiclass else [1, 1]
                    # Drop second box at higher CRF or shift slightly to produce distinct AP points across 4 CRFs
                    jitter = float(qi) * (2.5 + ci * 0.5)
                    pred_b = [
                        [10.0 + jitter * 0.4, 10.0, 50.0, 50.0],
                        [70.0 + jitter * 3.0, 70.0, 110.0 + jitter * 3.0, 110.0],
                        [150.0, 150.0, 180.0, 180.0],  # FP whose rank varies by CRF
                    ]
                    pred_s = [0.95 - 0.05 * qi + score_shift, max(0.05, 0.80 - 0.22 * qi + score_shift), 0.30 + 0.14 * qi]
                    pred_s = [max(0.02, min(0.99, s)) for s in pred_s]
                    pred_c = [1, 3, 1] if multiclass else [1, 1, 1]
                    recs.append(
                        {
                            "frame_ids": [f"S{ci}/000001"],
                            "height": 192,
                            "width": 256,
                            "packet_sizes": [pkt_base + ci * 40],
                            "frame_types": ["I"],
                            "raw_detections": {
                                "gt_boxes": [gt_b],
                                "gt_classes": [gt_c],
                                "ignore_boxes": [[]],
                                "pred_boxes": [pred_b],
                                "pred_scores": [pred_s],
                                "pred_classes": [pred_c],
                            },
                        }
                    )
                out[q] = recs
            return out

        for multiclass, allowed in ((False, [1]), (True, [1, 3])):
            recs_by_m = {
                "anchor": _make_records(1.0, 0.0, multiclass),
                "accmpeg_nonneg": _make_records(0.88, 0.02, multiclass),
            }
            cis = compute_paired_clip_bootstrap_cis(
                recs_by_m, anchor_name="anchor", allowed_coco=allowed, crfs=CRFS, bootstrap_resamples=200, seed=2026
            )
            self.assertIn("accmpeg_nonneg", cis)
            # Even if some synthetic resamples are non-overlapping, helper returns clean dict without raising
            if "bdbr_frcnn_ap50_ci95" in cis["accmpeg_nonneg"]:
                lo, hi = cis["accmpeg_nonneg"]["bdbr_frcnn_ap50_ci95"]
                self.assertLessEqual(lo, hi)

    def test_end_to_end_mini_clip_real_codec_train_and_eval_smoke(self):
        if shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None:
            self.skipTest("ffmpeg/ffprobe not in PATH")

        # 1. End-to-end mini-clip evaluation with MockTorchvisionDetector + REAL libx265 & libx264
        torch.manual_seed(2026)
        ds = _SyntheticAccMPEGDataset(num_clips=2, clip_len=4, img_hw=(128, 192), seed=2026)
        model = AccModel(tile_size=16, freeze_backbone=False)
        model.eval()
        teacher = FrozenFPNDetectorTeacher(pretrained=False, use_yolov8s=False)
        teacher.detector = _MockTorchvisionDetector()
        teacher.use_torchvision = True
        codec = HybridX265STE(preset="ultrafast", gop_len=4, bframes=0, use_real_x265_in_forward=False)

        vspecs = [
            {"name": "accmpeg_nonneg", "model": model, "qp_mode": "nonneg", "bound": 0.2, "smooth_frames": 2, "conv_size": 1},
            {"name": "accmpeg_bidir10", "model": model, "qp_mode": "bidir_gap10", "bound": 0.2, "smooth_frames": 2, "conv_size": 1},
        ]

        for cname in ("x265_ldp", "x264_ldp"):
            rep = evaluate_accmpeg_on_dataset(
                dataset_name="mot17",
                dataset=ds,
                allowed_coco=[1],
                variant_specs=vspecs,
                codec_name=cname,
                codec=codec,
                fpn_teacher=teacher,
                device=torch.device("cpu"),
                crfs=[27, 32, 37, 42],
                gop_len=4,
                max_clips=2,
                bootstrap_resamples=50,
                run_tracking=True,
                require_real_detector=True,
            )
            self.assertEqual(rep["schema_version"], SCHEMA_VERSION)
            self.assertEqual(rep["codec"], cname)
            self.assertEqual(rep["num_clips"], 2)
            for m in ("anchor", "accmpeg_nonneg", "accmpeg_bidir10"):
                self.assertIn(m, rep["methods"])
                for q in ("27", "32", "37", "42"):
                    row = rep["methods"][m]["per_qp"][q]
                    self.assertGreater(row["total_bpp"], 0.0)
                    self.assertIn("frcnn_ap50_pct", row)
                    self.assertIn("hota_pct", row)

        # 2. Full CLI `train_and_eval` synthetic smoke test + report artifacts check
        with tempfile.TemporaryDirectory() as td:
            summary = eval_accmpeg_main(
                [
                    "--mode", "train_and_eval",
                    "--output_dir", td,
                    "--kaggle_input_root", str(Path(td) / "no_kaggle"),
                    "--allow_synthetic_smoke",
                    "--no_pretrained_teacher",
                    "--no_init_torchvision_backbone",
                    "--no_yolov8s",
                    "--no_bidir10",
                    "--epochs", "2",
                    "--batch_size", "2",
                    "--train_frames", "4",
                    "--val_frames", "2",
                    "--datasets", "mot17",
                    "--codecs", "x265_ldp",
                    "--gop_len", "4",
                    "--img_h", "128",
                    "--img_w", "192",
                    "--max_clips", "2",
                    "--bootstrap_resamples", "0",
                    "--preset", "ultrafast",
                ]
            )
            self.assertEqual(summary["schema_version"], SCHEMA_VERSION)
            self.assertTrue(summary["training"]["yolov8s_strictly_unseen_zeroshot"])
            self.assertTrue((Path(td) / "checkpoints" / "accmpeg_v4_best.pt").is_file())
            self.assertTrue((Path(td) / "accmpeg_v4_summary.json").is_file())
            self.assertTrue((Path(td) / "ACCMPEG_V4_REPORT.md").is_file())
            self.assertTrue((Path(td) / "table_accmpeg_v4.tex").is_file())
            tex_txt = (Path(td) / "table_accmpeg_v4.tex").read_text(encoding="utf-8")
            self.assertIn("du2022accmpeg", tex_txt)

    def test_kaggle_web_notebook_validity_self_containment_and_cli_contract(self):
        nb_path = ROOT / "notebooks" / "kaggle_accmpeg_v4" / "accmpeg_v4_kaggle.ipynb"
        self.assertTrue(nb_path.is_file(), f"Missing Kaggle notebook: {nb_path}")
        nb = json.loads(nb_path.read_text(encoding="utf-8"))
        self.assertEqual(nb.get("nbformat"), 4)
        self.assertGreaterEqual(len(nb.get("cells", [])), 6)

        # Verify all code cells parse cleanly as valid Python syntax
        code_sources: List[str] = []
        for idx, cell in enumerate(nb["cells"]):
            if cell.get("cell_type") == "code":
                src = "".join(cell.get("source", []))
                ast.parse(src, filename=f"accmpeg_v4_kaggle.ipynb:cell_{idx}")
                code_sources.append(src)

        full_text = "\n".join("".join(c.get("source", [])) for c in nb["cells"])
        # Verify exact Phase 1 Kaggle dataset slugs are documented/configured
        for slug in (
            "ahmedsamir1598/mot17challenge",
            "ismailelbouknify/mot-20",
            "leducnhuan/kitti-tracking",
            "huseyincavus/visdrone2019-vid",
        ):
            self.assertIn(slug, full_text)
        self.assertIn("https://github.com/wagur1/tscope-v4.git", full_text)
        self.assertIn("https://github.com/KuntaiDu/AccMPEG.git", full_text)
        # Verify runtime Py3.10/3.11 PEP 701 f-string hotfix for cloned vcm_video_datasets.py
        self.assertIn("vcm_video_datasets.py", full_text)
        self.assertIn("_NON_DIGIT_RE.sub", full_text)

        # Verify embedded sources materialize byte-for-byte identical to repo files
        embed_cell = next(s for s in code_sources if "EMBEDDED_FILES" in s)
        ns: Dict[str, Any] = {}
        # Extract EMBEDDED_FILES dict literal via AST without executing subprocess calls
        tree = ast.parse(embed_cell)
        for node in tree.body:
            if isinstance(node, ast.Assign) and any(
                isinstance(t, ast.Name) and t.id == "EMBEDDED_FILES" for t in node.targets
            ):
                code_obj = compile(ast.Module(body=[node], type_ignores=[]), "<embed>", "exec")
                exec(code_obj, {}, ns)
                break
        self.assertIn("EMBEDDED_FILES", ns)
        embedded = ns["EMBEDDED_FILES"]
        for rel_p in ("models/accmpeg_model.py", "scripts/eval_accmpeg_v4.py"):
            self.assertIn(rel_p, embedded)
            exp_sha, b64_payload = embedded[rel_p]
            raw = zlib.decompress(base64.b64decode(b64_payload))
            disk_raw = (ROOT / rel_p).read_bytes()
            self.assertEqual(hashlib.sha256(raw).hexdigest(), exp_sha)
            self.assertEqual(
                raw.replace(b"\r\n", b"\n"),
                disk_raw.replace(b"\r\n", b"\n"),
                f"Embedded {rel_p} drifted from repo file!",
            )

        # Verify every `--flag` passed to eval_accmpeg_v4.py in the notebook exists in build_arg_parser()
        parser = build_arg_parser()
        valid_flags = set()
        for act in parser._actions:
            valid_flags.update(act.option_strings)
        checked_flags = 0
        for src in code_sources:
            tree_c = ast.parse(src)
            for node in ast.walk(tree_c):
                if isinstance(node, ast.List):
                    elts_src = ast.unparse(node)
                    if "eval_accmpeg_v4.py" in elts_src:
                        for elt in node.elts:
                            if isinstance(elt, ast.Constant) and isinstance(elt.value, str) and elt.value.startswith("--"):
                                self.assertIn(elt.value, valid_flags, f"Notebook uses unknown CLI flag: {elt.value}")
                                checked_flags += 1
        self.assertGreaterEqual(checked_flags, 15)


if __name__ == "__main__":
    unittest.main()
