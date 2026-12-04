import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from scripts.eval_instance_segmentation import (
    _PreparedMaskBootstrapCurve,
    _canonical_mots_seq_key,
    _decode_coco_rle_pure_py,
    build_arg_parser,
    compute_frame_mask_iou_and_boundary,
    decode_mots_rle_to_mask,
    parse_mots_txt_file,
    run_summarize,
    score_mask_coco_metrics,
    summarize_instance_seg_results,
)


def _encode_coco_rle_test_helper(mask: np.ndarray) -> str:
    """Minimal pure-Python COCO compressed RLE encoder for deterministic unit tests."""
    flat = np.asarray(mask, dtype=np.uint8).reshape(-1, order="F")
    cnts = []
    cur = 0
    run_len = 0
    for v in flat.tolist():
        if v == cur:
            run_len += 1
        else:
            cnts.append(run_len)
            cur = v
            run_len = 1
    cnts.append(run_len)

    chars = []
    for i, x in enumerate(cnts):
        if i > 2:
            x -= cnts[i - 2]
        more = True
        while more:
            c = x & 0x1F
            x >>= 5
            more = (x != -1) if (c & 0x10) else (x != 0)
            if more:
                c |= 0x20
            chars.append(chr(c + 48))
    return "".join(chars)


class InstanceSegmentationEvalTests(unittest.TestCase):
    def test_seq_key_normalization_and_rle_roundtrip(self) -> None:
        self.assertEqual(_canonical_mots_seq_key("MOT17-11-FRCNN"), "0011")
        self.assertEqual(_canonical_mots_seq_key("MOT17-11"), "0011")
        self.assertEqual(_canonical_mots_seq_key("KITTI-0002"), "0002")
        self.assertEqual(_canonical_mots_seq_key("0018"), "0018")

        orig = np.zeros((32, 48), dtype=bool)
        orig[6:22, 10:28] = True
        orig[24:30, 35:44] = True
        rle_str = _encode_coco_rle_test_helper(orig)
        decoded_same = _decode_coco_rle_pure_py(rle_str, 32, 48)
        self.assertTrue(np.array_equal(orig, decoded_same))

        decoded_resized = decode_mots_rle_to_mask(rle_str, 32, 48, 64, 96, min_pixels=4)
        self.assertIsNotNone(decoded_resized)
        self.assertEqual(decoded_resized.shape, (64, 96))
        self.assertGreater(int(decoded_resized.sum()), 100)

        # Tiny <min_pixels mask is filtered out
        tiny = np.zeros((32, 48), dtype=bool)
        tiny[0, 0] = True
        tiny_rle = _encode_coco_rle_test_helper(tiny)
        self.assertIsNone(decode_mots_rle_to_mask(tiny_rle, 32, 48, 32, 48, min_pixels=4))

    def test_mask_iou_boundary_iou_and_ignore_suppression(self) -> None:
        dev = torch.device("cpu")
        gt = np.zeros((1, 48, 64), dtype=bool)
        gt[0, 10:34, 14:40] = True
        ig = np.zeros((48, 64), dtype=bool)
        ig[4:20, 44:60] = True

        # Exact match + one prediction completely inside ignore region
        pred_perfect = np.zeros((2, 48, 64), dtype=bool)
        pred_perfect[0] = gt[0]
        pred_perfect[1, 6:18, 46:58] = True
        scores = np.array([0.95, 0.80], dtype=np.float32)

        st_perf = compute_frame_mask_iou_and_boundary(pred_perfect, scores, gt, ig, device=dev)
        self.assertEqual(st_perf["matched_count"], 1)
        self.assertAlmostEqual(st_perf["matched_iou_sum"], 1.0, places=5)
        self.assertAlmostEqual(st_perf["matched_biou_sum"], 1.0, places=5)
        ap_perf = score_mask_coco_metrics([st_perf])
        self.assertAlmostEqual(ap_perf["mask_ap50_pct"], 100.0, places=2)
        self.assertAlmostEqual(ap_perf["mask_ap50_95_pct"], 100.0, places=2)

        # Eroded / boundary-degraded mask drops Boundary IoU sharply
        pred_eroded = np.zeros((1, 48, 64), dtype=bool)
        pred_eroded[0, 13:31, 17:37] = True
        st_er = compute_frame_mask_iou_and_boundary(pred_eroded, np.array([0.9], dtype=np.float32), gt, None, device=dev)
        self.assertEqual(st_er["matched_count"], 1)
        self.assertLess(st_er["matched_biou_sum"], st_er["matched_iou_sum"])
        ap_er = score_mask_coco_metrics([st_er])
        self.assertGreater(ap_er["mask_ap50_pct"], 0.0)
        self.assertLess(ap_er["mask_ap50_95_pct"], 100.0)

    def test_multiclass_kitti_mots_bootstrap_and_bdbr_summary(self) -> None:
        dev = torch.device("cpu")
        crfs = [27, 32, 37, 42]
        active_methods = ["anchor_x265", "tscope_iwa_gop_qp_reuse"]
        seg_models = ["maskrcnn_r50_fpn_v2"]
        allowed_classes = [1, 2]
        clip_records = {
            (m, q, sm, c): []
            for m in active_methods
            for q in crfs
            for sm in seg_models
            for c in allowed_classes
        }

        # Build 4 clips x 3 frames per clip; at higher CRF (idx 0..3) drop/miss 0,1,2,3 objects so AP50 varies cleanly across all 4 CRFs
        gt_car = np.zeros((1, 32, 32), dtype=bool)
        gt_car[0, 4:24, 4:24] = True
        gt_ped = np.zeros((1, 32, 32), dtype=bool)
        gt_ped[0, 8:28, 10:22] = True

        q_to_shift = {27: 0, 32: 1, 37: 2, 42: 3}
        for ci in range(4):
            for q in crfs:
                sh = q_to_shift[q]
                for m_name, rate_scale in [("anchor_x265", 1.0), ("tscope_iwa_gop_qp_reuse", 0.80)]:
                    tot_bits = int(round((100000 / (q - 20)) * rate_scale))
                    for cid, gt_arr in [(1, gt_car), (2, gt_ped)]:
                        fcs = []
                        iou_s, biou_s, cnt_s = 0.0, 0.0, 0
                        for f_i in range(4):
                            # Frame f_i is a TP if f_i < (4 - sh) (or +0.5 extra overlap for test), else shifted outside IoU=0.50
                            pred_arr = np.zeros_like(gt_arr)
                            miss = f_i >= (4 - sh)
                            if miss:
                                pred_arr[0, 0:6, 0:6] = True
                            else:
                                if cid == 1:
                                    pred_arr[0, 4 + sh : 24, 4 + sh : 24] = True
                                else:
                                    pred_arr[0, 8 + sh : 28, 10 + sh : 22] = True
                            st = compute_frame_mask_iou_and_boundary(
                                pred_arr, np.array([0.95 - 0.1 * f_i - 0.02 * sh], dtype=np.float32), gt_arr, None, device=dev
                            )
                            iou_s += st["matched_iou_sum"]
                            biou_s += st["matched_biou_sum"]
                            cnt_s += st["matched_count"]
                            fcs.append({k: st[k] for k in ("n_gt", "scores", "gt_iou_mat", "ig_ioa")})
                        clip_records[(m_name, q, "maskrcnn_r50_fpn_v2", cid)].append(
                            {
                                "frame_caches": fcs,
                                "matched_iou_sum": iou_s,
                                "matched_biou_sum": biou_s,
                                "matched_count": cnt_s,
                                "tot_bits": tot_bits,
                                "tot_pix": 32 * 32 * 4,
                                "p_bits": int(tot_bits * 0.9),
                                "p_pix": 32 * 32 * 4,
                            }
                        )

        # Verify _PreparedMaskBootstrapCurve uniform weights match score_mask_coco_metrics
        anc_recs = clip_records[("anchor_x265", 27, "maskrcnn_r50_fpn_v2", 1)]
        boot_curve = _PreparedMaskBootstrapCurve(
            {q: clip_records[("anchor_x265", q, "maskrcnn_r50_fpn_v2", 1)] for q in crfs}, crfs
        )
        res_unif = boot_curve.evaluate_resampled_curves(np.ones((1, 4), dtype=np.float64))
        exact_m27 = score_mask_coco_metrics([fc for r in anc_recs for fc in r["frame_caches"]])
        self.assertAlmostEqual(float(res_unif["mask_ap50_pct"][0, 0]), exact_m27["mask_ap50_pct"], places=1)

        out = summarize_instance_seg_results(
            clip_records=clip_records,
            active_methods=active_methods,
            seg_models=seg_models,
            allowed_classes=allowed_classes,
            crfs=crfs,
            bootstrap_resamples=50,
        )
        iwa_res = out["models"]["maskrcnn_r50_fpn_v2"]["tscope_iwa_gop_qp_reuse"]
        self.assertLess(iwa_res["bdbr_tot_mask_ap50_pct"], 0.0)
        self.assertIn("per_class_bdbr", iwa_res)
        self.assertIn("car", iwa_res["per_class_bdbr"])
        self.assertIn("pedestrian", iwa_res["per_class_bdbr"])
        self.assertIn("bdbr_tot_mask_ap50_ci95", iwa_res)

    def test_mots_txt_parse_and_summarize_outputs(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            mask = np.zeros((24, 32), dtype=bool)
            mask[4:18, 6:22] = True
            rle_s = _encode_coco_rle_test_helper(mask)
            txt_p = td_p / "0011.txt"
            txt_p.write_text(f"1 2001 2 24 32 {rle_s}\n1 10000 10 24 32 {rle_s}\n", encoding="utf-8")
            parsed = parse_mots_txt_file(txt_p, allowed_classes=[2])
            self.assertEqual(len(parsed[1]["instances"]), 1)
            self.assertEqual(len(parsed[1]["ignores"]), 1)

            def _fake_rep(ds_name: str, bpp_vals):
                methods = {}
                for mk, mult in [("anchor_x265", 1.0), ("tscope_iwa_gop_qp_reuse", 0.85), ("tscope_full", 0.90)]:
                    pqp = {}
                    for q, b in zip(["27", "32", "37", "42"], bpp_vals):
                        pqp[q] = {
                            "total_bpp": round(b * mult, 5),
                            "p_frame_bpp": round(b * mult * 0.9, 5),
                            "mask_ap50_pct": 65.0 - int(q) * 0.5,
                            "mask_ap50_95_pct": 42.0 - int(q) * 0.3,
                            "mean_mask_iou_pct": 74.0,
                            "mean_boundary_iou_pct": 52.0,
                            "matched_instances": 100,
                        }
                    methods[mk] = {
                        "per_qp": pqp,
                        "bdbr_tot_mask_ap50_pct": 0.0 if mk == "anchor_x265" else -12.0,
                        "bdbr_p_mask_ap50_pct": 0.0 if mk == "anchor_x265" else -11.5,
                        "bdbr_tot_mask_ap50_95_pct": 0.0 if mk == "anchor_x265" else -10.5,
                        "bdbr_p_mask_ap50_95_pct": 0.0 if mk == "anchor_x265" else -10.0,
                        "bdbr_tot_mask_ap50_ci95": [-16.0, -7.0],
                    }
                return {"schema_version": 3, "dataset": ds_name, "results": {"num_clips": 4, "models": {"maskrcnn_r50_fpn_v2": methods, "yolov8s_seg": methods}}}

            m_p = td_p / "instseg_mots20_11_report.json"
            k_p = td_p / "instseg_kitti_mots_report.json"
            m_p.write_text(json.dumps(_fake_rep("mots20_11", [0.2222, 0.10105, 0.04496, 0.01932])), encoding="utf-8")
            k_p.write_text(json.dumps(_fake_rep("kitti_mots", [0.19, 0.09, 0.04, 0.018])), encoding="utf-8")

            args = build_arg_parser().parse_args(["--mode", "summarize", "--output_dir", str(td_p), "--compare_json", str(td_p / "missing.json")])
            run_summarize(args)
            self.assertTrue((td_p / "instance_segmentation_summary.json").is_file())
            self.assertTrue((td_p / "INSTANCE_SEGMENTATION_REPORT.md").is_file())
            self.assertTrue((td_p / "table_instance_segmentation.tex").is_file())


if __name__ == "__main__":
    unittest.main()
