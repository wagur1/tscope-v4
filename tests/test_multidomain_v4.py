"""Unit & integration tests for multi-domain T-SCOPE v3/v4 datasets, model, codecs, training & eval."""
import argparse
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from models.model_factory import build_tscope_model, load_tscope_checkpoint
from models.temporal_scope_v4 import TemporalSCOPEv4Pretrained
from scripts.eval_multidomain_suite import _compute_j_and_f_score
from scripts.train_multidomain_colab import train_multidomain
from vcm_datasets.multi_domain_dataset import BalancedMultiDomainVideoDataset
from vcm_datasets.vcm_video_datasets import (
    KITTI_TRAIN_SEQS,
    KITTI_VAL_SEQS,
    RealVCMVideoDataset,
    parse_davis_mask_png,
    parse_kitti_mots_mask_png,
    parse_kitti_mots_rle_txt_file,
    parse_ua_detrac_xml_file,
    parse_visdrone_vid_gt_file,
)
from video_codecs.hybrid_x265_ste import HybridX265STE, has_ffmpeg_encoder


def _encode_simple_coco_rle(mask_bool: np.ndarray) -> str:
    """Pure-Python COCO compressed RLE encoder (inverse of `_decode_rle_str_binary`)."""
    flat = mask_bool.reshape(-1, order="F").astype(np.uint8)
    counts = []
    cur_val = 0
    run_len = 0
    for v in flat:
        if int(v) == cur_val:
            run_len += 1
        else:
            counts.append(run_len)
            cur_val = int(v)
            run_len = 1
    counts.append(run_len)
    out = bytearray()
    for i, c in enumerate(counts):
        x = c if i < 2 else c - counts[i - 2]
        more = True
        while more:
            b = x & 0x1F
            x >>= 5
            more = (x != -1) if (b & 0x10) else (x != 0)
            if more:
                b |= 0x20
            out.append(b + 48)
    return out.decode("ascii")


class MultiDomainV4Tests(unittest.TestCase):
    def test_kitti_splits_disjoint(self) -> None:
        self.assertTrue(set(KITTI_TRAIN_SEQS).isdisjoint(set(KITTI_VAL_SEQS)))
        self.assertEqual(len(KITTI_TRAIN_SEQS) + len(KITTI_VAL_SEQS), 21)

    def test_parsers_and_four_domain_mixed_collate(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            h, w = 128, 192

            # 1. MOT17 mock
            mot_seq = root / "mot17" / "train" / "MOT17-02-FRCNN"
            (mot_seq / "img1").mkdir(parents=True)
            (mot_seq / "gt").mkdir(parents=True)
            gt_lines = []
            for f in range(1, 7):
                Image.fromarray(np.full((h, w, 3), 80 + f, dtype=np.uint8)).save(
                    mot_seq / "img1" / f"{f:06d}.jpg"
                )
                gt_lines.append(f"{f},1,20,20,30,40,1,1,1.0")
            (mot_seq / "gt" / "gt.txt").write_text("\n".join(gt_lines), encoding="utf-8")

            # 2. KITTI mock with RWTH .txt RLE mask
            k_img = root / "kitti" / "training" / "image_02" / "0000"
            k_lbl = root / "kitti" / "training" / "label_02"
            k_mots = root / "kitti_mots_txt"
            k_img.mkdir(parents=True)
            k_lbl.mkdir(parents=True)
            k_mots.mkdir(parents=True)
            klines, rle_lines = [], []
            mask_k = np.zeros((h, w), dtype=bool)
            mask_k[30:70, 50:100] = True
            rle_str = _encode_simple_coco_rle(mask_k)
            for f in range(6):
                Image.fromarray(np.full((h, w, 3), 90 + f, dtype=np.uint8)).save(k_img / f"{f:06d}.png")
                klines.append(f"{f} 1 Car 0 0 0 50 30 100 70 0 0 0 0 0 0 0")
                rle_lines.append(f"{f} 1001 1 {h} {w} {rle_str}")
            (k_lbl / "0000.txt").write_text("\n".join(klines), encoding="utf-8")
            (k_mots / "0000.txt").write_text("\n".join(rle_lines), encoding="utf-8")
            # Validate 16-bit PNG MOTS helper too
            mots_png = root / "mots_16bit.png"
            arr16 = np.zeros((h, w), dtype=np.uint16)
            arr16[30:70, 50:100] = 1001
            arr16[0:10, 0:10] = 10000
            Image.fromarray(arr16).save(mots_png)
            fg_p, ig_p, recs_p = parse_kitti_mots_mask_png(mots_png)
            self.assertEqual(int(fg_p.sum()), 40 * 50)
            self.assertEqual(int(ig_p.sum()), 100)
            self.assertEqual(len(recs_p), 1)
            self.assertEqual(len(parse_kitti_mots_rle_txt_file(k_mots / "0000.txt")), 6)

            # 3. VisDrone-VID mock
            vd_seq = root / "visdrone" / "VisDrone2019-VID-train" / "sequences" / "uav00001"
            vd_ann = root / "visdrone" / "VisDrone2019-VID-train" / "annotations"
            vd_seq.mkdir(parents=True)
            vd_ann.mkdir(parents=True)
            vd_lines = []
            for f in range(1, 7):
                Image.fromarray(np.full((h, w, 3), 70 + f, dtype=np.uint8)).save(vd_seq / f"{f:07d}.jpg")
                vd_lines.append(f"{f},5,10,15,24,20,1,4,0,0")
                vd_lines.append(f"{f},0,140,80,30,30,0,0,0,0")
            (vd_ann / "uav00001.txt").write_text("\n".join(vd_lines), encoding="utf-8")
            vd_act, vd_ig = parse_visdrone_vid_gt_file(vd_ann / "uav00001.txt")
            self.assertEqual(len(vd_act[1]), 1)
            self.assertEqual(vd_act[1][0][5], 3)  # VisDrone car=4 -> COCO car=3
            self.assertEqual(len(vd_ig[1]), 1)

            # 4. DAVIS-2017 mock
            dv_img = root / "davis" / "JPEGImages" / "480p" / "bear"
            dv_ann = root / "davis" / "Annotations" / "480p" / "bear"
            dv_set = root / "davis" / "ImageSets" / "2017"
            dv_img.mkdir(parents=True)
            dv_ann.mkdir(parents=True)
            dv_set.mkdir(parents=True)
            (dv_set / "train.txt").write_text("bear\n", encoding="utf-8")
            (dv_set / "val.txt").write_text("camel\n", encoding="utf-8")
            for f in range(6):
                Image.fromarray(np.full((h, w, 3), 110 + f, dtype=np.uint8)).save(dv_img / f"{f:05d}.jpg")
                m_arr = np.zeros((h, w), dtype=np.uint8)
                m_arr[20:60, 40:90] = 1
                Image.fromarray(m_arr).save(dv_ann / f"{f:05d}.png")
            ma_d, md_d, rec_d = parse_davis_mask_png(dv_ann / "00000.png")
            self.assertGreater(float(md_d.sum()), float(ma_d.sum()))
            self.assertEqual(len(rec_d), 1)

            # 5. UA-DETRAC XML mock
            det_seq = root / "detrac" / "Insight-MVT_Annotation_Test" / "MVI_20011"
            det_xml_dir = root / "detrac" / "DETRAC-Test-Annotations-XML"
            det_seq.mkdir(parents=True)
            det_xml_dir.mkdir(parents=True)
            for f in range(1, 7):
                Image.fromarray(np.full((h, w, 3), 60 + f, dtype=np.uint8)).save(det_seq / f"img{f:05d}.jpg")
            xml_body = """<sequence name="MVI_20011"><ignored_region><box left="0" top="0" width="20" height="20"/></ignored_region>
            <frame num="1"><target_list><target id="7"><box left="30" top="25" width="40" height="30"/><attribute vehicle_type="car"/></target></target_list></frame></sequence>"""
            (det_xml_dir / "MVI_20011.xml").write_text(xml_body, encoding="utf-8")
            dt_act, dt_ig = parse_ua_detrac_xml_file(det_xml_dir / "MVI_20011.xml")
            self.assertEqual(dt_act[1][0][5], 3)
            self.assertEqual(len(dt_ig), 1)

            # 6. Test mixed 4-domain BalancedMultiDomainVideoDataset + DataLoader collation
            ds_map = {
                "mot17": RealVCMVideoDataset(str(root / "mot17"), 0, 1, 4, 2, (96, 128), True, True, "train", dataset_filter="mot17"),
                "kitti": RealVCMVideoDataset(str(root / "kitti"), 0, 1, 4, 2, (96, 128), True, True, "train", dataset_filter="kitti", kitti_mots_mask_root=str(k_mots)),
                "visdrone": RealVCMVideoDataset(str(root / "visdrone"), 0, 1, 4, 2, (96, 128), True, True, "train", dataset_filter="visdrone", truncate_boxes=True),
                "davis": RealVCMVideoDataset(str(root / "davis"), 0, 1, 4, 2, (96, 128), True, True, "train", dataset_filter="davis", truncate_boxes=True),
            }
            bal = BalancedMultiDomainVideoDataset(ds_map, clips_per_epoch=20, seed=7)
            self.assertEqual(len(bal), 20)
            dom_counts = {}
            for batch in DataLoader(bal, batch_size=4, shuffle=False):
                self.assertEqual(tuple(batch["video"].shape), (4, 4, 3, 96, 128))
                for dn in batch["domain_name"]:
                    dom_counts[dn] = dom_counts.get(dn, 0) + 1
            self.assertEqual(set(dom_counts.keys()), {"mot17", "kitti", "visdrone", "davis"})

    def test_v4_model_forward_bypass_gmacs_grad_and_factory(self) -> None:
        mdl = build_tscope_model(
            "v4_resnet18", base_ch=32, max_delta_qp=4.0, pretrained_backbone=False
        )
        self.assertIsInstance(mdl, TemporalSCOPEv4Pretrained)
        mdl.freeze_backbone()
        self.assertFalse(mdl.backbone_conv1.weight.requires_grad)
        mdl.unfreeze_backbone()
        self.assertTrue(mdl.backbone_conv1.weight.requires_grad)
        pgs = mdl.parameter_groups(1e-3, backbone_lr_mult=0.2)
        self.assertAlmostEqual(pgs[1]["lr"], 2e-4)

        x = torch.rand(1, 4, 3, 64, 96)
        fam = torch.zeros(1, dtype=torch.long)
        sev = torch.tensor([0.5])

        out_full = mdl(x, fam, sev, reuse_iframe_qp=False, disable_temporal=False)
        self.assertEqual(tuple(out_full["i_edit"].shape), (1, 4, 3, 64, 96))
        self.assertEqual(tuple(out_full["ctu_qp_offsets"].shape), (1, 4, 4, 6))
        out_full["i_edit"].mean().backward()
        self.assertIsNotNone(mdl.attn_head.weight.grad)

        mdl.eval()
        with torch.no_grad():
            out_iwa = mdl(x, fam, sev, reuse_iframe_qp=True, disable_temporal=False)
            out_sp = mdl(x, fam, sev, reuse_iframe_qp=False, disable_temporal=True)
            self.assertEqual(mdl.estimate_gmacs(384, 640, 32, reuse_iframe_qp=True)["bypass_inter_steps"], 31)
            self.assertEqual(tuple(out_iwa["i_edit"].shape), (1, 4, 3, 64, 96))
            self.assertEqual(tuple(out_sp["i_edit"].shape), (1, 4, 3, 64, 96))

        with tempfile.TemporaryDirectory() as td:
            ckpt_p = Path(td) / "v4_test.pt"
            torch.save({"arch": "v4_resnet18", "variant": "full_tscope", "base_ch": 32, "ema_state_dict": mdl.state_dict()}, ckpt_p)
            reloaded, meta = load_tscope_checkpoint(ckpt_p, torch.device("cpu"))
            self.assertEqual(meta["arch"], "v4_resnet18")
            self.assertEqual(meta["weight_source"], "ema_state_dict")
            with torch.no_grad():
                r_out = reloaded(x, fam, sev)
                self.assertTrue(torch.allclose(out_sp["i_edit"], reloaded(x, fam, sev, disable_temporal=True)["i_edit"], atol=1e-5))
                self.assertEqual(tuple(r_out["i_edit"].shape), (1, 4, 3, 64, 96))

        legacy_soup = ROOT_DIR / "release_ckpts" / "tscope_soup_full_tscope.pt"
        if legacy_soup.is_file():
            leg_m, leg_meta = load_tscope_checkpoint(legacy_soup, torch.device("cpu"))
            self.assertEqual(leg_meta["arch"], "v3_unet")
            self.assertEqual(tuple(leg_m(x, fam, sev)["i_edit"].shape), (1, 4, 3, 64, 96))

    def test_vp9_cross_codec_and_davis_jf_helpers(self) -> None:
        m_gt = [np.zeros((32, 32), dtype=bool)]
        m_gt[0][8:24, 8:24] = True
        j_p, f_p, jf_p = _compute_j_and_f_score(m_gt[0][None], m_gt, torch.device("cpu"))
        self.assertAlmostEqual(j_p, 100.0, places=3)
        self.assertAlmostEqual(f_p, 100.0, places=3)
        self.assertAlmostEqual(jf_p, 100.0, places=3)

        if has_ffmpeg_encoder("libvpx-vp9"):
            codec = HybridX265STE(use_real_x265_in_forward=False, gop_len=4)
            clip = torch.rand(1, 4, 3, 64, 64)
            res = codec.evaluate_real_x265(clip, 32, ctu_qp_offsets=None, family_id=2, gop_len=4, bframes=0)
            self.assertEqual(res["encoder"], "libvpx-vp9")
            self.assertGreater(res["total_bpp"], 0.0)
            self.assertEqual(tuple(res["video_recon"].shape), (1, 4, 3, 64, 64))

    def test_train_multidomain_synthetic_both_archs(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            for arch in ("v3_unet", "v4_resnet18"):
                out_d = Path(td) / arch
                ns = argparse.Namespace(
                    arch=arch,
                    variant="full_tscope",
                    mot17_root="",
                    kitti_root="",
                    kitti_mots_root="",
                    visdrone_root="",
                    davis_root="",
                    domain_weights_json="",
                    out_dir=str(out_d),
                    drive_backup_dir="",
                    resume_ckpt="",
                    epochs=1,
                    clips_per_epoch=8,
                    ste_start_epoch=1,
                    batch_size=2,
                    val_batch_size=2,
                    max_val_clips_per_domain=4,
                    val_every=1,
                    lr=1e-4,
                    backbone_lr_mult=0.2,
                    backbone_freeze_epochs=1,
                    ema_decay=0.99,
                    img_h=64,
                    img_w=96,
                    clip_len=4,
                    enable_x265_ste=False,
                    x265_preset="faster",
                    pretrained_backbone=False,
                    use_pretrained_fpn=False,
                    allow_synthetic_smoke=True,
                    disable_amp=True,
                    disable_bf16=True,
                    num_workers=0,
                    log_every=2,
                    seed=2026,
                )
                res = train_multidomain(ns)
                self.assertTrue((out_d / "best_ema.pt").is_file())
                self.assertTrue((out_d / "latest.pt").is_file())
                self.assertTrue((out_d / "train_metrics.json").is_file())
                self.assertTrue(np.isfinite(res["history"][0]["train_loss"]))

    def test_fg_bg_psnr_and_msssim_metrics(self) -> None:
        from scripts.eval_fg_bg_quality import compute_masked_psnr_msssim

        torch.manual_seed(7)
        orig = torch.rand(3, 3, 128, 128)
        fg_mask = torch.zeros(3, 128, 128, dtype=torch.bool)
        # Frame 0 & 1 have center foreground patch; frame 2 has zero foreground (tests empty-FG guard)
        fg_mask[:2, 32:96, 32:96] = True

        ident = compute_masked_psnr_msssim(orig, orig.clone(), fg_mask)
        self.assertGreaterEqual(ident["full_psnr_db"], 90.0)
        self.assertGreaterEqual(ident["fg_psnr_db"], 90.0)
        self.assertGreaterEqual(ident["bg_psnr_db"], 90.0)
        self.assertGreater(ident["full_msssim"], 0.999)
        self.assertGreater(ident["fg_msssim"], 0.999)

        # Heavily degrade ONLY background while keeping foreground exact
        blurred_bg = torch.full_like(orig, 0.5)
        recon = torch.where(fg_mask.unsqueeze(1).expand_as(orig), orig, blurred_bg)
        deg = compute_masked_psnr_msssim(orig, recon, fg_mask)
        self.assertGreater(deg["fg_psnr_db"], deg["bg_psnr_db"] + 40.0)
        self.assertGreater(deg["fg_msssim"], deg["bg_msssim"] + 0.15)
        self.assertGreater(deg["psnr_fg_minus_bg_db"], 40.0)


if __name__ == "__main__":
    unittest.main()
