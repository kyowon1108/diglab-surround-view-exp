"""E1: Lens audit, Solv3R depth convention check (range vs axial_z vs solv3r_norm),
and single-timestamp 4-step double-line progression on AVM-SLAM dev:3-A.

Strictly read-only toward solv3r-avmslam, avm-solv3r-mapper, and third_party/solv3r.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F

HOME = Path.home()
OTF = HOME / "OTFPARK"
REF_ROOT = OTF / "solv3r-avmslam"
MAPPER_ROOT = OTF / "avm-solv3r-mapper"
BLENDER6 = OTF / "data" / "blender6"
RIG_JSON = BLENDER6 / "rig" / "rig.json"
WORK = Path(sys.argv[1]).resolve()
KIT = WORK / "kit"
OUT = WORK / "e1"
OUT.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(REF_ROOT))
sys.path.insert(0, str(MAPPER_ROOT))
sys.path.insert(0, str(REF_ROOT / "third_party" / "solv3r"))

from solv3r import Solv3R  # noqa: E402
from solv3r_avmslam.cameras import FisheyeIntrinsics as RefFisheye, rotated_pinhole_remap_grid  # noqa: E402
from solv3r_avmslam.data import load_recording  # noqa: E402
from solv3r_avmslam.pipeline import OnlineAvmPipeline, PipelineConfig  # noqa: E402
from solv3r_avmslam.rig import Rig  # noqa: E402

EQUISOLID_KB8 = (-1.0 / 24.0, 1.0 / 1920.0, -1.0 / 322560.0, 1.0 / 92897280.0)
S_GL_CV = np.diag([1.0, -1.0, -1.0, 1.0])
CAM_MAP = (("SVM_Left", "left"), ("SVM_Front", "front"), ("SVM_Right", "right"), ("SVM_Rear", "rear"))


def run_kit(input_dir: Path, out_dir: Path) -> None:
    if out_dir.exists():
        import shutil
        shutil.rmtree(out_dir)
    cmd = [sys.executable, str(KIT / "run.py"), "run", "--input", str(input_dir), "--out", str(out_dir)]
    res = subprocess.run(cmd, capture_output=True, text=True, check=True)
    print(res.stdout.strip())


def run_e1_lens() -> dict:
    """Compare lens models using Professor D.Kim's official nearview lens checker."""
    rig_meta = json.load(open(RIG_JSON))
    intr = rig_meta["cameras"]["SVM_Front"]["intrinsics"]
    W0, H0 = intr["width"], intr["height"]
    f0, cx0, cy0 = intr["fl_px"][0], intr["cx"], intr["cy"]
    tmax = 0.5 * intr["fov_deg_h"]

    cases = {}
    # 1) Equisolid exact vs KB8 at native 1280x960
    lens_dir = OUT / "lens_equisolid_vs_kb8_1280"
    lens_dir.mkdir(parents=True, exist_ok=True)
    cfg = {
        "width": W0,
        "height": H0,
        "angle_stop_deg": tmax,
        "reference": {"model": "equisolid", "fx": f0, "fy": f0, "cx": cx0, "cy": cy0, "theta_max_deg": tmax, "k": []},
        "candidate": {"model": "kb", "fx": f0, "fy": f0, "cx": cx0, "cy": cy0, "theta_max_deg": tmax, "k": list(EQUISOLID_KB8)},
    }
    (lens_dir / "lens.json").write_text(json.dumps(cfg, indent=2))
    run_kit(lens_dir, OUT / "lens_equisolid_vs_kb8_1280_res")
    cases["equisolid_vs_kb8_1280"] = str(OUT / "lens_equisolid_vs_kb8_1280_res" / "lens_px.csv")

    # 2) Equisolid exact vs KB8 resized to 336x252 (Dec 9)
    s = 336.0 / W0
    lens_dir2 = OUT / "lens_equisolid_vs_kb8_336"
    lens_dir2.mkdir(parents=True, exist_ok=True)
    cfg2 = {
        "width": 336,
        "height": 252,
        "angle_stop_deg": tmax,
        "reference": {"model": "equisolid", "fx": f0 * s, "fy": f0 * s, "cx": (cx0 + 0.5) * s - 0.5, "cy": (cy0 + 0.5) * s - 0.5, "theta_max_deg": tmax, "k": []},
        "candidate": {"model": "kb", "fx": f0 * s, "fy": f0 * s, "cx": (cx0 + 0.5) * s - 0.5, "cy": (cy0 + 0.5) * s - 0.5, "theta_max_deg": tmax, "k": list(EQUISOLID_KB8)},
    }
    (lens_dir2 / "lens.json").write_text(json.dumps(cfg2, indent=2))
    run_kit(lens_dir2, OUT / "lens_equisolid_vs_kb8_336_res")
    cases["equisolid_vs_kb8_336"] = str(OUT / "lens_equisolid_vs_kb8_336_res" / "lens_px.csv")

    # 3) Principal-point 0.5 px error diagnostic at 1280x960 (why (W-1)/2 matters)
    lens_dir3 = OUT / "lens_pp_halfpx_shift_1280"
    lens_dir3.mkdir(parents=True, exist_ok=True)
    cfg3 = {
        "width": W0,
        "height": H0,
        "angle_stop_deg": tmax,
        "reference": {"model": "equisolid", "fx": f0, "fy": f0, "cx": cx0, "cy": cy0, "theta_max_deg": tmax, "k": []},
        "candidate": {"model": "equisolid", "fx": f0, "fy": f0, "cx": W0 / 2.0, "cy": H0 / 2.0, "theta_max_deg": tmax, "k": []},
    }
    (lens_dir3 / "lens.json").write_text(json.dumps(cfg3, indent=2))
    run_kit(lens_dir3, OUT / "lens_pp_halfpx_shift_1280_res")
    cases["pp_halfpx_shift_1280"] = str(OUT / "lens_pp_halfpx_shift_1280_res" / "lens_px.csv")

    # 4) Verify AVM-SLAM KB4 forward/resize identity check (data3 cam0..3)
    z = np.load(OTF / "data" / "storm" / "avmslam" / "data3.npz")
    avm_diag = {}
    for v, name in enumerate(("left", "front", "right", "back")):
        d = OUT / f"lens_avmslam_{name}_identity"
        d.mkdir(parents=True, exist_ok=True)
        W_a, H_a = int(z["width"]), int(z["height"])
        fv, cxv, cyv = float(z["f"][v]), float(z["cx"][v]), float(z["cy"][v])
        kv = [float(x) for x in z["k"][v]]
        c_cfg = {
            "width": W_a,
            "height": H_a,
            "angle_stop_deg": 95.0,
            "reference": {"model": "kb", "fx": fv, "fy": fv, "cx": cxv, "cy": cyv, "theta_max_deg": 95.0, "k": kv},
            "candidate": {"model": "kb", "fx": fv, "fy": fv, "cx": cxv, "cy": cyv, "theta_max_deg": 95.0, "k": kv},
        }
        (d / "lens.json").write_text(json.dumps(c_cfg, indent=2))
        run_kit(d, OUT / f"lens_avmslam_{name}_identity_res")
        avm_diag[name] = {
            "f": fv, "cx": cxv, "cy": cyv, "w": W_a, "h": H_a, "k": kv,
            "csv": str(OUT / f"lens_avmslam_{name}_identity_res" / "lens_px.csv"),
        }
    return {"blender6": cases, "avmslam": avm_diag}


def sample_gt_range_for_pinhole(gt_fish_480: np.ndarray, cam_fish_480: RefFisheye, map_x: np.ndarray, map_y: np.ndarray, valid_vp: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Map exact Euclidean gt_range from Equisolid fisheye (480x640) to virtual pinhole (H_vp, W_vp).
    Reject depth-discontinuity pixels where 3x3 neighbors differ > 5% so interpolation never mixes foreground/background.
    """
    gt_min = cv2.erode(gt_fish_480, np.ones((3, 3), np.uint8))
    gt_max = cv2.dilate(gt_fish_480, np.ones((3, 3), np.uint8))
    smooth = (gt_fish_480 > 0.05) & (gt_fish_480 < 150.0) & ((gt_max - gt_min) / np.maximum(gt_fish_480, 1e-3) < 0.05)
    # Scale map_x, map_y from vp's fish resolution (e.g. 336x252) to 480x640
    gt_vp = cv2.remap(gt_fish_480, map_x.astype(np.float32), map_y.astype(np.float32),
                      interpolation=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0.0)
    ok_vp = cv2.remap(smooth.astype(np.uint8), map_x.astype(np.float32), map_y.astype(np.float32),
                      interpolation=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0) > 0
    return gt_vp, (valid_vp & ok_vp & (gt_vp > 0.05) & (gt_vp < 60.0))


def run_e1_depth(model: Solv3R) -> dict:
    """Evaluate Solv3R depth convention (range vs axial_z vs solv3r_norm) using real gt_range across Blender6."""
    rig_meta = json.load(open(RIG_JSON))
    H_vp, W_vp = 252, 336
    # Use Dec 9 rig config: 336x252, FOV 105, pitch -15, yaw (-35, +35) -> front corner reaches ~55 deg
    fov_deg, pitch_deg, yaws_deg = 105.0, -15.0, (-35.0, 35.0)
    results_all = {}

    for tag, (hw, fov_d, pitch_d) in (
        ("dec9_336x252_fov105", ((252, 336), 105.0, -15.0)),
    ):
        Hv, Wv = hw
        cams_vp = []
        cams_gt = []
        for rig_key, file_tag in CAM_MAP:
            intr = rig_meta["cameras"][rig_key]["intrinsics"]
            c_nat = RefFisheye.kb(intr["fl_px"][0], intr["cx"], intr["cy"], intr["width"], intr["height"], EQUISOLID_KB8, 0.5 * intr["fov_deg_h"])
            cams_vp.append(c_nat.resized(Wv, Hv))
            cams_gt.append(c_nat.resized(640, 480))

        # Precompute remap grids (vp <- fish_vp, and vp <- fish_gt_640x480)
        metas_vp = []
        metas_gt = []
        for v in range(4):
            for yaw in yaws_deg:
                mx, my, fx, fy, cx, cy, R_cv, val = rotated_pinhole_remap_grid(cams_vp[v], fov_deg=fov_d, yaw_deg=yaw, pitch_deg=pitch_d, out_hw=(Hv, Wv))
                # Same direction projected to 640x480 gt_range
                mx_g, my_g, _, _, _, _, _, val_g = rotated_pinhole_remap_grid(cams_gt[v], fov_deg=fov_d, yaw_deg=yaw, pitch_deg=pitch_d, out_hw=(Hv, Wv))
                u = np.arange(Wv, dtype=np.float64)
                vv = np.arange(Hv, dtype=np.float64)
                uu, vvv = np.meshgrid(u, vv)
                rays = np.stack([(uu - cx) / fx, (vvv - cy) / fy, np.ones_like(uu)], axis=-1)
                metas_vp.append((v, yaw, mx, my, val, rays, fx, cx, cy))
                metas_gt.append((v, mx_g, my_g, val_g))

        # Calibration (split=0): scene-01, 02, 03 | Held-out (split=1): scene-04, 05 | Slope separate
        scene_splits = [
            ("scene-01_reverse_B3", 0),
            ("scene-02_reverse_C8_mirror", 0),
            ("scene-03_reverse_B11_pillar", 0),
            ("scene-04_parallel_south_aisle", 1),
            ("scene-05_switchback_B6", 1),
        ]
        all_d, all_rays, all_gt, all_split, all_valid, all_rnorm = [], [], [], [], [], []
        all_cam_idx = []
        per_cam_stats = {name: {"raw_ratio_range": [], "raw_ratio_axial": [], "raw_ratio_snorm": []} for _, name in CAM_MAP}
        ray_norm_samples = []

        def run_scenes(s_list):
            for sname, sp in s_list:
                sdir = BLENDER6 / "scenes" / sname
                gdir = BLENDER6 / "gt_range" / sname
                f_paths = sorted((sdir / "images").glob("f*_front.png"))
                idxs = np.linspace(0, len(f_paths) - 1, 8, dtype=int)
                ego_masks_vp = []
                for v, (_, file_tag) in enumerate(CAM_MAP):
                    m = cv2.imread(str(sdir / "masks" / f"{file_tag}_ego.png"), cv2.IMREAD_GRAYSCALE)
                    ego_masks_vp.append(cv2.resize(m.astype(np.float32), (Wv, Hv), interpolation=cv2.INTER_AREA) > (0.01 * 255.0))
                for pi in idxs:
                    fid = f_paths[pi].stem.split("_")[0]  # e.g. f001
                    gt_npz = np.load(gdir / f"{fid}.npz", allow_pickle=False)
                    imgs_vp = []
                    val_vp = []
                    for vi, (v, yaw, mx, my, val, rays, fx, cx, cy) in enumerate(metas_vp):
                        _, file_tag = CAM_MAP[v]
                        bgr = cv2.imread(str(sdir / "images" / f"{fid}_{file_tag}.png"))
                        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                        rgb_r = cv2.resize(rgb, (Wv, Hv), interpolation=cv2.INTER_AREA)
                        warped = cv2.remap(rgb_r, mx, my, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0))
                        we = cv2.remap(ego_masks_vp[v].astype(np.uint8), mx, my, interpolation=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
                        vm = val & (we == 0)
                        x_f = warped.astype(np.float32) / 255.0
                        x_f[~vm] = np.array([0.485, 0.456, 0.406], dtype=np.float32)
                        imgs_vp.append(x_f.transpose(2, 0, 1))
                        val_vp.append(vm)
                    t_in = torch.from_numpy(np.ascontiguousarray(np.stack(imgs_vp))).to("cuda")
                    with torch.no_grad():
                        ctx = model.encode(t_in)
                        z_s = model.solve(ctx, calls=8)
                        out = model.decode(z_s, ctx)
                    d_pred = out["depth"][..., 0].float().cpu().numpy()   # (8, Hv, Wv)
                    r_pred = out["rays"][..., :3].float().cpu().numpy()   # (8, Hv, Wv, 3)
                    r_norm = np.linalg.norm(r_pred, axis=-1)              # (8, Hv, Wv)
                    ray_norm_samples.append(r_norm[np.stack(val_vp)][::50])

                    # Sample ALL 8 virtual pinholes -> collect front (or all) for depth.npz
                    for vi, (v, yaw, mx, my, val, rays, fx, cx, cy) in enumerate(metas_vp):
                        _, file_tag = CAM_MAP[v]
                        _, mx_g, my_g, val_g = metas_gt[vi]
                        gt_vp, ok_gt = sample_gt_range_for_pinhole(gt_npz[file_tag], cams_gt[v], mx_g, my_g, val_vp[vi] & val_g)
                        # Stride 6x6 for compact accurate depth.npz
                        ys = np.arange(0, Hv, 6)
                        xs = np.arange(0, Wv, 6)
                        sel = ok_gt[np.ix_(ys, xs)]
                        if sel.sum() == 0:
                            continue
                        dv = d_pred[vi][np.ix_(ys, xs)][sel]
                        rv = rays[np.ix_(ys, xs)][sel]
                        gv = gt_vp[np.ix_(ys, xs)][sel]
                        nv = r_norm[vi][np.ix_(ys, xs)][sel]
                        # Front-pinhole subset strictly matches FORMATS.md ("전방 핀홀 표본 전용")
                        if file_tag == "front":
                            all_d.append(dv)
                            all_rays.append(rv)
                            all_gt.append(gv)
                            all_split.append(np.full(dv.shape, sp, dtype=np.int32))
                            all_valid.append(np.ones(dv.shape, dtype=bool))
                            all_rnorm.append(nv)
                        # Also track per-camera stats (all 4 cameras, split=1 only)
                        if sp == 1:
                            cos_v = rv[:, 2] / np.linalg.norm(rv, axis=-1)
                            per_cam_stats[file_tag]["raw_ratio_range"].append(gv / np.maximum(dv, 1e-6))
                            per_cam_stats[file_tag]["raw_ratio_axial"].append(gv / np.maximum(dv / np.maximum(cos_v, 1e-4), 1e-6))
                            per_cam_stats[file_tag]["raw_ratio_snorm"].append(gv / np.maximum(dv * np.maximum(nv, 1e-6), 1e-6))

        run_scenes(scene_splits)

        d_dir = OUT / f"depth_{tag}"
        d_dir.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            d_dir / "depth.npz",
            depth=np.concatenate(all_d).astype(np.float64),
            rays=np.concatenate(all_rays).astype(np.float64),
            gt_range=np.concatenate(all_gt).astype(np.float64),
            split=np.concatenate(all_split).astype(np.int32),
            valid=np.concatenate(all_valid).astype(bool),
            pred_ray_norm=np.concatenate(all_rnorm).astype(np.float64),
        )
        res_dir = OUT / f"depth_{tag}_res"
        run_kit(d_dir, res_dir)

        rn_all = np.concatenate(ray_norm_samples)
        # Also compute per-camera held-out relative error (using global median ratio from front split=0)
        gt0 = np.concatenate([x for x, s in zip(all_gt, all_split) if s[0] == 0])
        d0 = np.concatenate([x for x, s in zip(all_d, all_split) if s[0] == 0])
        r0 = np.concatenate([x for x, s in zip(all_rays, all_split) if s[0] == 0])
        n0 = np.concatenate([x for x, s in zip(all_rnorm, all_split) if s[0] == 0])
        cos0 = r0[:, 2] / np.linalg.norm(r0, axis=-1)
        scales = {
            "range": float(np.median(gt0 / d0)),
            "axial_z": float(np.median(gt0 / (d0 / cos0))),
            "solv3r_norm": float(np.median(gt0 / (d0 * n0))),
        }
        cam_summary = {}
        for cname, st in per_cam_stats.items():
            cam_summary[cname] = {}
            for m, kname in (("range", "raw_ratio_range"), ("axial_z", "raw_ratio_axial"), ("solv3r_norm", "raw_ratio_snorm")):
                arr = np.concatenate(st[kname])
                # Note arr = gt / pred_raw, so pred_scaled / gt = scale / arr -> rel err = |scale / arr - 1|
                rel = np.abs(scales[m] / np.maximum(arr, 1e-6) - 1.0) * 100.0
                cam_summary[cname][m] = {
                    "median_rel_pct": round(float(np.median(rel)), 2),
                    "p95_rel_pct": round(float(np.percentile(rel, 95)), 2),
                    "n": int(len(arr)),
                }

        results_all[tag] = {
            "depth_csv": str(res_dir / "depth.csv"),
            "pred_ray_norm_quantiles": {
                "p05": round(float(np.percentile(rn_all, 5)), 4),
                "p50": round(float(np.percentile(rn_all, 50)), 4),
                "p95": round(float(np.percentile(rn_all, 95)), 4),
                "mean": round(float(np.mean(rn_all)), 4),
            },
            "scales_fit_split0_front": scales,
            "per_camera_split1": cam_summary,
            "n_fit": int((np.concatenate(all_split) == 0).sum()),
            "n_test": int((np.concatenate(all_split) == 1).sum()),
        }
        # Save slope sanity check too (separate from flat split=0/1!)
        print(f"[E1 depth {tag}] ray_norm p05/p50/p95 = {results_all[tag]['pred_ray_norm_quantiles']} n_fit={results_all[tag]['n_fit']} n_test={results_all[tag]['n_test']}")
    return results_all


def run_e1_four_step_avmslam(model: Solv3R) -> dict:
    """E1-C: Fixed-timestamp (f=750) 4-step turn-on diagnostic on AVM-SLAM dev:3-A:
    (1) Calibrated flat projection only (z=0)
    (2) + Solv3R predicted depth (single frame f=750, no temporal accum, no refiner)
    (3) + Temporal accumulation (f=725..750, no refiner)
    (4) + Online extrinsic rotation refiner (f=725..750, refiner=True)
    Also measures cross-camera floor photometric/edge disagreement on overlapping regions!
    """
    seq = load_recording("data3", export_dir=str(OTF / "data" / "storm" / "avmslam"),
                         data_root=str(OTF / "data" / "parkrecon3d"),
                         mask_dir=str(REF_ROOT / "masks" / "avmslam"))
    idxs = [i for i, fid in enumerate(seq.frame_ids) if 725 <= fid <= 750]
    idx_750 = idxs[-1]
    rig = seq.rig((252, 336))
    ref_idx = idxs[0]
    T_wref_inv = np.linalg.inv(seq.T_world_canonical(ref_idx))

    def draw_ego(img_u8, range_m=12.0, half_l=2.436, half_w=0.980):
        out = img_u8.copy()
        px = out.shape[0]
        r_f = int(round((-half_l + range_m / 2.0) / range_m * px - 0.5))
        r_r = int(round((half_l + range_m / 2.0) / range_m * px - 0.5))
        c_l = int(round((-half_w + range_m / 2.0) / range_m * px - 0.5))
        c_r = int(round((half_w + range_m / 2.0) / range_m * px - 0.5))
        cv2.rectangle(out, (c_l, r_f), (c_r, r_r), (10, 12, 16), -1)
        cv2.rectangle(out, (c_l, r_f), (c_r, r_r), (60, 235, 255), 2)
        return out

    def annotate(img_u8, title, subtitle):
        out = img_u8.copy()
        cv2.rectangle(out, (0, 0), (out.shape[1], 44), (15, 18, 22), -1)
        cv2.putText(out, title, (8, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (235, 240, 245), 1, cv2.LINE_AA)
        cv2.putText(out, subtitle, (8, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.39, (120, 230, 180), 1, cv2.LINE_AA)
        return out

    # Step 1: Pure calibrated z=0 flat Pull-IPM on f=750 (exact intrinsics/extrinsics, no Solv3R)
    imgs_750 = seq.load_frame(idx_750, rig.size)
    T_cam_750 = seq.T_canonical_from_cam(idx_750, idx_750)
    T_ref_750 = T_wref_inv @ seq.T_world_canonical(idx_750)
    H, W = rig.size
    bev_px, range_m = 480, 12.0
    cc = (np.arange(bev_px) + 0.5) / bev_px * range_m - range_m / 2.0
    yy_col, xx_row = np.meshgrid(cc, cc)
    x_flu, y_flu = -xx_row, -yy_col
    pts_ego = np.stack([x_flu, y_flu, np.zeros_like(x_flu)], axis=-1).reshape(-1, 3)

    cam_cols = np.zeros((4, bev_px * bev_px, 3), dtype=np.float32)
    cam_val = np.zeros((4, bev_px * bev_px), dtype=bool)
    cam_w = np.zeros((4, bev_px * bev_px), dtype=np.float32)
    for v in range(4):
        T_ce = np.linalg.inv(T_cam_750[v])
        Xc = pts_ego @ T_ce[:3, :3].T + T_ce[:3, 3]
        uv, th = rig.cams[v].project(Xc)
        u_i, v_i = uv[:, 0], uv[:, 1]
        inb = (Xc[:, 2] > 0.05) & (th <= rig.cams[v].theta_max) & (u_i >= 0) & (u_i <= W - 1) & (v_i >= 0) & (v_i <= H - 1)
        u_2d = u_i.reshape(bev_px, bev_px).astype(np.float32)
        v_2d = v_i.reshape(bev_px, bev_px).astype(np.float32)
        ego_v = cv2.remap(rig.ego_masks[v].astype(np.uint8), u_2d, v_2d,
                          interpolation=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=1).ravel()
        ok = inb & (ego_v == 0)
        samp = cv2.remap(imgs_750[v].astype(np.float32), u_2d, v_2d,
                         interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0)).reshape(-1, 3)
        cam_cols[v] = samp
        cam_val[v] = ok
        dist = np.linalg.norm(Xc, axis=-1)
        cam_w[v] = np.where(ok, np.exp(-dist / 4.0), 0.0)

    wsum = cam_w.sum(axis=0)
    flat_rgb = np.where(wsum[:, None] > 1e-6, (cam_cols * cam_w[:, :, None]).sum(axis=0) / np.maximum(wsum[:, None], 1e-6), 0.0)
    step1_u8 = flat_rgb.reshape(bev_px, bev_px, 3).clip(0, 255).astype(np.uint8)

    # Measure cross-camera floor disagreement on Step 1 overlapping pairs
    seam_stats = {}
    for a, b, label in ((0, 1, "L-F"), (1, 2, "F-R"), (2, 3, "R-B"), (3, 0, "B-L")):
        ov = cam_val[a] & cam_val[b] & (np.abs(pts_ego[:, 0]) < 4.5) & (np.abs(pts_ego[:, 1]) < 4.5)
        if ov.sum() > 50:
            # Grayscale abs diff (after mean-matching to remove exposure!)
            ga = cam_cols[a, ov].mean(axis=1)
            gb = cam_cols[b, ov].mean(axis=1)
            ga_n = ga - np.median(ga)
            gb_n = gb - np.median(gb)
            diff = np.abs(ga_n - gb_n)
            seam_stats[label] = {"n_px": int(ov.sum()), "median_abs_luma": round(float(np.median(diff)), 2), "p95_abs_luma": round(float(np.percentile(diff, 95)), 2)}

    # Step 2: Single-frame f=750 with Solv3R depth (no temporal, no refiner)
    cfg2 = PipelineConfig(solv3r_calls=8, bev_px=480, chase_px=360, enable_extrinsic_refiner=False, device="cuda")
    p2 = OnlineAvmPipeline(rig, config=cfg2, model=model)
    out2 = p2.step(imgs_750, T_ref_750, T_cam_750, render_chase=False)

    # Step 3: Temporal accumulation f=725..750 (no refiner)
    cfg3 = PipelineConfig(solv3r_calls=8, bev_px=480, chase_px=360, enable_extrinsic_refiner=False, device="cuda")
    p3 = OnlineAvmPipeline(rig, config=cfg3, model=model)
    for idx in idxs:
        out3 = p3.step(seq.load_frame(idx, rig.size), T_wref_inv @ seq.T_world_canonical(idx), seq.T_canonical_from_cam(idx, idx), render_chase=False)

    # Step 4: Temporal accumulation + Online extrinsic rotation refiner
    cfg4 = PipelineConfig(solv3r_calls=8, bev_px=480, chase_px=360, enable_extrinsic_refiner=True, device="cuda")
    p4 = OnlineAvmPipeline(rig, config=cfg4, model=model)
    for idx in idxs:
        out4 = p4.step(seq.load_frame(idx, rig.size), T_wref_inv @ seq.T_world_canonical(idx), seq.T_canonical_from_cam(idx, idx), render_chase=False)

    # Save 4-panel progression + zoomed seam difference strip
    panels = [
        annotate(draw_ego(step1_u8), "1) Calibrated Flat (z=0)", f"f=750 | no depth/temporal"),
        annotate(draw_ego(out2.bev_rgb_u8), "2) + Solv3R Depth (1f)", f"cov={float(np.mean(out2.bev_alpha>0.5)):.2f} | obs={out2.n_obs}"),
        annotate(draw_ego(out3.bev_rgb_u8), "3) + Temporal (26f)", f"cov={float(np.mean(out3.bev_alpha>0.5)):.2f} | obs={out3.n_obs}"),
        annotate(draw_ego(out4.bev_rgb_u8), "4) + Extrinsic Refiner", f"max_dR={float(np.max(np.abs(out4.extrinsic_delta_deg))):.3f} deg"),
    ]
    strip = np.concatenate(panels, axis=1)
    cv2.imwrite(str(OUT / "e1_4step_doubleline_f750.png"), cv2.cvtColor(strip, cv2.COLOR_RGB2BGR))

    # Also save diff map between step 3 and step 4 + zoomed front crosswalk / right yellow line crop
    diff_34 = np.abs(out4.bev_rgb_u8.astype(np.float32) - out3.bev_rgb_u8.astype(np.float32)).mean(axis=-1)
    diff_12 = np.abs(out2.bev_rgb_u8.astype(np.float32) - step1_u8.astype(np.float32)).mean(axis=-1)
    zoom_sl = (slice(100, 380), slice(140, 440))  # right yellow line + front crosswalk
    z_panels = [
        annotate(cv2.resize(step1_u8[zoom_sl], (320, 320), interpolation=cv2.INTER_NEAREST), "Zoom 1) Calib z=0", "crosswalk + yellow line"),
        annotate(cv2.resize(out2.bev_rgb_u8[zoom_sl], (320, 320), interpolation=cv2.INTER_NEAREST), "Zoom 2) + Depth", "1-frame Solv3R"),
        annotate(cv2.resize(out3.bev_rgb_u8[zoom_sl], (320, 320), interpolation=cv2.INTER_NEAREST), "Zoom 3) + Temporal", "26-frame accum"),
        annotate(cv2.resize(out4.bev_rgb_u8[zoom_sl], (320, 320), interpolation=cv2.INTER_NEAREST), "Zoom 4) + Refiner", f"diff(3,4)={float(np.mean(diff_34)):.2f}"),
    ]
    cv2.imwrite(str(OUT / "e1_4step_zoom_f750.png"), cv2.cvtColor(np.concatenate(z_panels, axis=1), cv2.COLOR_RGB2BGR))

    # Step 1 vs Step 2 floor comparison for adjacent-cam overlap metric
    return {
        "frame_id": 750,
        "step1_flat_overlap_luma_diff": seam_stats,
        "step2_single_frame": {"cov": round(float(np.mean(out2.bev_alpha > 0.5)), 4), "obs": int(out2.n_obs), "s_glob": round(float(out2.s_glob), 4)},
        "step3_temporal_26f": {"cov": round(float(np.mean(out3.bev_alpha > 0.5)), 4), "obs": int(out3.n_obs), "s_glob": round(float(out3.s_glob), 4)},
        "step4_plus_refiner": {
            "cov": round(float(np.mean(out4.bev_alpha > 0.5)), 4),
            "obs": int(out4.n_obs),
            "s_glob": round(float(out4.s_glob), 4),
            "delta_deg": np.round(out4.extrinsic_delta_deg, 4).tolist(),
        },
        "mean_abs_rgb_diff_step1_vs_step2": round(float(np.mean(diff_12)), 2),
        "mean_abs_rgb_diff_step3_vs_step4": round(float(np.mean(diff_34)), 2),
        "four_step_png": str(OUT / "e1_4step_doubleline_f750.png"),
        "zoom_png": str(OUT / "e1_4step_zoom_f750.png"),
    }


def main():
    lens_res = run_e1_lens()
    model = Solv3R.from_pretrained(str(REF_ROOT / "checkpoints" / "solv3r.safetensors"), device="cuda")
    depth_res = run_e1_depth(model)
    step_res = run_e1_four_step_avmslam(model)
    summary = {"lens": lens_res, "depth": depth_res, "four_step_avmslam": step_res}
    (OUT / "e1_summary.json").write_text(json.dumps(summary, indent=2))
    print("E1_COMPLETE")


if __name__ == "__main__":
    main()
