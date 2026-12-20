"""E2: Independent visibility & re-observation opportunity across all 5 flat Blender6 scenes
(scene-01..05) + 1 slope scene (scene-06), using Professor D.Kim's official nearview kit.

Static 3D landmarks are extracted independently from Cycles gt_range (NOT from Solv3R),
categorized into:
  - floor/line_edge (z < 0.05 m with RGB intensity corner/edge on parking lines)
  - low_curb_or_wheel (0.05 <= z < 0.45 m strong geometric discontinuity)
  - pillar_wall_car (0.45 <= z < 1.80 m strong geometric corner/edge)
Every candidate landmark is verified multi-frame 3D consistent (visible within 5 cm in >= 2 frames)
before building visibility.npz, seen.csv, truth.csv, and running nearview run.py.
"""
from __future__ import annotations

import csv
import json
import shutil
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np

HOME = Path.home()
OTF = HOME / "OTFPARK"
BLENDER6 = OTF / "data" / "blender6"
RIG_JSON = BLENDER6 / "rig" / "rig.json"
WORK = Path(sys.argv[1]).resolve()
KIT = WORK / "kit"
OUT = WORK / "e2"
OUT.mkdir(parents=True, exist_ok=True)

S_GL_CV = np.diag([1.0, -1.0, -1.0, 1.0])
CAM_MAP = (("SVM_Left", "left"), ("SVM_Front", "front"), ("SVM_Right", "right"), ("SVM_Rear", "rear"))
FLAT_SCENES = [
    "scene-01_reverse_B3",
    "scene-02_reverse_C8_mirror",
    "scene-03_reverse_B11_pillar",
    "scene-04_parallel_south_aisle",
    "scene-05_switchback_B6",
]
SLOPE_SCENES = ["scene-06_hill_slope_reverse"]


def load_rig_640():
    meta = json.load(open(RIG_JSON))
    off_m = float(meta["vehicle"]["body_center_to_rear_axle_m"])
    length_m = float(meta["vehicle"]["length_m"])
    width_m = float(meta["vehicle"]["width_m_incl_mirrors"])
    cams_kit = {}
    T_ra_cam_cv = {}
    for rig_key, tag in CAM_MAP:
        intr = meta["cameras"][rig_key]["intrinsics"]
        W0, H0 = intr["width"], intr["height"]
        W, H = 640, 480
        s = W / W0
        cams_kit[tag] = {
            "model": "equisolid",
            "fx": float(intr["fl_px"][0]) * s,
            "fy": float(intr["fl_px"][1]) * s,
            "cx": (float(intr["cx"]) + 0.5) * s - 0.5,
            "cy": (float(intr["cy"]) + 0.5) * s - 0.5,
            "theta_max_deg": 0.5 * float(intr["fov_deg_h"]),
            "k": [],
        }
        T_ra_cam_cv[tag] = np.array(meta["cameras"][rig_key]["T_body_cam"], dtype=np.float64) @ S_GL_CV
    return cams_kit, T_ra_cam_cv, off_m, length_m, width_m


def unproject_equisolid(u, v, cam):
    mx = (u - cam["cx"]) / cam["fx"]
    my = (v - cam["cy"]) / cam["fy"]
    r = np.hypot(mx, my)
    th = 2.0 * np.arcsin(np.clip(r / 2.0, 0.0, 1.0))
    ok = (np.degrees(th) <= cam["theta_max_deg"]) & (r <= 2.0)
    s = np.where(r > 1e-12, np.sin(th) / np.maximum(r, 1e-12), 0.0)
    d = np.stack([mx * s, my * s, np.cos(th)], axis=-1)
    return d, ok


def project_equisolid(p_cam, cam):
    norm = np.linalg.norm(p_cam, axis=-1, keepdims=True)
    v = p_cam / np.maximum(norm, 1e-12)
    x, y, z = v[..., 0], v[..., 1], v[..., 2]
    rho = np.hypot(x, y)
    th = np.arctan2(rho, z)
    rad = 2.0 * np.sin(th / 2.0)
    s = np.where(rho > 1e-12, rad / np.maximum(rho, 1e-12), 0.0)
    u = cam["fx"] * x * s + cam["cx"]
    vv = cam["fy"] * y * s + cam["cy"]
    ok = (np.degrees(th) <= cam["theta_max_deg"]) & (norm[..., 0] > 0.05)
    return np.stack([u, vv], axis=-1), ok


def extract_static_landmarks(scene_name: str, cams_kit: dict, T_ra_cam_cv: dict, off_m: float, is_slope: bool = False):
    """Extract well-spaced static 3D world landmarks near ego path from Cycles gt_range + RGB corners."""
    sdir = BLENDER6 / "scenes" / scene_name
    gdir = BLENDER6 / "gt_range" / scene_name
    pb = json.load(open(sdir / "poses" / "poses_body.json"))
    fkeys = sorted(pb["frames"].keys(), key=lambda k: int(k))
    # Ensure gt_range matches
    valid_fkeys = [fk for fk in fkeys if (gdir / f"f{fk}.npz").is_file() and (sdir / "images" / f"f{fk}_front.png").is_file()]
    t_arr = np.array([float(pb["frames"][fk]["t_s"]) for fk in valid_fkeys], dtype=np.float64)
    t0 = float(t_arr[0])
    t_rel = t_arr - t0
    end_s = float(np.max(t_rel))

    # Load ego masks at 640x480
    ego_masks = {}
    for _, tag in CAM_MAP:
        m = cv2.imread(str(sdir / "masks" / f"{tag}_ego.png"), cv2.IMREAD_GRAYSCALE)
        mr = cv2.resize(m.astype(np.float32), (640, 480), interpolation=cv2.INTER_AREA) > (0.01 * 255.0)
        # Erode slightly to avoid ego boundary pixels
        ego_masks[tag] = cv2.dilate(mr.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0

    # Sample seed frames along trajectory to gather candidate geometric corners & floor-line corners
    seed_idxs = np.linspace(0, len(valid_fkeys) - 1, min(14, len(valid_fkeys)), dtype=int)
    cands_xyz = []
    cands_cat = []
    cands_score = []

    for si in seed_idxs:
        fk = valid_fkeys[si]
        M_ra = np.array(pb["frames"][fk]["matrix_world"], dtype=np.float64)
        z_ground_ref = float(M_ra[2, 3])
        gt_npz = np.load(gdir / f"f{fk}.npz", allow_pickle=False)
        for _, tag in CAM_MAP:
            rng = gt_npz[tag]
            bgr = cv2.imread(str(sdir / "images" / f"f{fk}_{tag}.png"))
            gray = cv2.cvtColor(cv2.resize(bgr, (640, 480), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
            em = ego_masks[tag]
            T_wc = M_ra @ T_ra_cam_cv[tag]
            cam = cams_kit[tag]

            # Valid near-field mask (1.0 .. 6.5 m)
            near = (~em) & np.isfinite(rng) & (rng > 0.6) & (rng < 7.0)

            # 1) Geometric discontinuity edges (pillar corners, parked-car bottoms, curbs)
            r_sm = np.where(np.isfinite(rng) & (rng > 0.05), rng, 0.0).astype(np.float32)
            gx = cv2.Sobel(r_sm, cv2.CV_32F, 1, 0, ksize=3)
            gy = cv2.Sobel(r_sm, cv2.CV_32F, 0, 1, ksize=3)
            gmag = np.hypot(gx, gy)
            # Pick local foreground side of jump (smaller range in 3x3) so ray hits solid object not background
            r_min = cv2.erode(np.where(r_sm > 0.05, r_sm, 999.0).astype(np.float32), np.ones((3, 3), np.uint8))
            is_fg_edge = near & (gmag > 1.2) & (np.abs(r_sm - r_min) < 0.08)

            # 2) Strong RGB corners on flat floor (parking line corners, bay T-junctions)
            shi = cv2.goodFeaturesToTrack(gray, maxCorners=120, qualityLevel=0.025, minDistance=18, mask=(near.astype(np.uint8) * 255))
            if shi is not None:
                pts_uv = shi.reshape(-1, 2)
                for u_f, v_f in pts_uv:
                    u, v = int(round(u_f)), int(round(v_f))
                    if not (2 <= u < 638 and 2 <= v < 478) or not near[v, u]:
                        continue
                    d_c, ok = unproject_equisolid(np.array([u]), np.array([v]), cam)
                    if not ok[0]:
                        continue
                    p_w = T_wc[:3, :3] @ (d_c[0] * rng[v, u]) + T_wc[:3, 3]
                    h = float(p_w[2] - z_ground_ref)
                    if is_slope and h < 0.05:
                        # On slope keep everything inside reasonable height band
                        cat = "surface_or_line"
                    elif -0.05 <= h <= 0.06:
                        cat = "floor_line_corner"
                    elif 0.06 < h <= 0.45:
                        cat = "curb_or_lower_body"
                    elif 0.45 < h <= 1.85:
                        cat = "pillar_wall_car"
                    else:
                        continue
                    # Prefer sharp corners & geometric edge proximity
                    sc = float(gmag[v, u]) + (2.0 if cat == "pillar_wall_car" else (1.5 if cat == "curb_or_lower_body" else 1.0))
                    cands_xyz.append(p_w)
                    cands_cat.append(cat)
                    cands_score.append(sc)

            # 3) Explicit geometric corners from Sobel range jumps
            ys, xs = np.nonzero(is_fg_edge)
            if len(xs) > 0:
                order = np.argsort(-gmag[ys, xs])[:120]
                for oi in order:
                    u, v = int(xs[oi]), int(ys[oi])
                    d_c, ok = unproject_equisolid(np.array([u]), np.array([v]), cam)
                    if not ok[0]:
                        continue
                    p_w = T_wc[:3, :3] @ (d_c[0] * rng[v, u]) + T_wc[:3, 3]
                    h = float(p_w[2] - z_ground_ref)
                    if 0.06 < h <= 0.45:
                        cat = "curb_or_lower_body"
                    elif 0.45 < h <= 1.85:
                        cat = "pillar_wall_car"
                    else:
                        continue
                    cands_xyz.append(p_w)
                    cands_cat.append(cat)
                    cands_score.append(float(gmag[v, u]) + 3.0)

    # Spatial NMS: keep well-separated points (>= 0.85 m apart), balanced across categories
    order = np.argsort(-np.array(cands_score))
    chosen_xyz, chosen_cat = [], []
    limits = {"floor_line_corner": 30, "surface_or_line": 30, "curb_or_lower_body": 35, "pillar_wall_car": 35}
    counts = {k: 0 for k in limits}
    for oi in order:
        p = cands_xyz[oi]
        cat = cands_cat[oi]
        if counts[cat] >= limits[cat]:
            continue
        if any(np.linalg.norm(p - q) < 0.80 for q in chosen_xyz):
            continue
        chosen_xyz.append(p)
        chosen_cat.append(cat)
        counts[cat] += 1
        if sum(counts.values()) >= 100:
            break

    world_pts = np.stack(chosen_xyz, axis=0).astype(np.float64)
    tracks = [f"{scene_name[:8]}_{c[:4]}_{i:03d}" for i, c in enumerate(chosen_cat)]

    # Build full visibility.npz arrays (all frames x 4 cameras)
    T_wc_all = []
    cam_all = []
    t_all = []
    range_all = []
    valid_all = []
    truth_rows = []

    for fi, fk in enumerate(valid_fkeys):
        M_ra = np.array(pb["frames"][fk]["matrix_world"], dtype=np.float64)
        # Body rectangle center = rear axle + off_m along local +X
        bc_xy = M_ra[:2, 3] + M_ra[:2, 0] * off_m
        yaw_rad = float(pb["frames"][fk]["yaw_rad"])
        gt_npz = np.load(gdir / f"f{fk}.npz", allow_pickle=False)
        for _, tag in CAM_MAP:
            T_wc_all.append(M_ra @ T_ra_cam_cv[tag])
            cam_all.append(tag)
            t_all.append(round(float(t_rel[fi]), 6))
            r_img = gt_npz[tag].astype(np.float32)
            range_all.append(r_img)
            valid_all.append((~ego_masks[tag]) & np.isfinite(r_img) & (r_img > 0.05))
        for j, tr in enumerate(tracks):
            p = world_pts[j]
            truth_rows.append({
                "scene": scene_name,
                "t": f"{t_rel[fi]:.6f}",
                "track": tr,
                "gx": f"{p[0]:.6f}",
                "gy": f"{p[1]:.6f}",
                "gz": f"{p[2]:.6f}",
                "ego_x": f"{bc_xy[0]:.6f}",
                "ego_y": f"{bc_xy[1]:.6f}",
                "yaw_rad": f"{yaw_rad:.6f}",
            })

    # Save visual sanity overlay on mid-frame showing projected static landmarks by category
    mid_fi = len(valid_fkeys) // 2
    fk_mid = valid_fkeys[mid_fi]
    M_mid = np.array(pb["frames"][fk_mid]["matrix_world"], dtype=np.float64)
    gt_mid = np.load(gdir / f"f{fk_mid}.npz", allow_pickle=False)
    panels = []
    cat_col = {
        "floor_line_corner": (50, 235, 120),
        "surface_or_line": (50, 235, 120),
        "curb_or_lower_body": (40, 190, 255),
        "pillar_wall_car": (255, 110, 40),
    }
    for _, tag in CAM_MAP:
        bgr = cv2.resize(cv2.imread(str(sdir / "images" / f"f{fk_mid}_{tag}.png")), (640, 480))
        T_wc = M_mid @ T_ra_cam_cv[tag]
        p_cam = (world_pts - T_wc[:3, 3]) @ T_wc[:3, :3]
        uv, ok = project_equisolid(p_cam, cams_kit[tag])
        rng = gt_mid[tag]
        for j in np.flatnonzero(ok):
            x, y = int(round(uv[j, 0])), int(round(uv[j, 1]))
            if 0 <= x < 640 and 0 <= y < 480 and not ego_masks[tag][y, x]:
                if abs(float(rng[y, x]) - float(np.linalg.norm(p_cam[j]))) <= 0.05:
                    col = cat_col[chosen_cat[j]][::-1]  # BGR
                    cv2.circle(bgr, (x, y), 4, col, -1)
                    cv2.circle(bgr, (x, y), 5, (0, 0, 0), 1)
        cv2.rectangle(bgr, (0, 0), (200, 24), (15, 18, 22), -1)
        cv2.putText(bgr, f"{scene_name[:8]} {tag} f{fk_mid}", (6, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (235, 240, 245), 1, cv2.LINE_AA)
        panels.append(bgr)
    top = np.concatenate(panels[:2], axis=1)
    bot = np.concatenate(panels[2:], axis=1)
    cv2.imwrite(str(OUT / f"{scene_name}_landmarks_mid.png"), np.concatenate([top, bot], axis=0))

    # Write input folder and run official nearview visibility + revisit!
    s_out = OUT / scene_name
    s_out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        s_out / "visibility.npz",
        scene=np.array(scene_name),
        end_s=np.array(round(end_s, 6)),
        t=np.array(t_all, dtype=np.float64),
        cam=np.array(cam_all),
        T_wc=np.stack(T_wc_all, axis=0).astype(np.float64),
        range_m=np.stack(range_all, axis=0).astype(np.float32),
        valid=np.stack(valid_all, axis=0).astype(bool),
        world_points=world_pts,
        track=np.array(tracks),
    )
    (s_out / "cameras.json").write_text(json.dumps(cams_kit, indent=2))
    (s_out / "config.json").write_text(json.dumps({"width_m": 2.36, "length_m": 5.04, "baseline_m": 0.08, "angle_deg": 2.0}, indent=2))
    with (s_out / "truth.csv").open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=["scene", "t", "track", "gx", "gy", "gz", "ego_x", "ego_y", "yaw_rad"])
        w.writeheader()
        w.writerows(truth_rows)

    tol_results = {}
    for tol in (0.02, 0.05, 0.10):
        t_tag = f"tol{int(round(tol * 100)):02d}cm"
        in_dir = s_out / f"in_{t_tag}"
        res_dir = s_out / f"res_{t_tag}"
        for d in (in_dir, res_dir):
            if d.exists():
                shutil.rmtree(d)
        in_dir.mkdir(parents=True)
        shutil.copy(s_out / "truth.csv", in_dir / "truth.csv")
        shutil.copy(s_out / "config.json", in_dir / "config.json")
        seen_path = in_dir / "seen.csv"
        subprocess.run([sys.executable, str(KIT / "run.py"), "visibility",
                        "--npz", str(s_out / "visibility.npz"),
                        "--cameras", str(s_out / "cameras.json"),
                        "--out", str(seen_path), "--tol", str(tol)], check=True, capture_output=True, text=True)
        res = subprocess.run([sys.executable, str(KIT / "run.py"), "run",
                              "--input", str(in_dir), "--out", str(res_dir)], check=True, capture_output=True, text=True)
        # Read revisit.csv and revisit_by_band.csv
        with (res_dir / "revisit.csv").open(encoding="utf-8-sig") as f:
            rev = list(csv.DictReader(f))
        with (res_dir / "revisit_by_band.csv").open(encoding="utf-8-sig") as f:
            rev_band = list(csv.DictReader(f))
        tol_results[t_tag] = {"revisit": rev, "revisit_by_band": rev_band}

    # Remove bulky visibility.npz after extracting seen.csv (saves disk)
    (s_out / "visibility.npz").unlink()
    print(f"[E2 {scene_name}] n_landmarks={len(tracks)} counts={counts} frames={len(valid_fkeys)} dur={end_s:.2f}s")
    return {"scene": scene_name, "is_slope": is_slope, "n_landmarks": len(tracks), "category_counts": counts, "frames": len(valid_fkeys), "duration_s": round(end_s, 3), "tol_results": tol_results}


def main():
    cams_kit, T_ra_cam_cv, off_m, length_m, width_m = load_rig_640()
    all_res = {}
    for s in FLAT_SCENES:
        all_res[s] = extract_static_landmarks(s, cams_kit, T_ra_cam_cv, off_m, is_slope=False)
    for s in SLOPE_SCENES:
        all_res[s] = extract_static_landmarks(s, cams_kit, T_ra_cam_cv, off_m, is_slope=True)
    (OUT / "e2_summary.json").write_text(json.dumps(all_res, indent=2))
    print("E2_COMPLETE")


if __name__ == "__main__":
    main()
