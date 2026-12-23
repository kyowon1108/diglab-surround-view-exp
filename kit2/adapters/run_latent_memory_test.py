"""Test 2: Solv3R `ctx.x0` Latent + Epipolar Memory Tracker + Dynamic 3D Triangulation (`C_tri`)
tested end-to-end on Blender6 S03 & S04 via Professor D.Kim's untouched `bridge.py --radius 2.0`
and `study.py e3`.

Key fixes verified from S03 diagnostic:
1) Rotation-invariant cross-camera descriptor: pure Solv3R `ctx.x0` DINOv2 token + RGB + edge saliency
   (no unrotated 3x3 pixel patch across rotated cameras!).
2) Tiled edge + Solv3R depth-jump + corner seed detector (6x8 tiles) so 1D painted lines, curbs,
   pillar silhouettes, and newly entering FOV edges are all seeded without frame-0 saturation.
3) Exact O(anchors) `solve_with_ctri` filter (0.05s CPU instead of 8 min over 400k background tracks).
"""
from __future__ import annotations

from collections import defaultdict
import csv
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time

import cv2
import numpy as np
import torch
import torch.nn.functional as F

HOME = Path.home()
OTF = HOME / "OTFPARK"
REF_ROOT = OTF / "solv3r-avmslam"
E2_ROOT = OTF / "diglab_e1_e2" / "e2"
BLENDER6 = OTF / "data" / "blender6"
RIG_JSON = BLENDER6 / "rig" / "rig.json"

WORK = Path(sys.argv[1]).resolve()
KIT_E3 = WORK / "kit_e3"
SCRIPTS = WORK / "scripts"

sys.path.insert(0, str(SCRIPTS))
sys.path.insert(0, str(KIT_E3))
sys.path.insert(0, str(KIT_E3 / "kit"))
sys.path.insert(0, str(REF_ROOT))
sys.path.insert(0, str(REF_ROOT / "third_party" / "solv3r"))

from experiments import COLUMNS, EPS, SEEN, TRUTH, config, group, indexed, kind, priority, visible_events  # noqa: E402
from nearview.evaluate import clearance  # noqa: E402
from nearview.fusion import dedup  # noqa: E402
from nearview.tools import from_pixels, num, q, read, unit, vec  # noqa: E402
from solv3r import Solv3R  # noqa: E402
from solv3r_avmslam.cameras import FisheyeIntrinsics as RefFisheye, rotated_pinhole_remap_grid  # noqa: E402
from solv3r_avmslam.pipeline.stage1_preprocess import FisheyeRigPreprocessor  # noqa: E402
from solv3r_avmslam.pipeline.stage2_depth import Solv3RDepthEstimator  # noqa: E402
from solv3r_avmslam.rig import Rig  # noqa: E402
from test_ctri_ideal import solve_with_ctri  # noqa: E402

EQUISOLID_KB8 = (-1.0 / 24.0, 1.0 / 1920.0, -1.0 / 322560.0, 1.0 / 92897280.0)
S_GL_CV = np.diag([1.0, -1.0, -1.0, 1.0])
CAM_MAP = (("SVM_Left", "left"), ("SVM_Front", "front"), ("SVM_Right", "right"), ("SVM_Rear", "rear"))
SCALE_AXIAL_Z = 2.784083629491188
H_VP, W_VP = 252, 336
FOV_DEG, PITCH_DEG, YAWS_DEG = 105.0, -15.0, (-35.0, 35.0)


class LatentEpipolarMemoryTracker:
    """Lightweight GPU tracker combining Solv3R `ctx.x0` DINOv2 patch tokens + tiled edge/depth-jump seeds
    + 3D anchor-ray epipolar verification & rotation-invariant cross-camera epipolar handoff.
    """

    def __init__(self, vp_meta: list, valid_pin: np.ndarray, device: str = "cuda", max_corners_per_view: int = 576):
        self.vp_meta = vp_meta
        self.valid_pin = valid_pin
        self.dev = torch.device(device)
        self.max_corners = max_corners_per_view
        self.tiles_r, self.tiles_c = 6, 8  # 48 tiles of 42x42 px
        self.max_per_tile = max(4, max_corners_per_view // 48)

        g = torch.Generator(device="cpu")
        g.manual_seed(42)
        proj = torch.randn((768, 32), generator=g)
        q_mat, _ = torch.linalg.qr(proj)
        self.x0_proj = q_mat.to(self.dev)  # (768, 32)

        kx = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=torch.float32, device=self.dev).view(1, 1, 3, 3) / 8.0
        ky = torch.tensor([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=torch.float32, device=self.dev).view(1, 1, 3, 3) / 8.0
        self.sobel = torch.cat([kx, ky], dim=0)

        self.prev_gray = [None] * len(vp_meta)
        self.view_pts = [np.empty((0, 2), np.float32) for _ in vp_meta]
        self.view_ids = [np.empty(0, int) for _ in vp_meta]
        self.tracks = {}   # tid -> dict(c0, d0, d_init, feat_intra, feat_x0, rgb0, last_t, cam0)
        self.next_id = 0
        self.timing_ms = []

    @torch.no_grad()
    def build_features(self, pinhole_imgs: torch.Tensor, x0: torch.Tensor, d_pred_t: torch.Tensor):
        """Returns:
          f_intra: (8, 44, H, W) L2-norm (x0 + local 3x3 patch for same-view drift check)
          f_x0:    (8, 32, H, W) L2-norm (rotation-invariant DINOv2 x0 for cross-camera matching!)
          sal:     (8, H, W) combined RGB-edge + depth-jump saliency map
        """
        V, _, H, W = pinhole_imgs.shape
        patches = x0[:, 5:, :].float() @ self.x0_proj  # (8, 432, 32)
        patches = F.normalize(patches, dim=-1).permute(0, 2, 1).reshape(V, 32, H // 14, W // 14)
        f_x0 = F.normalize(F.interpolate(patches, size=(H, W), mode="bilinear", align_corners=False), dim=1)

        gray = 0.299 * pinhole_imgs[:, 0:1] + 0.587 * pinhole_imgs[:, 1:2] + 0.114 * pinhole_imgs[:, 2:3]
        grad = F.conv2d(gray, self.sobel, padding=1)
        gmag = torch.hypot(grad[:, 0], grad[:, 1])

        log_d = torch.log(d_pred_t.clamp_min(1e-3)).unsqueeze(1)
        dgrad = F.conv2d(log_d, self.sobel, padding=1)
        dmag = torch.hypot(dgrad[:, 0], dgrad[:, 1]).clamp(0.0, 0.5)

        sal = gmag + 0.65 * dmag  # catches BOTH painted lines AND geometric curb/pillar/car boundaries!

        unf = F.unfold(gray, kernel_size=3, padding=1).reshape(V, 9, H, W)
        unf = unf - unf.mean(dim=1, keepdim=True)
        fine = F.normalize(torch.cat([unf, pinhole_imgs - 0.5], dim=1), dim=1, eps=1e-4)
        f_intra = F.normalize(torch.cat([0.65 * f_x0, 0.75 * fine], dim=1), dim=1)
        return f_intra, f_x0, sal

    @staticmethod
    def _sample_map(fmap: torch.Tensor, uv_np: np.ndarray, norm: bool = True) -> torch.Tensor:
        if len(uv_np) == 0:
            return torch.empty((0, fmap.shape[0]), device=fmap.device)
        _, H, W = fmap.shape
        uv = torch.from_numpy(uv_np.astype(np.float32)).to(fmap.device)
        gx = 2.0 * (uv[:, 0] + 0.5) / W - 1.0
        gy = 2.0 * (uv[:, 1] + 0.5) / H - 1.0
        grid = torch.stack([gx, gy], dim=-1).view(1, -1, 1, 2)
        out = F.grid_sample(fmap.unsqueeze(0), grid, mode="bilinear", align_corners=False)[0, :, :, 0].T
        return F.normalize(out, dim=-1) if norm else out

    @staticmethod
    def _epipolar_dist_px(c0: np.ndarray, d0: np.ndarray, d_init: float, K: np.ndarray, T_cw: np.ndarray, uv: np.ndarray) -> float:
        ss = np.array([max(0.25, 0.40 * d_init), d_init, min(22.0, 2.0 * d_init + 0.6)], dtype=np.float64)
        pts_c = (c0[None, :] + ss[:, None] * d0[None, :]) @ T_cw[:3, :3].T + T_cw[:3, 3]
        ok = pts_c[:, 2] > 0.08
        if ok.sum() < 2:
            return 0.0
        uvs = pts_c[ok] @ K.T
        uvs = uvs[:, :2] / uvs[:, 2:3]
        best = 1e9
        for a, b in zip(uvs[:-1], uvs[1:]):
            ab = b - a
            den = float(np.dot(ab, ab))
            t = np.clip(np.dot(uv - a, ab) / den, 0.0, 1.0) if den > 1e-8 else 0.0
            best = min(best, float(np.linalg.norm(uv - (a + t * ab))))
        return best

    def _detect_tiled_seeds(self, gray: np.ndarray, sal_np: np.ndarray, valid_v: np.ndarray, existing_pts: np.ndarray) -> np.ndarray:
        """Tiled 3x3 NMS over combined image-edge + depth-edge + corner response so every region gets seeds!"""
        H, W = gray.shape
        occ = (~valid_v).copy()
        # Exclude 2 px border and 3 px around existing tracked points
        occ[:2, :] = True; occ[-2:, :] = True; occ[:, :2] = True; occ[:, -2:] = True
        mask_free = (~occ).astype(np.uint8) * 255
        for x, y in existing_pts:
            cv2.circle(mask_free, (int(round(x)), int(round(y))), 3, 0, -1)

        # Count current tracks per tile
        th, tw = H // self.tiles_r, W // self.tiles_c
        tile_counts = np.zeros((self.tiles_r, self.tiles_c), dtype=int)
        for x, y in existing_pts:
            tr = min(int(y) // th, self.tiles_r - 1)
            tc = min(int(x) // tw, self.tiles_c - 1)
            tile_counts[tr, tc] += 1

        # Corner eigenvalue bonus + edge/depth saliency
        eig = cv2.cornerMinEigenVal(gray, blockSize=3)
        if eig.max() > 1e-6:
            eig = eig / float(np.percentile(eig[valid_v], 99) + 1e-6)
        score = sal_np + 0.45 * np.clip(eig, 0.0, 2.0)
        # 3x3 local maximum NMS (radius >= 2 px spacing)
        dil = cv2.dilate(score, np.ones((3, 3), np.uint8))
        peaks = (score >= dil - 1e-7) & (score >= 0.035) & (mask_free > 0)

        new_pts = []
        for tr in range(self.tiles_r):
            for tc in range(self.tiles_c):
                quota = self.max_per_tile - tile_counts[tr, tc]
                if quota <= 0:
                    continue
                r0, r1 = tr * th, (tr + 1) * th
                c0, c1 = tc * tw, (tc + 1) * tw
                sub_p = peaks[r0:r1, c0:c1]
                if not sub_p.any():
                    continue
                ys, xs = np.nonzero(sub_p)
                vals = score[r0:r1, c0:c1][ys, xs]
                order = np.argsort(-vals)
                picked = []
                for oi in order:
                    y_g, x_g = int(r0 + ys[oi]), int(c0 + xs[oi])
                    if any((x_g - px) ** 2 + (y_g - py) ** 2 < 9 for px, py in picked):
                        continue
                    picked.append((x_g, y_g))
                    if len(picked) >= quota:
                        break
                new_pts.extend(picked)
        if not new_pts:
            return np.empty((0, 2), dtype=np.float32)
        return np.array(new_pts, dtype=np.float32)

    @torch.no_grad()
    def step_frame(
        self,
        t_val: float,
        scene_name: str,
        pinhole_imgs: torch.Tensor,
        x0: torch.Tensor,
        d_pred: np.ndarray,
        T_wc_views: list[np.ndarray],
        scale: float,
    ) -> list[dict]:
        t0 = time.perf_counter()
        d_pred_t = torch.from_numpy(d_pred).to(self.dev).float()
        f_intra, f_x0, sal_t = self.build_features(pinhole_imgs, x0, d_pred_t)
        sal_np = sal_t.cpu().numpy()
        vp_u8 = (pinhole_imgs.permute(0, 2, 3, 1).cpu().numpy() * 255.0).clip(0, 255).astype(np.uint8)
        T_cw_views = [np.linalg.inv(T) for T in T_wc_views]

        frame_obs = []
        observed_cam_for_tid = defaultdict(set)

        # 1) Intra-view LK + Hybrid Descriptor + Epipolar Gate
        for vi, (ci, cname, crop_name, K, _) in enumerate(self.vp_meta):
            gray = cv2.cvtColor(vp_u8[vi], cv2.COLOR_RGB2GRAY)
            mask_u8 = self.valid_pin[vi].astype(np.uint8) * 255
            pts, ids = self.view_pts[vi], self.view_ids[vi]

            if self.prev_gray[vi] is not None and len(pts) > 0:
                fwd, ok1, _ = cv2.calcOpticalFlowPyrLK(self.prev_gray[vi], gray, pts, None, winSize=(15, 15), maxLevel=3)
                rev, ok2, _ = cv2.calcOpticalFlowPyrLK(gray, self.prev_gray[vi], fwd, None, winSize=(15, 15), maxLevel=3)
                keep = (ok1.ravel() > 0) & (ok2.ravel() > 0) & (np.linalg.norm(rev - pts, axis=1) < 0.85)
                keep &= (fwd[:, 0] >= 0) & (fwd[:, 0] < W_VP - 1) & (fwd[:, 1] >= 0) & (fwd[:, 1] < H_VP - 1)
                pts, ids = fwd[keep], ids[keep]
                if len(pts) > 0:
                    good_m = mask_u8[np.rint(pts[:, 1]).astype(int), np.rint(pts[:, 0]).astype(int)] > 0
                    pts, ids = pts[good_m], ids[good_m]

                if len(pts) > 0:
                    cur_f = self._sample_map(f_intra[vi], pts, norm=True)
                    anc_f = torch.stack([self.tracks[int(tid)]["feat_intra"] for tid in ids], dim=0)
                    sims = (cur_f * anc_f).sum(dim=-1).cpu().numpy()
                    T_cw = T_cw_views[vi]
                    keep2 = np.array([
                        (sim >= 0.70) and (self._epipolar_dist_px(
                            self.tracks[int(tid)]["c0"], self.tracks[int(tid)]["d0"],
                            self.tracks[int(tid)]["d_init"], K, T_cw, uv
                        ) <= 2.8)
                        for tid, uv, sim in zip(ids, pts, sims)
                    ], dtype=bool)
                    pts, ids, sims = pts[keep2], ids[keep2], sims[keep2]
                else:
                    sims = np.empty(0, dtype=np.float32)

                for tid, (u, v), sim in zip(ids, pts, sims):
                    self.tracks[int(tid)]["last_t"] = t_val
                    observed_cam_for_tid[int(tid)].add(cname)
                    frame_obs.append(dict(
                        scene=scene_name, t=t_val, cam=cname, crop=crop_name,
                        track=f"M{int(tid):06d}", u=float(u), v=float(v),
                        quality=float(np.clip(sim, 0.05, 1.0)),
                    ))

            self.view_pts[vi] = pts
            self.view_ids[vi] = ids
            self.prev_gray[vi] = gray

        # 2) Rotation-Invariant Cross-Camera Epipolar Search using pure Solv3R `ctx.x0` + RGB + Edge Saliency!
        cand_tids = [
            tid for tid, tr in self.tracks.items()
            if (0.0 <= t_val - tr["last_t"] <= 1.2) and len(observed_cam_for_tid[tid]) < 2
        ]
        if cand_tids:
            if len(cand_tids) > 1000:
                cand_tids = cand_tids[-1000:]
            c0_t = torch.tensor(np.stack([self.tracks[tid]["c0"] for tid in cand_tids]), dtype=torch.float32, device=self.dev)
            d0_t = torch.tensor(np.stack([self.tracks[tid]["d0"] for tid in cand_tids]), dtype=torch.float32, device=self.dev)
            di_t = torch.tensor([self.tracks[tid]["d_init"] for tid in cand_tids], dtype=torch.float32, device=self.dev)
            fx0_anc = torch.stack([self.tracks[tid]["feat_x0"] for tid in cand_tids], dim=0)   # (M, 32)
            rgb_anc = torch.stack([self.tracks[tid]["rgb0"] for tid in cand_tids], dim=0)      # (M, 3)

            mult = torch.linspace(0.38, 2.20, 48, device=self.dev)[None, :]
            ss = (di_t[:, None] * mult).clamp(0.40, 15.0)
            pts_w = c0_t[:, None, :] + ss[:, :, None] * d0_t[:, None, :]  # (M, 48, 3)
            valid_pin_t = torch.from_numpy(self.valid_pin).to(self.dev)

            for vi, (ci, cname, crop_name, K, _) in enumerate(self.vp_meta):
                # Cross-camera only (or cross-crop when physical camera not yet observing tid)
                need_mask = np.array([cname not in observed_cam_for_tid[tid] for tid in cand_tids], dtype=bool)
                if not need_mask.any():
                    continue
                sub_idx = np.nonzero(need_mask)[0]
                T_cw = torch.tensor(T_cw_views[vi], dtype=torch.float32, device=self.dev)
                Kt = torch.tensor(K, dtype=torch.float32, device=self.dev)

                pc = pts_w[sub_idx] @ T_cw[:3, :3].T + T_cw[:3, 3]
                z = pc[..., 2]
                uv = (pc @ Kt.T)[..., :2] / z.clamp_min(1e-3)[..., None]
                in_b = (z > 0.15) & (uv[..., 0] >= 3) & (uv[..., 0] < W_VP - 4) & (uv[..., 1] >= 3) & (uv[..., 1] < H_VP - 4)
                enough = in_b.sum(dim=1) >= 8
                if not bool(enough.any()):
                    continue

                e_idx = torch.nonzero(enough, as_tuple=False)[:, 0]
                uv_e = uv[e_idx]
                inb_e = in_b[e_idx]
                gx = 2.0 * (uv_e[..., 0] + 0.5) / W_VP - 1.0
                gy = 2.0 * (uv_e[..., 1] + 0.5) / H_VP - 1.0
                grid = torch.stack([gx, gy], dim=-1).unsqueeze(0)

                s_x0 = F.normalize(F.grid_sample(f_x0[vi:vi+1], grid, mode="bilinear", align_corners=False)[0].permute(1, 2, 0), dim=-1)
                s_rgb = F.grid_sample(pinhole_imgs[vi:vi+1], grid, mode="bilinear", align_corners=False)[0].permute(1, 2, 0)
                s_val = F.grid_sample(valid_pin_t[vi:vi+1, None].float(), grid, mode="nearest", align_corners=False)[0, 0] > 0.5
                s_sal = F.grid_sample(sal_t[vi:vi+1, None], grid, mode="bilinear", align_corners=False)[0, 0]

                sim_x0 = (s_x0 * fx0_anc[sub_idx][e_idx][:, None, :]).sum(dim=-1)
                rgb_diff = (s_rgb - rgb_anc[sub_idx][e_idx][:, None, :]).abs().mean(dim=-1)
                ok_s = inb_e & s_val & (s_sal >= 0.035) & (rgb_diff <= 0.13) & (sim_x0 >= 0.76)

                score = sim_x0 - 1.1 * rgb_diff + 0.20 * s_sal.clamp(0.0, 0.35)
                score_m = torch.where(ok_s, score, torch.full_like(score, -5.0))
                best_sc, best_k = score_m.max(dim=1)
                ar = torch.arange(48, device=self.dev)[None, :]
                far = (ar - best_k[:, None]).abs() > 4
                sec_sc = torch.where(far, score_m, torch.full_like(score_m, -5.0)).max(dim=1).values

                accept = (best_sc > 0.66) & ((best_sc - sec_sc) >= 0.055)
                if bool(accept.any()):
                    acc_i = torch.nonzero(accept, as_tuple=False)[:, 0].cpu().numpy()
                    uv_np = uv_e.cpu().numpy()
                    bk_np = best_k.cpu().numpy()
                    sim_np = sim_x0.cpu().numpy()
                    e_np = e_idx.cpu().numpy()
                    new_p, new_i = [], []
                    for ai in acc_i:
                        tid = cand_tids[sub_idx[e_np[ai]]]
                        if cname in observed_cam_for_tid[tid]:
                            continue
                        u_h, v_h = float(uv_np[ai, bk_np[ai], 0]), float(uv_np[ai, bk_np[ai], 1])
                        observed_cam_for_tid[tid].add(cname)
                        self.tracks[tid]["last_t"] = t_val
                        q_sc = float(np.clip(sim_np[ai, bk_np[ai]] * 0.90, 0.05, 1.0))
                        frame_obs.append(dict(
                            scene=scene_name, t=t_val, cam=cname, crop=crop_name,
                            track=f"M{int(tid):06d}", u=u_h, v=v_h, quality=q_sc,
                        ))
                        new_p.append([u_h, v_h])
                        new_i.append(tid)
                    if new_p:
                        self.view_pts[vi] = np.vstack([self.view_pts[vi], np.array(new_p, np.float32)]) if len(self.view_pts[vi]) else np.array(new_p, np.float32)
                        self.view_ids[vi] = np.concatenate([self.view_ids[vi], np.array(new_i, int)]) if len(self.view_ids[vi]) else np.array(new_i, int)

        # 3) Tiled Edge + Depth-Jump + Corner Seed Detection
        for vi, (ci, cname, crop_name, K, _) in enumerate(self.vp_meta):
            det = self._detect_tiled_seeds(self.prev_gray[vi], sal_np[vi], self.valid_pin[vi], self.view_pts[vi])
            if len(det) > 0:
                ri = np.rint(det[:, 1]).astype(int)
                ci_px = np.rint(det[:, 0]).astype(int)
                ok_d = np.isfinite(d_pred[vi, ri, ci_px]) & (d_pred[vi, ri, ci_px] > 0.05)
                det = det[ok_d]
                if len(det) > 0:
                    f_in = self._sample_map(f_intra[vi], det, norm=True)
                    f_x = self._sample_map(f_x0[vi], det, norm=True)
                    rgb_s = self._sample_map(pinhole_imgs[vi], det, norm=False)
                    d_vals = d_pred[vi, np.rint(det[:, 1]).astype(int), np.rint(det[:, 0]).astype(int)]
                    center, rays_w, dists = from_pixels(det, d_vals, K, T_wc_views[vi], scale, "axial_z")
                    new_ids = np.arange(self.next_id, self.next_id + len(det), dtype=int)
                    self.next_id += len(det)
                    for j, nid in enumerate(new_ids):
                        u0, v0 = float(det[j, 0]), float(det[j, 1])
                        self.tracks[int(nid)] = {
                            "c0": center.copy(),
                            "d0": unit(rays_w[j]),
                            "d_init": float(dists[j]),
                            "feat_intra": f_in[j],
                            "feat_x0": f_x[j],
                            "rgb0": rgb_s[j],
                            "last_t": t_val,
                            "cam0": cname,
                        }
                        frame_obs.append(dict(
                            scene=scene_name, t=t_val, cam=cname, crop=crop_name,
                            track=f"M{int(nid):06d}", u=u0, v=v0, quality=0.90,
                        ))
                    self.view_pts[vi] = np.vstack([self.view_pts[vi], det]) if len(self.view_pts[vi]) else det
                    self.view_ids[vi] = np.concatenate([self.view_ids[vi], new_ids]) if len(self.view_ids[vi]) else new_ids

        torch.cuda.synchronize()
        self.timing_ms.append(1000.0 * (time.perf_counter() - t0))
        return frame_obs


def load_blender_rig(scene_name: str):
    rig_meta = json.load(open(RIG_JSON))
    off_m = float(rig_meta["vehicle"]["body_center_to_rear_axle_m"])
    T_ra_bc = np.eye(4, dtype=np.float64)
    T_ra_bc[0, 3] = off_m
    T_bc_ra = np.linalg.inv(T_ra_bc)
    sdir = BLENDER6 / "scenes" / scene_name
    cams_vp, ego_masks, T_ra_cam_list, T_bc_cam_list = [], [], [], []
    for rig_key, tag in CAM_MAP:
        intr = rig_meta["cameras"][rig_key]["intrinsics"]
        c_nat = RefFisheye.kb(intr["fl_px"][0], intr["cx"], intr["cy"], intr["width"], intr["height"],
                              EQUISOLID_KB8, 0.5 * intr["fov_deg_h"])
        cams_vp.append(c_nat.resized(W_VP, H_VP))
        m = cv2.imread(str(sdir / "masks" / f"{tag}_ego.png"), cv2.IMREAD_GRAYSCALE)
        ego_masks.append(cv2.resize(m.astype(np.float32), (W_VP, H_VP), interpolation=cv2.INTER_AREA) > (0.01 * 255.0))
        T_ra_cam_cv = np.array(rig_meta["cameras"][rig_key]["T_body_cam"], dtype=np.float64) @ S_GL_CV
        T_ra_cam_list.append(T_ra_cam_cv)
        T_bc_cam_list.append(T_bc_ra @ T_ra_cam_cv)
    rig = Rig(cams=cams_vp, ego_masks=np.stack(ego_masks), names=tuple(tag for _, tag in CAM_MAP))
    return rig, np.stack(T_ra_cam_list), np.stack(T_bc_cam_list)


def test_blender_scene(tag: str, scene_name: str, model: Solv3R) -> dict:
    print(f"\n================ LATENT MEMORY + C_tri ON {tag} ({scene_name}) ================", flush=True)
    t_wall = time.perf_counter()
    data_dir = WORK / "mem_data" / tag
    inp_dir = WORK / "mem_inputs" / tag
    out_dir = WORK / "mem_runs" / tag
    for d in (data_dir, inp_dir, out_dir):
        if d.exists():
            shutil.rmtree(d)

    subprocess.run([sys.executable, str(KIT_E3 / "stage_scene.py"), "--e2", str(E2_ROOT / scene_name), "--out", str(data_dir)], check=True)
    truth_ts = sorted({float(r["t"]) for r in csv.DictReader(open(data_dir / "truth.csv", encoding="utf-8-sig"))})

    sdir = BLENDER6 / "scenes" / scene_name
    gdir = BLENDER6 / "gt_range" / scene_name
    pb = json.load(open(sdir / "poses" / "poses_body.json"))
    fkeys = [fk for fk in sorted(pb["frames"].keys(), key=lambda k: int(k))
             if (gdir / f"f{fk}.npz").is_file() and (sdir / "images" / f"f{fk}_front.png").is_file()]

    rig, T_ra_cam, T_bc_cam = load_blender_rig(scene_name)
    pre = FisheyeRigPreprocessor(rig, yaws_deg=YAWS_DEG, fov_deg=FOV_DEG, pitch_deg=PITCH_DEG, device="cuda")
    est = Solv3RDepthEstimator(calls=8, device="cuda", model=model, warm_start_mode="cold")

    vp_meta = []
    for ci in range(4):
        for ki, yaw in enumerate(YAWS_DEG):
            _, _, fx, fy, cx, cy, R_cv, _ = rotated_pinhole_remap_grid(
                rig.cams[ci], fov_deg=FOV_DEG, yaw_deg=yaw, pitch_deg=PITCH_DEG, out_hw=(H_VP, W_VP)
            )
            K = np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float64)
            T_rel = np.eye(4, dtype=np.float64)
            T_rel[:3, :3] = R_cv
            vp_meta.append((ci, CAM_MAP[ci][1], f"{CAM_MAP[ci][1]}_{ki}", K, T_rel))

    valid_pin_np = pre.pinhole_valid.cpu().numpy()
    tracker = LatentEpipolarMemoryTracker(vp_meta, valid_pin_np, device="cuda", max_corners_per_view=576)

    (data_dir / "views").mkdir(parents=True)
    views_rows, tracks_rows = [], []

    for idx, fk in enumerate(fkeys):
        fid = f"f{fk}"
        t_val = truth_ts[idx]
        T_w_ra = np.array(pb["frames"][fk]["matrix_world"], dtype=np.float64)
        imgs4 = np.stack([
            cv2.resize(cv2.cvtColor(cv2.imread(str(sdir / "images" / f"{fid}_{cname}.png")), cv2.COLOR_BGR2RGB),
                       (W_VP, H_VP), interpolation=cv2.INTER_AREA)
            for _, cname in CAM_MAP
        ], axis=0)

        prep = pre.process(imgs4, T_ego_from_cam=T_bc_cam)
        with torch.no_grad():
            ctx = model.encode(prep.pinhole_imgs_solv3r, reference_first=True)
        depth_res = est.infer(prep, tok_mask=pre.tok_mask)
        d_pred = depth_res.depth_rel.float().cpu().numpy()

        T_wc_views = []
        for vi, (ci, cname, crop_name, K, T_rel) in enumerate(vp_meta):
            T_wc = T_w_ra @ T_ra_cam[ci] @ T_rel
            T_wc_views.append(T_wc)
            rel_npz = f"views/{fid}_{crop_name}.npz"
            np.savez(data_dir / rel_npz, depth_z=d_pred[vi].astype(np.float32), K=K,
                     T_wc_est=T_wc, T_wc_ref=T_wc, valid=valid_pin_np[vi], scale=np.float64(SCALE_AXIAL_Z))
            views_rows.append(dict(scene=scene_name, t=t_val, cam=cname, crop=crop_name,
                                   file=rel_npz, floor_z=0.0, sigma_px=1.0))

        obs_t = tracker.step_frame(t_val, scene_name, prep.pinhole_imgs, ctx.x0, d_pred, T_wc_views, SCALE_AXIAL_Z)
        tracks_rows.extend(obs_t)

    print(f"  [{tag}] GPU tracking finished ({len(tracks_rows)} obs, med={np.median(tracker.timing_ms):.2f}ms/frame)", flush=True)

    with open(data_dir / "views.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["scene", "t", "cam", "crop", "file", "floor_z", "sigma_px"])
        w.writeheader()
        w.writerows(views_rows)
    with open(data_dir / "tracks.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["scene", "t", "cam", "crop", "track", "u", "v", "quality"])
        w.writeheader()
        w.writerows(tracks_rows)

    subprocess.run([sys.executable, str(KIT_E3 / "bridge.py"), "--input", str(data_dir), "--out", str(inp_dir), "--radius", "2.0"], check=True)
    subprocess.run([sys.executable, str(KIT_E3 / "study.py"), "e3", "--input", str(inp_dir), "--out", str(out_dir)], check=True)
    shutil.rmtree(data_dir / "views", ignore_errors=True)

    ass_rows = list(csv.DictReader(open(out_dir / "association.csv", encoding="utf-8-sig")))
    st = {c: 0 for c in ("n", "eligible", "first_miss_n", "success_n", "clean_n", "same_n", "cross_n", "wrong_updates", "updates")}
    for r in ass_rows:
        if r["horizon"] == "2.0" and r["split"] == "pooled":
            for c in st:
                st[c] += int(r[c])

    # Fast exact O(anchors) `auto` & `oracle` evaluation for B vs C vs C_tri!
    cfg = config(inp_dir)
    seen = read(inp_dir / "seen.csv", SEEN)
    truth = read(inp_dir / "truth.csv", TRUTH)
    refs = indexed(truth, "scene t track")
    by_ref = group(truth, "scene track")
    vis = group(seen, "scene track")
    clean_obs = dedup(read(inp_dir / "obs.csv", COLUMNS))
    links_map = {(r["scene"], num(r["t"]), r["track"], r["cam"]): r["ref"]
                 for r in read(inp_dir / "links.csv", "scene t track cam ref")}
    first_q = {(m.scene, m.t, m.track, m.cam): m.quality for m in clean_obs}

    # Exact anchor discovery matching experiments.py lines 196-219:
    # At each (scene, t), solve() emits one row for the best-priority camera per track in all_cam!
    by_st = defaultdict(list)
    for m in clean_obs:
        by_st[m.scene, m.track, m.t].append(m)
    origin = {}
    for (sc, tr_id, t_v), ms in by_st.items():
        m_win = min(ms, key=priority)
        ref = links_map[sc, t_v, tr_id, m_win.cam]
        if ref != "-":
            origin.setdefault((sc, t_v, ref), []).append((tr_id, m_win.cam))

    anchor_for_ref = {}
    for (sc, ref), rs in vis.items():
        start, _, _ = visible_events(rs, cfg)
        seeds = origin.get((sc, start, ref), [])
        if seeds:
            win_tr, win_cam = min(seeds, key=lambda x: (-first_q[sc, start, x[0], x[1]], x[1], x[0]))
            anchor_for_ref[sc, ref] = (start, win_tr)

    needed_tids = {tr_id for _, tr_id in anchor_for_ref.values()}
    sub_obs = [m for m in clean_obs if m.track in needed_tids]
    auto_out = solve_with_ctri(sub_obs, cfg) if sub_obs else []
    hist_auto = group(auto_out, "scene track scope method")

    auto_metrics = {sc_mode: defaultdict(list) for sc_mode in ("first_cam", "all_cam")}
    for (sc, ref), rs in vis.items():
        if (sc, ref) not in anchor_for_ref:
            continue
        start, tr_id = anchor_for_ref[sc, ref]
        if num(rs[0]["end_s"]) - start + EPS < 2.0:
            continue
        first = refs[sc, start, ref]
        fixed = vec(first, "g")
        until = start + 2.0 + EPS
        pose = [r for r in sorted(by_ref[sc, ref], key=lambda r: num(r["t"])) if start <= num(r["t"]) <= until][-1]
        for sc_mode in ("first_cam", "all_cam"):
            for mname in ("B", "C", "C_tri"):
                run = [r for r in hist_auto.get((sc, tr_id, sc_mode, mname), []) if start <= r["t"] <= until]
                snap = run[-1] if run and until - run[-1]["t"] <= cfg["max_age_s"] + EPS else None
                if snap is not None:
                    pt = vec(snap, "p")
                    auto_metrics[sc_mode][mname].append({
                        "err_cm": 100.0 * float(np.linalg.norm(pt - fixed)),
                        "gap_cm": 100.0 * abs(clearance(pt, pose, cfg) - clearance(fixed, pose, cfg)),
                        "kind": kind(ref),
                    })

    auto_sum = {}
    for sc_mode in ("first_cam", "all_cam"):
        auto_sum[sc_mode] = {}
        for mname, items in auto_metrics[sc_mode].items():
            auto_sum[sc_mode][mname] = {
                "n_tracked": len(items),
                "within10": sum(x["err_cm"] <= 10.0 for x in items),
                "pt_med_cm": round(float(q([x["err_cm"] for x in items], 50)), 2),
                "pt_p95_cm": round(float(q([x["err_cm"] for x in items], 95)), 1),
                "gap_p95_cm": round(float(q([x["gap_cm"] for x in items], 95)), 1),
            }

    res = {
        "tag": tag,
        "tracker_median_ms": round(float(np.median(tracker.timing_ms)), 2),
        "total_tracks_emitted": len(tracks_rows),
        "association_2s": {
            **st,
            "first_miss_pct": round(100.0 * st["first_miss_n"] / max(st["n"], 1), 1),
            "hit_pct": round(100.0 * st["success_n"] / max(st["eligible"], 1), 1),
            "clean_pct": round(100.0 * st["clean_n"] / max(st["eligible"], 1), 1),
            "wrong_update_pct": round(100.0 * st["wrong_updates"] / max(st["updates"], 1), 1),
        },
        "auto_end_to_end_2s": auto_sum,
        "elapsed_s": round(time.perf_counter() - t_wall, 1),
    }
    print(json.dumps(res, indent=2, ensure_ascii=False), flush=True)
    return res


def main():
    model = Solv3R.from_pretrained(str(REF_ROOT / "checkpoints" / "solv3r.safetensors"), device="cuda")
    out = {}
    for tag, sname in (("S03", "scene-03_reverse_B11_pillar"), ("S04", "scene-04_parallel_south_aisle")):
        out[tag] = test_blender_scene(tag, sname, model)
    (WORK / "mem_runs" / "latent_memory_summary.json").write_text(json.dumps(out, indent=2, ensure_ascii=False))
    print("LATENT_MEMORY_BLENDER_COMPLETE", flush=True)


if __name__ == "__main__":
    main()
