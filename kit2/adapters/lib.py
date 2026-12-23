"""E1-E4 on the frozen Dec-9 input: 4 fisheyes -> 8 crops (336x252, FOV 105, pitch -15, yaw +-35), Solv3R calls=8, cold start.
Reads solv3r-avmslam, blender6, the untouched kit and the E2 tables only. Writes under ~/OTFPARK/diglab_final."""
from __future__ import annotations
import csv, json, math, sys, time
from pathlib import Path
import cv2, numpy as np, torch
import torch.nn.functional as F

OTF = Path.home() / "OTFPARK"; REF = OTF / "solv3r-avmslam"; B6 = OTF / "data/blender6"; KIT = OTF / "diglab_e3/kit_e3"; E2 = OTF / "diglab_e1_e2/e2"; WORK = OTF / "diglab_final"
for p in (REF / "third_party/solv3r", REF, KIT / "kit", KIT): sys.path.insert(0, str(p))
from solv3r_avmslam.cameras import FisheyeIntrinsics, rotated_pinhole_remap_grid
from solv3r_avmslam.pipeline.stage1_preprocess import FisheyeRigPreprocessor
from solv3r_avmslam.pipeline.stage3_lifting import GeometryLifter, MetricScaleTracker
from solv3r_avmslam.pipeline.stage4_elevation import ElevationSurfaceGrid
from solv3r_avmslam.pipeline.stage5_appearance import CurvedAppearanceGrid
from solv3r_avmslam.pipeline.stage6_obstacles import ObstacleSurfelMap
from solv3r_avmslam.pipeline.stage7_renderer import MultiViewGaussianRenderer
from solv3r_avmslam.pipeline.types import PipelineConfig
from solv3r_avmslam.rig import Rig

KB8 = (-1 / 24, 1 / 1920, -1 / 322560, 1 / 92897280); GL = np.diag([1., -1., -1., 1.])
CAMS = (("SVM_Left", "left"), ("SVM_Front", "front"), ("SVM_Right", "right"), ("SVM_Rear", "rear"))
SCENES = {"S03": "scene-03_reverse_B11_pillar", "S04": "scene-04_parallel_south_aisle", "S05": "scene-05_switchback_B6", "S06": "scene-06_hill_slope_reverse", "S06H": "scene-06_hill_slope_reverse"}
H, W, FOV, PITCH, YAWS, CALLS = 252, 336, 105., -15., (-35., 35.), 8
SCALE = 2.784083629491188          # fixed axial scale, fitted on S01-S03 only (E1, E3 main table)
SIGMA = 1.0; L_M, W_M = 5.04, 2.36; BEV, RNG = 480, 12.0


class Scene:
    def __init__(s, tag):
        s.tag, s.name = tag, SCENES[tag]; s.dir = B6 / "scenes" / s.name; s.gdir = B6 / "gt_range" / s.name; s.out = WORK / tag; s.out.mkdir(parents=True, exist_ok=True)
        s.poses = json.load(open(s.dir / "poses/poses_body.json"))["frames"]
        s.keys = [k for k in sorted(s.poses, key=int) if (s.gdir / f"f{k}.npz").is_file() and (s.dir / f"images/f{k}_front.png").is_file()]
        m = json.load(open(B6 / "rig/rig.json")); s.T_ra_bc = np.eye(4); s.T_ra_bc[0, 3] = float(m["vehicle"]["body_center_to_rear_axle_m"]); inv = np.linalg.inv(s.T_ra_bc)
        nat, s.T_bc_cam, ego = [], [], []
        for rk, t in CAMS:
            i = m["cameras"][rk]["intrinsics"]; nat.append(FisheyeIntrinsics.kb(i["fl_px"][0], i["cx"], i["cy"], i["width"], i["height"], KB8, .5 * i["fov_deg_h"]))
            s.T_bc_cam.append(inv @ (np.array(m["cameras"][rk]["T_body_cam"], float) @ GL))
            ego.append(cv2.resize(cv2.imread(str(s.dir / f"masks/{t}_ego.png"), 0).astype(np.float32), (W, H), interpolation=cv2.INTER_AREA) > 2.55)
        s.T_bc_cam = np.stack(s.T_bc_cam); s.nat = nat; s.rig = Rig(cams=[c.resized(W, H) for c in nat], ego_masks=np.stack(ego), names=tuple(t for _, t in CAMS)); s.gtcam = [c.resized(640, 480) for c in nat]
        t = np.array([float(s.poses[k]["t_s"]) for k in s.keys]); t -= t[0]
        tr = sorted({r["t"] for r in csv.DictReader(open(E2 / s.name / "truth.csv", encoding="utf-8-sig"))}, key=float); assert len(tr) == len(s.keys) and np.abs(np.array(tr, float) - t).max() < 1e-3
        s.t = np.array(tr, float)
        s.K, s.Tcv, s.cam, s.crop, s.mg = [], [], [], [], []
        for ci in range(4):
            for ki, yaw in enumerate(YAWS):
                _, _, fx, fy, cx, cy, R, _ = rotated_pinhole_remap_grid(s.rig.cams[ci], fov_deg=FOV, yaw_deg=yaw, pitch_deg=PITCH, out_hw=(H, W))
                gx, gy, _, _, _, _, _, gv = rotated_pinhole_remap_grid(s.gtcam[ci], fov_deg=FOV, yaw_deg=yaw, pitch_deg=PITCH, out_hw=(H, W))
                T = np.eye(4); T[:3, :3] = R; s.K.append(np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1.]])); s.Tcv.append(T); s.cam.append(ci); s.crop.append(f"{CAMS[ci][1]}_{ki}"); s.mg.append((gx, gy, gv))
        s.T_bc_view = np.stack([s.T_bc_cam[c] @ T for c, T in zip(s.cam, s.Tcv)])
        # S06 (8% slope): the kit's floor candidate is a horizontal plane. World axes are therefore fixed to the vehicle's ground plane at the first frame
        # (causal, like an online map whose origin is the start pose). S06H keeps the render's gravity-aligned axes with floor_z = rear-axle height (12-22 setting).
        s.A = np.linalg.inv(np.array(s.poses[s.keys[0]]["matrix_world"], float) @ s.T_ra_bc) if tag == "S06" else np.eye(4)
    def T_w_ra(s, i): return s.A @ np.array(s.poses[s.keys[i]]["matrix_world"], float)
    def T_w_bc(s, i): return s.T_w_ra(i) @ s.T_ra_bc
    def T_wv(s, i): return s.T_w_bc(i) @ s.T_bc_view
    def floor_z(s, i): return float(s.T_w_ra(i)[2, 3]) if s.tag == "S06H" else 0.0
    def raw(s, i, wh=None):
        a = [cv2.cvtColor(cv2.imread(str(s.dir / f"images/f{s.keys[i]}_{t}.png")), cv2.COLOR_BGR2RGB) for _, t in CAMS]
        return np.stack([cv2.resize(x, wh, interpolation=cv2.INTER_AREA) for x in a] if wh else a)
    def gt_fish(s, i): d = np.load(s.gdir / f"f{s.keys[i]}.npz"); return [d[t].astype(np.float32) for _, t in CAMS]
    def gt_crops(s, i):
        g = s.gt_fish(i); o = np.full((8, H, W), np.nan, np.float32)
        for v, (gx, gy, gv) in enumerate(s.mg):
            x, y = np.rint(gx).astype(int), np.rint(gy).astype(int); ok = gv & (x >= 0) & (x < 640) & (y >= 0) & (y < 480); a = g[s.cam[v]][y.clip(0, 479), x.clip(0, 639)]; o[v] = np.where(ok & np.isfinite(a) & (a > 0), a, np.nan)
        return o


def copy_tables(sc, dst):
    """E2 tables, moved into the scene's world axes (identity except S06)."""
    import shutil
    shutil.copyfile(E2 / sc.name / "config.json", dst / "config.json"); q = lambda p: sc.A[:3, :3] @ np.array(p, float) + sc.A[:3, 3]
    for src, name in ((E2 / sc.name / "truth.csv", "truth.csv"), (E2 / sc.name / "in_tol05cm/seen.csv", "seen.csv")):
        if sc.tag != "S06": shutil.copyfile(src, dst / name); continue
        R = list(csv.DictReader(open(src, encoding="utf-8-sig"))); ti = {t: i for i, t in enumerate(sorted({r["t"] for r in R}, key=float))} if name == "truth.csv" else {}
        for r in R:
            for a in ("g", "c"):
                if a + "x" in r: r[a + "x"], r[a + "y"], r[a + "z"] = (repr(float(v)) for v in q([r[a + k] for k in "xyz"]))
            if "yaw_rad" in r: T = sc.T_w_bc(ti[r["t"]]); r["ego_x"], r["ego_y"], r["yaw_rad"] = T[0, 3], T[1, 3], math.atan2(T[1, 0], T[0, 0])
        with open(dst / name, "w", newline="", encoding="utf-8-sig") as f: w = csv.DictWriter(f, list(R[0])); w.writeheader(); w.writerows(R)


def make_cfg(refiner=False): return PipelineConfig(solv3r_calls=CALLS, yaws_deg=YAWS, fov_deg=FOV, pitch_deg=PITCH, bev_range_m=RNG, bev_px=BEV, enable_extrinsic_refiner=refiner, warm_start_mode="cold", device="cuda")
def make_pre(sc): return FisheyeRigPreprocessor(sc.rig, yaws_deg=YAWS, fov_deg=FOV, pitch_deg=PITCH, device="cuda")


class Mapper:
    """Dec-9 map (elevation + floor colour + obstacles + renderer), all modules imported unchanged. step() takes metric axial depth."""
    R = None
    def __init__(s, cfg, pre, T_bc_cam):
        s.cfg, s.pre, s.Tc = cfg, pre, T_bc_cam; s.el = ElevationSurfaceGrid(size_m=cfg.grid_size_m, res_m=cfg.elev_res_m, device="cuda"); s.ap = CurvedAppearanceGrid(size_m=cfg.grid_size_m, res_m=cfg.app_res_m, device="cuda")
        s.ob = ObstacleSurfelMap(voxel_m=cfg.voxel_m, z_min=.12, z_max=1.65, max_range_m=cfg.max_obs_range_m, device="cuda"); s.li = GeometryLifter(max_obj_range_m=max(7.5, cfg.lift_obs_range_m), geom_floor_range_m=cfg.lift_floor_range_m, geom_obs_range_m=cfg.lift_obs_range_m); s.n = 0
        if Mapper.R is None: Mapper.R = MultiViewGaussianRenderer(device="cuda")
        Tv = torch.as_tensor(T_bc_cam, dtype=torch.float32, device="cuda")[pre.cam_indices]; s.C = Tv[:, :3, 3]; s.dw = torch.einsum("vij,vhwj->vhwi", torch.bmm(Tv[:, :3, :3], pre.R_cam_from_vcam), pre.raw_z1); s.down = -s.dw[..., 2]
    @torch.no_grad()
    def clear(s, xy):
        """Replacement: wipe the 15 cm patch where a track was displayed before its position changed."""
        if len(xy) == 0: return
        for g, r, bufs in ((s.el, 1, (s.el.w_g, s.el.wz_g, s.el.z_g, s.el.w_low, s.el.wh_low, s.el.cnt_low)), (s.ap, 3, (s.ap.sum_w, s.ap.sum_w_col, s.ap.sum_w_rgb, s.ap.sum_w_lum))):
            ix = torch.floor((xy[:, 0] - g.origin_x + g.size_m / 2) / g.res_m).long(); iy = torch.floor((xy[:, 1] - g.origin_y + g.size_m / 2) / g.res_m).long(); o = torch.arange(-r, r + 1, device="cuda")
            jx = (ix[:, None, None] + o[None, None]).expand(-1, 2 * r + 1, -1).reshape(-1); jy = (iy[:, None, None] + o[None, :, None]).expand(-1, -1, 2 * r + 1).reshape(-1); ok = (jx >= 0) & (jx < g.N) & (jy >= 0) & (jy < g.N); jx, jy = jx[ok], jy[ok]
            for b in bufs: b[jy, jx] = 0.
            if g is s.ap: g.min_gsd[jy, jx] = 10.
    @torch.no_grad()
    def step(s, prep, conf_raw, z_m, mask, T, stale_xy=None):
        cfg, pre, li = s.cfg, s.pre, s.li; Tt = torch.as_tensor(T, dtype=torch.float32, device="cuda"); exy = (float(T[0, 3]), float(T[1, 3]))
        z_m = torch.where(mask, z_m, torch.zeros_like(z_m)); pts = s.C[:, None, None] + s.dw * z_m[..., None]; rng = z_m * pre.raw_norm; nrm = li._estimate_outward_normals(pts, s.C); edge = li._plane_compensated_edge_mask(z_m, s.down, li.rel_grad_max)
        conf = conf_raw.clamp(1., 100.); q75 = (torch.quantile(conf.reshape(-1), .75) - 1).clamp_min(1e-3); w = (pre.pinhole_edge_w * ((conf - 1) / q75).clamp(.15, 1.)).clamp_min(1e-4)
        z = pts[..., 2]; fl = (z.abs() <= .16) & (s.down > .14); ob = ((z >= .20) & (z <= 1.65)) | ((z >= .12) & (z < .20) & (nrm[..., 2].abs() < .65)); vc = mask & ~edge
        ov = vc & ob & (rng <= min(li.max_obj_range_m, li.geom_obs_range_m)) & (conf >= 1.35); fv = vc & fl & (rng <= li.geom_floor_range_m); fg = F.max_pool2d((ov | (vc & (z >= .12))).float()[:, None], 3, 1, 1)[:, 0] > .5
        gs = (rng * pre.pix_ang[:, None, None] * .75).clamp(1e-3, .25); gs = torch.where(fl, gs, gs.clamp_max(li.max_obj_scale)); pw = pts.reshape(-1, 3) @ Tt[:3, :3].T + Tt[:3, 3]; nw = nrm.reshape(-1, 3) @ Tt[:3, :3].T; wf = w.reshape(-1)
        s.el.recenter_if_needed(exy); s.ap.recenter_if_needed(exy)
        if stale_xy is not None: s.clear(stale_xy)
        s.el.update(pw, wf, fv.reshape(-1), torch.zeros_like(fv).reshape(-1), (vc & ~fl).reshape(-1), ego_xy_w=exy, ego_z_w=float(T[2, 3]), roi_half_m=max(7., cfg.max_floor_range_m + 1))
        s.ap.update(prep.imgs_harmonized, pre, T, s.Tc, s.el, sem4=None, max_range_m=cfg.max_floor_range_m, depth_m=z_m, valid_clean=vc, fg_mask_dilated=fg, extrinsic_refiner=None)
        s.ob.carve_from_solv3r_depth(z_m, conf_raw, vc, T, s.Tc, pre.cam_indices, pre.R_cam_from_vcam, pre.pinhole_fx, pre.pinhole_cx, pre.pinhole_cy); m = ov.reshape(-1)
        s.ob.update(pw[m], prep.pinhole_imgs.permute(0, 2, 3, 1).reshape(-1, 3)[m], wf[m], gs.reshape(-1)[m], obs_normals_world=nw[m], ego_xy_world=exy, decay=cfg.obs_decay)
        g = s.ob.query_ego_gs(T, min_w=.10 if s.n == 0 else .26, range_m=cfg.query_obs_range_m, max_scale=.070, prune_isolated=s.n > 0); bev, alp, _ = Mapper.R.render_bev(s.ap, g, T, range_m=RNG, px=BEV, elev_grid=s.el); s.n += 1
        s.last = dict(ov=ov, vc=vc, fg=fg, pw=pw.reshape(8, H, W, 3), z=z_m); return bev, alp


class Tracks:
    """Vectorised kit State (B and C). Same constants and order of operations as kit/nearview/fusion.py; checked against it in check_states.py."""
    def __init__(s, method, n=0): s.m = method; s.N = 0; s.d = {}; s.grow(n)
    def grow(s, n):
        if n <= s.N: return
        n = max(n, 2 * s.N, 4096); new = dict(p=torch.zeros(n, 2, 3), cost=torch.zeros(n, 2), votes=torch.zeros(n), win=torch.zeros(n), w=torch.zeros(n), last=torch.full((n,), -1e9), vc=torch.zeros(n, 3), vd=torch.zeros(n, 3), two=torch.zeros(n), dec=torch.zeros(n))
        for k, v in new.items():
            v = v.double().cuda()
            if s.N: v[:s.N] = s.d[k]
            s.d[k] = v
        s.N = n
    def pos(s, i): return s.d["p"][i, s.d["win"][i].long()]
    @torch.no_grad()
    def step(s, i, t, c, d, r, q, f, floor, sigma=SIGMA):
        D = s.d; a = c + d * r[:, None]; fresh = (t - D["last"][i]) > 2.0; j = i[fresh]
        if len(j):
            cf, df, rf = c[fresh], d[fresh], r[fresh]; lam = (floor - cf[:, 2]) / torch.where(df[:, 2] < -1e-6, df[:, 2], torch.full_like(df[:, 2], -1e-6)); two = (s.m == "C") & (df[:, 2] < -1e-6) & (lam > 0) & (lam < 15.) & ((lam - rf).abs() > .04)
            D["p"][j, 0] = a[fresh]; D["p"][j, 1] = torch.where(two[:, None], cf + lam[:, None] * df, a[fresh]); D["cost"][j] = 0; D["votes"][j] = 0; D["win"][j] = 0; D["w"][j] = q[fresh]; D["vc"][j] = cf; D["vd"][j] = df; D["two"][j] = two.double(); D["dec"][j] = 0
        o = ~fresh; i2 = i[o]
        if len(i2):
            c2, d2, a2, q2, f2 = c[o], d[o], a[o], q[o], f[o]; ind = (torch.linalg.norm(D["vc"][i2] - c2, dim=1) >= .08) & (torch.rad2deg(torch.arccos((D["vd"][i2] * d2).sum(1).clamp(-1, 1))) >= 2.); two = D["two"][i2] > 0
            up = torch.ones_like(two) if s.m == "B" else (~two & ind); k = i2[up]
            if len(k):
                x = D["p"][k, 0]; g = q2[up] * torch.clamp(.18 / torch.linalg.norm(a2[up] - x, dim=1).clamp_min(1e-10), max=1.); ww = D["w"][k]; D["p"][k, 0] = (ww[:, None] * x + g[:, None] * a2[up]) / (ww + g)[:, None]; D["w"][k] = ww + g; D["vc"][k] = c2[up]; D["vd"][k] = d2[up]
            if s.m == "C":
                rr = D["p"][i2] - c2[:, None]; zz = (rr * d2[:, None]).sum(-1); e = f2[:, None, None] * (rr / zz.clamp_min(1e-9)[..., None] - d2[:, None]) / sigma; go = two & (zz > 1e-6).all(1) & ind & (torch.linalg.norm(e[:, 0] - e[:, 1], dim=1) >= 2.); k = i2[go]
                if len(k):
                    D["cost"][k] += q2[go][:, None] * torch.linalg.norm(e[go], dim=2).clamp(max=6.); D["votes"][k] += 1; D["vc"][k] = c2[go]; D["vd"][k] = d2[go]; dec = (D["votes"][k] >= 2) & ((D["cost"][k, 0] - D["cost"][k, 1]).abs() >= 1.); D["win"][k[dec]] = D["cost"][k[dec]].argmin(1).double(); D["dec"][k[dec]] = 1
        D["last"][i] = t


def spread(pre, z_sys, view, u, v, z_new, sig=4.0):
    """Turn per-track corrected depths into a dense depth: normalised Gaussian spread of the log ratio, falling back to the prediction."""
    ui, vi = u.round().long().clamp(0, W - 1), v.round().long().clamp(0, H - 1); lr = torch.log((z_new / z_sys[view, vi, ui].clamp_min(1e-4)).clamp(.1, 10.)).float(); num = torch.zeros(8 * H * W, device="cuda"); den = torch.zeros_like(num); lin = view * H * W + vi * W + ui; num.scatter_add_(0, lin, lr); den.scatter_add_(0, lin, torch.ones_like(lr))
    k = torch.arange(-12, 13, device="cuda").float(); k = torch.exp(-.5 * (k / sig) ** 2); x = torch.stack([num, den]).reshape(2, 8, H, W).permute(1, 0, 2, 3).reshape(16, 1, H, W); x = F.conv2d(F.conv2d(x, k.view(1, 1, 1, -1), padding=(0, 12)), k.view(1, 1, -1, 1), padding=(12, 0)).reshape(8, 2, H, W)
    return z_sys * torch.exp(x[:, 0] / (x[:, 1] + .05))
