"""Evidence for the failure captions. Failure 2: the wall next to the S04 line, both candidates vs truth. Failure 3: how far apart the two candidates look on the image after the reset."""
from lib import *
sc = Scene("S04"); q = np.load(sc.out / "sections.npz"); c = q["C"][8]; G, D = (np.load(sc.out / f"{k}.npy", mmap_mode="r") for k in ("gt", "depth")); S = np.load(sc.out / "s_use.npy"); pre = make_pre(sc); V = pre.pinhole_valid.cpu().numpy(); ray = (pre.raw_z1 / pre.raw_norm[..., None]).cpu().numpy(); nrm = pre.raw_norm.cpu().numpy(); E = []
for i in range(0, 70, 3):
    Tv = sc.T_wv(i); d = np.einsum("vij,vhwj->vhwi", Tv[:, :3, :3], ray); C = Tv[:, None, None, :3, 3]; g = np.nan_to_num(G[i]); X = C + d * g[..., None]; m = V & np.isfinite(G[i]) & (X[..., 2] > .1) & (X[..., 2] < 1.6) & (np.linalg.norm(X[..., :2] - c, axis=-1) < 1.5) & (d[..., 2] < -1e-6); r = D[i] * S[i][:, None, None] * nrm; lam = -C[..., 2] / np.minimum(d[..., 2], -1e-6); m &= lam < 15; E.append(np.c_[100 * np.abs(r - g)[m], 100 * np.abs(lam - g)[m]])
E = np.concatenate(E); out = {"failure2_wall_points_near_line": dict(n=len(E), depth_err_cm_median=round(float(np.median(E[:, 0])), 1), floor_err_cm_median=round(float(np.median(E[:, 1])), 1), both_over_10cm_pct=round(100 * float(((E > 10).all(1)).mean()), 1))}
sc = Scene("S05"); q = np.load(sc.out / "sections.npz"); from point import follow
P = np.r_[q["C"][26], q["z"][26]]; f = follow(sc, P, 0, 157); D = np.load(sc.out / "depth.npy", mmap_mode="r"); S = np.load(sc.out / "s_use.npy"); i0 = next(i for i in range(60, 157) if f[i].get("new")); a = []
for i in range(i0, 157):
    if not f[i]["seen"]: continue
    v, x, y = f[i]["seen"]; T = sc.T_wv(i); r = np.array([(x - sc.K[v][0, 2]) / sc.K[v][0, 0], (y - sc.K[v][1, 2]) / sc.K[v][1, 1], 1.]); n = np.linalg.norm(r); d = T[v, :3, :3] @ r / n; o = T[v, :3, 3]
    if i == i0: c0, d0 = o, d; p = [o + d * D[i, v, round(y), round(x)] * S[i, v] * n, o + d * (-o[2] / d[2])]; continue
    e = [sc.K[v][0, 0] * ((u - o) / ((u - o) @ d) - d) for u in p]; a.append((float(np.linalg.norm(e[0] - e[1])), float(np.linalg.norm(o - c0)), math.degrees(math.acos(min(1, d @ d0)))))
a = np.array(a); out["failure3_after_reset"] = dict(observations=len(a), candidate_distance_cm=round(100 * float(np.linalg.norm(p[0] - p[1])), 1), image_gap_px_max=round(float(a[:, 0].max()), 2), needed_px=2.0, camera_moved_m_max=round(float(a[:, 1].max()), 2), angle_deg_max=round(float(a[:, 2].max()), 1)); json.dump(out, open(WORK / "log/failure_checks.json", "w"), indent=1); print(json.dumps(out))
