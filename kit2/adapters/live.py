"""Capture-to-display time. One pass, GPU synchronised around every part, nothing else running. Shared parts (warp, Solv3R, scale) are added to each method;
B and C also pay for optical flow (same steps as the kit's lk.py, 1500 points per crop), track update and depth correction.
Display times come from a single-worker queue fed at the recorded capture times: a newer frame replaces a waiting one (waiting frame = dropped)."""
from lib import *
from solv3r import Solv3R
from solv3r_avmslam.pipeline.stage2_depth import Solv3RDepthEstimator
sc = Scene(sys.argv[1]); pre = make_pre(sc); cfg = make_cfg(); model = Solv3R.from_pretrained(str(REF / "checkpoints/solv3r.safetensors"), device="cuda"); est = Solv3RDepthEstimator(calls=CALLS, device="cuda", model=model, warm_start_mode="cold"); lif = GeometryLifter(max_obj_range_m=max(7.5, cfg.lift_obs_range_m), geom_floor_range_m=cfg.lift_floor_range_m, geom_obs_range_m=cfg.lift_obs_range_m); trk = MetricScaleTracker(device="cuda"); V = pre.pinhole_valid; Vn = V.cpu().numpy(); n = len(sc.keys); M = {m: Mapper(cfg, pre, sc.T_bc_cam) for m in "ABC"}; st = {m: Tracks(m) for m in "BC"}; shown = {m: torch.full((0, 2), float("nan"), device="cuda", dtype=torch.float64) for m in "BC"}; prev = [None] * 8; P = [np.empty((0, 2), np.float32)] * 8; I = [np.empty(0, int)] * 8; ser = 0; fx, cx, cy = sc.K[0][0, 0], sc.K[0][0, 2], sc.K[0][1, 2]; raw = [sc.raw(i) for i in range(min(n, 130))]; n = len(raw); ms = []
def clk(): torch.cuda.synchronize(); return time.perf_counter()
for i in range(n):
    T = sc.T_w_bc(i); Tv = torch.as_tensor(sc.T_wv(i), dtype=torch.float64, device="cuda"); t = float(sc.t[i]); a0 = clk(); im = np.stack([cv2.resize(x, (W, H), interpolation=cv2.INTER_AREA) for x in raw[i]]); p = pre.process(im, T_ego_from_cam=sc.T_bc_cam); a1 = clk(); r = est.infer(p, tok_mask=pre.tok_mask); a2 = clk(); s = lif.lift(pre, p, r, T_ego_from_cam=sc.T_bc_cam, scale_tracker=trk).s_use; z = r.depth_rel * s[:, None, None]; a3 = clk(); M["A"].step(p, r.conf, z, V, T); a4 = clk()
    G = (p.pinhole_imgs * 255).clamp(0, 255).to(torch.uint8).permute(0, 2, 3, 1).cpu().numpy(); vi = []
    for v in range(8):
        g = cv2.cvtColor(G[v], cv2.COLOR_RGB2GRAY); mk = Vn[v].astype(np.uint8) * 255; q, ids = P[v], I[v]
        if prev[v] is not None and len(q):
            f, o1, _ = cv2.calcOpticalFlowPyrLK(prev[v], g, q, None); b, o2, _ = cv2.calcOpticalFlowPyrLK(g, prev[v], f, None); k = (o1.ravel() > 0) & (o2.ravel() > 0) & (np.linalg.norm(b - q, axis=1) < 1.) & (f[:, 0] >= 0) & (f[:, 0] < W - 1) & (f[:, 1] >= 0) & (f[:, 1] < H - 1); q, ids = f[k], ids[k]; k = mk[np.rint(q[:, 1]).astype(int), np.rint(q[:, 0]).astype(int)] > 0; q, ids = q[k], ids[k]
        for x, y in q: cv2.circle(mk, (int(round(x)), int(round(y))), 6, 0, -1)
        if len(q) < 1500:
            w = cv2.goodFeaturesToTrack(g, 1500 - len(q), .01, 7, mask=mk)
            if w is not None: w = w.reshape(-1, 2); ids = np.r_[ids, np.arange(ser, ser + len(w))]; ser += len(w); q = np.vstack((q, w)).astype(np.float32)
        P[v], I[v], prev[v] = q, ids, g; vi.append(np.full(len(q), v))
    a5 = clk(); part = []
    for m in "BC":
        b0 = clk(); id_ = torch.as_tensor(np.concatenate(I), device="cuda").long(); VI = torch.as_tensor(np.concatenate(vi), device="cuda").long(); uv = torch.as_tensor(np.concatenate(P), dtype=torch.float64, device="cuda"); a, b = uv[:, 0].round().long().clamp(0, W - 1), uv[:, 1].round().long().clamp(0, H - 1); ok = z[VI, b, a] > 0; id_, VI, uv, a, b = id_[ok], VI[ok], uv[ok], a[ok], b[ok]; ray = torch.stack([(uv[:, 0] - cx) / fx, (uv[:, 1] - cy) / fx, torch.ones(len(uv), device="cuda", dtype=torch.float64)], 1); rn = torch.linalg.norm(ray, dim=1); dw = torch.einsum("nij,nj->ni", Tv[VI, :3, :3], ray / rn[:, None]); st[m].grow(int(id_.max()) + 1); sh = shown[m]
        if len(sh) < st[m].N: shown[m] = sh = torch.cat([sh, torch.full((st[m].N - len(sh), 2), float("nan"), device="cuda", dtype=torch.float64)])
        st[m].step(id_, t, Tv[VI, :3, 3], dw, z[VI, b, a].double() * rn, torch.ones_like(rn), torch.full_like(rn, fx), sc.floor_z(i)); q = st[m].pos(id_); old = sh[id_]; mv = torch.isfinite(old[:, 0]) & (torch.linalg.norm(q[:, :2] - old, dim=1) > .04); up = mv | torch.isnan(old[:, 0]); stale = old[mv].float(); sh[id_[up]] = q[up, :2]; zp = torch.einsum("ni,ni->n", Tv[VI, :3, 2], q - Tv[VI, :3, 3]); ok = zp > .05; zc = spread(pre, z, VI[ok], uv[ok, 0], uv[ok, 1], zp[ok]); b1 = clk(); M[m].step(p, r.conf, zc, V, T, stale); part.append((clk() - b1, b1 - b0))
    ms.append([1e3 * x for x in (a1 - a0, a2 - a1, a3 - a2, a4 - a3, a5 - a4, part[0][1], part[0][0], part[1][1], part[1][0])])
ms = np.array(ms); np.save(sc.out / "ms_live.npy", ms); sh = ms[:, :3].sum(1); tot = {"A": sh + ms[:, 3], "B": sh + ms[:, 4] + ms[:, 5] + ms[:, 6], "C": sh + ms[:, 4] + ms[:, 7] + ms[:, 8]}; rows = []
for m, d in tot.items():
    free = 0.; i = 0; disp = [""] * n
    while i < n:
        start = max(free, sc.t[i])
        while i + 1 < n and sc.t[i + 1] <= start: i += 1
        free = start + d[i] / 1e3; disp[i] = f"{free:.6f}"; i += 1
    rows += [(sc.tag, m, f"{sc.t[j]:.6f}", disp[j]) for j in range(n)]
with open(sc.out / "timing.csv", "w", newline="") as f: w = csv.writer(f); w.writerow(["scene", "method", "capture_s", "display_s"]); w.writerows(rows)
print(sc.tag, "median ms: warp, solv3r, scale, mapA, flow, trackB, mapB, trackC, mapC =", np.round(np.median(ms[2:], 0), 1), "| processing A/B/C", [round(float(np.median(v[2:])), 1) for v in tot.values()])
