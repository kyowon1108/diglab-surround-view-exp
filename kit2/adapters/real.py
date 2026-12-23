"""E4 on the real garage (AVM-SLAM dev 3-A only, no ground truth): Dec-9 map A next to the C map with automatic links. Same settings as maps.py."""
from lib import *
from draw import *
import shutil
from solv3r import Solv3R
from solv3r_avmslam.data import load_recording
from solv3r_avmslam.pipeline.stage2_depth import Solv3RDepthEstimator
seq = load_recording("data3", export_dir=str(OTF / "data/storm/avmslam"), data_root=str(OTF / "data/parkrecon3d"), mask_dir=str(REF / "masks/avmslam")); F0, F1, SHOW = 620, 760, 660; idx = [i for i, f in enumerate(seq.frame_ids) if F0 <= f <= F1]; fid = [seq.frame_ids[i] for i in idx]; assert 600 <= min(fid) and max(fid) <= 900; t = np.array([seq.t_s[i] for i in idx]); t -= t[0]; rig = seq.rig((H, W)); Tc = seq.T_canonical_from_cam(idx[0], idx[0]); assert np.abs(Tc - seq.T_canonical_from_cam(idx[-1], idx[-1])).max() < 1e-6; Tr = np.linalg.inv(seq.T_world_canonical(idx[0])); pre = FisheyeRigPreprocessor(rig, yaws_deg=YAWS, fov_deg=FOV, pitch_deg=PITCH, device="cuda"); cfg = make_cfg(); model = Solv3R.from_pretrained(str(REF / "checkpoints/solv3r.safetensors"), device="cuda"); est = Solv3RDepthEstimator(calls=CALLS, device="cuda", model=model, warm_start_mode="cold"); lif = GeometryLifter(max_obj_range_m=max(7.5, cfg.lift_obs_range_m), geom_floor_range_m=cfg.lift_floor_range_m, geom_obs_range_m=cfg.lift_obs_range_m); trk = MetricScaleTracker(device="cuda")
Tcv = []; Ks = []
for c in range(4):
    for yaw in YAWS: _, _, fx, _, cx, cy, R, _ = rotated_pinhole_remap_grid(rig.cams[c], fov_deg=FOV, yaw_deg=yaw, pitch_deg=PITCH, out_hw=(H, W)); T = np.eye(4); T[:3, :3] = R; Tcv.append(Tc[c] @ T)
Tcv = np.stack(Tcv); V = pre.pinhole_valid; Vn = V.cpu().numpy(); M = {m: Mapper(cfg, pre, Tc) for m in "AC"}; st = Tracks("C"); sh = torch.full((0, 2), float("nan"), device="cuda", dtype=torch.float64); prev = [None] * 8; P = [np.empty((0, 2), np.float32)] * 8; I = [np.empty(0, int)] * 8; ser = 0; out = WORK / "real_dev3a"; shutil.rmtree(out, ignore_errors=True); out.mkdir(); n_ = 0; stat = []
for k, i in enumerate(idx):
    T = Tr @ seq.T_world_canonical(i); im = seq.load_frame(i, (H, W)); p = pre.process(im, T_ego_from_cam=Tc); r = est.infer(p, tok_mask=pre.tok_mask); s = lif.lift(pre, p, r, T_ego_from_cam=Tc, scale_tracker=trk).s_use; z = r.depth_rel * s[:, None, None]; A, _ = M["A"].step(p, r.conf, z, V, T); G = (p.pinhole_imgs * 255).clamp(0, 255).to(torch.uint8).permute(0, 2, 3, 1).cpu().numpy(); vi = []
    for v in range(8):
        g = cv2.cvtColor(G[v], cv2.COLOR_RGB2GRAY); mk = Vn[v].astype(np.uint8) * 255; q, ids = P[v], I[v]
        if prev[v] is not None and len(q):
            f, o1, _ = cv2.calcOpticalFlowPyrLK(prev[v], g, q, None); b, o2, _ = cv2.calcOpticalFlowPyrLK(g, prev[v], f, None); ok = (o1.ravel() > 0) & (o2.ravel() > 0) & (np.linalg.norm(b - q, axis=1) < 1.) & (f[:, 0] >= 0) & (f[:, 0] < W - 1) & (f[:, 1] >= 0) & (f[:, 1] < H - 1); q, ids = f[ok], ids[ok]; ok = mk[np.rint(q[:, 1]).astype(int), np.rint(q[:, 0]).astype(int)] > 0; q, ids = q[ok], ids[ok]
        for x, y in q: cv2.circle(mk, (int(round(x)), int(round(y))), 6, 0, -1)
        w = cv2.goodFeaturesToTrack(g, max(1, 1500 - len(q)), .01, 7, mask=mk)
        if w is not None: w = w.reshape(-1, 2); ids = np.r_[ids, np.arange(ser, ser + len(w))]; ser += len(w); q = np.vstack((q, w)).astype(np.float32)
        P[v], I[v], prev[v] = q, ids, g; vi.append(np.full(len(q), v))
    Tv = torch.as_tensor(T @ Tcv, dtype=torch.float64, device="cuda"); id_ = torch.as_tensor(np.concatenate(I), device="cuda").long(); VI = torch.as_tensor(np.concatenate(vi), device="cuda").long(); uv = torch.as_tensor(np.concatenate(P), dtype=torch.float64, device="cuda"); a, b = uv[:, 0].round().long().clamp(0, W - 1), uv[:, 1].round().long().clamp(0, H - 1); ok = z[VI, b, a] > 0; id_, VI, uv, a, b = id_[ok], VI[ok], uv[ok], a[ok], b[ok]; ray = torch.stack([(uv[:, 0] - cx) / fx, (uv[:, 1] - cy) / fx, torch.ones(len(uv), device="cuda", dtype=torch.float64)], 1); rn = torch.linalg.norm(ray, dim=1); dw = torch.einsum("nij,nj->ni", Tv[VI, :3, :3], ray / rn[:, None]); st.grow(int(id_.max()) + 1)
    if len(sh) < st.N: sh = torch.cat([sh, torch.full((st.N - len(sh), 2), float("nan"), device="cuda", dtype=torch.float64)])
    st.step(id_, float(t[k]), Tv[VI, :3, 3], dw, z[VI, b, a].double() * rn, torch.ones_like(rn), torch.full_like(rn, fx), float(T[2, 3])); q = st.pos(id_); old = sh[id_]; mv = torch.isfinite(old[:, 0]) & (torch.linalg.norm(q[:, :2] - old, dim=1) > .04); up = mv | torch.isnan(old[:, 0]); stale = old[mv].float(); sh[id_[up]] = q[up, :2]; zp = torch.einsum("ni,ni->n", Tv[VI, :3, 2], q - Tv[VI, :3, 3]); ok = zp > .05; zc = spread(pre, z, VI[ok], uv[ok, 0], uv[ok, 1], zp[ok]); C, _ = M["C"].step(p, r.conf, zc, V, T, stale); stat.append((float(st.d["dec"][id_].mean()), float((st.d["win"][id_] > 0).double().mean())))
    if fid[k] < SHOW: continue
    two_maps(A, C, ("A", "Ca"), im, f"t = {t[k]:.1f} s", half_l=2.435, half_w=.98, fill=(28, 32, 38), g=1.15).save(out / f"{n_:04d}.png"); n_ += 1
json.dump(dict(frames=[SHOW, F1], n=n_, t=[round(float(t[fid.index(SHOW)]), 1), round(float(t[-1]), 1)], seconds=float(t[-1] - t[fid.index(SHOW)]), decided_pct_median=100 * float(np.median([x[0] for x in stat[SHOW - F0:]])), floor_pct_median=100 * float(np.median([x[1] for x in stat[SHOW - F0:]]))), open(out / "info.json", "w")); print(open(out / "info.json").read())
