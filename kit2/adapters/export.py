"""Stage 0: run Solv3R once per frame on the 8 crops, cache raw depth, confidence, the Dec-9 per-view scale and the kit's views."""
from lib import *
import shutil
from solv3r import Solv3R
from solv3r_avmslam.pipeline.stage2_depth import Solv3RDepthEstimator
sc = Scene(sys.argv[1]); pre = make_pre(sc); model = Solv3R.from_pretrained(str(REF / "checkpoints/solv3r.safetensors"), device="cuda"); est = Solv3RDepthEstimator(calls=CALLS, device="cuda", model=model, warm_start_mode="cold"); cfg = make_cfg()
lif = GeometryLifter(max_obj_range_m=max(7.5, cfg.lift_obs_range_m), geom_floor_range_m=cfg.lift_floor_range_m, geom_obs_range_m=cfg.lift_obs_range_m); trk = MetricScaleTracker(device="cuda"); n = len(sc.keys); V = pre.pinhole_valid.cpu().numpy(); t0 = time.time()
D = np.lib.format.open_memmap(sc.out / "depth.npy", "w+", np.float32, (n, 8, H, W)); C = np.lib.format.open_memmap(sc.out / "conf.npy", "w+", np.float32, (n, 8, H, W)); IM = np.lib.format.open_memmap(sc.out / "imgs.npy", "w+", np.uint8, (n, 4, H, W, 3)); G = np.lib.format.open_memmap(sc.out / "gt.npy", "w+", np.float32, (n, 8, H, W)); CR = np.lib.format.open_memmap(sc.out / "crops.npy", "w+", np.uint8, (n, 8, H, W, 3)); S = np.zeros((n, 8)); ms = []
for kind in ("fix", "sys"):
    shutil.rmtree(sc.out / f"data_{kind}", ignore_errors=True); (sc.out / f"data_{kind}/views").mkdir(parents=True)
    copy_tables(sc, sc.out / f"data_{kind}")
(sc.out / "data_fix/images").mkdir(); rows = {"fix": [], "sys": []}
for i in range(n):
    im = sc.raw(i, (W, H)); torch.cuda.synchronize(); a = time.perf_counter(); p = pre.process(im, T_ego_from_cam=sc.T_bc_cam); torch.cuda.synchronize(); b = time.perf_counter(); r = est.infer(p, tok_mask=pre.tok_mask); torch.cuda.synchronize(); c = time.perf_counter(); ms.append((1e3 * (b - a), 1e3 * (c - b)))
    l = lif.lift(pre, p, r, T_ego_from_cam=sc.T_bc_cam, scale_tracker=trk); S[i] = l.s_use.cpu().numpy(); IM[i] = im; D[i] = r.depth_rel.cpu().numpy(); C[i] = r.conf.cpu().numpy(); G[i] = sc.gt_crops(i); CR[i] = (p.pinhole_imgs.permute(0, 2, 3, 1).cpu().numpy() * 255).clip(0, 255).astype(np.uint8); T = sc.T_wv(i)
    for v in range(8):
        for kind in ("fix", "sys"):
            np.savez(sc.out / f"data_{kind}/views/{i:04d}_{v}.npz", depth_z=D[i, v], K=sc.K[v], T_wc_est=T[v], T_wc_ref=T[v], valid=V[v], scale=np.float64(SCALE if kind == "fix" else S[i, v]))
            row = dict(scene=sc.name, t=sc.t[i], cam=CAMS[sc.cam[v]][1], crop=sc.crop[v], file=f"views/{i:04d}_{v}.npz", floor_z=round(sc.floor_z(i), 5), sigma_px=SIGMA)
            if kind == "fix": row["image"] = f"images/{i:04d}_{v}.png"; cv2.imwrite(str(sc.out / "data_fix" / row["image"]), cv2.cvtColor(CR[i, v], cv2.COLOR_RGB2GRAY))
            rows[kind].append(row)
np.save(sc.out / "s_use.npy", S); np.save(sc.out / "ms_solv3r.npy", np.array(ms))
for kind, rr in rows.items():
    with open(sc.out / f"data_{kind}/views.csv", "w", newline="") as f: w = csv.DictWriter(f, list(rr[0])); w.writeheader(); w.writerows(rr)
print(sc.tag, "frames", n, "sec", round(time.time() - t0, 1), "scale median/min/max", np.round([np.median(S), S.min(), S.max()], 3), "ms warp/solv3r", np.round(np.median(ms, 0), 1), flush=True)
