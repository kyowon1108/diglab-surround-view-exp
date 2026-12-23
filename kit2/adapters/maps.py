"""E1 and E4 maps for one scene. Every method runs the same Dec-9 map code on the same images, poses, confidence and masks.
 A      Dec-9 output (its own causal scale)            PRED/REF  E1: predicted / ground-truth range, fixed scale, common mask
 F      every ray cut by the estimated floor           B, C      track-corrected depth; a track replaces its previous position
 suffix i = ground-truth links (diagnostic), a = automatic links (LK)."""
from lib import *
from sections_def import runs, clearance
sc = Scene(sys.argv[1]); PRE = "noclear_" if len(sys.argv) > 3 else ""; LIM = int(sys.argv[2]) if len(sys.argv) > 2 else 10**9; NOCLEAR = len(sys.argv) > 3; ME = ["A", "PRED", "REF", "F", "Bi", "Ci", "Ba", "Ca"]; pre = make_pre(sc); cfg = make_cfg(); V = pre.pinhole_valid; n = min(len(sc.keys), LIM); D, C, IM, G = (np.load(sc.out / f"{k}.npy", mmap_mode="r") for k in ("depth", "conf", "imgs", "gt")); S = np.load(sc.out / "s_use.npy"); LK = np.load(sc.out / "lk1500.npy"); lki = np.searchsorted(LK[:, 0], np.arange(len(sc.keys) + 1)); q = np.load(sc.out / "sections.npz"); M = {m: Mapper(cfg, pre, sc.T_bc_cam) for m in ME}; st = {m: Tracks(m[0], 0) for m in ME[4:]}; shown = {m: torch.full((0, 2), float("nan"), device="cuda", dtype=torch.float64) for m in ME[4:]}
tt = lambda x: torch.as_tensor(np.asarray(x), dtype=torch.float64, device="cuda"); Kt = torch.stack([tt(k) for k in sc.K]); fx, cx, cy = sc.K[0][0, 0], sc.K[0][0, 2], sc.K[0][1, 2]; g0 = torch.arange(2, W - 2, 4, device="cuda"); g1 = torch.arange(2, H - 2, 4, device="cuda"); gv, gy, gx = [a.reshape(-1) for a in torch.meshgrid(torch.arange(8, device="cuda"), g1, g0, indexing="ij")]
X3 = torch.zeros((0, 3), dtype=torch.float64, device="cuda"); Xl = torch.zeros(0, dtype=torch.float64, device="cuda"); camof = torch.tensor(sc.cam, device="cuda"); B = {m: np.lib.format.open_memmap(sc.out / f"{PRE}bev_{m}.npy", "w+", np.uint8, (n, BEV, BEV, 3)) for m in ME}; sec, cov, flips, Arows = [], [], [], []; prof_s = np.arange(-50, 51) / 100.
seen = {}
for r in csv.DictReader(open(sc.out / "data_fix/seen.csv", encoding="utf-8-sig")): seen.setdefault(float(r["t"]), []).append((r["track"], r["cam"], np.array([float(r[k]) for k in ("gx", "gy", "gz")])))
truth_t = {}
for r in csv.DictReader(open(sc.out / "data_fix/truth.csv", encoding="utf-8-sig")): truth_t.setdefault(float(r["t"]), []).append(r["track"])
heldA = {}; cc = (np.arange(BEV) + .5) / BEV * RNG - RNG / 2; yy, xx = np.meshgrid(cc, cc); fwd, left = -xx, -yy; ego = (np.abs(fwd) < L_M / 2 + .05) & (np.abs(left) < W_M / 2 + .05); fwd, left = -np.meshgrid(cc, cc, indexing="ij")[0], -np.meshgrid(cc, cc, indexing="ij")[1]; ego = (np.abs(fwd) < L_M / 2 + .05) & (np.abs(left) < W_M / 2 + .05); near = (np.hypot(np.maximum(np.abs(fwd) - L_M / 2, 0), np.maximum(np.abs(left) - W_M / 2, 0)) < 2) & ~ego; t0 = time.time()

def project(Xw, T):                                   # Xw (N,3) -> per view u, v, z  (8,N)
    p = torch.einsum("vji,vnj->vni", T[:, :3, :3], Xw[None] - T[:, None, :3, 3]); z = p[..., 2]; zz = z.clamp_min(1e-3); return p[..., 0] / zz * fx + cx, p[..., 1] / zz * fx + cy, z

for i in range(n):
    T = sc.T_w_bc(i); Tv = tt(sc.T_wv(i)); t = float(sc.t[i]); fz = sc.floor_z(i); prep = pre.process(IM[i].copy(), T_ego_from_cam=sc.T_bc_cam); d = torch.from_numpy(D[i].copy()).cuda(); cf = torch.from_numpy(C[i].copy()).cuda(); gt = torch.from_numpy(G[i].copy()).cuda(); z_sys = d * torch.from_numpy(S[i]).float().cuda()[:, None, None]; out = {}
    out["A"] = M["A"].step(prep, cf, z_sys, V, T); com = V & torch.isfinite(gt); out["PRED"] = M["PRED"].step(prep, cf, d * SCALE, com, T); out["REF"] = M["REF"].step(prep, cf, torch.nan_to_num(gt) / pre.raw_norm, com, T)
    dirz = torch.einsum("vj,vhwj->vhw", Tv[:, 2, :3].float(), pre.raw_z1); lam = (fz - Tv[:, 2, 3].float())[:, None, None] / torch.where(dirz < -1e-6, dirz, torch.full_like(dirz, -1e-6)); okF = V & (dirz < -1e-6) & (lam * pre.raw_norm < 15); out["F"] = M["F"].step(prep, cf, lam, okF, T)
    zn = z_sys.double(); nrm = pre.raw_norm.double()
    # ideal links: seeds on a 4 px grid, carried by their ground-truth 3-D position, visible when the ground-truth range agrees
    alive = torch.nonzero(t - Xl <= 2.0)[:, 0]; u, w, z = project(X3[alive], Tv); ui, wi = u.round().long(), w.round().long(); inb = (z > .05) & (ui >= 0) & (ui < W) & (wi >= 0) & (wi < H); a, b = ui.clamp(0, W - 1), wi.clamp(0, H - 1); vv = torch.arange(8, device="cuda")[:, None].expand_as(a); rr = torch.linalg.norm(X3[alive][None] - Tv[:, None, :3, 3], dim=-1); vis = inb & V[vv, b, a] & ((gt[vv, b, a].double() - rr).abs() < .03 + .02 * rr)
    occ = torch.zeros((8, 1, H, W), device="cuda"); occ[vv[vis], 0, b[vis], a[vis]] = 1; occ = F.max_pool2d(occ, 5, 1, 2)[:, 0] > 0; gg = gt[gv, gy, gx]; sd = V[gv, gy, gx] & torch.isfinite(gg) & (gg < 8) & ~occ[gv, gy, gx]; sv, sy, sx = gv[sd], gy[sd], gx[sd]; ray = pre.raw_z1[sv, sy, sx].double(); ray = ray / torch.linalg.norm(ray, dim=1, keepdim=True); X = Tv[sv, :3, 3] + torch.einsum("nij,nj->ni", Tv[sv, :3, :3], ray) * gg[sd].double()[:, None]; n0 = len(X3); X3 = torch.cat([X3, X]); Xl = torch.cat([Xl, torch.full((len(X),), t, dtype=torch.float64, device="cuda")])
    vi_, ai_ = torch.nonzero(vis, as_tuple=True); I = torch.cat([alive[ai_], torch.arange(n0, len(X3), device="cuda")]); VI = torch.cat([vi_, sv]); U = torch.cat([u[vi_, ai_], sx.double()]); Wv = torch.cat([w[vi_, ai_], sy.double()]); Xl[I] = t
    lk_ = LK[lki[i]:lki[i + 1]]; obs = {"i": (I, VI, U, Wv), "a": (torch.as_tensor(lk_[:, 2], device="cuda").long(), torch.as_tensor(lk_[:, 1], device="cuda").long(), tt(lk_[:, 3]), tt(lk_[:, 4]))}
    for k, (I, VI, U, Wv) in obs.items():
        a, b = U.round().long().clamp(0, W - 1), Wv.round().long().clamp(0, H - 1); good = V[VI, b, a] & (zn[VI, b, a] > 0); I, VI, U, Wv, a, b = I[good], VI[good], U[good], Wv[good], a[good], b[good]; ray = torch.stack([(U - cx) / fx, (Wv - cy) / fx, torch.ones_like(U)], 1); rn = torch.linalg.norm(ray, dim=1); dw = torch.einsum("nij,nj->ni", Tv[VI, :3, :3], ray / rn[:, None]); rg = zn[VI, b, a] * rn; ql = (1 / rn) if k == "i" else torch.ones_like(rn)
        o = torch.argsort(I * 100 + (VI.double() * 0), stable=True); key = I.double() * 10 - ql; o = torch.argsort(key); first = torch.ones(len(o), dtype=torch.bool, device="cuda"); first[1:] = I[o][1:] != I[o][:-1]; pick = o[first]; nid = int(I.max()) + 1 if len(I) else 0
        for m in ("B" + k, "C" + k):
            s = st[m]; s.grow(nid); sh = shown[m]
            if len(sh) < s.N: shown[m] = sh = torch.cat([sh, torch.full((s.N - len(sh), 2), float("nan"), device="cuda", dtype=torch.float64)])
            s.step(I[pick], t, Tv[VI[pick], :3, 3], dw[pick], rg[pick], ql[pick], torch.full_like(rn[pick], fx), fz); p = s.pos(I[pick]); old = sh[I[pick]]; mv = torch.isfinite(old[:, 0]) & (torch.linalg.norm(p[:, :2] - old, dim=1) > .04); fresh = torch.isnan(old[:, 0]); upd = mv | fresh; stale = old[mv].float(); sh[I[pick][upd]] = p[upd, :2]; flips.append((sc.tag, i, m, int(len(pick)), int(mv.sum()), int(s.d["dec"][I[pick]].sum()), int(s.d["two"][I[pick]].sum()), int((s.d["win"][I[pick]] > 0).sum())))
            pa = s.pos(I); zp = torch.einsum("ni,ni->n", Tv[VI, :3, 2], pa - Tv[VI, :3, 3]); ok = zp > .05; zc = spread(pre, z_sys, VI[ok], U[ok], Wv[ok], zp[ok]); out[m] = M[m].step(prep, cf, zc, V, T, None if NOCLEAR else stale)
    # sections and area, on the displayed picture of every method
    e = np.nonzero(q["elig"][i])[0]; Cc, nn, tg = q["C"][e], q["n"][e], q["t"][e]; pts = Cc[:, None, None] + np.array([-.05, 0, .05])[None, :, None, None] * tg[:, None, None] + prof_s[None, None, :, None] * nn[:, None, None]; f = (pts - T[:2, 3]) @ T[:2, :2]; mu, mv_ = ((-f[..., 1] + RNG / 2) / RNG * BEV - .5).astype(np.float32), ((-f[..., 0] + RNG / 2) / RNG * BEV - .5).astype(np.float32)
    for m in ME:
        bev, alp = out[m]; B[m][i] = bev; cov.append((i, m, int((alp[~ego] > .5).sum()), int((~ego).sum()), int((alp[near] > .5).sum()), int(near.sum())))
        if len(e):
            y = np.where(alp > .5, .5 * (bev[..., 0].astype(np.float32) + bev[..., 1]), 0).astype(np.float32); pr = cv2.remap(y, mu.reshape(len(e), -1), mv_.reshape(len(e), -1), cv2.INTER_LINEAR).reshape(len(e), 3, 101).mean(1)
            for k_, j in enumerate(e): sec.append((i, int(j), m, "|".join(f"{x:.2f}" for x in runs(pr[k_], q["thr"][j])), round(float(q["clr"][i, j]), 3)))
    # A.csv: where the Dec-9 map put each visible landmark at this instant (obstacle surfel, or ray x displayed floor surface); held up to 2 s
    L = M["A"].last; best = {}
    for tr, cam, g in seen.get(t, []):
        for v in range(8):
            if CAMS[sc.cam[v]][1] != cam: continue
            p = (g - sc.T_wv(i)[v, :3, 3]) @ sc.T_wv(i)[v, :3, :3]
            if p[2] <= 0: continue
            x, y = p[0] / p[2] * fx + cx, p[1] / p[2] * fx + cy; a, b = round(x), round(y)
            if 0 <= a < W and 0 <= b < H and bool(V[v, b, a]): best[tr] = max(best.get(tr, (-1,)), (p[2] / np.linalg.norm(p), v, x, y))
    if best:
        trs = list(best); v = torch.tensor([best[k][1] for k in trs], device="cuda"); x = tt([best[k][2] for k in trs]); y = tt([best[k][3] for k in trs]); a, b = x.round().long(), y.round().long(); isob = L["ov"][v, b, a]; ray = torch.stack([(x - cx) / fx, (y - cy) / fx, torch.ones_like(x)], 1); dw = torch.einsum("nij,nj->ni", Tv[v, :3, :3], ray); zz = torch.linspace(.15, 8, 1571, device="cuda", dtype=torch.float64); P = Tv[v, None, :3, 3] + zz[None, :, None] * dw[:, None]; h = M["A"].el.sample_z_and_normal_grid(P[..., :2].float())[0].double(); under = (P[..., 2] <= h) & (dw[:, None, 2] < 0); has = under.any(1); k = under.float().argmax(1); Pf = P[torch.arange(len(trs)), k]; zf = zz[k]; blk = L["fg"][v, b, a] | (L["vc"][v, b, a] & (zf - L["z"][v, b, a].double() > torch.maximum(torch.full_like(zf, .12), .06 * zf))); gx_, gy_ = M["A"].ap.world_to_norm_grid(Pf[:, :2].float()); ww = F.grid_sample(M["A"].ap.sum_w[None, None], torch.stack([gx_, gy_], -1)[None, None], align_corners=False)[0, 0, 0]; okf = has & ~blk & (ww >= .05) & (torch.linalg.norm(Pf[:, :2] - tt(T[:2, 3]), dim=1) <= 6.5); Po = L["pw"][v, b, a].double()
        for j, tr in enumerate(trs):
            if bool(isob[j]): heldA[tr] = (t, Po[j].tolist(), "obstacle")
            elif bool(okf[j]): heldA[tr] = (t, Pf[j].tolist(), "floor")
    for tr in truth_t.get(t, []):
        if tr in heldA and t - heldA[tr][0] <= 2.0 + 1e-8: Arows.append(dict(scene=sc.name, t=sc.t[i], track=tr, px=heldA[tr][1][0], py=heldA[tr][1][1], pz=heldA[tr][1][2]))
    if (i + 1) % 40 == 0 or i == n - 1: print(sc.tag, i + 1, "/", n, round(time.time() - t0, 1), "s, ideal tracks", len(X3), "vram GB", round(torch.cuda.max_memory_allocated() / 1e9, 1), flush=True)
def dump(name, head, rows):
    with open(sc.out / (PRE + name), "w", newline="") as f: w_ = csv.writer(f); w_.writerow(head); w_.writerows(rows)
dump("sec.csv", ["i", "sec", "method", "offsets", "clr"], sec); dump("cov.csv", ["i", "method", "valid", "roi", "valid_near", "roi_near"], cov); dump("flips.csv", ["scene", "i", "method", "observed", "moved", "decided", "two", "floor_won"], flips)
for k in ("fix", "sys") if not NOCLEAR else ():
    with open(sc.out / f"data_{k}/A.csv", "w", newline="") as f: w_ = csv.DictWriter(f, ["scene", "t", "track", "px", "py", "pz"]); w_.writeheader(); w_.writerows(Arows)
