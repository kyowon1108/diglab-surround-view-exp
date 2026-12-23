"""Fixed cross-sections, chosen from the renderer's own orthographic truth image (scenes/*/bev) before any map output is read.
Rule: isolated painted line (exactly one bright run within +-50 cm), straight for +-20 cm, floor visible, at least 0.6 m apart."""
from lib import *

def runs(p, thr, step=1.0):
    """Bright runs of a 1-D profile sampled every `step` cm; runs closer than 3 cm are one line. Returns centres in cm."""
    b = p > thr; out = []; i = 0; n = len(p); c = (np.arange(n) - (n - 1) / 2) * step
    while i < n:
        if b[i]:
            j = i
            while j + 1 < n and b[j + 1]: j += 1
            out.append([c[i], c[j]]); i = j + 1
        else: i += 1
    m = []
    for a in out:
        if m and a[0] - m[-1][1] < 3.0: m[-1][1] = a[1]
        else: m.append(a)
    return [(.5 * (a + b)) for a, b in m if b - a >= 2.0]

def ground(sc, xy):
    """Ground height at world xy from ground-truth ranges (0 on the flat scenes)."""
    if sc.tag != "S06H": return np.zeros(len(xy))
    f = sc.out / "ground.npz"
    if not f.exists():
        P = []; uu, vv = np.meshgrid(np.arange(0, 640, 4), np.arange(0, 480, 4)); pix = np.stack([uu.ravel(), vv.ravel()], -1)
        for i in range(0, len(sc.keys), 3):
            g = sc.gt_fish(i); T = sc.T_w_bc(i)
            for c in range(4):
                d, ok, _ = sc.gtcam[c].unproject(pix.astype(float)); r = g[c][pix[:, 1], pix[:, 0]]; X = (d * np.nan_to_num(r)[:, None]) @ (T @ sc.T_bc_cam[c])[:3, :3].T + (T @ sc.T_bc_cam[c])[:3, 3]; P.append(X[ok & np.isfinite(r) & (r > .4) & (r < 9)])
        P = np.concatenate(P); lo = P[:, :2].min(0) - 1; n = np.ceil((P[:, :2].max(0) + 1 - lo) / .2).astype(int); ix = ((P[:, :2] - lo) / .2).astype(int); o = np.argsort(ix[:, 1] * n[0] + ix[:, 0], kind="stable"); key = (ix[:, 1] * n[0] + ix[:, 0])[o]; z = P[o, 2]; Z = np.full(n[1] * n[0], np.nan); u, s = np.unique(key, return_index=True)
        for k, a, b in zip(u, s, np.r_[s[1:], len(key)]):
            if b - a >= 5: Z[k] = np.percentile(z[a:b], 10)
        np.savez(f, Z=Z.reshape(n[1], n[0]), lo=lo)
    q = np.load(f); Z, lo = q["Z"], q["lo"]; k = np.nan_to_num(Z); m = np.isfinite(Z).astype(np.float32); k = cv2.GaussianBlur(k.astype(np.float32), (5, 5), 1); m = cv2.GaussianBlur(m, (5, 5), 1); G = np.where(m > .3, k / np.maximum(m, 1e-6), np.nan).astype(np.float32); u = ((xy - lo) / .2 - .5).astype(np.float32)
    return np.concatenate([cv2.remap(G, u[a:a + 30000, 0], u[a:a + 30000, 1], cv2.INTER_LINEAR, borderValue=np.nan).ravel() for a in range(0, len(u), 30000)])

def seen_by(sc, i, Pw, gt, valid):
    """Which world points are truly visible in one of the 8 crops at frame i (ground-truth range agrees within 3% + 3 cm)."""
    T = sc.T_wv(i); ok = np.zeros(len(Pw), bool)
    for v in range(8):
        p = (Pw - T[v, :3, 3]) @ T[v, :3, :3]; z = p[:, 2]; u = np.where(z > .05, p[:, 0] / np.maximum(z, .05) * sc.K[v][0, 0] + sc.K[v][0, 2], -9); w = np.where(z > .05, p[:, 1] / np.maximum(z, .05) * sc.K[v][1, 1] + sc.K[v][1, 2], -9); ui, wi = np.rint(np.nan_to_num(u, nan=-9)).astype(int), np.rint(np.nan_to_num(w, nan=-9)).astype(int); inb = (ui >= 0) & (ui < W) & (wi >= 0) & (wi < H); a, b = ui.clip(0, W - 1), wi.clip(0, H - 1); r = np.linalg.norm(p, axis=1); ok |= inb & valid[v, b, a] & (np.abs(gt[v, b, a] - r) < .03 + .03 * r)
    return ok

def clearance(T, xy):
    q = (xy - T[:2, 3]) @ T[:2, :2]; return np.linalg.norm(np.maximum(np.abs(q) - [L_M / 2, W_M / 2], 0), axis=1)

def main(tag):
    sc = Scene(tag); xy = np.array([sc.T_w_bc(i)[:2, 3] for i in range(len(sc.keys))]); lo, hi = xy.min(0) - 6.2, xy.max(0) + 6.2; R = .02; n = np.ceil((hi - lo) / R).astype(int); gx, gy = np.meshgrid(lo[0] + (np.arange(n[0]) + .5) * R, lo[1] + (np.arange(n[1]) + .5) * R); Ai = np.linalg.inv(sc.A); wx, wy = Ai[0, 0] * gx + Ai[0, 1] * gy + Ai[0, 3], Ai[1, 0] * gx + Ai[1, 1] * gy + Ai[1, 3]; A = np.zeros((n[1], n[0]), np.float32); N = np.zeros_like(A)
    for i in range(0, len(sc.keys), 2):
        b = cv2.imread(str(sc.dir / f"bev/f{sc.keys[i]}.png")); T = Ai @ sc.T_w_bc(i); yaw = math.atan2(T[1, 0], T[0, 0]); dx, dy = wx - T[0, 3], wy - T[1, 3]; f = dx * math.cos(yaw) + dy * math.sin(yaw); l = -dx * math.sin(yaw) + dy * math.cos(yaw); u, v = (-l / .0285714 + 209.5).astype(np.float32), (-f / .0285714 + 209.5).astype(np.float32)
        g = cv2.remap((.5 * (b[..., 1].astype(np.float32) + b[..., 2])), u, v, cv2.INTER_LINEAR, borderValue=-1); ok = (g >= 0) & (np.maximum(np.abs(f), np.abs(l)) < 5.9) & ((np.abs(f) > L_M / 2 + .15) | (np.abs(l) > W_M / 2 + .15)); A += np.where(ok, g, 0); N += ok
    M = np.where(N > 0, A / np.maximum(N, 1), 0); bg = np.median(M[N > 0]); hi_ = np.percentile(M[N > 0], 98.5); thr = bg + .4 * (hi_ - bg); B = ((M > thr) & (N > 0)).astype(np.uint8); dt = cv2.distanceTransform(B, cv2.DIST_L2, 5) * R; ridge = (dt >= cv2.dilate(dt, np.ones((3, 3))) - 1e-6) & (dt > .025) & (dt < .12); ys, xs = np.nonzero(ridge); o = np.random.default_rng(0).permutation(len(xs)); sm = lambda pts: cv2.remap(M, ((pts[..., 0] - lo[0]) / R - .5).astype(np.float32), ((pts[..., 1] - lo[1]) / R - .5).astype(np.float32), cv2.INTER_LINEAR, borderValue=0).reshape(pts.shape[:-1]); s = np.arange(-50, 51) / 100.; out = []
    for k in o:
        c = lo + (np.array([xs[k], ys[k]]) + .5) * R
        if out and np.min(np.linalg.norm(np.array([q[0] for q in out]) - c, axis=1)) < .6: continue
        y0, y1, x0, x1 = max(ys[k] - 12, 0), ys[k] + 13, max(xs[k] - 12, 0), xs[k] + 13; yy, xx = np.nonzero(B[y0:y1, x0:x1]); q = np.stack([xx, yy], 1).astype(float); w, E = np.linalg.eigh(np.cov(q.T))
        if w[1] < 12 * w[0]: continue
        nr, tg = E[:, 0], E[:, 1]; good = True; cen = []
        for a in (-.2, -.1, 0, .1, .2):
            r = runs(sm(c + a * tg + s[:, None] * nr), thr); good &= len(r) == 1 and abs(r[0]) < 5; cen.append(r[0] if len(r) else 0)
            if not good: break
        if not good or np.ptp(cen) > 2: continue
        c = c + np.mean(cen) / 100 * nr; out.append((c, nr, tg))
    C, Nn, Tt = (np.array([q[j] for q in out]) for j in range(3)); z = ground(sc, C); keep = np.isfinite(z); C, Nn, Tt, z = C[keep], Nn[keep], Tt[keep], z[keep]; pre = make_pre(sc); V = pre.pinhole_valid.cpu().numpy(); G = np.load(sc.out / "gt.npy", mmap_mode="r"); Pw = np.c_[C, z]; vis = np.stack([seen_by(sc, i, Pw, G[i], V) for i in range(len(sc.keys))]); seen = np.maximum.accumulate(vis, 0); clr = np.stack([clearance(sc.T_w_bc(i), C) for i in range(len(sc.keys))]); inb = np.stack([np.abs((C - sc.T_w_bc(i)[:2, 3]) @ sc.T_w_bc(i)[:2, :2]).max(1) < 5.4 for i in range(len(sc.keys))]); elig = seen & inb & (clr > .55)
    # expected contrast in the camera-colour domain, sampled with ground-truth geometry; its centre is an alignment check
    prof = np.zeros((len(C), 101)); cnt = np.zeros((len(C), 101)); IM = np.load(sc.out / "imgs.npy", mmap_mode="r"); line = (C[:, None] + s[None, :, None] * Nn[:, None]).reshape(-1, 2); Pl = np.c_[line, np.repeat(z, 101)]
    for i in range(0, len(sc.keys), 2):
        near = np.repeat((clr[i] < 2.5) & elig[i], 101); T = sc.T_w_bc(i)
        if not near.any(): continue
        a = pre.process(IM[i].copy(), T_ego_from_cam=sc.T_bc_cam).imgs_harmonized.cpu().numpy() * 255; v = seen_by(sc, i, Pl, G[i], V) & near
        for cam in range(4):
            Tc = T @ sc.T_bc_cam[cam]; p = (Pl - Tc[:3, 3]) @ Tc[:3, :3]; uv, th = sc.rig.cams[cam].project(p); ok = v & (p[:, 2] > .05) & (th < 1.4) & (uv[:, 0] > 1) & (uv[:, 0] < W - 2) & (uv[:, 1] > 1) & (uv[:, 1] < H - 2); m = sc.rig.ego_masks[cam][uv[:, 1].clip(0, H - 1).astype(int), uv[:, 0].clip(0, W - 1).astype(int)]; ok &= ~m
            val = cv2.remap((.5 * (a[cam, 0] + a[cam, 1])).astype(np.float32), uv[:, 0].astype(np.float32), uv[:, 1].astype(np.float32), cv2.INTER_LINEAR).ravel(); wg = np.where(ok, 1 / np.maximum(np.linalg.norm(p, axis=1), .5) ** 2, 0); prof += (val * wg).reshape(-1, 101); cnt += wg.reshape(-1, 101)
    P = prof / np.maximum(cnt, 1e-9); full = (cnt > 0).all(1); lo_ = np.percentile(P, 30, axis=1); pk = P[:, 40:61].max(1); amp = pk - lo_; thr2 = lo_ + .4 * amp; ali = np.array([(lambda r: r[0] if len(r) == 1 else np.nan)(runs(P[k], thr2[k])) for k in range(len(C))]); use = full & (amp > 25) & np.isfinite(ali) & (np.abs(ali) < 5); elig = elig[:, use]
    print(tag, "candidates", len(out), "| all 101 samples seen", int(full.sum()), "| amp pct", np.round(np.percentile(amp, [5, 50, 95]), 0) if len(amp) else 0, "| single run", int(np.isfinite(ali).sum()), "| used", int(use.sum()))
    np.savez(sc.out / "sections.npz", C=C[use], n=Nn[use], t=Tt[use], z=z[use], thr=thr2[use], amp=amp[use], elig=elig, clr=clr[:, use], ali=ali[use]); use.any() and print(tag, "used", int(use.sum()), "alignment truth image vs camera colour, cm: median", round(float(np.median(ali[use])), 2), "p95 abs", round(float(np.percentile(np.abs(ali[use]), 95)), 2), "eligible section-frames 0-2 m:", int((elig & (clr[:, use] < 2)).sum()), "all:", int(elig.sum()))
    vis_ = cv2.cvtColor(M.clip(0, 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)
    for c, nr, u in zip(C, Nn, use):
        a, b = ((c - .5 * nr - lo) / R).astype(int), ((c + .5 * nr - lo) / R).astype(int); cv2.line(vis_, tuple(int(q) for q in a), tuple(int(q) for q in b), (0, 255, 0) if u else (0, 0, 255), 3)
    cv2.imwrite(str(sc.out / "sections.jpg"), cv2.resize(vis_, None, fx=.5, fy=.5, interpolation=cv2.INTER_AREA))

if __name__ == "__main__": main(sys.argv[1])
