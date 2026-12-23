"""State of one true floor point (section centre) under the two-candidate rule with ground-truth links and the Dec-9 scale: used for video events."""
from lib import *
from sections_def import clearance
def follow(sc, Pw, a, b):
    """Frames a..b. Returns per frame: best view (or None), pixel, status, votes, error cm of the shown position, first error."""
    D = np.load(sc.out / "depth.npy", mmap_mode="r"); G = np.load(sc.out / "gt.npy", mmap_mode="r"); S = np.load(sc.out / "s_use.npy"); V = make_pre(sc).pinhole_valid.cpu().numpy(); st = Tracks("C", 1); tt = lambda x: torch.as_tensor(np.atleast_2d(x) if np.ndim(x) else [x], dtype=torch.float64, device="cuda"); out = []; i0 = torch.zeros(1, dtype=torch.long, device="cuda"); e0 = None
    for i in range(a, b):
        T = sc.T_wv(i); best = None
        for v in range(8):
            p = (Pw - T[v, :3, 3]) @ T[v, :3, :3]
            if p[2] < .05: continue
            x, y = p[0] / p[2] * sc.K[v][0, 0] + sc.K[v][0, 2], p[1] / p[2] * sc.K[v][1, 1] + sc.K[v][1, 2]; u, w = round(x), round(y); r = np.linalg.norm(p)
            if 0 <= u < W and 0 <= w < H and V[v, w, u] and abs(G[i, v, w, u] - r) < .03 + .02 * r and (best is None or p[2] / r > best[0]): best = (p[2] / r, v, x, y)
        if best:
            q, v, x, y = best; ray = np.array([(x - sc.K[v][0, 2]) / sc.K[v][0, 0], (y - sc.K[v][1, 2]) / sc.K[v][1, 1], 1.]); n = np.linalg.norm(ray); new = float(sc.t[i]) - float(st.d["last"][0]) > 2.; st.step(i0, float(sc.t[i]), tt(T[v, :3, 3]), tt(T[v, :3, :3] @ ray / n), tt(D[i, v, round(y), round(x)] * S[i, v] * n), tt(q), tt(sc.K[v][0, 0]), sc.floor_z(i)); err = 100 * float(np.linalg.norm(st.pos(i0)[0].cpu().numpy() - Pw))
            if new: e0 = err
        if st.d["last"][0] < -1e8: out.append(dict(seen=None, status="none", votes=0, err=None, e0=None)); continue
        two, dec, win = (float(st.d[k][0]) for k in ("two", "dec", "win")); out.append(dict(seen=best and best[1:], status="floor" if dec and win else "range" if dec else "pending" if two else "single", votes=int(st.d["votes"][0]), err=err, e0=e0, new=bool(best) and new))
    return out
if __name__ == "__main__":
    for tag in sys.argv[1].split(","):
        sc = Scene(tag); q = np.load(sc.out / "sections.npz"); n = len(sc.keys)
        for k in range(len(q["C"])):
            f = follow(sc, np.r_[q["C"][k], q["z"][k]], 0, n); el = [i for i in range(n) if q["elig"][i, k] and q["clr"][i, k] < 3]
            if len(el) < 10: continue
            c = {}; [c.__setitem__(f[i]["status"], c.get(f[i]["status"], 0) + 1) for i in el]; e = [f[i]["err"] for i in el if f[i]["err"] is not None]; print(tag, k, "frames", el[0], el[-1], len(el), c, "err med", round(float(np.median(e)), 1) if e else None)
