"""Kit E1 depth tables (export_depth.view -> study.py depth) for the scenes that had none, same summary as the 12-22 report (median over views of the per-view p95)."""
from lib import *
import shutil, subprocess
from export_depth import view as ev, write_frame
from concurrent.futures import ThreadPoolExecutor
sc = Scene(sys.argv[1]); D = np.load(sc.out / "depth.npy", mmap_mode="r"); V = make_pre(sc).pinhole_valid.cpu().numpy(); d = sc.out / "e1_depth_in"; o = sc.out / "e1_depth_out"; [shutil.rmtree(x, ignore_errors=True) for x in (d, o)]; (d / "depth").mkdir(parents=True)
def one(i): g = sc.gt_fish(i); write_frame(d / f"depth/{i:04d}.npz", [CAMS[c][1] for c in sc.cam], [ev(D[i, v], SCALE, sc.K[v], sc.T_bc_view[v], g[sc.cam[v]], sc.mg[v][0], sc.mg[v][1], V[v] & sc.mg[v][2], L_M, W_M) for v in range(8)])
with ThreadPoolExecutor(6) as ex: list(ex.map(one, range(len(sc.keys))))
subprocess.run([sys.executable, str(KIT / "study.py"), "depth", "--input", str(d), "--out", str(o)], check=True, stdout=subprocess.DEVNULL); shutil.rmtree(d); shutil.rmtree(o / "swap"); g = {}
for r in csv.DictReader(open(o / "depth_by_view.csv", encoding="utf-8-sig")): g.setdefault((r["band"], r["region"]), []).append((float(r["p95_cm"]), float(r["median_cm"]), int(r["eligible"]), int(r["paired"])))
print(sc.tag, {f"{k[0]}_{k[1]}": dict(p95=round(float(np.median([x[0] for x in v])), 1), med=round(float(np.median([x[1] for x in v])), 1), miss=round(100 * (1 - sum(x[3] for x in v) / sum(x[2] for x in v)), 2)) for k, v in sorted(g.items())})
