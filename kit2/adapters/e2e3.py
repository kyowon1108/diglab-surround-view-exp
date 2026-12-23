"""E2 / E3 with the untouched kit functions. usage: e2e3.py SCENE KIND RADII   KIND = fix (fixed scale) | sys (Dec-9 scale) | mem (latent tracker, fixed scale)
Only speed is changed: tracker IDs that never touch a reference mark at any radius cannot enter an E2/E3 table (the kit scores the ID attached to a
mark at its first instant), so they are dropped from obs.csv and links.csv together before study.py e3. Equality with the unfiltered run is checked on S03/S04."""
from lib import *
import shutil, subprocess
tag, kind, radii = sys.argv[1], sys.argv[2], sys.argv[3].split(","); D = WORK / tag; src = D / f"data_{kind}"; py = sys.executable; t0 = time.time()
if kind == "mem" and not src.exists():
    subprocess.run(["cp", "-al", str(D / "data_fix"), str(src)], check=True); (src / "tracks.csv").unlink(); shutil.copyfile(OTF / f"diglab_e3/mem_data/{tag}/tracks.csv", src / "tracks.csv")
def rd(p): return list(csv.DictReader(open(p, encoding="utf-8-sig")))
def wr(p, r):
    with open(p, "w", newline="", encoding="utf-8-sig") as f: w = csv.DictWriter(f, list(r[0])); w.writeheader(); w.writerows(r)
P = []
for r in radii: shutil.rmtree(D / f"in_{kind}_r{r}", ignore_errors=True); P.append(subprocess.Popen([py, str(KIT / "bridge.py"), "--input", str(src), "--out", str(D / f"in_{kind}_r{r}"), "--radius", r]))
assert all(p.wait() == 0 for p in P); L = {r: rd(D / f"in_{kind}_r{r}/links.csv") for r in radii}; keep = {x["track"] for l in L.values() for x in l if x["ref"] != "-"}; P = []
for r in radii:
    d = D / f"in_{kind}_r{r}"; o = rd(d / "obs.csv"); a = len(o); wr(d / "obs.csv", [x for x in o if x["track"] in keep]); wr(d / "links.csv", [x for x in L[r] if x["track"] in keep]); del o
    out = D / f"e3_{kind}_r{r}"; shutil.rmtree(out, ignore_errors=True); P.append(subprocess.Popen([py, str(KIT / "study.py"), "e3", "--input", str(d), "--out", str(out)], stdout=subprocess.DEVNULL))
assert all(p.wait() == 0 for p in P); print(tag, kind, radii, "observations", a, "IDs kept", len(keep), round(time.time() - t0, 1), "s")
ref = OTF / ("diglab_e3/mem_runs" if kind == "mem" else "diglab_e3/e3_runs") / tag / "association.csv"
if "2" in radii and kind != "sys" and ref.exists(): print("  E2 table equal to the one submitted on 12-22:", sorted(map(str, rd(ref))) == sorted(map(str, rd(D / f"e3_{kind}_r2/association.csv"))))
