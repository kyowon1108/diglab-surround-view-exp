"""Write the kit's sections.csv / coverage.csv (/ timing.csv) and score them with the untouched `study.py maps`."""
from lib import *
import shutil, subprocess
SETS = {"E1": (("PRED", "PRED"), ("REF", "REF")), "E4i": (("A", "A"), ("Bi", "B"), ("Ci", "C")), "E4a": (("A", "A"), ("Ba", "B"), ("Ca", "C")), "E4f": (("F", "F"), ("REF", "REF"))}
def one(tag, name, near):
    D = WORK / tag; sc = Scene(tag); d = D / f"maps_{name}_{'0-2' if near else 'all'}"; o = D / f"{d.name}_out"; [shutil.rmtree(x, ignore_errors=True) for x in (d, o)]; d.mkdir(); mm = dict(SETS[name]); s = [r for r in csv.DictReader(open(D / "sec.csv")) if r["method"] in mm and (not near or float(r["clr"]) < 2)]; c = [r for r in csv.DictReader(open(D / "cov.csv")) if r["method"] in mm]; dt = 1 / 6
    shutil.copyfile(D / "data_fix/config.json", d / "config.json"); k = ("valid_near", "roi_near") if near else ("valid", "roi")
    with open(d / "sections.csv", "w", newline="") as f: w = csv.writer(f); w.writerow(["scene", "t", "track", "method", "dt_s", "offsets_cm"]); [w.writerow([tag, sc.t[int(r["i"])], f"s{int(r['sec']):02d}", mm[r["method"]], round(dt, 6), r["offsets"]]) for r in s]
    with open(d / "coverage.csv", "w", newline="") as f: w = csv.writer(f); w.writerow(["scene", "t", "method", "valid_px", "roi_px"]); [w.writerow([tag, sc.t[int(r["i"])], mm[r["method"]], r[k[0]], r[k[1]]]) for r in c]
    tm = D / "timing.csv"
    if name == "E4a" and tm.exists(): shutil.copyfile(tm, d / "timing.csv")
    subprocess.run([sys.executable, str(KIT / "study.py"), "maps", "--input", str(d), "--out", str(o)], check=True, stdout=subprocess.DEVNULL)
    M = {r["method"]: r for r in csv.DictReader(open(o / "map_summary.csv", encoding="utf-8-sig"))}; A = {r["method"]: r for r in csv.DictReader(open(o / "area.csv", encoding="utf-8-sig"))}
    for m in mm.values():
        e = np.array([min(abs(float(x)) for x in r["offsets"].split("|")) for r in s if mm[r["method"]] == m and r["offsets"]]); n = sum(mm[r["method"]] == m for r in s); print(f"{tag} {name:3s} {'0-2' if near else 'all'} {m:4s} sections {len({r['sec'] for r in s}):3d} section-frames {n:5d} dup {float(M[m]['duplicate_pct']):5.1f} miss {float(M[m]['missing_pct']):5.1f} offset med/p95 {np.median(e):5.1f}/{np.percentile(e, 95):5.1f} area {float(A[m]['area_pct']):5.1f}")
if __name__ == "__main__":
    for tag in sys.argv[1].split(","):
        for name in SETS:
            for near in (True, False): one(tag, name, near)
