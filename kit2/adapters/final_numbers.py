"""Every number quoted in REPORT.md, computed from the CSVs. Clean = exactly one line, within 5 cm of the truth."""
from lib import *
rd = lambda p: list(csv.DictReader(open(p, encoding="utf-8-sig"))); TG = ("S03", "S04", "S05", "S06"); rng = np.random.default_rng(0)
Q = {}
for t in TG:
    for r in rd(WORK / t / "sec.csv"):
        o = [float(x) for x in r["offsets"].split("|") if x]; Q.setdefault((t, r["method"]), []).append((t + r["sec"], len(o) > 0 and max(o) - min(o) >= 10, not o, len(o) > 0 and max(o) - min(o) < 10 and abs(min(o, key=abs)) < 5, abs(min(o, key=abs)) if o else np.nan, float(r["clr"]) < 2))
def show(tags, near=True):
    for m in ("A", "PRED", "REF", "F", "Bi", "Ci", "Ba", "Ca"):
        x = [r for t in tags for r in Q[t, m] if r[5] or not near]; a = np.array([[r[1], r[2], r[3]] for r in x], float); e = np.array([r[4] for r in x]); s = np.array([r[0] for r in x]); u = np.unique(s); by = [np.nonzero(s == k)[0] for k in u]; bs = [a[np.concatenate([by[j] for j in rng.integers(0, len(u), len(u))]), 2].mean() * 100 for _ in range(1000)]; print(f"  {'+'.join(tags):12s} {'0-2m' if near else 'all'} {m:5s} lines {len(u):3d} obs {len(x):5d} dup {100*a[:,0].mean():5.1f} miss {100*a[:,1].mean():5.1f} clean {100*a[:,2].mean():5.1f} [{np.percentile(bs,2.5):.0f},{np.percentile(bs,97.5):.0f}] offset med {np.nanmedian(e):.1f} p95 {np.nanpercentile(e,95):.1f}")
print("# map sections"); [show([t]) for t in TG]; show(["S04", "S05", "S06"]); show(list(TG))
print("# E3 pooled over scenes, 2 s, 0-5 m, marks where A, B and C all exist (ideal links)")
for kind in ("fix", "sys"):
    P = {}
    for t in TG:
        for x in rd(WORK / t / f"e3_{kind}_r2/detail.csv"):
            if float(x["horizon"]) == 2 and x["scope"] in ("all_cam", "native") and x["mode"] in ("ideal", "original") and x["band"] in ("0-2", "2-5"): P.setdefault((t, x["ref"]), {"kind": "floor" if x["kind"] in ("floor", "other") else x["kind"]})[x["method"]] = x
    for kd in ("floor", "low", "upper"):
        a = [v for v in P.values() if v["kind"] == kd]; ok = [v for v in a if all(not int(v[m]["missing"]) for m in "ABC")]; f = lambda m, c: np.array([abs(float(v[m][c])) for v in ok]); print(f"  {kind} {kd:5s} marks {len(a)} shown A/B/C/F", [sum(not int(v[m]['missing']) for v in a) for m in "ABCF"], f"common {len(ok)}", " ".join(f"{m}: within10 {int((f(m,'error_cm')<=10).sum())} med {np.median(f(m,'error_cm')):.1f} gap_p95 {np.percentile(f(m,'gap_cm'),95):.1f} |" for m in "ABC") if ok else "")
print("# funnel by kind, fixed scale, 2 s, ideal, all_cam, C")
for tags in (("S03", "S04", "S05"), ("S06",)):
    c = {}
    for t in tags:
        for x in rd(WORK / t / "e3_fix_r2/funnel.csv"):
            if x["split"] == "kind" and x["mode"] == "ideal" and x["scope"] == "all_cam" and x["method"] == "C" and float(x["horizon"]) == 2:
                d = c.setdefault(x["subgroup"], {}); [d.__setitem__(k, d.get(k, 0) + int(float(x[k] or 0))) for k in ("n", "two_n", "two_votes_n", "decided_n", "selected_improved_n", "missing", "no_pair", "both_bad", "pending", "wrong_choice", "within10")]
    print(" ", tags, json.dumps(c))
print("# B -> C gap p95 gain, ideal all_cam 0-2 m 2 s")
for kind in ("fix", "sys"):
    for t in TG:
        for x in rd(WORK / t / f"e3_{kind}_r2/contrasts.csv"):
            if x["band"] == "0-2" and float(x["horizon"]) == 2 and x["right"] == "ideal/all_cam/C" and x["left"] in ("ideal/all_cam/B", "original/native/A"): print(" ", kind, t, x["left"], "common", x["common"], x["left_p95_cm"][:6], "->", x["right_p95_cm"][:6], "gain", x["gain_pct"][:6])
            if x["band"] == "0-2" and float(x["horizon"]) == 2 and x["left"] == "original/native/A" and x["right"] in ("ideal/all_cam/C",): pass
