"""E3 p95 at 0-2 m with the two depth scales, on marks shown by A, B, F and C under both scales: how much of the A-to-C gap is the scale?"""
from lib import *
rd = lambda p: list(csv.DictReader(open(p, encoding="utf-8-sig")))
for nm, tags in (("flat S03-S05", ("S03", "S04", "S05")), ("slope S06", ("S06",))):
    P = {}
    for kind in ("fix", "sys"):
        for t in tags:
            for r in rd(WORK / t / f"e3_{kind}_r2/detail.csv"):
                if float(r["horizon"]) == 2 and r["band"] == "0-2" and ((r["mode"] == "ideal" and r["scope"] == "all_cam") or r["mode"] == "original"): P.setdefault((t, r["ref"]), {})[kind, r["method"]] = r
    ok = [v for v in P.values() if all(not int(v[k, m]["missing"]) for k in ("fix", "sys") for m in "ABFC")]
    for kind in ("fix", "sys"): print(nm, kind, "marks", len(ok), {m: round(float(np.percentile([abs(float(v[kind, m]["gap_cm"])) for v in ok], 95)), 1) for m in "ABFC"}, "median", {m: round(float(np.median([abs(float(v[kind, m]["gap_cm"])) for v in ok])), 1) for m in "ABFC"})
    big = sorted(ok, key=lambda v: -abs(float(v["fix", "C"]["gap_cm"])))[:4]; print("   largest C errors", [(v["fix", "C"]["kind"], v["fix", "C"]["failure"], round(abs(float(v["fix", "C"]["gap_cm"])), 1), "A", round(abs(float(v["fix", "A"]["gap_cm"])), 1)) for v in big])
