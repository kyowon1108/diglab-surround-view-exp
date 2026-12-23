"""Rows for the professor's REPORT.md template (kit 2.0), computed from the kit's own detail.csv / association_detail.csv / funnel rows."""
from lib import *
rd = lambda p: list(csv.DictReader(open(p, encoding="utf-8-sig"))); TG = ("S03", "S04", "S05", "S06"); K = {"floor": "바닥 선", "other": "바닥 선", "low": "낮은 경계", "upper": "높은 물체"}
print("## E2, LK, radius 2 px: scene | horizon | n / eligible | first miss | success / clean | wrong / updates")
def e2(rows): s = lambda k: sum(int(float(r[k] or 0)) for r in rows); n = len(rows); return f"{n} / {s('possible')} | {s('first_miss')} ({100*s('first_miss')/n:.1f}%) | {s('success')} / {s('clean_success')} | {s('wrong_n')} / {s('followed_n')} ({100*s('wrong_n')/max(s('followed_n'),1):.1f}%)"
AS = {t: rd(WORK / t / "e3_fix_r2/association_detail.csv") for t in TG}
for t in TG:
    for h in (.5, 1, 2): print(f"| {t} | {h} | " + e2([r for r in AS[t] if float(r["horizon"]) == h]) + " |")
print("by kind, 4 scenes, 2 s")
for k in ("바닥 선", "낮은 경계", "높은 물체"): print(f"| {k} | " + e2([r for t in TG for r in AS[t] if float(r["horizon"]) == 2 and K[r["kind"]] == k]) + " |")
print("0-2 m only, 4 scenes, 2 s | " + e2([r for t in TG for r in AS[t] if float(r["horizon"]) == 2 and r["band"] == "0-2"]))
print("## E3 ideal all_cam 2 s 0-2 m: common = marks shown by all six methods"); D = {t: rd(WORK / t / "e3_fix_r2/detail.csv") for t in TG}; ME = ("A", "B", "F", "C", "C_no_gate", "C_one")
for nm, tags in (("flat S03-S05", TG[:3]), ("slope S06", TG[3:])):
    for band in ("0-2", "2-5"):
        P = {}
        for t in tags:
            for r in D[t]:
                if float(r["horizon"]) == 2 and r["band"] == band and ((r["mode"] == "ideal" and r["scope"] == "all_cam") or r["mode"] == "original"): P.setdefault((t, r["ref"]), {})[r["method"]] = r
        com = [v for v in P.values() if all(not int(v[m]["missing"]) for m in ME)]; bc = [v for v in P.values() if not int(v["B"]["missing"]) and not int(v["C"]["missing"])]
        g = lambda m, S: np.percentile([abs(float(v[m]["gap_cm"])) for v in S], 95) if S else float("nan")
        for m in ME: fx = [float(v[m]["first_fix_s"]) for v in P.values() if v[m]["first_fix_s"]]; print(f"| {nm} {band} | {m} | {len(com)} / {len(P)} | {g(m, com):.1f} | {100*np.mean([int(v[m]['over10']) for v in com]) if com else float('nan'):.1f}% | {100*np.mean([int(v[m]['missing']) for v in P.values()]):.1f}% | {len(fx)} / {np.median(fx) if fx else float('nan'):.2f} |")
        print(f"   B->C on {len(bc)} marks both show: {g('B', bc):.1f} -> {g('C', bc):.1f} cm, gain {100*(1-g('C',bc)/g('B',bc)):.1f}%")
print("## funnel C ideal all_cam: kind / horizon | n | two | votes2 | decided | improved | both_bad | pending | wrong | no_pair | missing")
def fn(R): s = lambda f: sum(1 for r in R if f(r)); i = lambda r, k: int(float(r[k] or 0)); return " | ".join(str(x) for x in (len(R), s(lambda r: i(r, "two")), s(lambda r: i(r, "two") and i(r, "votes") >= 2), s(lambda r: i(r, "accepted")), s(lambda r: i(r, "accepted") and i(r, "improved")), *(s(lambda r, k=k: r["failure"] == k) for k in ("both_bad", "pending", "wrong_choice", "no_pair", "missing"))))
C = {t: [r for r in D[t] if r["mode"] == "ideal" and r["scope"] == "all_cam" and r["method"] == "C"] for t in TG}
for nm, tags in (("평지", TG[:3]), ("경사로", TG[3:])):
    for k in ("바닥 선", "낮은 경계", "높은 물체"): print(f"| {nm} {k}, 2초 | " + fn([r for t in tags for r in C[t] if float(r["horizon"]) == 2 and K[r["kind"]] == k]) + " |")
    for h in (.5, 1, 2): print(f"| {nm} 전체, {h}초 | " + fn([r for t in tags for r in C[t] if float(r["horizon"]) == h]) + " |")
print("## auto, 0-2 m, 2 s: C measured", {t: f"{sum(1 for r in D[t] if r['mode']=='auto' and r['scope']=='all_cam' and r['method']=='C' and r['band']=='0-2' and float(r['horizon'])==2 and not int(r['missing']))}/{sum(1 for r in D[t] if r['mode']=='auto' and r['scope']=='all_cam' and r['method']=='C' and r['band']=='0-2' and float(r['horizon'])==2)}" for t in TG})
print("censored files", [str(p.relative_to(WORK)) for t in TG for p in (WORK / t).glob("e3_fix_r2/censored.csv")])
s = {}
for r in csv.DictReader(open(WORK / "S05/sec.csv")):
    o = [float(x) for x in r["offsets"].split("|") if x]; s[int(r["sec"]), r["method"], int(r["i"])] = 3 if not o else 2 if max(o) - min(o) >= 10 else 0 if abs(min(o, key=abs)) < 5 else 1
print("S05 line 14, states per frame 40-160 (0 ok,1 off,2 dup,3 miss)"); [print(m, "".join(str(s.get((14, m, i), "-")) for i in range(40, 160))) for m in ("A", "Ca", "Ci")]
print("## E2 pooled over 4 drives, 2 s, by distance / start / motion"); ALL = [r for t in TG for r in AS[t] if float(r["horizon"]) == 2]
for key in ("band", "start_group", "motion"):
    for g in sorted({r[key] for r in ALL}): print(f"| {key} {g} | " + e2([r for r in ALL if r[key] == g]) + " |")
print("## hindsight best candidate, ideal all_cam 0-2 m 2 s (marks with two candidates)")
for t in TG:
    for r in rd(WORK / t / "e3_fix_r2/candidate_check.csv"):
        if r["mode"] == "ideal" and r["scope"] == "all_cam" and r["band"] == "0-2" and float(r["horizon"]) == 2: print(t, {k: r[k][:6] for k in ("n", "two_n", "common", "b_gap_p95_cm", "best_gap_p95_cm", "c_gap_p95_cm", "b_point_p95_cm", "best_point_p95_cm", "c_point_p95_cm")})
two = [r for t in TG for r in C[t] if float(r["horizon"]) == 2 and int(r["two"]) and r["band"] in ("0-2", "2-5", "5+")]; print("all two-candidate marks", len(two), "best<=10cm", sum(float(r["best_cm"]) <= 10 for r in two), "C<=10cm", sum(float(r["error_cm"]) <= 10 for r in two))
for nm, tags in (("flat", TG[:3]), ("slope", TG[3:])): w = [r for t in tags for r in C[t] if float(r["horizon"]) == 2 and int(r["two"])]; print(nm, len(w), "best<=10cm", sum(float(r["best_cm"]) <= 10 for r in w), "C<=10cm", sum(float(r["error_cm"]) <= 10 for r in w))
