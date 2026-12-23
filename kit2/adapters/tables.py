"""Collect the E2 / E3 numbers for the report from the kit's own CSVs."""
from lib import *
rd = lambda p: list(csv.DictReader(open(p, encoding="utf-8-sig"))); f = lambda x, n=1: "-" if x in ("", None) else f"{float(x):.{n}f}"
print("## E2 radius sensitivity (all distances pooled, 2 s)")
for kind, tags in (("fix", ("S03", "S04", "S05", "S06")), ("mem", ("S03", "S04"))):
    for t in tags:
        for r in "123":
            p = WORK / t / f"e3_{kind}_r{r}/association.csv"
            if not p.exists(): continue
            a = {}
            for x in rd(p):
                if x["split"] == "pooled" and float(x["horizon"]) == 2:
                    for k in ("n", "eligible", "first_miss_n", "success_n", "clean_n", "cross_n", "wrong_updates", "updates"): a[k] = a.get(k, 0) + int(float(x[k] or 0))
            print(f"{'LK ' if kind=='fix' else 'latent'} {t} r={r}px  n {a['n']} eligible {a['eligible']} first-miss {a['first_miss_n']} ({100*a['first_miss_n']/a['n']:.1f}%) success {a['success_n']} clean {a['clean_n']} cross {a['cross_n']} wrong {a['wrong_updates']}/{a['updates']} ({100*a['wrong_updates']/max(a['updates'],1):.1f}%)")
print("## E2 by kind, r=2, 2 s, LK"); 
for t in ("S03", "S04", "S05", "S06"):
    b = {}
    for x in rd(WORK / t / "e3_fix_r2/association.csv"):
        if x["split"] == "kind" and float(x["horizon"]) == 2:
            c = b.setdefault(x["subgroup"], [0, 0, 0, 0]); [c.__setitem__(i, c[i] + int(float(x[k] or 0))) for i, k in enumerate(("n", "first_miss_n", "eligible", "success_n"))]
    print(t, {k: dict(zip(("n", "first_miss", "eligible", "success"), v)) for k, v in b.items()})
for kind in ("fix", "sys"):
    print(f"## E3 0-2 m, 2 s, all_cam, scale={kind}")
    for t in ("S03", "S04", "S05", "S06"):
        p = WORK / t / f"e3_{kind}_r2/scores.csv"
        if not p.exists(): continue
        for x in rd(p):
            if x["split"] == "pooled" and x["band"] == "0-2" and float(x["horizon"]) == 2 and x["scope"] in ("all_cam", "native"): print(t, f"{x['mode']:8s} {x['method']:9s} n {x['n']:>3s} measured {x['measured']:>3s} miss {f(x['miss_pct'])} gap_p95 {f(x['gap_p95_cm'])} point_p95 {f(x['point_p95_cm'])} over10 {f(x['over10_pct'])} fix_n {x['fix_n']} t {f(x['fix_median_s'],2)}")
    print(f"## A vs B/C/F on common marks, all distances, scale={kind}, 2 s")
    for t in ("S03", "S04", "S05", "S06"):
        p = WORK / t / f"e3_{kind}_r2/detail.csv"
        if not p.exists(): continue
        d = [x for x in rd(p) if float(x["horizon"]) == 2 and x["scope"] in ("all_cam", "native")]
        for bn, bs in (("0-2", ("0-2",)), ("0-5", ("0-2", "2-5"))):
            for kd in ("all", "floor", "low", "upper"):
                g = {}
                for x in d:
                    if x["band"] in bs and (kd == "all" or x["kind"] == kd) and x["mode"] in ("ideal", "original"): g.setdefault(x["method"], {})[x["ref"]] = x
                if not g: continue
                n = len(next(iter(g.values()))); ok = [k for k in g["B"] if all(m in g and not int(g[m][k]["missing"]) for m in "ABC")]; e = lambda m, c: np.array([abs(float(g[m][k][c])) for k in ok]); line = " ".join(f"{m}: gap p50 {np.median(e(m,'gap_cm')):.1f} p95 {np.percentile(e(m,'gap_cm'),95):.1f} pt50 {np.median(e(m,'error_cm')):.1f} in10 {int((e(m,'error_cm')<=10).sum())} |" for m in "ABC") if ok else "-"
                print(t, bn, f"{kd:5s} n {n:3d} A-missing {sum(int(x['missing']) for x in g['A'].values()):3d} common {len(ok):3d} | {line}")
print("## funnel ideal all_cam 2 s, all distances, scale fix / sys")
for kind in ("fix", "sys"):
    for t in ("S03", "S04", "S05", "S06"):
        p = WORK / t / f"e3_{kind}_r2/funnel.csv"
        if not p.exists(): continue
        for h in (.5, 1., 2.):
            c = {}
            for x in rd(p):
                if x["split"] == "pooled" and x["mode"] == "ideal" and x["scope"] == "all_cam" and x["method"] == "C" and float(x["horizon"]) == h:
                    for k in ("n", "two_n", "two_votes_n", "decided_n", "selected_improved_n", "missing", "no_pair", "both_bad", "pending", "wrong_choice", "within10"): c[k] = c.get(k, 0) + int(float(x[k] or 0))
            print(kind, t, h, c)
