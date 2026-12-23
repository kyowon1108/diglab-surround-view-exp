"""List candidate 10 s windows for the E4 videos: per section, how A / B / C (automatic and ground-truth links) look over time."""
from lib import *
for tag in sys.argv[1].split(","):
    R = list(csv.DictReader(open(WORK / tag / "sec.csv"))); q = np.load(WORK / tag / "sections.npz"); g = {}
    for r in R:
        o = [float(x) for x in r["offsets"].split("|") if x]; s = "miss" if not o else "dup" if max(o) - min(o) >= 10 else "ok" if abs(o[0]) < 5 and len(o) == 1 else "off"; g.setdefault((int(r["sec"]), r["method"]), {})[int(r["i"])] = s
    for k in sorted({a for a, _ in g}):
        fr = sorted(g[k, "A"]); near = [i for i in fr if q["clr"][i, k] < 3.0]
        if len(near) < 6: continue
        c = lambda m: "/".join(str(sum(g[k, m][i] == s for i in near)) for s in ("ok", "off", "dup", "miss")); print(tag, f"sec {k:2d} xy {q['C'][k].round(1)} frames {near[0]}-{near[-1]} n {len(near)} ok/off/dup/miss  A {c('A')}  Ba {c('Ba')}  Ca {c('Ca')}  Bi {c('Bi')}  Ci {c('Ci')}")
