"""Windows that contain first sight, re-observation and correction (or its absence) of a line, with the line quality inside the same 10 s."""
from lib import *
from point import follow
for tag in sys.argv[1].split(","):
    sc = Scene(tag); q = np.load(sc.out / "sections.npz"); n = len(sc.keys); s = {}
    for r in csv.DictReader(open(sc.out / "sec.csv")):
        o = [float(x) for x in r["offsets"].split("|") if x]; s[int(r["sec"]), r["method"], int(r["i"])] = 3 if not o else 2 if max(o) - min(o) >= 10 else 0 if abs(min(o, key=abs)) < 5 else 1
    for k in range(len(q["C"])):
        f = follow(sc, np.r_[q["C"][k], q["z"][k]], 0, n); first = next((i for i, e in enumerate(f) if e["seen"]), None)
        if first is None: continue
        dec = next((i for i, e in enumerate(f) if i >= first and e["status"] in ("floor", "range")), None); v1 = next((i for i, e in enumerate(f) if i >= first and e["votes"] >= 1), None); a = min(max(0, first - 4), n - 60); c = lambda m: "/".join(str(sum(s.get((k, m, i)) == j for i in range(a, a + 60))) for j in range(4)); print(tag, k, "first", first, "vote1", v1, "decide", dec, f"err {f[first]['err']:.0f}", "win", a, "clr", round(float(q["clr"][a:a + 60, k].min()), 1), "ok/off/dup/miss A", c("A"), "Ca", c("Ca"), "Ci", c("Ci"))
