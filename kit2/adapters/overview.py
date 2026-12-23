"""Still figures. fig1: E1 depth swap (full map and one zoomed line per drive). fig2: E4 maps of four drives."""
from draw import *
def pick(tag):
    """Zoom line for fig1: the 0-2 m line that is double most often with PRED; frame in the middle of those moments."""
    g = {}
    for r in csv.DictReader(open(WORK / tag / "sec.csv")):
        o = [float(x) for x in r["offsets"].split("|") if x]
        if r["method"] == "PRED" and float(r["clr"]) < 2 and len(o) > 1 and max(o) - min(o) >= 10: g.setdefault(int(r["sec"]), []).append(int(r["i"]))
    k = max(g, key=lambda s: len(g[s])); return k, g[k][len(g[k]) // 2]
LAB = {"S03": "기둥 옆 후진", "S04": "평행 주차", "S05": "전후진 전환", "S06": "8% 경사로"}; P, L = 296, 120
def sheet(cols, heads, rows, fn):
    J = Image.new("RGB", (L + len(cols) * (P + 8), 40 + len(rows) * (P + 8)), (255, 255, 255)); d = ImageDraw.Draw(J); [d.text((L + c * (P + 8) + P / 2, 20), h, font=fnt(18, True), fill=(25, 28, 33), anchor="mm") for c, h in enumerate(heads)]
    for r, (tag, i, *x) in enumerate(rows):
        y = 40 + r * (P + 8); d.text((10, y + P / 2 - 34), tag, font=fnt(20, True), fill=(25, 28, 33)); d.text((10, y + P / 2 - 6), LAB[tag], font=fnt(15), fill=(25, 28, 33)); d.text((10, y + P / 2 + 16), f"t = {float(Scene(tag).t[i]):.1f} s", font=fnt(15), fill=(25, 28, 33))
        for c in range(len(cols)): J.paste(cols[c](tag, i, *x), (L + c * (P + 8), y))
    J.save(WORK / fn)
bev = lambda tag, m, i: np.load(WORK / tag / f"bev_{m}.npy", mmap_mode="r")[i]
def Z(m):
    def f(tag, i, k): sc = Scene(tag); q = np.load(sc.out / "sections.npz"); T = sc.T_w_bc(i); n_, t_, _ = orient(T, q["n"][k], q["t"][k]); return zoom(bev(tag, m, i), T, q["C"][k], n_, t_, P)
    return f
def Mf(m):
    def f(tag, i, k):
        im = carmap(bev(tag, m, i), P); sc = Scene(tag); q = np.load(sc.out / "sections.npz"); T = sc.T_w_bc(i); w = np.array([[1, 1], [1, -1], [-1, -1], [-1, 1]]) * 1.6; p = (q["C"][k] + w[:, :1] * q["n"][k] + w[:, 1:] * q["t"][k] - T[:2, 3]) @ T[:2, :2]; pts = [((-y + 6) / 12 * P, (-x + 6) / 12 * P) for x, y in p]; ImageDraw.Draw(im).line(pts + [pts[0]], fill=(90, 255, 120), width=2); return im
    return f
R = []
for tag in ("S03", "S04", "S05", "S06"): k, i = pick(tag); R.append((tag, i, k)); print(tag, "line", k, "frame", i)
sheet([Mf("PRED"), Mf("REF"), Z("PRED"), Z("REF")], [NAME["PRED"], NAME["REF"], "PRED 확대", "REF 확대"], R, "fig1_e1_depth_swap.png")
sheet([(lambda m: lambda tag, i: carmap(bev(tag, m, i), P))(m) for m in ("A", "Bi", "Ca", "Ci", "F", "REF")], [NAME[m] for m in ("A", "Bi", "Ca", "Ci", "F", "REF")], [("S03", 108), ("S04", 58), ("S05", 110), ("S06", 88)], "fig2_e4_maps.png")
