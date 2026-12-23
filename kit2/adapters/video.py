"""E4 clips, 60 frames at 6 Hz = 10 s real time: zoomed maps around one fixed line, camera input, and the drawn line position against t."""
from draw import *
from point import follow
import shutil
CASES = {"success": ("S05", 14, 94), "fail1": ("S06", 9, 62), "fail2": ("S04", 8, 10), "fail3": ("S05", 26, 97)}
name = sys.argv[1]; tag, k, a = CASES[name]; b = a + 60; sc = Scene(tag); q = np.load(sc.out / "sections.npz"); c, nr, tg, z = q["C"][k], q["n"][k], q["t"][k], float(q["z"][k]); full = follow(sc, np.r_[c, z], 0, b); out = sc.out / f"vid_{name}"; shutil.rmtree(out, ignore_errors=True); out.mkdir(); ME = ("A", "Ca", "Ci", "REF"); nr, tg, sg = orient(sc.T_w_bc(a), nr, tg); BV = {m: np.load(sc.out / f"bev_{m}.npy", mmap_mode="r") for m in ME}; CR = np.load(sc.out / "crops.npy", mmap_mode="r"); sec = {}
for r in csv.DictReader(open(sc.out / "sec.csv")):
    if int(r["sec"]) == k: sec[r["method"], int(r["i"])] = [sg * float(x) for x in r["offsets"].split("|") if x]
ev = []; pv, ps = 0, None                         # (frame, event, camera) under ground-truth links
for i, e in enumerate(full):
    cam = CAMK[sc.cam[e["seen"][0]]] if e["seen"] else None
    if e.get("new"): ev.append((i, "초기화" if ev else "첫 관측", cam)); pv = 0
    if e["votes"] == 1 and pv == 0: ev.append((i, "재관측", cam))
    if ps == "pending" and e["status"] in ("floor", "range"): ev.append((i, "위치 수정", cam))
    pv, ps = e["votes"], e["status"]
X0, Y0, GW, GH = 420, 420, 836, 200; tx = lambda i: X0 + (i - a + .5) / 60 * GW; oy = lambda o: Y0 + GH / 2 - o / 50 * (GH / 2 - 8); last = None; t = lambda i: float(sc.t[i])
for i in range(a, b):
    J = Image.new("RGB", (1280, 680), BG); d = ImageDraw.Draw(J); T = sc.T_w_bc(i); e = full[i]; d.text((1256, 16), f"{tag}   t = {t(i):.1f} s", font=fnt(20, True), fill=INK, anchor="ra")
    for n, m in enumerate(ME):
        x = 24 + n * 312; J.paste(zoom(BV[m][i], T, c, nr, tg), (x, 72)); d.rectangle((x - 1, 71, x + 296, 368), outline=COL[m], width=2); d.text((x, 45), NAME[m], font=fnt(18, True), fill=COL[m]); o = sec.get((m, i)); d.text((x, 374), "" if o is None else "누락" if not o else f"이중 {max(o) - min(o):.0f} cm" if max(o) - min(o) >= 10 else f"{'정상' if abs(min(o, key=abs)) < 5 else '이탈'} {abs(min(o, key=abs)):.0f} cm", font=fnt(17), fill=INK)
    if e["seen"]: last = e["seen"]
    if last: v, x, y = last; g = bright(CR[i, v], 1.2); dc = ImageDraw.Draw(g); e["seen"] and dc.ellipse((x - 9, y - 9, x + 9, y + 9), outline=(90, 255, 120), width=3); J.paste(g.resize((320, 240)), (24, 420)); d.text((24, 398), f"입력: {CAMK[sc.cam[v]]} 카메라", font=fnt(15), fill=DIM)
    d.rectangle((X0, Y0, X0 + GW, Y0 + GH), outline=(80, 86, 94)); d.text((X0, 398), "선이 그려진 위치 (cm, 0 = 정답, + = 오른쪽)", font=fnt(15), fill=DIM)
    for o in (-40, -20, 0, 20, 40): d.line((X0, oy(o), X0 + GW, oy(o)), fill=(90, 255, 120) if o == 0 else (44, 48, 54)); d.text((X0 - 6, oy(o)), f"{o:+d}" if o else "0", font=fnt(13), fill=(90, 255, 120) if o == 0 else DIM, anchor="rm")
    for s in range(math.ceil(t(a)), int(t(b - 1)) + 1, 2): x = tx(a + (s - t(a)) * 6); d.line((x, Y0 + GH, x, Y0 + GH + 5), fill=DIM); d.text((x, Y0 + GH + 7), str(s), font=fnt(13), fill=DIM, anchor="ma")
    d.text((X0 + GW, Y0 + GH + 26), "t (s, 주행 시작 기준)", font=fnt(13), fill=DIM, anchor="ra")
    for n, m in enumerate(ME[:3]):
        for j in range(a, i + 1):
            for o in sec.get((m, j)) or []: x = tx(j) + (n - 1) * 3; d.ellipse((x - 3, oy(o) - 3, x + 3, oy(o) + 3), fill=COL[m])
        lx = X0 + 400 + (0, 90, 265)[n]; d.ellipse((lx, 402, lx + 9, 411), fill=COL[m]); d.text((lx + 14, 398), NAME[m], font=fnt(15), fill=COL[m])
    for r, (j, lab, _) in enumerate([x for x in ev if a <= x[0] < b]):
        if j <= i: x = tx(j); d.line((x, Y0, x, Y0 + GH), fill=EVT, width=2); d.text((x + 5, Y0 + 4 + 18 * (r % 3)), lab, font=fnt(15, True), fill=EVT)
    d.line((tx(i), Y0, tx(i), Y0 + GH), fill=INK); J.save(out / f"{i - a:04d}.png")
kind = lambda o: 3 if not o else 2 if max(o) - min(o) >= 10 else 0 if abs(min(o, key=abs)) < 5 else 1; cnt = {m: np.bincount([kind(sec[m, i]) for i in range(a, b) if (m, i) in sec], minlength=4).tolist() for m in ME}
json.dump(dict(scene=tag, section=int(k), frames=[a, b - 1], t=[round(t(a), 1), round(t(b - 1), 1)], normal_off_double_missing=cnt, events=[dict(t=round(t(i), 2), event=n, camera=cm) for i, n, cm in ev], error_cm_first=full[0]["err"] if full[0]["err"] else next(e["err"] for e in full if e["err"] is not None), error_cm_last=full[-1]["err"]), open(sc.out / f"vid_{name}.json", "w"), ensure_ascii=False, indent=1); print(name, open(sc.out / f"vid_{name}.json").read().replace("\n", ""))
