from lib import *
tag, fr = sys.argv[1], [int(x) for x in sys.argv[2].split(",")]; sc = Scene(tag); q = np.load(sc.out / "sections.npz"); ME = ["A", "Bi", "Ci", "Ba", "Ca", "REF"]; rows = []
for i in fr:
    T = sc.T_w_bc(i); r = []
    for m in ME:
        b = np.load(sc.out / f"bev_{m}.npy", mmap_mode="r")[i].copy()
        for j in np.nonzero(q["elig"][i])[0]:
            e = [(q["C"][j] + a * q["n"][j] - T[:2, 3]) @ T[:2, :2] for a in (-.5, .5)]; p = [(int((-x[1] + 6) * 40), int((-x[0] + 6) * 40)) for x in e]; cv2.line(b, p[0], p[1], (0, 255, 0), 1)
        cv2.rectangle(b, (240 - 47, 240 - 101), (240 + 47, 240 + 101), (60, 200, 255), 1); cv2.putText(b, f"{m} {i}", (6, 20), 0, .6, (255, 255, 0), 2); r.append(b)
    rows.append(np.concatenate(r, 1))
cv2.imwrite(str(sc.out / "peek.jpg"), cv2.cvtColor(np.concatenate(rows), cv2.COLOR_RGB2BGR))
