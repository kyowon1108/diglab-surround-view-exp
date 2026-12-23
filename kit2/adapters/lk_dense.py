"""Kit lk.py, unmodified: (1) default 250 corners per crop -> data_*/tracks.csv for E2/E3, (2) maximum=1500 -> arrays for the dense E4 auto map."""
from lib import *
import lk, shutil
sc = Scene(sys.argv[1]); d = sc.out / "data_fix"; t0 = time.time()
if sys.argv[2] == "250":
    (d / "tracks.csv").unlink(missing_ok=True); lk.link(d, d / "tracks.csv"); shutil.copyfile(d / "tracks.csv", sc.out / "data_sys/tracks.csv")
else:
    box = {}; lk.save = lambda p, rows: box.update(r=rows); lk.link(d, sc.out / "unused.csv", 1500); r = box["r"]; ti = {float(t): i for i, t in enumerate(sc.t)}; vi = {c: i for i, c in enumerate(sc.crop)}; ids = {}
    a = np.array([(ti[float(q["t"])], vi[q["crop"]], ids.setdefault(q["track"], len(ids)), q["u"], q["v"]) for q in r], np.float64); a = a[np.argsort(a[:, 0], kind="stable")]; np.save(sc.out / "lk1500.npy", a); print("per frame", len(a) // len(sc.t), "tracks", len(ids))
print(sc.tag, sys.argv[2], round(time.time() - t0, 1), "s")
