"""The vectorised B / C states must reproduce the kit's own solve() on the kit's own ideal observations."""
from lib import *
import subprocess, shutil, tempfile
from experiments import solve, config
from nearview.fusion import dedup
from nearview.tools import read
src = OTF / "diglab_e3/e3_inputs/S04"; cfg = config(src); ms = dedup(read(src / "ideal.csv")); ref = {(r["method"], r["track"], r["t"]): r for r in solve(ms, cfg) if r["scope"] == "all_cam" and r["method"] in "BC"}; ids = {k: i for i, k in enumerate(sorted({m.track for m in ms}))}; by = {}
for m in ms:
    k = (m.t, m.track)
    if k not in by or (-m.quality, m.cam) < (-by[k].quality, by[k].cam): by[k] = m
err = 0; n = 0; dec = 0; tt = lambda x: torch.tensor(np.array(x), dtype=torch.float64, device="cuda")
for meth in "BC":
    S = Tracks(meth, len(ids))
    for t in sorted({m.t for m in ms}):
        q = [m for (a, _), m in by.items() if a == t]; i = torch.tensor([ids[m.track] for m in q], device="cuda"); S.step(i, t, tt([m.c for m in q]), tt([m.d for m in q]), tt([m.distance for m in q]), tt([m.quality for m in q]), tt([m.focal for m in q]), q[0].floor); p = S.pos(i).cpu().numpy(); dc = S.d["dec"][i].cpu().numpy()
        for a, m in enumerate(q): r = ref[meth, m.track, t]; err = max(err, np.abs(p[a] - [r["px"], r["py"], r["pz"]]).max()); n += 1; dec += int(meth == "C" and (r["status"] in ("floor", "range")) != bool(dc[a]))
print("compared", n, "updates; max position difference m:", err, "; status mismatches:", dec)
