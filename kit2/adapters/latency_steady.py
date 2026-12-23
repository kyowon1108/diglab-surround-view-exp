"""Delay and dropped input after the first displayed frame (the first frame also contains GPU start-up). Reads results/S0x/timing.csv."""
import csv, sys
from pathlib import Path
R = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent.parent / "results"
def pct(v, p): v = sorted(v); k = (len(v) - 1) * p / 100; f = int(k); return v[f] + (v[min(f + 1, len(v) - 1)] - v[f]) * (k - f)
print("scene,method,inputs,dropped_pct,p50_ms,p95_ms")
for t in ("S03", "S04", "S05", "S06"):
    d = {}
    for r in csv.DictReader(open(R / t / "timing.csv")): d.setdefault(r["method"], []).append(r)
    for m, x in d.items():
        first = next(float(r["display_s"]) for r in x if r["display_s"]); y = [r for r in x if float(r["capture_s"]) > first]; lat = [1000 * (float(r["display_s"]) - float(r["capture_s"])) for r in y if r["display_s"]]; print(f"{t},{m},{len(y)},{100 * (1 - len(lat) / len(y)):.1f},{pct(lat, 50):.0f},{pct(lat, 95):.0f}")
