"""Quick look at the section results (the kit's own `maps` command writes the reported tables)."""
from lib import *
PRE = sys.argv[2] if len(sys.argv) > 2 else ""
for tag in sys.argv[1].split(","):
    R = list(csv.DictReader(open(WORK / tag / (PRE + "sec.csv")))); Cv = list(csv.DictReader(open(WORK / tag / (PRE + "cov.csv"))))
    for band, hi in (("0-2m", 2.), ("all", 99.)):
        print("==", tag, band)
        for m in ("A", "PRED", "REF", "F", "Bi", "Ci", "Ba", "Ca"):
            r = [x for x in R if x["method"] == m and float(x["clr"]) < hi]; o = [[float(a) for a in x["offsets"].split("|") if a] for x in r]; miss = np.mean([len(a) == 0 for a in o]); dup = np.mean([len(a) > 1 and max(a) - min(a) >= 10 for a in o]); e = [min(map(abs, a)) for a in o if a]; c = [x for x in Cv if x["method"] == m]; k = ("valid_near", "roi_near") if hi == 2. else ("valid", "roi")
            print(f"{m:5s} n {len(r):5d} dup {100*dup:5.1f}% miss {100*miss:5.1f}%  closest med/p95 cm {np.median(e) if e else -1:5.1f}/{np.percentile(e,95) if e else -1:5.1f}  one clean line within 5cm {100*np.mean([len(a)==1 and abs(a[0])<5 for a in o]):5.1f}%  area {100*sum(int(x[k[0]]) for x in c)/sum(int(x[k[1]]) for x in c):5.1f}%")
