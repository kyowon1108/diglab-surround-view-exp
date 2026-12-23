"""E1 clip: PRED and REF maps of one drive in the same layout as the real-garage clip. 60 frames = 10 s."""
from draw import *
import shutil
tag, a = sys.argv[1], int(sys.argv[2]); sc = Scene(tag); out = sc.out / "vid_e1"; shutil.rmtree(out, ignore_errors=True); out.mkdir(); B = {m: np.load(sc.out / f"bev_{m}.npy", mmap_mode="r") for m in ("PRED", "REF")}; IM = np.load(sc.out / "imgs.npy", mmap_mode="r")
for i in range(a, a + 60): two_maps(B["PRED"][i], B["REF"][i], ("PRED", "REF"), IM[i], f"{tag}   t = {float(sc.t[i]):.1f} s").save(out / f"{i - a:04d}.png")
