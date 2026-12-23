"""Does Mapper with the Dec-9 scale reproduce the unmodified OnlineAvmPipeline? Also: how far does the online extrinsic refiner move on exact synthetic extrinsics?"""
from lib import *
from solv3r import Solv3R
from solv3r_avmslam.pipeline.orchestrator import OnlineAvmPipeline
sc = Scene("S03"); model = Solv3R.from_pretrained(str(REF / "checkpoints/solv3r.safetensors"), device="cuda"); P = OnlineAvmPipeline(sc.rig, make_cfg(False), model); Q = OnlineAvmPipeline(sc.rig, make_cfg(True), model); pre = make_pre(sc); M = Mapper(make_cfg(), pre, sc.T_bc_cam); D, C, S = (np.load(sc.out / f"{k}.npy", mmap_mode="r") for k in ("depth", "conf", "s_use")); df, dq, dd = [], [], []
for i in range(40):
    im = sc.raw(i, (W, H)); T = sc.T_w_bc(i); a = P.step(im, T, sc.T_bc_cam, render_chase=False); q = Q.step(im, T, sc.T_bc_cam, render_chase=False); prep = pre.process(im, T_ego_from_cam=sc.T_bc_cam); d = torch.from_numpy(D[i].copy()).cuda(); c = torch.from_numpy(C[i].copy()).cuda(); b, al = M.step(prep, c, d * torch.from_numpy(S[i]).float().cuda()[:, None, None], pre.pinhole_valid, T)
    df.append(float(np.abs(a.bev_rgb_u8.astype(int) - b).mean())); dq.append(float(np.abs(a.bev_rgb_u8.astype(int) - q.bev_rgb_u8).mean())); dd.append(float(np.abs(q.extrinsic_delta_deg).max()))
print("mean abs BEV diff original vs Mapper: max over frames", max(df), "| refiner on vs off:", round(max(dq), 2), "max refiner angle deg", round(max(dd), 3), "| total_bev ms", a.timings_ms)
