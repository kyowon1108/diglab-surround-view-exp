"""Export ONE frame of the student's virtual pinholes. K and estimates are in OpenCV axes.
No map reset, intrinsic refitting or training is performed here."""
from pathlib import Path
import numpy as np
from depth_pair import axial_to_range


def edge_mask(gt, threshold=.05):
    """Mark, do not discard, local depth jumps. Compute on the original GT image."""
    g=np.asarray(gt,float)
    good=np.isfinite(g)&(g>0)
    padded=np.pad(np.where(good,g,np.nan),1,mode='edge')
    windows=np.lib.stride_tricks.sliding_window_view(padded,(3,3))
    mx=np.max(np.where(np.isfinite(windows),windows,-np.inf),axis=(-1,-2))
    mn=np.min(np.where(np.isfinite(windows),windows,np.inf),axis=(-1,-2))
    return good&((mx-mn)>=threshold*np.maximum(g,1e-6))


def view(depth_z,scale,K,T_body_view,gt_fish,remap_x,remap_y,valid,
         length_m,width_m):
    """T_body_view maps camera positions into the body-centred frame, +X forward, +Y left.
    remap_x/y index the ORIGINAL gt_fish resolution. valid excludes ego/invalid optics."""
    g=np.asarray(gt_fish,float)
    p=axial_to_range(depth_z,K,scale)
    if any(np.shape(x)!=p.shape for x in (remap_x,remap_y,valid)):
        raise ValueError('virtual-view dimension mismatch')
    u=np.rint(remap_x); v=np.rint(remap_y)
    ok=(u>=0)&(u<g.shape[1])&(v>=0)&(v<g.shape[0])&np.asarray(valid,bool)
    u=np.where(ok,u,0).astype(int);v=np.where(ok,v,0).astype(int)
    ref=g[v,u]
    ok&=np.isfinite(ref)&(ref>0)
    y,x=np.indices(p.shape)
    rays=np.stack([x,y,np.ones_like(x)],-1)@np.linalg.inv(K).T
    rays/=np.linalg.norm(rays,axis=-1,keepdims=True)
    T=np.asarray(T_body_view)
    if T.shape!=(4,4) or min(length_m,width_m)<=0:
        raise ValueError('invalid body-centred calibration')
    pts=(np.where(ok,ref,0)[...,None]*rays)@T[:3,:3].T+T[:3,3]
    gap=np.linalg.norm(np.maximum(np.abs(pts[...,:2])-[length_m/2,width_m/2],0),axis=-1)
    return dict(pred_m=p,gt_m=ref,valid=ok,edge=edge_mask(g)[v,u],gap_m=gap)


def write_frame(path,cameras,views):
    path=Path(path)
    if path.exists() or path.suffix!='.npz' or not views or len(views)!=len(cameras):
        raise ValueError('use new .npz and one physical camera name per virtual view')
    path.parent.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(path,cam=np.array(cameras,dtype=str),
                        **{k:np.stack([r[k] for r in views]) for k in views[0]})
