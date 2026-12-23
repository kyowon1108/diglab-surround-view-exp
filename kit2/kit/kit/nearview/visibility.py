"""Compute potential re-observation from an independently rendered range image."""
import json
from pathlib import Path
import numpy as np
from .tools import project,xyz,save


def extract(src, lens_json, dst, tol):
    """NPZ can be one short chunk. All camera-frame ranges must be Euclidean, metres."""
    cams=json.loads(Path(lens_json).read_text(encoding='utf-8-sig'))
    if tol<=0: raise ValueError('tol must be positive')
    out=[]
    with np.load(src,allow_pickle=False) as z:
        points=z['world_points']
        labels=z['track']
        frames=z['range_m']
        poses=z['T_wc']
        names=z['cam']
        ts=z['t']
        if (len(poses)!=len(frames) or len(points)!=len(labels) or len(set(labels))!=len(labels)
                or poses.shape[1:]!=(4,4) or len(names)!=len(ts) or len(ts)!=len(poses)):
            raise ValueError('malformed visibility arrays')
        scene=str(z['scene'].item())
        end=float(z['end_s'].item())
        mask=z['valid'] if 'valid' in z else None
        for i,(T,name,t,depth) in enumerate(zip(poses,names,ts,frames)):
            name=str(name)
            center=T[:3,3]
            p=(points-center)@T[:3,:3]
            uv=project(p,cams[name])
            h,w=depth.shape
            ok=np.isfinite(uv).all(axis=1)
            x,y=np.rint(np.where(ok[:,None],uv,-1)).astype(int).T
            ok &= (x>=0)&(x<w)&(y>=0)&(y<h)
            for j in np.flatnonzero(ok):
                if mask is not None and not mask[i,y[j],x[j]]: continue
                observed=depth[y[j],x[j]]
                if not (np.isfinite(observed) and observed>0 and
                        abs(observed-np.linalg.norm(p[j]))<=tol): continue
                out.append(dict(scene=scene,t=float(t),end_s=end,track=str(labels[j]),cam=name,
                                **xyz('c',center),**xyz('g',points[j])))
    if not out:
        raise ValueError('no points visible; check axes, units, depth convention and validity')
    save(dst,out)
