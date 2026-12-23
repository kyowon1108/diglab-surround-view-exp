"""Shared data validation, projections and geometry. OpenCV camera coordinates."""
import csv
import json
import math
from pathlib import Path
import numpy as np


def read(path, fields=''):
    with Path(path).open('r', encoding='utf-8-sig', newline='') as f:
        reader = csv.DictReader(f)
        missing = set(fields.split()) - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f'{path}: missing columns {sorted(missing)}')
        rows = list(reader)
    if not rows:
        raise ValueError(f'{path}: empty input')
    return rows


def save(path, rows, fields=None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fields or list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def report(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, allow_nan=False, ensure_ascii=False)+'\n',
                    encoding='utf-8')


def num(v):
    a = float(v)
    if not math.isfinite(a):
        raise ValueError(f'non-finite input: {v}')
    return a


def vec(r, prefix):
    return np.array([num(r[prefix+s]) for s in 'xyz'])


def xyz(prefix, p):
    return {prefix+k: float(v) for k, v in zip('xyz', p)}


def unit(a):
    n = np.linalg.norm(a, axis=-1, keepdims=True)
    if np.any(n < 1e-10):
        raise ValueError('zero-length bearing')
    return a/n


def q(a, pct):
    return float(np.percentile(a, pct)) if len(a) else None


def check_pct(a):
    return dict(n=len(a), median=q(a,50), p95=q(a,95), p99=q(a,99))


def project(points, cam):
    """Project camera-space XYZ. Returns uv (N,2); reject invalid domain with NaN."""
    v = unit(np.asarray(points, dtype=float))
    x, y, z = v.T
    rho = np.hypot(x,y)
    theta = np.arctan2(rho,z)
    model = cam['model']
    k = list(cam.get('k',[]))
    if len(k)>4:
        raise ValueError('k must be [k1,k2,k3,k4] or shorter')
    a,b,d,e = k + [0.]*(4-len(k))
    ok = np.degrees(theta) <= cam['theta_max_deg']
    if model in ('kb','equisolid'):
        radius = (theta*(1+theta**2*(a+theta**2*(b+theta**2*(d+theta**2*e))))
                  if model=='kb' else 2*np.sin(theta/2))
        s = radius/np.maximum(rho,1e-12)
        ok &= (rho > 1e-12) | (z>0)
    elif model in ('mei','pinhole'):
        den = z + (cam['xi'] if model=='mei' else 0.)
        ok &= den>1e-9
        r2 = (rho/np.maximum(den,1e-9))**2
        s = (1+a*r2+b*r2**2)/np.maximum(den,1e-9)
        if d or e:
            raise ValueError('Mei/pinhole here supports radial k1,k2 only')
    else:
        raise ValueError('model must be kb, equisolid, mei or pinhole')
    uv = np.column_stack((cam['fx']*x*s+cam['cx'],cam['fy']*y*s+cam['cy']))
    uv[~ok] = np.nan
    return uv


def lens(path, out):
    """Compare two independent lens models on exactly the same known rays."""
    cfg = json.loads(Path(path).read_text(encoding='utf-8-sig'))
    a = np.arange(0.0, cfg.get('angle_stop_deg',95)+0.001, 0.5)
    az, el = np.meshgrid(np.arange(0,360,5), a)
    az, el = np.radians(az.ravel()), np.radians(el.ravel())
    pts = np.column_stack((np.sin(el)*np.cos(az),np.sin(el)*np.sin(az),np.cos(el)))
    uv, test = (project(pts,cfg[m]) for m in ('reference','candidate'))
    if cfg['reference']==cfg['candidate']:
        print('WARNING: identical models. Identity check only.')
    err = np.linalg.norm(uv-test,axis=1)
    mask = np.isfinite(uv).all(axis=1)
    if 'width' in cfg:
        mask &= (uv[:,0]>=0)&(uv[:,0]<cfg['width'])&(uv[:,1]>=0)&(uv[:,1]<cfg['height'])
    rows = []
    for start in range(0,int(a[-1])+1,15):
        m = mask & (np.degrees(el)>=start) & (np.degrees(el)<start+15)
        if m.any():
            rows.append(dict(angle_from_deg=start,ref_count=int(m.sum()),
                             **check_pct(err[m&np.isfinite(err)])))
    if not rows:
        raise ValueError('no valid reference ray')
    save(out/'lens_px.csv',rows)


def depth(path, out):
    """Fit one scale on an independent calibration split. Evaluate held-out ranges."""
    with np.load(path, allow_pickle=False) as z:
        d,ray,gt,split = [np.asarray(z[k],float) for k in ('depth','rays','gt_range','split')]
        weight_mask = z['valid'].astype(bool) if 'valid' in z else np.ones_like(d,bool)
        if ray.shape != d.shape+(3,) or any(t.shape!=d.shape for t in (gt,split,weight_mask)):
            raise ValueError('depth/gt_range/split/valid shape mismatch or rays last dim != 3')
        norm = np.linalg.norm(ray,axis=-1)
        cos = ray[...,2]/np.maximum(norm,1e-10)
        mask = weight_mask & np.isfinite(gt) & (gt>0) & (cos>1e-4) & np.isfinite(norm)
        ok = mask & np.isfinite(d) & (d>0)
        fit, test = ok&(split==0), ok&(split==1)
        if not fit.any() or not test.any():
            raise ValueError('need valid separate calibration (0) and held-out (1) samples')
        pred = {'range':d, 'axial_z':d/np.maximum(cos,1e-4)}
        if 'pred_ray_norm' in z:
            n = np.asarray(z['pred_ray_norm'],float)
            if n.shape!=d.shape or not np.all(np.isfinite(n[ok]) & (n[ok]>0)):
                raise ValueError('invalid original Solv3R ray norms')
            pred['solv3r_norm'] = d*n
        theta = np.degrees(np.arccos(np.clip(cos,-1,1)))
        rows = []
        for name, raw in pred.items():
            scale = float(np.median(gt[fit]/raw[fit]))
            for lo,hi in [(0,90),(0,20),(20,40),(40,90)]:
                sel = test & (theta>=lo) & (theta<hi)
                eligible = mask & (split==1)&(theta>=lo)&(theta<hi)
                ae = np.abs(raw[sel]*scale-gt[sel])
                rows.append(dict(mode=name,theta_deg=f'{lo}-{hi}',scale=scale,
                                 eligible=int(eligible.sum()),n=int(sel.sum()),
                                 raw_median_cm=q(100*np.abs(raw[sel]-gt[sel]),50),
                                 median_cm=q(100*ae,50),p95_cm=q(100*ae,95),
                                 median_rel_pct=q(100*ae/gt[sel],50)))
        save(out/'depth.csv',rows)


def from_pixels(uv, depth, K, camera_to_world, scale, mode, ray_norm=None):
    """Bridge for perspective crops. No assumptions about the model depth convention."""
    uv = np.asarray(uv,float).reshape(-1,2)
    H = np.column_stack([uv,np.ones(len(uv))])
    rays = unit(H @ np.linalg.inv(np.asarray(K,float)).T)
    T = np.asarray(camera_to_world,float)
    if T.shape!=(4,4) or not np.allclose(T[:3,:3].T@T[:3,:3],np.eye(3),atol=1e-4):
        raise ValueError('expected a rigid camera-to-world transform')
    distance = np.asarray(depth,float).reshape(-1)*scale
    if mode=='axial_z':
        distance = distance/rays[:,2]
    elif mode=='solv3r_norm':
        if ray_norm is None:
            raise ValueError('supply original predicted ray lengths')
        distance = distance*np.asarray(ray_norm).reshape(-1)
    elif mode!='range':
        raise ValueError('unknown mode')
    if distance.shape!=(len(uv),) or not np.all(np.isfinite(distance)&(distance>0)):
        raise ValueError('need one positive depth per sample')
    return T[:3,3], rays@T[:3,:3].T, distance
