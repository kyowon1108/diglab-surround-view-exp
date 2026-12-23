"""Sample archived Solv3R pinhole-crop outputs at independently tracked image pixels."""
import argparse
from pathlib import Path
import numpy as np
from nearview.tools import read,save,from_pixels,num
from nearview.fusion import export_samples
from nearview.evaluate import groups

COLUMNS='file scene t cam crop track u v quality floor_z f_px sigma_px scale mode'


def collect(src,dst):
    rows=read(src,COLUMNS)
    records=[]
    for (name,),batch in groups(rows,['file']).items():
        root=src.resolve().parent
        path=(root/name).resolve()
        if root not in path.parents or path.suffix!='.npz':
            raise ValueError('file must be an NPZ inside the input directory')
        with np.load(path,allow_pickle=False) as z:
            image=z['depth']
            K=z['K']
            pose=z['T_wc']
            if image.ndim!=2 or K.shape!=(3,3):
                raise ValueError('need depth[H,W] and K[3,3] per crop')
            norms=z['pred_ray_norm'] if 'pred_ray_norm' in z else None
            if norms is not None and norms.shape!=image.shape: raise ValueError('norm shape mismatch')
            for r in batch:
                u,v=int(r['u']),int(r['v'])
                if not (0<=u<image.shape[1] and 0<=v<image.shape[0]):
                    raise ValueError(f'pixel outside {name}: {(u,v)}')
                if not np.isfinite(image[v,u]) or image[v,u]<=0:
                    continue  # eligible truth rows remain, so missing estimates are measurable
                c,d,m=from_pixels([[u,v]],[image[v,u]],K,pose,num(r['scale']),r['mode'],
                                  None if norms is None else [norms[v,u]])
                rec=next(export_samples(r['scene'],num(r['t']),r['cam'],r['crop'],[r['track']],
                    c,d,m,[num(r['quality'])],num(r['floor_z']),num(r['f_px']),num(r['sigma_px'])))
                rec.update({k:r.get(k,'') for k in ['nx','ny','nz']})
                records.append(rec)
    if not records: raise ValueError('no finite observations')
    if dst.exists(): raise ValueError('refusing to overwrite an existing CSV file')
    save(dst,records)
    print(f'exported {len(records)} of {len(rows)} observations')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--index',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    args=p.parse_args()
    collect(args.index,args.out)
