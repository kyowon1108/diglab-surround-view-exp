"""Turn archived perspective crops into ideal tracks and optional real tracker observations.
Ground-truth poses are used exclusively for projection / evaluation, never in automatic rays.
"""
import argparse
from pathlib import Path
import shutil
import numpy as np
from experiments import read,save,group,num,vec,unit,xyz,SEEN,report
from nearview.tools import from_pixels


def archive(path, depth_z, K, T_wc_est, T_wc_ref, valid, scale):
    """Call once per perspective view after decoding. Both transforms include virtual rotation."""
    path=Path(path)
    if path.suffix!='.npz' or path.exists():
        raise ValueError('use a new .npz path')
    path.parent.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(path,depth_z=depth_z,K=K,T_wc_est=T_wc_est,T_wc_ref=T_wc_ref,valid=valid,scale=scale)


def load_view(root,r):
    path=(root/r['file']).resolve()
    if root.resolve() not in path.parents or path.suffix!='.npz':
        raise ValueError('expected a local NPZ in the input folder')
    with np.load(path,allow_pickle=False) as z:
        d,K,E,T,v,scale=[z[k] for k in ('depth_z','K','T_wc_est','T_wc_ref','valid','scale')]
    if (d.ndim!=2 or v.shape!=d.shape or K.shape!=(3,3) or E.shape!=(4,4) or T.shape!=(4,4)
            or not np.isfinite(E).all() or not np.isfinite(T).all()
            or any(not np.allclose(a[:3,:3].T@a[:3,:3],np.eye(3),atol=1e-4) for a in (E,T))):
        raise ValueError('view dimensions / camera poses invalid')
    if num(scale.item())<=0:
        raise ValueError('positive scale required')
    return d,K,E,T,v.astype(bool),scale.item()


def prepare(root,out,radius=2.):
    if radius<=0 or not np.isfinite(radius):
        raise ValueError('positive match radius required')
    if out.exists() and any(out.iterdir()):
        raise ValueError('choose an empty output directory')
    out.mkdir(parents=True,exist_ok=True)
    for name in ['truth.csv','seen.csv','config.json','A.csv','SYNTHETIC.json']:
        if name not in ('A.csv','SYNTHETIC.json') or (root/name).exists():
            shutil.copyfile(root/name,out/name)
    seen=read(root/'seen.csv',SEEN)
    vis=group([{**r,'t':num(r['t'])} for r in seen],'scene t cam')
    views=read(root/'views.csv','scene t cam crop file floor_z sigma_px')
    tracked=(root/'tracks.csv').exists()
    tracks=read(root/'tracks.csv','scene t cam crop track u v quality') if tracked else []
    det=group([{**r,'t':num(r['t'])} for r in tracks],'scene t cam crop')
    ideal={}; auto={}; used=set(); dropped=0
    for r in views:
        sc,t,c,k=r['scene'],num(r['t']),r['cam'],r['crop']
        idx=(sc,t,c,k)
        if idx in used:
            raise ValueError('duplicate view')
        used.add(idx)
        d,K,E,T,v,scale=load_view(root,r)
        h,w=d.shape
        def observe(ident,x,y,quality):
            i,j=round(x),round(y)
            if not(0<=i<w and 0<=j<h and v[j,i] and np.isfinite(d[j,i]) and d[j,i]>0):
                return None
            center,ray,dist=from_pixels([[x,y]],[d[j,i]],K,E,scale,'axial_z')
            return dict(scene=sc,t=t,track=ident,cam=c,crop=k,**xyz('c',center),**xyz('d',ray[0]),
                        range_m=dist[0],floor_z=num(r['floor_z']),quality=quality,
                        f_px=(K[0,0]+K[1,1])/2,sigma_px=num(r['sigma_px']),visible=1)
        gt=[]
        for label in vis.get((sc,t,c),[]):
            if np.linalg.norm(vec(label,'c')-T[:3,3])>1e-3:
                raise ValueError('reference pose centre disagrees with seen.csv')
            p=T[:3,:3].T@(vec(label,'g')-T[:3,3])
            if p[2]<=0:
                continue
            uv=K@p; x,y=uv[:2]/uv[2]
            if not (0<=round(x)<w and 0<=round(y)<h and v[round(y),round(x)]):
                continue
            ref=label['track']
            gt.append((ref,x,y))
            qual=p[2]/np.linalg.norm(p)
            row=observe(ref,x,y,qual)
            ky=sc,t,ref,c
            if row and (ky not in ideal or row['quality']>ideal[ky]['quality']):
                ideal[ky]=row
        for pt in det.get(idx,[]):
            x=num(pt['u']);y=num(pt['v']);quality=num(pt['quality'])
            row=observe(pt['track'],x,y,quality)
            if not row:
                dropped+=1
                continue
            key=sc,t,pt['track'],c
            # Choose crop by tracker score before scoring correspondence.
            if key not in auto or row['quality']>auto[key][0]['quality']:
                matches=[(np.hypot(x-u,y-z),ref) for ref,u,z in gt if np.hypot(x-u,y-z)<=radius]
                auto[key]=(row,matches)
    if set(det)-used:
        raise ValueError('tracker records refer to missing views')
    if ideal:
        save(out/'ideal.csv',list(ideal.values()))
    if tracked and not auto:
        raise ValueError('no usable tracker observations')
    if auto:
        # When two detections claim one reference only the closest wins. Ambiguous marks stay unmatched.
        chosen={}; labels=[]
        for key,(row,links) in auto.items():
            if len(links)==1:
                dist,ref=links[0]
                tag=row['scene'],row['t'],row['cam'],ref
                chosen[tag]=min(chosen.get(tag,(float('inf'),key)),(dist,key))
        winning={key:tag[-1] for tag,(_,key) in chosen.items()}
        for key,(row,links) in auto.items():
            labels.append(dict(scene=key[0],t=key[1],track=key[2],cam=key[3],ref=winning.get(key,'-')))
        save(out/'obs.csv',[v[0] for v in auto.values()])
        save(out/'links.csv',labels)
    if not auto and not ideal:
        raise ValueError('no observations. Check coordinate frames, masks and exposure times')
    report(out/'bridge.json',dict(pixel_radius=radius,views=len(views),ideal_observations=len(ideal),
                                   tracker_observations=len(auto),invalid_depth_or_mask=dropped,
                                   tracks_input=tracked,truth_use='ideal projection and offline evaluation only'))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--radius',type=float,default=2.)
    args=parser.parse_args()
    prepare(args.input,args.out,args.radius)
