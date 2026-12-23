"""Optional sparse Lucas-Kanade baseline, only within each virtual crop. No labels consumed."""
import argparse
from pathlib import Path
import numpy as np
from experiments import read, save, group, num


def link(src,dst,maximum=250):
    import cv2
    if dst.exists():
        raise ValueError('choose a new tracks file')
    views=read(src/'views.csv','scene t cam crop image')
    out=[]
    for (sc,cam,crop),rs in group(views,'scene cam crop').items():
        prev=None; serial=0
        ids=np.empty(0,int); pts=np.empty((0,2),np.float32)
        for r in sorted(rs,key=lambda x:num(x['t'])):
            image_path=(src/r['image']).resolve()
            if src.resolve() not in image_path.parents:
                raise ValueError('store images inside the input folder')
            img=cv2.imdecode(np.fromfile(image_path,dtype=np.uint8),cv2.IMREAD_GRAYSCALE)
            if img is None:
                raise ValueError('unreadable image')
            data_path=(src/r['file']).resolve()
            if src.resolve() not in data_path.parents or data_path.suffix!='.npz':
                raise ValueError('expected a local .npz file')
            with np.load(data_path,allow_pickle=False) as z:
                mask=(z['valid'].astype(np.uint8)*255)
            if mask.shape!=img.shape:
                raise ValueError('need images on the depth pixel grid')
            if prev is not None and len(pts):
                fwd,ok,_=cv2.calcOpticalFlowPyrLK(prev,img,pts,None)
                rev,ok2,_=cv2.calcOpticalFlowPyrLK(img,prev,fwd,None)
                keep=(ok.ravel()>0)&(ok2.ravel()>0)&(np.linalg.norm(rev-pts,axis=1)<1.0)
                h,w=img.shape
                keep&=(fwd[:,0]>=0)&(fwd[:,0]<w-1)&(fwd[:,1]>=0)&(fwd[:,1]<h-1)
                pts=fwd[keep]; ids=ids[keep]
                good=mask[np.rint(pts[:,1]).astype(int),np.rint(pts[:,0]).astype(int)]>0
                pts=pts[good]; ids=ids[good]
            for x,y in pts:
                cv2.circle(mask,(int(round(x)),int(round(y))),6,0,-1)
            if len(pts)<maximum:
                new=cv2.goodFeaturesToTrack(img,maximum-len(pts),.01,7,mask=mask)
                if new is not None:
                    new=new.reshape(-1,2)
                    ids=np.r_[ids,np.arange(serial,serial+len(new))]
                    serial+=len(new)
                    pts=np.vstack((pts,new))
            for idx,(x,y) in zip(ids,pts):
                out.append(dict(scene=sc,t=r['t'],cam=cam,crop=crop,track=f'{cam}_{crop}_{idx}',
                                u=float(x),v=float(y),quality=1.))
            prev=img
    if not out:
        raise ValueError('no corners')
    save(dst,out)
    print('Within-crop only. Do not claim cross-camera association.',len(out))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    args=p.parse_args()
    link(args.input,args.out)
