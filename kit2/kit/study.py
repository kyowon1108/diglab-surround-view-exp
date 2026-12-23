"""DIGLAB Surround View 2.0. Example: python study.py demo --out runs/demo"""
import argparse
import hashlib
import json
import platform
from pathlib import Path
import numpy as np
from experiments import ROOT, config, evaluate, audit_recorded, read, save, report, xyz, unit
from depth_pair import depth_job,map_job
from bridge import archive,prepare


def fixture(folder):
    """Deliberately invented measurements. No rendering or network inference."""
    folder.mkdir(parents=True)
    report(folder/'config.json',dict(width_m=2.36,length_m=5.04))
    report(folder/'SYNTHETIC.json',dict(warning='Software check only. Includes scripted depth errors and ID switches.'))
    truth=[]; seen=[]; obs=[]; labels=[]; ideal=[]; orig=[]; sections=[]; times=[]; coverage=[]
    for i in range(17):
        t=i/6
        offset=.145*max(0,i-1)
        for j in range(14):
            if i<j%4:
                continue
            track='demo_'+('floo','curb','pill')[j%3]+'_'+str(j)
            pt=np.array([3.15+.13*j,1.25+j*.08,[0.,.25,1.40][j%3]])
            truth.append(dict(scene='demo',t=t,track=track,**xyz('g',pt),
                              ego_x=offset,ego_y=0.,yaw_rad=0.))
            if not (j==5 and i<6):
                orig.append(dict(scene='demo',t=t,track=track,**xyz('p',pt+[.21,.07,-.08])))
            cams=['front'] if i<5 else (['front','left'] if i<9 or j%2==0 else ['left'])
            for camera in cams:
                c=np.array([offset+1.5,0.,.91]) if camera=='front' else np.array([offset,.97,1.12])
                seen.append(dict(scene='demo',t=t,end_s=16/6,track=track,cam=camera,
                                 **xyz('c',c),**xyz('g',pt)))
                ray=unit(pt-c)
                length=np.linalg.norm(pt-c)*(1+(-.16 if j%3==0 else .03 if j%2 else .21))
                r=dict(scene='demo',t=t,track=track,cam=camera,crop=camera+'_0',
                       **xyz('c',c),**xyz('d',ray),range_m=length,floor_z=0.,
                       quality=.9 if camera=='left' else .8,f_px=170,sigma_px=1.5,visible=1)
                ideal.append(r)
                if (j==4 and i==j%4) or (j==1 and i>1) or (i+j)%29==7:
                    continue
                # Wrong ID after a switch, re-identification after a gap, and missed seed.
                ident=(3-j if i>=5 and j in (0,3) else j)
                if i>=5 and j==8:
                    ident=88
                pred=f'T{ident:02d}'
                obs.append({**r,'track':pred})
                labels.append(dict(scene='demo',t=t,track=pred,cam=camera,ref=track))
        for name in ('PRED','REF','A','B','C'):
            sections.append(dict(scene='demo',t=t,track='slice1',method=name,dt_s=1/6,
                offsets_cm='' if i==2 else ('0|13' if i<5 and name in ('A','B','PRED') else '2')))
            times.append(dict(scene='demo',method=name,capture_s=t,display_s='' if i==9 else t+.13))
            coverage.append(dict(scene='demo',t=t,method=name,valid_px=85+i%3,roi_px=100))
    for name,rows in [('truth',truth),('seen',seen),('obs',obs),('links',labels),('ideal',ideal),('A',orig),
                      ('sections',sections),('timing',times),('coverage',coverage)]:
        save(folder/(name+'.csv'),rows)
    (folder/'depth').mkdir()
    gt=np.array([[[1.,1.,3.,3.],[2.,2.,6.,6.]]])
    p=gt*.89
    p[0,0,0]=0.
    np.savez_compressed(folder/'depth'/'frame01.npz',cam=['front'],gt_m=gt,pred_m=p,
        gap_m=gt*.84,valid=np.ones_like(gt,bool),edge=np.array([[[0,1,1,0],[0,1,1,0]]]))


def small_bridge(folder):
    """Minimal view and pixel-coordinate demo with independent, precomputed ID records."""
    folder.mkdir(parents=True)
    report(folder/'config.json',dict(width_m=2.36,length_m=5.04))
    report(folder/'SYNTHETIC.json',dict(warning='Artificial pinhole clip'))
    views=[]; seen=[]; truth=[]; tr=[]
    K=np.array([[28.,0.,23.5],[0.,28.,15.5],[0.,0.,1.]])
    for i in range(13):
        t=i/6
        E=np.eye(4)
        E[:3,:3]=[[0,0,1],[-1,0,0],[0,-1,0]]
        E[:3,3]=[1.,.09*i,1.]
        g=np.array([3.7,1.4,0.])
        pr=K@(E[:3,:3].T@(g-E[:3,3]))
        filename=f'view{i}.npz'
        archive(folder/filename,np.full((32,48),2.32),K,E,E,np.ones((32,48),bool),1.)
        s=dict(scene='toy',t=t)
        truth.append(dict(**s,track='toy_floo_0',**xyz('g',g),ego_x=0.,ego_y=.09*i,yaw_rad=0.))
        seen.append(dict(**s,track='toy_floo_0',cam='front',end_s=2.,**xyz('c',E[:3,3]),**xyz('g',g)))
        views.append(dict(**s,cam='front',crop='l',file=filename,floor_z=0.,sigma_px=1.))
        tr.append(dict(**s,cam='front',crop='l',track='id7',u=pr[0]/pr[2],v=pr[1]/pr[2],quality=1.))
    for name,rows in [('views',views),('truth',truth),('seen',seen),('tracks',tr)]:
        save(folder/(name+'.csv'),rows)


def execute(mode,src,out):
    if out.exists() and any(out.iterdir()):
        raise ValueError('Choose an empty output directory to avoid mixing runs.')
    out.mkdir(parents=True,exist_ok=True)
    if mode=='demo':
        print('SYNTHETIC CHECK ONLY. No measured driving performance.')
        fixture(out/'input')
        small_bridge(out/'views')
        prepare(out/'views',out/'from_views')
        for task in ('e3','depth','maps'):
            execute(task,out/'input',out/task)
        execute('e3',out/'from_views',out/'bridge_check')
        execute('replay',None,out/'recorded_check')
        return
    if mode!='replay' and (src is None or not src.is_dir()):
        raise ValueError('provide --input DIRECTORY')
    info=dict(experiment=mode,kit_version='2.0',python=platform.python_version(),numpy=np.__version__,
              source='published E2 records' if mode=='replay' else
              'SYNTHETIC CHECK ONLY' if (src/'SYNTHETIC.json').exists() else 'user-supplied')
    if mode=='replay':
        info.update(audit_recorded(out))
    else:
        info['files']=[p.name for p in sorted(src.iterdir())]
        if mode in ('maps','e3'):
            cfg=config(src)
            info['config']=cfg
            if mode=='e3':
                info['modes']=evaluate(src,out,cfg)
                info['has_original_A']=(src/'A.csv').exists()
                if 'auto' not in info['modes']:
                    print('No tracker supplied. Association and automatic performance not measured.')
                if not info['has_original_A']:
                    print('A.csv missing. Original pipeline not evaluated.')
            else:
                map_job(src,out,cfg)
        elif mode=='depth':
            depth_job(src,out)
    info['code_files']={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(ROOT.glob('*.py'))}
    report(out/'manifest.json',info)
    print(mode, '->',out)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode',choices=['replay','demo','depth','e3','maps'])
    p.add_argument('--input',type=Path)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    execute(a.mode,a.input,a.out)
