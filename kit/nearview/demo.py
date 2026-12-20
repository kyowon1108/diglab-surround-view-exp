"""Deterministic, invented fixtures. No external weights or real driving data."""
import numpy as np
from .tools import report,save,unit,xyz
from .fusion import export_samples,DEFAULTS


def make(folder):
    folder.mkdir(exist_ok=True,parents=True)
    report(folder/'config.json',DEFAULTS)
    rng=np.random.default_rng(241219)
    cam=dict(model='kb',fx=220,fy=221,cx=319.5,cy=239.5,k=[.01,-.004,0,0],theta_max_deg=94)
    report(folder/'lens.json',dict(reference=cam,candidate={**cam,'fx':223,'k':[.02,-.002]},
                                   angle_stop_deg=94,width=640,height=480))
    theta=np.radians(rng.uniform(-52.5,52.5,2000))
    rays=np.column_stack([np.sin(theta),np.zeros_like(theta),np.cos(theta)])
    dist=rng.uniform(.5,6,len(theta))
    z=dist*np.cos(theta)/1.7
    np.savez_compressed(folder/'depth.npz',rays=rays,depth=z,gt_range=dist,
                        split=np.arange(len(theta))//1000)
    truth=[]; observations=[]; vis=[]; oracle=[]; cuts=[]; latency=[]
    for i in range(31):
        t=round(.1*i,2)
        ego=t*1.05
        latency.append(dict(scene='fixture',method='mock',capture_s=t,
                            display_s='' if i==9 else t+(.45 if not i else .112+.004*(i%5))))
        for j in range(12):
            if i<j or i>j+18: continue
            point=np.array([3+j*.19,1.38+.18*j, .0 if j%2==0 else .23])
            tid=f'p{j:02d}'
            truth.append(dict(scene='fixture',t=t,track=tid,**xyz('g',point),
                              ego_x=ego,ego_y=0.,yaw_rad=0.))
            for meth in ('mock1','mock2'):
                cuts.append(dict(scene='fixture',t=t,track=tid,method=meth,dt_s=.1,
                    offsets_cm='' if i==j else ('-4|14' if i-j<(4 if meth=='mock1' else 3) else '2.5')))
            if j%3 and i>=j+8:
                center=np.array([ego+.35,.9,1.15]); cam_id='left'
            else:
                center=np.array([ego+2.1,0,.65]); cam_id='front'
            vis.append(dict(scene='fixture',t=t,end_s=3.,track=tid,cam=cam_id,
                            **xyz('c',center),**xyz('g',point)))
            if (i+j)%37==0: continue
            ray=unit(point-center)
            actual=np.linalg.norm(point-center)
            distance=actual*(.82 if j%2==0 and i<=j+4 else 1.025)+rng.normal(0,.018)
            for crop,w in [('left_crop',.85),('right_crop',.65)]:
                row=next(export_samples('fixture',t,cam_id,crop,[tid],center,[ray],
                                         [distance],[w],0.,180,2.0))
                observations.append(row)
                oracle.append({**row,'range_m':actual})
    for name,records in [('truth',truth),('obs',observations),('seen',vis),
                         ('obs_D_range',oracle),('sections',cuts),('timing',latency)]:
        save(folder/(name+'.csv'),records)
    # Minimal projection example. Second landmark is occluded at the same pixel.
    report(folder/'cameras.json',{'front':dict(model='pinhole',fx=8,fy=8,cx=4,cy=4,
                                                theta_max_deg=80)})
    depth=np.zeros((2,9,9))
    depth[0,4,4]=2.
    depth[1,4,3]=np.hypot(2,.25)
    poses=np.tile(np.eye(4),(2,1,1)); poses[1,0,3]=.25
    np.savez_compressed(folder/'visibility.npz',scene='projection',t=[0.,.5],end_s=2.,
        range_m=depth,T_wc=poses,cam=['front','front'],
        world_points=[[0.,0.,2.],[0.,0.,4.]],track=['near','hidden'])
