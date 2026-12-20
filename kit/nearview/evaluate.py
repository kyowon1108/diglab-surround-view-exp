"""Offline evaluation, kept separate from causal updates."""
from collections import defaultdict
import numpy as np
from .tools import num,vec,unit,q,save,read,report,check_pct
from .fusion import angle


def key(r):
    return r['scene'],num(r['t']),r['track']


def groups(rows,fields):
    data=defaultdict(list)
    for r in rows:
        data[tuple(r[k] for k in fields)].append(r)
    return data


def revisits(rows,cfg,truth=()):
    """One first encounter per (scene,track). Remove right-censored exposures equally."""
    refs={key(row):row for row in truth}
    if len(refs)!=len(truth):
        raise ValueError('duplicate reference point in truth.csv')
    events=[]
    for (scene,track),rs in groups(rows,['scene','track']).items():
        views={}
        end=num(rs[0]['end_s'])
        for r in rs:
            t=num(r['t'])
            if num(r['end_s'])!=end or t>end+1e-8:
                raise ValueError('inconsistent scene end')
            c,p=vec(r,'c'),vec(r,'g')
            if np.linalg.norm(p-vec(rs[0],'g'))>1e-4:
                raise ValueError('static points only for reobservation')
            if (t,r['cam']) in views and np.linalg.norm(views[t,r['cam']][0]-c)>1e-4:
                raise ValueError('crop origin mismatch')
            views[t,r['cam']]=(c,unit(p-c))
        t0=min(t for t,_ in views)
        origins={cam:v for (t,cam),v in views.items() if t==t0}
        first={k:None for k in ('same','cross')}
        times=set()
        for (t,cam),(c,d) in sorted(views.items()):
            if t<=t0: continue
            typ='same' if cam in origins else 'cross'
            old=[origins[cam]] if typ=='same' else list(origins.values())
            if any(np.linalg.norm(c-x)>=cfg['baseline_m'] and
                   angle(d,y)>=cfg['angle_deg'] for x,y in old):
                if first[typ] is None: first[typ]=t-t0
                times.add(t)
        ref=refs.get((scene,t0,track))
        gap=None
        if ref is not None:
            if np.linalg.norm(vec(ref,'g')-vec(rs[0],'g'))>1e-4:
                raise ValueError('first seen point disagrees with independent truth')
            gap=clearance(vec(ref,'g'),ref,cfg)
        events.append(dict(scene=scene,track=track,first_s=t0,follow_s=end-t0,
                           simultaneous=len(origins),same_s=first['same'],cross_s=first['cross'],
                           second_s=sorted(times)[1]-t0 if len(times)>=2 else None,
                           first_gap_m=gap,band=distance_band(gap) if gap is not None else 'unknown'))
    return events, revisit_summary(events)


def distance_band(gap):
    return '0-2' if gap<2 else ('2-5' if gap<5 else '5+')


def revisit_summary(events,by_band=False):
    result=[]
    fields=['scene','band'] if by_band else ['scene']
    for conditions,data in groups(events,fields).items():
        for horizon in (.5,1.,2.):
            valid=[r for r in data if r['follow_s']>=horizon-1e-8]
            hit=lambda r,k:r[k] is not None and r[k]<=horizon+1e-8
            same=sum(hit(r,'same_s') for r in valid)
            cross=sum(hit(r,'cross_s') for r in valid)
            either=sum(hit(r,'same_s') or hit(r,'cross_s') for r in valid)
            twice=sum(hit(r,'second_s') for r in valid)
            result.append(dict(**dict(zip(fields,conditions)),window_s=horizon,eligible=len(valid),
                censored=len(data)-len(valid),same_n=same,cross_n=cross,any_n=either,
                two_times_n=twice,two_times_pct=100*twice/len(valid) if valid else None,
                any_pct=100*either/len(valid) if valid else None,
                cross_pct=100*cross/len(valid) if valid else None))
    return result


def clearance(p,r,cfg):
    a=num(r['yaw_rad'])
    delta=p[:2]-np.array([num(r['ego_x']),num(r['ego_y'])])
    xy=np.array([[np.cos(a),np.sin(a)],[-np.sin(a),np.cos(a)]])@delta
    half=np.array([cfg['length_m'],cfg['width_m']])/2
    return float(np.linalg.norm(np.maximum(np.abs(xy)-half,0)))


def points(preds,truth,cfg):
    pred={}
    for r in preds:
        k=key(r)+(r['method'],)
        if k in pred: raise ValueError(f'duplicate prediction: {k}')
        pred[k]=vec(r,'p')
    if len(set(map(key,truth)))!=len(truth):
        raise ValueError('duplicate reference point')
    if not set(map(key,preds)).intersection(map(key,truth)):
        raise ValueError('no reference matches; check scene, timestamp and track')
    rows=[]
    methods=sorted(set(a["method"] for a in preds))
    for r in truth:
        scene,t,track=key(r)
        p=vec(r,'g')
        gap=clearance(p,r,cfg)
        band=distance_band(gap)
        for method in methods:
            x=pred.get((scene,t,track,method))
            rows.append(dict(scene=scene,t=t,track=track,method=method,band=band,
                gt_gap_m=gap,error_cm=100*np.linalg.norm(x-p) if x is not None else None,
                signed_gap_cm=100*(clearance(x,r,cfg)-gap) if x is not None else None))
    out=[]
    for (s,m,b),rs in groups(rows,['scene','method','band']).items():
        e=[r['error_cm'] for r in rs if r['error_cm'] is not None]
        g=[r['signed_gap_cm'] for r in rs if r['signed_gap_cm'] is not None]
        out.append(dict(scene=s,method=m,band=b,eligible=len(rs),n=len(e),
            missing_pct=100*(1-len(e)/len(rs)),point_p95_cm=q(e,95),
            gap_median_cm=q(np.abs(g),50),gap_p95_cm=q(np.abs(g),95),
            over10_pct=100*sum(x>10 for x in g)/len(g) if g else None))
    return rows,out


def sections(rows,cfg):
    """One row per eligible map slice, even when empty. Require paired method support."""
    methods=set(r['method'] for r in rows)
    seen=set()
    for r in rows:
        k=key(r)+(r['method'],)
        if k in seen: raise ValueError('duplicate section')
        seen.add(k)
    for rs in groups(rows,['scene','t','track']).values():
        if set(x['method'] for x in rs)!=methods or len(set(num(x['dt_s']) for x in rs))!=1:
            raise ValueError('need paired rows and identical dt_s for each map slice')
    result=[]
    for (s,m,track),rs in groups(rows,['scene','method','track']).items():
        total=missing=double=0.
        err=[]
        for r in rs:
            dt=num(r['dt_s'])
            if dt<=0: raise ValueError('non-positive dt')
            offsets=[num(x) for x in r['offsets_cm'].split('|') if x.strip()]
            total+=dt
            if not offsets: missing+=dt
            else:
                if max(offsets)-min(offsets)>=cfg['duplicate_cm']: double+=dt
                err.append(min(map(abs,offsets)))
        result.append(dict(scene=s,method=m,track=track,eligible_s=total,
            missing_pct=100*missing/total,duplicate_s=double,
            duplicate_pct=100*double/total,closest_p95_cm=q(err,95)))
    return result


def timing(rows):
    stats=[]
    for (scene,method),rs in groups(rows,['scene','method']).items():
        rs=sorted(rs,key=lambda r:num(r['capture_s']))
        if len({num(r['capture_s']) for r in rs})!=len(rs):
            raise ValueError('duplicate capture timestamps')
        lat=[]
        for r in rs:
            if r['display_s'].strip():
                ms=1000*(num(r['display_s'])-num(r['capture_s']))
                if ms < 0: raise ValueError('negative display latency')
                lat.append(ms)
        stats.append(dict(scene=scene,method=method,inputs=len(rs),
            dropped_pct=100*(1-len(lat)/len(rs)),first_ms=lat[0] if lat else None,
            steady_n=max(0,len(lat)-1),p50_ms=q(lat[1:],50),
            p95_ms=q(lat[1:],95),p99_ms=q(lat[1:],99),
            over100_pct=100*sum(x>100+1e-6 for x in lat[1:])/(len(lat)-1) if len(lat)>1 else None))
    return stats
