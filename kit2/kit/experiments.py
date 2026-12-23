"""Reference study on sparse static landmarks. Only solve() updates track states."""
from collections import defaultdict
from pathlib import Path
import json
import sys
import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT/'kit'))
from nearview.fusion import DEFAULTS, METHODS, COLUMNS, State, dedup, angle
from nearview.tools import read, save, report, num, unit, vec, xyz, q
from nearview.evaluate import clearance, distance_band, revisits, sections, timing

EPS = 1e-8
HORIZONS = (.5, 1., 2.)
OBSKEY = 'scene t track cam'
SEEN = 'scene t end_s track cam cx cy cz gx gy gz'
TRUTH = 'scene t track gx gy gz ego_x ego_y yaw_rad'


def indexed(rows, fields):
    result = {}
    for row in rows:
        key = tuple(num(row[k]) if k=='t' else row[k] for k in fields.split())
        if key in result:
            raise ValueError(f'duplicate {fields}: {key}')
        result[key] = row
    return result


def config(src):
    data = json.loads((src/'config.json').read_text(encoding='utf-8-sig'))
    if not {'width_m','length_m'} <= data.keys() or data.keys()-DEFAULTS.keys():
        raise ValueError('provide width_m, length_m and only known kit settings')
    cfg = {**DEFAULTS, **data}
    if any(num(v)<0 for v in cfg.values()) or any(cfg[k]<=0 for k in
        ('width_m','length_m','min_votes','max_age_s','huber_m','max_floor_m','duplicate_cm')):
        raise ValueError('invalid settings')
    if int(cfg['min_votes'])!=cfg['min_votes']:
        raise ValueError('min_votes must be integral')
    return cfg


def group(rows, names):
    out=defaultdict(list)
    for r in rows:
        out[tuple(r[n] for n in names.split())].append(r)
    return out


def percentage(n, d):
    return 100*n/d if d else None


def kind(ref):
    for tok,cat in [('_floo_', 'floor'),('_curb_', 'low'),('_pill_', 'upper')]:
        if tok in ref:
            return cat
    return 'other'


def priority(m):
    return (-m.quality,m.cam,m.crop,m.track)


def solve(measures, cfg):
    """No labels, references or future-dependent choices. One physical observation per instant.
    first_cam locks the initial camera; all_cam takes the best-quality available camera.
    """
    results=[]
    by_id=defaultdict(list)
    for m in measures:
        by_id[m.scene,m.track,m.t].append(m)
    for scope in ('first_cam','all_cam'):
        states={}
        for (scene,ident,t),ms in sorted(by_id.items()):
            key=scene,ident
            if key not in states:
                states[key] = (min(ms,key=priority).cam,{})
            first_cam, pool = states[key]
            valid = ms if scope=='all_cam' else [m for m in ms if m.cam==first_cam]
            if not valid:
                continue
            m=min(valid,key=priority)
            for name in METHODS:
                s=pool.get(name)
                if s is None or t-s.last.t>cfg['max_age_s']:
                    s=pool[name]=State(m,name,cfg)
                else:
                    s.step(m)
                row=s.output(m)
                results.append(dict(**row,cam=m.cam,scope=scope,seed_t=s.first.t,
                    seed_cam=s.first.cam, **xyz('seed_',s.first.point),
                    **xyz('alt_',s.pts[1] if len(s.pts)==2 else np.full(3,np.nan))))
            # Unconditional projection, only a sensible baseline for ground features.
            if m.d[2]<-1e-6:
                lam=(m.floor-m.c[2])/m.d[2]
                if 0<lam<cfg['max_floor_m']:
                    results.append(dict(scene=scene,t=t,track=ident,method='F',cam=m.cam,
                        scope=scope,seed_t=t,seed_cam=m.cam,status='flat',votes=0,
                        separation_sigma=None,candidates=1,**xyz('p',m.c+lam*m.d),
                        **xyz('seed_',m.point),**xyz('alt_',np.full(3,np.nan))))
    for row in results:
        for c in 'xyz':
            if np.isnan(row['alt_'+c]):
                row['alt_'+c]=None
    return results


def link_inputs(rows,labels,seen):
    """Match table is for scoring / oracle assignment only. Never used to correct auto IDs."""
    refs=indexed(labels,OBSKEY)
    keys={(m.scene,m.t,m.track,m.cam) for m in dedup(rows)}
    if keys!=set(refs):
        raise ValueError('links.csv must label every deduplicated visible observation exactly once')
    vis={(r['scene'],num(r['t']),r['track'],r['cam']) for r in seen}
    assigned=set()
    for (sc,t,tr,cam),r in refs.items():
        ref=r['ref']
        if not ref or ref.strip()!=ref:
            raise ValueError('use - for an unmatched detection')
        if ref=='-':
            continue
        key=sc,t,ref,cam
        if key not in vis or key in assigned:
            raise ValueError(f'reference not visible or reused in a camera: {key}')
        assigned.add(key)
    oracle=[]
    for r in rows:
        if str(r['visible'])!='1':
            continue
        ref=refs[r['scene'],num(r['t']),r['track'],r['cam']]['ref']
        if ref!='-':
            oracle.append({**r,'track':ref})
    return {k:v['ref'] for k,v in refs.items()},oracle


def visible_events(rs,cfg):
    t0=min(num(r['t']) for r in rs)
    orig={r['cam']:r for r in rs if num(r['t'])==t0}
    possible=set()
    for r in rs:
        t=num(r['t'])
        if t<=t0:
            continue
        cam=r['cam']
        for u in ([orig[cam]] if cam in orig else orig.values()):
            if (np.linalg.norm(vec(u,'c')-vec(r,'c'))>=cfg['baseline_m'] and
                angle(unit(vec(u,'g')-vec(u,'c')),unit(vec(r,'g')-vec(r,'c')))>=cfg['angle_deg']):
                possible.add((t,cam))
                break
    return t0,orig,possible


def evaluate(src,out,cfg):
    seen=read(src/'seen.csv',SEEN)
    truth=read(src/'truth.csv',TRUTH)
    refs=indexed(truth,'scene t track')
    indexed(seen,OBSKEY)
    for r in seen:
        k=r['scene'],num(r['t']),r['track']
        if k not in refs or np.linalg.norm(vec(r,'g')-vec(refs[k],'g'))>1e-4:
            raise ValueError('missing / inconsistent independent truth at '+str(k))
    events,_=revisits(seen,cfg,truth)
    save(out/'events.csv',events)
    by_ref=group(truth,'scene track')
    vis=group(seen,'scene track')
    models={}
    links={}
    if (src/'obs.csv').exists():
        raw=read(src/'obs.csv',COLUMNS)
        clean=dedup(raw)
        if not clean:
            raise ValueError('no visible detections')
        auto_results=solve(clean,cfg)
        links,oracle=link_inputs(raw,read(src/'links.csv',OBSKEY+' ref'),seen)
        models['auto']=auto_results
        models['oracle']=solve(dedup(oracle),cfg)
    if (src/'ideal.csv').exists():
        perfect=read(src/'ideal.csv',COLUMNS)
        visible=indexed(seen,OBSKEY)
        if any((m.scene,m.t,m.track,m.cam) not in visible for m in dedup(perfect)):
            raise ValueError('ideal.csv must be indexed by visible reference points')
        models['ideal']=solve(dedup(perfect),cfg)
    if not models:
        raise ValueError('need obs.csv + links.csv or ideal.csv')
    histories={}
    for mode,outputs in models.items():
        if outputs:
            save(out/('updates_'+mode+'.csv'),outputs)
        histories[mode]=group(outputs,'scene track scope method')
    origin={}
    if 'auto' in models:
        # Evaluate the output ID attached to the true physical mark at the first instant.
        # ID switches or unrelated future observations remain in the trajectory.
        for r in models['auto']:
            if r['scope']=='all_cam' and r['method']=='B':
                k=r['scene'],r['t'],r['track'],r['cam']
                ref=links[k]
                if ref!='-':
                    origin.setdefault((r['scene'],r['t'],ref),[]).append(r)
    external={}
    if (src/'A.csv').exists():
        external=indexed(read(src/'A.csv','scene t track px py pz'),'scene t track')
        if not set(external)&set(refs):
            raise ValueError('A.csv and truth.csv have no common keys')
    first_quality={(m.scene,m.t,m.track,m.cam):m.quality for m in clean} if 'auto' in models else {}
    detail=[]; assoc=[]; skipped=[]
    for (sc,ref),rs in vis.items():
        start,orig,possible=visible_events(rs,cfg)
        finish=num(rs[0]['end_s'])
        first=refs[sc,start,ref]
        fixed=vec(first,'g')
        initial_gap=clearance(fixed,first,cfg)
        pose_seq=sorted([r for r in by_ref[sc,ref] if num(r['t'])>=start],key=lambda r:num(r['t']))
        if any(np.linalg.norm(vec(r,'g')-fixed)>1e-4 for r in pose_seq):
            raise ValueError('use only static reference points')
        seeds=origin.get((sc,start,ref),[])
        anchor=min(seeds,key=lambda r:(-first_quality[sc,start,r['track'],r['cam']],r['cam'],r['track'])) if seeds else None
        for h in HORIZONS:
            if finish-start+EPS<h:
                skipped.append(dict(scene=sc,ref=ref,horizon=h,reason='end_of_drive'))
                continue
            until=start+h+EPS
            poses=[r for r in pose_seq if num(r['t'])<=until]
            pose=poses[-1]
            if until-num(pose['t'])>.201:
                raise ValueError('supply dense truth.csv at every timestamp through 2 s (>=5 Hz)')
            travel=sum(np.hypot(num(x['ego_x'])-num(y['ego_x']),num(x['ego_y'])-num(y['ego_y']))
                       for x,y in zip(poses,poses[1:]))
            base=dict(scene=sc,ref=ref,kind=kind(ref),band=distance_band(initial_gap),first_s=start,
                      start_group='initial' if start==0 else 'later',horizon=h,pose_s=num(pose['t']),
                      travel_m=travel,motion='under_8cm' if travel<.08 else ('8_to_50cm' if travel<.5 else '50cm_plus'))
            opts={(t,c) for t,c in possible if t<=until}
            if 'auto' in models:
                rows=histories['auto'].get((sc,anchor['track'],'all_cam','B'),[]) if anchor else []
                follow=[r for r in rows if start<r['t']<=until]
                correct=[r for r in follow if links[sc,r['t'],r['track'],r['cam']]==ref]
                good=[r for r in correct if (r['t'],r['cam']) in opts]
                bad=len(follow)-len(correct)
                assoc.append(dict(**base,possible=int(bool(opts)),first_miss=int(not anchor),
                    auto_id=anchor['track'] if anchor else '',success=int(bool(good)),
                    same_hit=int(any(r['cam'] in orig for r in good)),
                    cross_hit=int(any(r['cam'] not in orig for r in good)),wrong_n=bad,
                    followed_n=len(follow),wrong_any=int(bad>0),clean_success=int(bool(good) and not bad),
                    lost=int(bool(opts) and bool(anchor) and not good),hit_s=good[0]['t']-start if good else None))
            for mode,hist in histories.items():
                ident=(anchor['track'] if anchor else None) if mode=='auto' else ref
                for scope in ('first_cam','all_cam'):
                    for method in (*METHODS,'F'):
                        run=[r for r in hist.get((sc,ident,scope,method),[]) if start<=r['t']<=until]
                        snap=run[-1] if run and until-run[-1]['t']<=cfg['max_age_s']+EPS else None
                        if snap and snap['t']>num(pose['t'])+EPS:
                            raise ValueError('truth pose missing for a model update')
                        detail.append(measure(base,mode,scope,method,snap,run,pose,fixed,cfg))
            if external:
                # A is the literal displayed output at the same scoring timestamp.
                snap=external.get((sc,num(pose['t']),ref))
                detail.append(measure(base,'original','native','A',snap,[],pose,fixed,cfg))
    if skipped:
        save(out/'censored.csv',skipped)
    if not detail:
        raise ValueError('no complete 0.5 second reference window')
    save(out/'detail.csv',detail)
    summarize(out,detail,assoc)
    return list(models)


def measure(base,mode,scope,method,snap,run,pose,gt,cfg):
    info=dict(**base,mode=mode,scope=scope,method=method,missing=int(not snap),status='missing',
              stale_s=None,error_cm=None,gap_cm=None,over10=None,two=0,votes=0,accepted=0,
              first_choice_s=None,first_fix_s=None,initial_cm=None,best_cm=None,best_gap_cm=None,
              gain_cm=None,improved=0,failure='missing',preexisting=0)
    if snap is None:
        return info
    def err(row):
        return 100*float(np.linalg.norm(vec(row,'p')-gt))
    error=err(snap)
    gap=100*(clearance(vec(snap,'p'),pose,cfg)-clearance(gt,pose,cfg))
    info.update(status=snap.get('status','original'),stale_s=max(0.,num(pose['t'])-num(snap['t'])),
                error_cm=error,gap_cm=gap,over10=int(gap>10),failure='not_applicable')
    if not run:
        return info
    start=base['first_s']
    initial=err(run[0])
    info.update(initial_cm=initial,gain_cm=initial-error,improved=int(error+1e-6<initial),
                preexisting=int(snap['seed_t']<start))
    # Time to first improvement is separate from time to first selection.
    improved=[r['t']-start for r in run if err(r)+1e-6<initial]
    info['first_fix_s']=improved[0] if improved else None
    if method not in ('C','C_no_gate'):
        return info
    votes=snap['votes']
    decisions=[r['t']-start for r in run if r['status'] in ('floor','range')]
    info.update(two=int(snap['candidates']==2),votes=votes,accepted=int(bool(decisions)),
                first_choice_s=decisions[0] if decisions else None)
    if not info['two']:
        info['failure']='no_pair'
        return info
    # Retrospective diagnostic. Never used in State.step.
    options=[vec(snap,k) for k in ('seed_','alt_')]
    closest=min(options,key=lambda p:np.linalg.norm(p-gt))
    best=100*np.linalg.norm(closest-gt)
    info['best_cm']=best
    info['best_gap_cm']=100*abs(clearance(closest,pose,cfg)-clearance(gt,pose,cfg))
    info['failure']=('both_bad' if best>10 else 'pending' if not decisions else
                     'wrong_choice' if error>10 else 'within10')
    return info


def summarize(out,detail,assoc):
    def tally(rs,k):
        return sum(r[k] for r in rs)
    def vals(rs,k):
        return [r[k] for r in rs if r[k] is not None]
    def score(rs):
        errors=np.abs(vals(rs,'gap_cm'))
        return dict(n=len(rs),measured=len(errors),miss_pct=percentage(tally(rs,'missing'),len(rs)),
            gap_p95_cm=q(errors,95),point_p95_cm=q(vals(rs,'error_cm'),95),
            over10_pct=percentage(sum(vals(rs,'over10')),len(errors)),
            stale_p50_s=q(vals(rs,'stale_s'),50),fix_n=len(vals(rs,'first_fix_s')),
            fix_median_s=q(vals(rs,'first_fix_s'),50))
    def slices(items,axes,fn):
        result=[]
        for axis in ('pooled','scene','kind','start_group','motion'):
            labels=axes+(' '+axis if axis!='pooled' else '')
            for key,rs in group(items,labels).items():
                result.append(dict(**dict(zip(axes.split(),key)),split=axis,
                                   subgroup='all' if axis=='pooled' else key[-1],**fn(rs)))
        return result
    dims='mode scope method band horizon'
    save(out/'scores.csv',slices(detail,dims,score))
    cs=[r for r in detail if r['method'] in ('C','C_no_gate')]
    def flow(rs):
        failures={k:sum(r['failure']==k for r in rs) for k in
                  ('missing','no_pair','both_bad','pending','wrong_choice','within10')}
        return dict(n=len(rs),two_n=tally(rs,'two'),
            two_votes_n=sum(r['two'] and r['votes']>=2 for r in rs),
            decided_n=tally(rs,'accepted'),
            selected_improved_n=sum(r['accepted'] and r['improved'] for r in rs),
            choice_median_s=q(vals(rs,'first_choice_s'),50),
            pair_best_p95_cm=q(vals(rs,'best_cm'),95),**failures)
    save(out/'funnel.csv',slices(cs,dims,flow))
    if assoc:
        def rates(rs):
            p=tally(rs,'possible')
            return dict(n=len(rs),eligible=p,first_miss_n=tally(rs,'first_miss'),
                success_n=tally(rs,'success'),hit_pct=percentage(tally(rs,'success'),p),
                clean_n=tally(rs,'clean_success'),clean_pct=percentage(tally(rs,'clean_success'),p),
                same_n=tally(rs,'same_hit'),cross_n=tally(rs,'cross_hit'),lost_n=tally(rs,'lost'),
                wrong_any_n=tally(rs,'wrong_any'),wrong_updates=tally(rs,'wrong_n'),
                updates=tally(rs,'followed_n'),wrong_update_pct=percentage(tally(rs,'wrong_n'),tally(rs,'followed_n')))
        save(out/'association_detail.csv',assoc)
        save(out/'association.csv',slices(assoc,'band horizon',rates))
    # Paired contrasts on exactly the same references. Missingness always on the full denominator.
    comparisons=[]; checks=[]
    for (sc,b,h),rs in group(detail,'scene band horizon').items():
        keys=group(rs,'mode scope method')
        def contrast(ka,kb):
            if ka not in keys or kb not in keys:
                return
            a={r['ref']:abs(r['gap_cm']) for r in keys[ka] if not r['missing']}
            bvals={r['ref']:abs(r['gap_cm']) for r in keys[kb] if not r['missing']}
            both=a.keys() & bvals.keys()
            e1=q([a[k] for k in both],95)
            e2=q([bvals[k] for k in both],95)
            comparisons.append(dict(scene=sc,band=b,horizon=h,left='/'.join(ka),right='/'.join(kb),
                n=len(keys[ka]),left_missing=len(keys[ka])-len(a),right_missing=len(keys[kb])-len(bvals),
                common=len(both),left_p95_cm=e1,right_p95_cm=e2,
                delta_cm=e2-e1 if both else None,gain_pct=percentage(e1-e2,e1) if both and e1>1e-7 else None))
        for mode in ('auto','oracle','ideal'):
            for scope in ('first_cam','all_cam'):
                for m in ('B','C_no_gate','C_one','F'):
                    contrast((mode,scope,m),(mode,scope,'C'))
                if (mode,scope,'C') not in keys:
                    continue
                one={r['ref']:r for r in keys[mode,scope,'B'] if not r['missing']}
                two=keys[mode,scope,'C']
                common=[r for r in two if r['best_cm'] is not None and r['ref'] in one]
                checks.append(dict(scene=sc,band=b,horizon=h,mode=mode,scope=scope,
                    n=len(two),two_n=tally(two,'two'),common=len(common),
                    b_point_p95_cm=q([one[r['ref']]['error_cm'] for r in common],95),
                    best_point_p95_cm=q(vals(common,'best_cm'),95),
                    c_point_p95_cm=q(vals(common,'error_cm'),95),
                    b_gap_p95_cm=q([abs(one[r['ref']]['gap_cm']) for r in common],95),
                    best_gap_p95_cm=q(vals(common,'best_gap_cm'),95),
                    c_gap_p95_cm=q(np.abs(vals(common,'gap_cm')),95)))
            contrast((mode,'first_cam','C'),(mode,'all_cam','C'))
            for m in ('B','C','F'):
                contrast(('original','native','A'),(mode,'all_cam',m))
        contrast(('oracle','all_cam','C'),('auto','all_cam','C'))
    save(out/'contrasts.csv',comparisons)
    save(out/'candidate_check.csv',checks)


def audit_recorded(out):
    allrows=[]
    for p in sorted((ROOT/'recorded').glob('scene-*.csv')):
        allrows.extend(read(p))
    flat=[r for r in allrows if not r['scene'].startswith('scene-06')]
    near=[r for r in flat if r['band']=='0-2']
    coords=group(read(ROOT/'recorded'/'near_first_halfsecond.csv'),'track')
    audit=[]
    for r in near:
        rows=coords[r['track'],]
        first={z['cam']:z for z in rows if num(z['t'])==num(r['first_s'])}
        if not first:
            raise ValueError('incomplete coordinate excerpt')
        disps=[np.linalg.norm(vec(z,'c')-vec(first[z['cam']],'c')) for z in rows if z['cam'] in first]
        possible=False
        for z in first.values():
            cen=vec(z,'c'); d=unit(vec(z,'g')-cen)
            if d[2]<-1e-6 and 0<-cen[2]/d[2]<15:
                possible=True
        audit.append(dict(**r,kind=kind(r['track']),max_center_half_s_m=max(disps),
                          plane_intersection=int(possible)))
    save(out/'near33.csv',audit)
    groups={'flat':flat,'near':near,'initial':[r for r in near if num(r['first_s'])==0],
            'later':[r for r in near if num(r['first_s'])>0],
            'slope':[r for r in allrows if r['scene'].startswith('scene-06')]}
    for s in sorted({z['scene'] for z in flat}):
        groups[s]=[r for r in near if r['scene']==s]
    table=[]
    for name,rs in groups.items():
        for h in HORIZONS:
            valid=[r for r in rs if num(r['follow_s'])+EPS>=h]
            def hit(k):
                return {r['track'] for r in valid if r[k] and num(r[k])<=h+EPS}
            same,cross=hit('same_s'),hit('cross_s')
            table.append(dict(group=name,window_s=h,eligible=len(valid),same=len(same),cross=len(cross),
                cross_only=len(cross-same),both=len(cross&same),any_n=len(same|cross),
                any_pct=percentage(len(same|cross),len(valid)),two_times=len(hit('second_s'))))
    save(out/'replay.csv',table)
    return dict(n_flat=len(flat),near=len(near),plane=sum(r['plane_intersection'] for r in audit),
        plane_and_two=sum(r['plane_intersection'] for r in audit if r['second_s'] and num(r['second_s'])<=2+EPS))

