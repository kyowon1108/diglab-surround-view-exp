"""E1 fixed-support depth substitution; E4 auditing of externally rendered sections."""
import numpy as np
from experiments import read, save, q, num, group, sections, timing, percentage


def axial_to_range(depth_z, K, scale=1.):
    d=np.asarray(depth_z,float)
    if d.ndim!=2 or not np.isfinite(scale) or scale<=0:
        raise ValueError('expected H x W depth and positive scale')
    y,x=np.indices(d.shape)
    r=np.stack([x,y,np.ones_like(x)],-1)@np.linalg.inv(K).T
    return d*scale*np.linalg.norm(r,axis=-1)/r[...,2]


def pairs(pred_m, ref_m, valid):
    """Metric ray lengths, on identical rays. Both copies have identical support."""
    p=np.asarray(pred_m,float); g=np.asarray(ref_m,float)
    if p.shape!=g.shape or p.shape!=np.shape(valid):
        raise ValueError('unaligned arrays')
    mask=np.asarray(valid,bool)&np.isfinite(p)&np.isfinite(g)&(p>0)&(g>0)
    return np.where(mask,p,0),np.where(mask,g,0),mask


def inject(frames, new_mapper, step):
    """Optional live integration: pass the same immutable non-depth context to two fresh maps.
    step(map, context, metric_range, mask) must not fit another scale or alter context.
    """
    a,b=new_mapper(),new_mapper()
    if a is b:
        raise ValueError('separate map instances are required')
    for ctx,p,g,valid in frames:
        x,y,m=pairs(p,g,valid)
        yield step(a,ctx,x,m.copy()),step(b,ctx,y,m.copy())


def depth_job(src,out):
    files=sorted((src/'depth').glob('*.npz'))
    if not files:
        raise ValueError('expected depth/*.npz')
    (out/'swap').mkdir()
    rows=[]
    for path in files:
        with np.load(path,allow_pickle=False) as z:
            pred,gt,mask=pairs(z['pred_m'],z['gt_m'],z['valid'])
            gap=z['gap_m']
            edge=z['edge']
            cams=z['cam']
            if (pred.ndim!=3 or edge.shape!=pred.shape or gap.shape!=pred.shape or
                    cams.shape!=(len(pred),) or not np.isin(edge,[0,1]).all()):
                raise ValueError('use [view,H,W] arrays, binary edge and [view] camera strings')
            known=z['valid'].astype(bool)&np.isfinite(z['gt_m'])&(z['gt_m']>0)
            if not np.all(np.isfinite(gap[known])&(gap[known]>=0)):
                raise ValueError('invalid body-referenced gap')
            np.savez_compressed(out/'swap'/path.name,pred_m=pred,gt_m=gt,mask=mask,cam=cams)
            for i,c in enumerate(cams):
                for band,region in [('0-2',gap[i]<2),('2-5',(gap[i]>=2)&(gap[i]<5)),('5+',gap[i]>=5)]:
                    for label,cond in [('edge',edge[i]==1),('smooth',edge[i]==0)]:
                        base=region&known[i]&cond
                        use=base&mask[i]
                        if not base.any():
                            continue
                        diff=np.abs(pred[i][use]-gt[i][use])
                        rows.append(dict(file=path.name,view=i,cam=str(c),band=band,region=label,
                            eligible=int(base.sum()),paired=int(use.sum()),miss_pct=percentage((base&~use).sum(),base.sum()),
                            median_cm=q(100*diff,50),p95_cm=q(100*diff,95),median_rel_pct=q(100*diff/gt[i][use],50)))
    if not rows:
        raise ValueError('no reference depth samples')
    save(out/'depth_by_view.csv',rows)


def map_job(src,out,cfg):
    rows=read(src/'sections.csv','scene t track method dt_s offsets_cm')
    for r in rows:
        r['t']=str(num(r['t']))
    for (sc,),rs in group(rows,'scene').items():
        if len({r['method'] for r in rs})<2:
            raise ValueError('need at least two paired methods')
    metrics=sections(rows,cfg)
    save(out/'map_metrics.csv',metrics)
    outrows=[]
    for key,rs in group(metrics,'scene method').items():
        total=sum(r['eligible_s'] for r in rs)
        dup=sum(r['duplicate_s'] for r in rs)
        outrows.append(dict(scene=key[0],method=key[1],section_seconds=total,
            duplicate_pct=percentage(dup,total),
            missing_pct=sum(r['missing_pct']*r['eligible_s'] for r in rs)/total))
    save(out/'map_summary.csv',outrows)
    if (src/'timing.csv').exists():
        times=read(src/'timing.csv','scene method capture_s display_s')
        save(out/'latency.csv',timing(times))
    if (src/'coverage.csv').exists():
        coverage=read(src/'coverage.csv','scene t method valid_px roi_px')
        by=group(coverage,'scene t')
        for (sc,t),rr in by.items():
            if len({num(r['roi_px']) for r in rr})!=1 or len(set(r['method'] for r in rr))!=len(rr):
                raise ValueError('compare identical masks without duplicate records')
            if any(not (0<=num(r['valid_px'])<=num(r['roi_px']) and num(r['roi_px'])>0) for r in rr):
                raise ValueError('invalid pixel count')
        counts=group(coverage,'scene method')
        for (sc,m),rr in counts.items():
            if len(rr)!=sum(1 for s,t in by if s==sc):
                raise ValueError('missing coverage frames')
        save(out/'area.csv',[dict(scene=s,method=m,area_pct=percentage(
            sum(num(r['valid_px']) for r in rr),sum(num(r['roi_px']) for r in rr)))
            for (s,m),rr in counts.items()])
