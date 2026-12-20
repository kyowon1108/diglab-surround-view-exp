"""Paired B/C decision sheet. One scene must represent one independent drive."""
from argparse import ArgumentParser
from pathlib import Path
import numpy as np
from nearview.tools import read,num,save,report,q
from nearview.evaluate import groups


def compare(results,out,band='0-2',seed=19):
    point=read(results/'point_detail.csv','scene t track method band signed_gap_cm')
    mapped=read(results/'map_metrics.csv','scene method track eligible_s missing_pct duplicate_s') if (results/'map_metrics.csv').exists() else []
    maps=groups(mapped,['scene','method'])
    by=groups([r for r in point if r['band']==band and r['method'] in ('B','C')],['scene','method'])
    scenes=sorted({s for s,_ in by})
    if not scenes: raise ValueError('no B and C data in this band')
    rows=[]
    for s in scenes:
        row={'scene':s,'band':band}
        both={}
        for method in ('B','C'):
            rs=by[s,method]
            errors={(x['t'],x['track']):abs(num(x['signed_gap_cm'])) for x in rs if x['signed_gap_cm']}
            both[method]=errors
            row[method+'_n']=len(errors)
            row[method+'_miss_pct']=100*(1-len(errors)/len(rs))
            measurements=maps.get((s,method),[])
            total=sum(num(x['eligible_s']) for x in measurements)
            row[method+'_map_missing_pct']=(sum(num(x['missing_pct'])*num(x['eligible_s'])
                for x in measurements)/total if total else None)
            row[method+'_dup_pct']=(100*sum(num(x['duplicate_s']) for x in measurements)/total
                                    if total else None)
        shared=both['B'].keys()&both['C'].keys()
        row['paired_n']=len(shared)
        for method in ('B','C'):
            row[method+'_p95_cm']=q([both[method][i] for i in shared],95)
        for metric in ('p95_cm','dup_pct'):
            b,c=row['B_'+metric],row['C_'+metric]
            row['gain_'+metric+'_pct']=100*(b-c)/b if b and c is not None else None
        rows.append(row)
    if out.exists() and any(out.iterdir()): raise ValueError('choose a fresh output folder')
    save(out/'paired.csv',rows)
    rng=np.random.default_rng(seed)
    info={'band':band,'drives':len(rows),'seed':seed,'meaning':'C minus B. Lower is better. No pooling of individual frames.'}
    for k in ('p95_cm','dup_pct','miss_pct','map_missing_pct'):
        a=np.array([r['C_'+k]-r['B_'+k] for r in rows if
                    r['B_'+k] is not None and r['C_'+k] is not None])
        ci=None
        if len(a)>=5:
            reps=rng.choice(a,(4000,len(a)),replace=True).mean(axis=1)
            ci=[q(reps,2.5),q(reps,97.5)]
        info[k]=dict(n=len(a),delta_mean=float(a.mean()) if len(a) else None,ci95=ci)
    report(out/'comparison.json',info)
    if len(rows)<5: print('Fewer than five drives: no confidence interval.')
    if info['dup_pct']['n']==0: print('No paired B/C map sections: duplicate duration NOT evaluated.')


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('--results',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--band',choices=['0-2','2-5','5+'],default='0-2')
    args=p.parse_args()
    compare(args.results,args.out,args.band)
