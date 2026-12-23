"""DIGLAB near-field experiments. Run from the extracted kit directory."""
import argparse
import json
from pathlib import Path
import platform
import numpy as np
from nearview import demo
from nearview.tools import read,save,report,lens,depth
from nearview.fusion import COLUMNS,DEFAULTS,infer
from nearview.evaluate import revisits,revisit_summary,points,sections,timing
from nearview.visibility import extract


def run(src,out,synthetic=False):
    if not src.is_dir(): raise ValueError('input must be a directory')
    if out.exists() and any(out.iterdir()):
        raise ValueError(f'choose a fresh --out directory to avoid stale results: {out}')
    cfg=DEFAULTS.copy()
    if (src/'config.json').exists():
        settings=json.loads((src/'config.json').read_text(encoding='utf-8-sig'))
        if not set(settings)<=set(cfg):
            raise ValueError('unknown config keys: '+str(set(settings)-set(cfg)))
        cfg.update(settings)
    if any(not np.isfinite(v) or v<0 for v in cfg.values()) or min(
        cfg[k] for k in ('min_votes','width_m','length_m','max_age_s','huber_m','duplicate_cm'))<=0:
        raise ValueError('invalid thresholds')
    out.mkdir(parents=True,exist_ok=True)
    done=[]
    if (src/'lens.json').exists():
        lens(src/'lens.json',out)
        done.append('lens')
    if (src/'depth.npz').exists():
        depth(src/'depth.npz',out)
        done.append('depth')
    truth=read(src/'truth.csv','scene t track gx gy gz ego_x ego_y yaw_rad') if (src/'truth.csv').exists() else []
    if (src/'seen.csv').exists():
        r=read(src/'seen.csv','scene t end_s track cam cx cy cz gx gy gz')
        events,scores=revisits(r,cfg,truth)
        save(out/'events.csv',events)
        save(out/'revisit.csv',scores)
        if truth:
            save(out/'revisit_by_band.csv',revisit_summary(events,by_band=True))
        done.append('revisit')
    preds=[]
    if (src/'obs.csv').exists():
        preds=infer(read(src/'obs.csv',COLUMNS),cfg)
        save(out/'predictions.csv',preds)
        done.append('causal')
        for name in ('range','pose','match'):
            replacement=src/('obs_D_'+name+'.csv')
            if replacement.exists():
                diag=infer(read(replacement,COLUMNS),cfg)
                for row in diag:
                    row['method']='D_'+name+'_'+row['method']
                save(out/('diagnostic_'+name+'.csv'),diag)
                preds.extend(diag)
                done.append('D_'+name)
    if (src/'A.csv').exists():
        preds.extend({**r,'method':'A'} for r in read(src/'A.csv','scene t track px py pz'))
        done.append('external_A')
    if preds and truth:
        detail,scores=points(preds,truth,cfg)
        save(out/'point_detail.csv',detail)
        save(out/'point_metrics.csv',scores)
        done.append('geometry')
    if (src/'sections.csv').exists():
        rows=read(src/'sections.csv','scene t track method dt_s offsets_cm')
        save(out/'map_metrics.csv',sections(rows,cfg))
        done.append('actual_map_slices' if not synthetic else 'mock_map_slices')
    if (src/'timing.csv').exists():
        save(out/'latency.csv',timing(read(src/'timing.csv','scene method capture_s display_s')))
        done.append('latency')
    if not done: raise ValueError('no recognized input files')
    report(out/'manifest.json',dict(data='SYNTHETIC CHECK ONLY' if synthetic else 'user-supplied',
             input_folder=str(src),stages=done,config=cfg,python=platform.python_version(),
             numpy=np.__version__,source_files=sorted(p.name for p in src.iterdir() if p.is_file())))
    print('Ran:',', '.join(done))
    if 'external_A' not in done: print('No A.csv: original pipeline not evaluated.')
    if 'geometry' not in done: print('No matched ground truth: absolute accuracy not evaluated.')
    print('Saved:',out)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    cmd=parser.add_subparsers(dest='mode',required=True)
    test=cmd.add_parser('demo',help='create synthetic fixtures and run all smoke checks')
    test.add_argument('--out',type=Path,default=Path('demo_run'))
    prod=cmd.add_parser('run',help='run available stages by input filename')
    prod.add_argument('--input',type=Path,required=True)
    prod.add_argument('--out',type=Path,required=True)
    vis=cmd.add_parser('visibility',help='project static world points into independent range maps')
    vis.add_argument('--npz',type=Path,required=True)
    vis.add_argument('--cameras',type=Path,required=True)
    vis.add_argument('--out',type=Path,required=True)
    vis.add_argument('--tol',type=float,default=.05)
    args=parser.parse_args()
    if args.mode=='demo':
        if args.out.exists() and any(args.out.iterdir()):
            parser.error('use a fresh demo folder')
        print('SYNTHETIC CHECK ONLY. No student data or trained network.')
        d=args.out/'input'
        demo.make(d)
        extract(d/'visibility.npz',d/'cameras.json',args.out/'projection_check.csv',.05)
        run(d,args.out/'results',True)
    elif args.mode=='visibility':
        if args.out.exists(): parser.error('output exists; choose a fresh path')
        extract(args.npz,args.cameras,args.out,args.tol)
    else:
        run(args.input,args.out)


if __name__=='__main__':
    main()
