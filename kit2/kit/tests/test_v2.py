import json
from pathlib import Path
import tempfile
import unittest
import numpy as np
from study import execute,fixture,small_bridge
from experiments import read,save,audit_recorded,solve,dedup,config,evaluate,link_inputs
from bridge import prepare
from depth_pair import pairs,inject,axial_to_range,map_job
from export_depth import view,edge_mask,write_frame


class Study(unittest.TestCase):
    def setUp(self):
        temp=tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root=Path(temp.name)
        self.src=self.root/'src'; self.out=self.root/'out'
        fixture(self.src)
        self.cfg=config(self.src)

    def test_reproduce_student(self):
        info=audit_recorded(self.out)
        self.assertEqual(info,dict(n_flat=316,near=33,plane=24,plane_and_two=21))
        d={(r['group'],float(r['window_s'])):r for r in read(self.out/'replay.csv')}
        self.assertEqual(d['near',2]['cross_only'],'1')
        self.assertEqual(d['near',2]['two_times'],'29')
        self.assertEqual(d['near',2]['any_n'],'32')
        self.assertEqual(d['initial',.5]['any_n'],'0')
        self.assertEqual(d['later',.5]['any_n'],'9')
        self.assertEqual(d['flat',2]['any_n'],'278')

    def test_edge_and_body_distance(self):
        g=np.array([[1.,1.,2.,2.]])
        np.testing.assert_array_equal(edge_mask(g),[[False,True,True,False]])
        y,x=np.indices(g.shape)
        z=view(g,1.,np.eye(3),np.eye(4),g,x,y,np.ones_like(g),4.,2.)
        np.testing.assert_allclose(z['gt_m'],g)
        self.assertEqual(z['gap_m'][0,0],0.)
        write_frame(self.root/'view.npz',['left'],[z])
        self.assertAlmostEqual(axial_to_range(g,np.eye(3))[0,1],np.sqrt(2))

    def test_common_support(self):
        x,y,m=pairs([1,0,2,np.nan],[3,4,5,2],[True,True,False,True])
        np.testing.assert_array_equal(x,[1,0,0,0])
        np.testing.assert_array_equal(y,[3,0,0,0])
        with self.assertRaises(ValueError):
            pairs([1],[2,3],[1])

    def test_isolated_depth_streams(self):
        def step(state,ctx,x,m):
            state.append(x[0])
            return sum(state)
        rows=list(inject([(1,[1],[5],[1]),(2,[2],[5],[1])],list,step))
        self.assertEqual(rows,[(1,5),(3,10)])

    def test_bridge_and_ideal_only(self):
        base=self.root/'mini'
        small_bridge(base)
        prepare(base,self.out)
        self.assertTrue(all(r['ref']=='toy_floo_0' for r in read(self.out/'links.csv')))
        self.assertTrue(all(r['track']=='id7' for r in read(self.out/'obs.csv')))
        (base/'tracks.csv').rename(base/'withheld.csv')
        prepare(base,self.root/'ideal')
        execute('e3',self.root/'ideal',self.root/'diag')
        self.assertFalse((self.root/'diag'/'association.csv').exists())
        self.assertEqual({r['mode'] for r in read(self.root/'diag'/'scores.csv')},{'ideal'})

    def test_wrong_links_not_repaired(self):
        evaluate(self.src,self.out,self.cfg)
        a=read(self.out/'association_detail.csv')
        self.assertTrue(any(int(r['wrong_n'])>0 for r in a))
        self.assertTrue(any(r['first_miss']=='1' for r in a))
        self.assertTrue(any(r['lost']=='1' for r in a))
        self.assertTrue(all(r['clean_success']=='0' for r in a if int(r['wrong_n'])))
        self.assertTrue(any(r['missing']=='1' and r['mode']=='auto' for r in read(self.out/'detail.csv')))

    def test_missing_labels(self):
        raw=read(self.src/'obs.csv')
        links=read(self.src/'links.csv')
        seen=read(self.src/'seen.csv')
        with self.assertRaises(ValueError):
            link_inputs(raw,links[:-1],seen)
        links[0]['ref']='wrong_unknown_ref'
        with self.assertRaises(ValueError):
            link_inputs(raw,links,seen)

    def test_one_vote_and_same_camera(self):
        rows=read(self.src/'obs.csv')
        obs=dedup(rows)
        a=solve(obs,self.cfg)
        self.assertEqual(len(a),len({(r['scene'],r['track'],r['method'],r['t'],r['scope']) for r in a}))
        cams={}
        for r in a:
            if r['scope']=='first_cam':
                cams.setdefault(r['track'],set()).add(r['cam'])
        self.assertTrue(all(len(c)==1 for c in cams.values()))
        self.assertEqual(cams['T88'],{'left'})
        self.assertEqual(cams['T00'],{'front'})
        self.assertTrue(any(r['cam']=='left' for r in a if r['scope']=='all_cam' and r['track']=='T00'))

    def test_prefix(self):
        obs=dedup(read(self.src/'obs.csv'))
        self.assertEqual(solve([m for m in obs if m.t<=1.],self.cfg),
                         [r for r in solve(obs,self.cfg) if r['t']<=1.])

    def test_horizon_no_future_output(self):
        evaluate(self.src,self.out,self.cfg)
        for r in read(self.out/'detail.csv'):
            self.assertLessEqual(float(r['pose_s']),float(r['first_s'])+float(r['horizon'])+1e-8)
        for r in read(self.out/'funnel.csv'):
            self.assertEqual(sum(int(r[k]) for k in ['missing','no_pair','both_bad','pending','wrong_choice','within10']),int(r['n']))
            self.assertLessEqual(int(r['selected_improved_n']),int(r['decided_n']))

    def test_demo_based_comparisons(self):
        execute('e3',self.src,self.out)
        comp=read(self.out/'contrasts.csv')
        self.assertTrue(any(r['left']=='original/native/A' for r in comp))
        self.assertTrue(any(r['left']=='auto/first_cam/C' and r['right']=='auto/all_cam/C' for r in comp))
        self.assertTrue(all(int(r['common'])<=int(r['n']) for r in comp))
        cases=read(self.out/'candidate_check.csv')
        self.assertTrue(any(int(r['common'])>0 for r in cases))
        for r in cases:
            self.assertLessEqual(int(r['common']),int(r['two_n']))
            if int(r['common']):
                self.assertLessEqual(float(r['best_point_p95_cm']),float(r['c_point_p95_cm'])+1e-7)
        with self.assertRaises(ValueError):
            execute('e3',self.src,self.out)
        self.assertEqual(json.loads((self.out/'manifest.json').read_text())['source'],'SYNTHETIC CHECK ONLY')

    def test_maps(self):
        map_job(self.src,self.out,self.cfg)
        self.assertTrue((self.out/'latency.csv').exists())
        self.assertTrue((self.out/'area.csv').exists())
        dup={r['method']:float(r['duplicate_pct']) for r in read(self.out/'map_summary.csv')}
        self.assertGreater(dup['PRED'],dup['REF'])
        rs=read(self.src/'sections.csv')
        save(self.src/'sections.csv',rs[1:])
        with self.assertRaises(ValueError):
            map_job(self.src,self.root/'error',self.cfg)

    def test_no_external_A(self):
        (self.src/'A.csv').rename(self.src/'withheld.csv')
        evaluate(self.src,self.out,self.cfg)
        self.assertFalse(any(r['method']=='A' for r in read(self.out/'detail.csv')))


if __name__=='__main__':
    unittest.main()
