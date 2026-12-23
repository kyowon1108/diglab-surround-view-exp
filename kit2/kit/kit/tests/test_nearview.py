import json
import tempfile
import unittest
from pathlib import Path
import numpy as np
from nearview.tools import project,read,save,depth,unit,xyz,from_pixels,report
from nearview.fusion import DEFAULTS,parse,dedup,infer,candidates
from nearview.evaluate import revisits,points,sections,clearance,timing
from nearview.visibility import extract
from nearview.demo import make
from run import run
from collect import collect
from compare import compare


class Checks(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.d=Path(self.tmp.name)
        self.cfg=DEFAULTS.copy()

    def test_optical_axis_and_equisolid(self):
        cam=dict(fx=120,fy=120,cx=60,cy=40,theta_max_deg=100,model='equisolid')
        uv=project([[0,0,1],[1,0,0],[0,0,-1]],cam)
        np.testing.assert_allclose(uv[:2],[[60,40],[60+120*np.sqrt(2),40]])
        self.assertTrue(np.isnan(uv[2]).all())

    def test_mei_kb(self):
        cam=dict(fx=100,fy=100,cx=0,cy=0,theta_max_deg=100,model='mei',xi=1)
        self.assertAlmostEqual(project([[1,0,0]],cam)[0,0],100)
        cam['model']='kb'
        self.assertAlmostEqual(project([[1,0,0]],cam)[0,0],50*np.pi)

    def test_axial(self):
        c,d,s=from_pixels([[1,0]],[2],np.eye(3),np.eye(4),1,'axial_z')
        np.testing.assert_allclose(c+d*s[0],[[2,0,2]])

    def test_calibration_split(self):
        a=self.d/'depth.npz'
        np.savez(a,depth=[1.,1.],rays=[[0,0,1],[0,0,1]],gt_range=[2.,10.],split=[0,1])
        depth(a,self.d)
        x=read(self.d/'depth.csv')[0]
        self.assertEqual(float(x['scale']),2.)
        self.assertEqual(float(x['median_cm']),800.)

    def test_crop_collection(self):
        p=self.d/'file.npz'
        np.savez(p,depth=np.ones((3,3)),T_wc=np.eye(4),K=np.eye(3))
        rec=dict(file=p.name,scene='s',t=0,cam='c',crop='l',track='p',u=1,v=0,
                 sigma_px=2,scale=2,mode='axial_z',quality=.8,floor_z=0,f_px=100)
        save(self.d/'index.csv',[rec])
        collect(self.d/'index.csv',self.d/'obs.csv')
        m=parse(read(self.d/'obs.csv')[0])
        np.testing.assert_allclose(m.point,[2,0,2])

    def test_visibility(self):
        make(self.d)
        extract(self.d/'visibility.npz',self.d/'cameras.json',self.d/'v.csv',.05)
        rows=read(self.d/'v.csv')
        self.assertEqual([r['track'] for r in rows],['near','near'])

    def test_deduplicate(self):
        make(self.d)
        rows=read(self.d/'obs.csv')[:2]
        self.assertEqual(len(dedup(rows)),1)
        self.assertEqual(dedup(rows)[0].quality,.85)
        rows[1]['cx']=9
        with self.assertRaises(ValueError): dedup(rows)

    def test_stationary(self):
        row=dict(scene='s',t=0,end_s=2,track='a',cam='f',cx=0,cy=0,cz=1,gx=1,gy=0,gz=0)
        _,s=revisits([row,{**row,'t':.2,'cam':'virtual'}],self.cfg)
        self.assertEqual(s[-1]['any_n'],0)

    def test_censor_and_cross(self):
        r=dict(scene='s',t=0,end_s=1.,track='a',cam='f',cx=0,cy=0,cz=1,gx=1,gy=0,gz=0)
        seen=[r,{**r,'t':.5,'cam':'r','cy':.5},{**r,'t':.5,'cam':'b','cy':.6},
              {**r,'t':.8,'cam':'b','cy':.8}]
        events,s=revisits(seen,self.cfg,[{**r,'ego_x':-5,'ego_y':0,'yaw_rad':0}])
        self.assertEqual(events[0]['band'],'2-5')
        self.assertEqual(s[0]['two_times_n'],0)
        self.assertEqual(s[1]['two_times_n'],1)
        self.assertEqual(s[0]['cross_n'],1)
        self.assertEqual(s[-1]['censored'],1)
        self.assertIsNone(s[-1]['any_pct'])

    def test_causal_prefix(self):
        make(self.d)
        data=read(self.d/'obs.csv')
        early=infer([r for r in data if float(r['t'])<=.8],self.cfg)
        full=infer(data,self.cfg)
        self.assertEqual(early,[r for r in full if r['t']<=.8])

    def test_decision_evidence_and_stillness(self):
        lines=[]
        for i,y in enumerate([0,0,.35,.7]):
            ray=unit(np.array([2.,-y,-1.]))
            lines.append(dict(scene='x',t=i/10,track='q',cam='f',crop='a',cx=0,cy=y,cz=1,
                              **xyz('d',ray),range_m=1.5,floor_z=0,quality=1,f_px=250,sigma_px=1,visible='1'))
        values=[r for r in infer(lines,self.cfg) if r['method']=='C']
        self.assertEqual(values[1]['votes'],0)
        self.assertEqual(values[-1]['status'],'floor')
        self.assertAlmostEqual(values[-1]['pz'],0.)

    def test_clearance(self):
        r=dict(yaw_rad=np.pi/2,ego_x=0,ego_y=0)
        self.assertAlmostEqual(clearance(np.array([0,3,0]),r,self.cfg),3.-4.87/2)
        self.assertAlmostEqual(clearance(np.array([2,0,1]),r,self.cfg),2.-1.96/2)

    def test_map_ghost_and_missing(self):
        row=dict(scene='s',track='k',t=0,method='B',dt_s=.1,offsets_cm='-2|12')
        r=sections([row,{**row,'t':.1,'dt_s':.3,'offsets_cm':''}],self.cfg)[0]
        self.assertAlmostEqual(r['duplicate_s'],.1)
        self.assertAlmostEqual(r['missing_pct'],75)

    def test_unpaired_sections(self):
        row=dict(scene='s',track='k',t=0,method='B',dt_s=.1,offsets_cm='-2|12')
        with self.assertRaises(ValueError):
            sections([row,{**row,'t':.1,'method':'C'}],self.cfg)

    def test_latency(self):
        r=[dict(scene='a',method='x',capture_s=i,display_s=str(i+.11) if i else '') for i in range(3)]
        z=timing(r)[0]
        self.assertAlmostEqual(z['dropped_pct'],100/3)
        self.assertAlmostEqual(z['p95_ms'],110)

    def test_full_run_and_optional_a(self):
        make(self.d)
        first=read(self.d/'truth.csv')[0]
        save(self.d/'A.csv',[dict(scene=first['scene'],track=first['track'],t=first['t'],
                                 px=0,py=1,pz=2)])
        out=self.d/'out'
        run(self.d,out,True)
        compare(out,self.d/'comp')
        metrics=read(out/'point_metrics.csv')
        self.assertEqual({r['band'] for r in read(out/'revisit_by_band.csv')},{'0-2','2-5'})
        self.assertTrue(any(r['method']=='A' and float(r['missing_pct'])>90 for r in metrics))
        self.assertTrue((self.d/'comp'/'paired.csv').exists())
        self.assertNotIn('D_', (out/'predictions.csv').read_text())
        self.assertEqual(json.loads((out/'manifest.json').read_text())['data'],'SYNTHETIC CHECK ONLY')
        with self.assertRaises(ValueError): run(self.d,out)

if __name__=='__main__':
    unittest.main()
