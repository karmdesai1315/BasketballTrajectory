import csv
import json
import tempfile
import unittest
from pathlib import Path
import numpy as np
from basketball.core import BallTracker, Detection, fit_trajectory, forecast, feature_vector, pose_angles
from basketball.pipeline import Analyzer, replay, write_json
from basketball.demo import synthetic_source
from basketball.learning import ShotNet, load_examples, train_manifest
from basketball.data import evaluate_tracks, evaluate_trajectory, split_annotations


class GeometryTests(unittest.TestCase):
    def rows(self, n=30, vx=200):
        rows=[]
        for i in range(n):
            t=i/60; x=100+vx*t; y=400-500*t+250*t*t
            rows.append(dict(t=t,x=x,y=y,raw_x=x,raw_y=y,radius=5,confidence=1,observed=True,segment=0))
        return rows

    def test_analytic_future_intersection(self):
        rows=self.rows()
        # 400 - 500t + 250t^2 = 200 -> descending root = 1 + sqrt(.2)
        t=1+np.sqrt(.2); expected_x=100+200*t
        r=forecast(rows,[expected_x-30,195,expected_x+30,205])
        self.assertEqual(r['prediction'],'likely_make')
        self.assertAlmostEqual(r['crossing_t'],t,places=7)
        self.assertAlmostEqual(r['crossing_x'],expected_x,places=7)
        miss=forecast(rows,[expected_x+60,195,expected_x+100,205])
        self.assertEqual(miss['prediction'],'likely_miss')

    def test_vertical_trajectory(self):
        r=forecast(self.rows(vx=0),[75,195,125,205])
        self.assertEqual(r['prediction'],'likely_make')

    def test_no_forecast_after_crossing(self):
        r=forecast(self.rows(n=110),[350,195,450,205])
        self.assertEqual(r['prediction'],'unknown')

    def test_non_ballistic_and_insufficient(self):
        self.assertEqual(forecast(self.rows(4),[0,10,20,20])['prediction'],'unknown')
        rows=self.rows()
        for row in rows: row['raw_y']=-row['raw_y']
        self.assertEqual(forecast(rows,[0,10,20,20])['status'],'non_ballistic_fit')

    def test_fit_resists_single_outlier(self):
        rows=self.rows(); rows[15]['raw_x']+=150
        r=forecast(rows,[360,195,420,205])
        self.assertAlmostEqual(r['crossing_x'],100+200*(1+np.sqrt(.2)),delta=8)

    def test_pose_angles(self):
        k=np.zeros((17,3)); k[:,2]=1
        k[5,:2]=[0,0]; k[7,:2]=[1,0]; k[9,:2]=[1,1]
        self.assertAlmostEqual(pose_angles(k)['left_elbow'],90)
        self.assertFalse(pose_angles(np.zeros((17,3)))['valid'])


class TrackingTests(unittest.TestCase):
    def test_missing_clutter_and_gap(self):
        tracker=BallTracker(gate=100,max_gap=.2)
        for i in range(20):
            t=i/60; ball=Detection([100+100*t-5,200-200*t-5,100+100*t+5,200-200*t+5],.9)
            clutter=Detection([800,500,820,520],.99)
            detections=[ball] if i==0 else [ball,clutter]
            if i==10: detections=[]
            r=tracker.update(t,detections)
            self.assertEqual(r['observed'],i!=10)
            self.assertLess(abs(r['x']-(100+100*t)),10)
        r=tracker.update(1.,[Detection([300,300,310,310],.9)])
        self.assertEqual(r['segment'],1)

    def test_duplicate_timestamp_rejected(self):
        tracker=BallTracker(); tracker.update(0,[])
        with self.assertRaises(ValueError): tracker.update(0,[])

    def test_predictions_are_frozen_and_causal(self):
        source=synthetic_source(); analyzer=Analyzer(source['hoop'])
        snapshot=None
        for frame in source['frames']:
            analyzer.step(frame['frame'],frame['t'],[Detection(**d) for d in frame['detections']])
            if len(analyzer.forecasts)==1 and snapshot is None:
                snapshot=json.dumps(analyzer.forecasts[0],sort_keys=True)
        self.assertEqual(snapshot,json.dumps(analyzer.forecasts[0],sort_keys=True))
        self.assertEqual([r['window'] for r in analyzer.forecasts],[5,10,20,30])
        self.assertEqual(analyzer.forecasts[-1]['quadratic']['prediction'],'likely_make')
        for f in analyzer.forecasts:
            self.assertLessEqual(f['quadratic'].get('fit',{}).get('last_t',f['t']),f['t'])

    def test_neural_windows_suppressed_after_rim_height_crossing(self):
        analyzer=Analyzer([90,95,110,105],windows=(5,))
        for i,y in enumerate([80,90,99,103,110]):
            analyzer.step(i,i*.05,[Detection([95,y-2,105,y+2],.9)])
        self.assertEqual(analyzer.forecasts,[])


class LearningTests(unittest.TestCase):
    def test_feature_prefix_has_mask_and_no_future(self):
        rows=GeometryTests().rows(35)
        x=feature_vector(rows,[300,200,360,210])
        rows[34]['raw_x']=1e9
        np.testing.assert_array_equal(x,feature_vector(rows,[300,200,360,210]))
        padded=feature_vector(rows[:5],[300,200,360,210]).reshape(30,-1)
        self.assertEqual(padded[:, -1].sum(),5)
        self.assertTrue(np.all(padded[5:]==0))

    def test_mlp_learns_and_roundtrips(self):
        rng=np.random.default_rng(7); x=rng.normal(size=(160,390)); y=(x[:,0]>0).astype(int)
        # Other dimensions do not carry meaningful signal in this controlled test.
        x[:,1:]=0
        net=ShotNet(); net.train(x[:120],y[:120],x[120:],y[120:],epochs=150)
        self.assertGreater(np.mean((net.predict(x[120:])>=.5)==y[120:]),.9)
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'model.npz'; net.save(path)
            np.testing.assert_allclose(net.predict(x),ShotNet.load(path).predict(x))

    def test_manifest_rejects_group_leakage(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); source=synthetic_source(); write_json(root/'input.json',source)
            replay(root/'input.json',root/'shot')
            rows=[dict(id='a',group='session',split='train',label=1,result='shot/result.json',release_t=0,contact_t=1.4),
                  dict(id='b',group='session',split='test',label=0,result='shot/result.json',release_t=0,contact_t=1.4)]
            write_json(root/'manifest.json',rows)
            with self.assertRaisesRegex(ValueError,'leakage'):
                load_examples(root/'manifest.json')

    def test_contact_frame_never_enters_features(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); source=synthetic_source(); write_json(root/'input.json',source)
            replay(root/'input.json',root/'shot')
            write_json(root/'manifest.json',[dict(id='a',group='session',split='train',label=1,
                                                result='shot/result.json',release_t=0,contact_t=.2)])
            examples=load_examples(root/'manifest.json')
            self.assertTrue(all(r['t']<.2 for d in examples for r in d['rows']))
            self.assertTrue(all(d['window']<20 for d in examples))

    def test_session_split_and_paths(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); rows=[dict(id=str(i),group=str(i//2),video='a.mp4') for i in range(20)]
            write_json(root/'in.json',rows); split_annotations(root/'in.json',root/'out.json')
            result=json.loads((root/'out.json').read_text()); seen={}
            for row in result:
                self.assertTrue(Path(row['video']).is_absolute())
                if row['group'] in seen: self.assertEqual(seen[row['group']],row['split'])
                seen[row['group']]=row['split']


class EndToEndTests(unittest.TestCase):
    def test_future_trajectory_metric_excludes_fit_frames(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); source=synthetic_source(); write_json(root/'input.json',source)
            replay(root/'input.json',root/'shot')
            with (root/'truth.csv').open('w',newline='') as f:
                writer=csv.DictWriter(f,fieldnames=['frame','x','y','visible']);writer.writeheader();writer.writerows(source['truth']['frames'])
            report=evaluate_trajectory(root/'shot/result.json',root/'truth.csv')
            rows=[r for r in report['errors'] if r['window']==30 and r['method']=='quadratic']
            self.assertTrue(all(r['n']>0 for r in rows))
            self.assertLess(rows[-1]['rmse_px'],20)

    def test_replay_make_miss_and_human_center_evaluation(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            for name,made in (('make',True),('miss',False)):
                source=synthetic_source(made=made); write_json(root/f'{name}.json',source)
                r=replay(root/f'{name}.json',root/name)
                self.assertEqual(r['forecasts'][-1]['quadratic']['prediction'],'likely_make' if made else 'likely_miss')
                self.assertTrue((root/name/'tracks.csv').exists())
                self.assertTrue((root/name/'trajectory.svg').exists())
                with (root/'truth.csv').open('w',newline='') as f:
                    writer=csv.DictWriter(f,fieldnames=['frame','x','y','visible']);writer.writeheader();writer.writerows(source['truth']['frames'])
                report=evaluate_tracks(root/name/'result.json',root/'truth.csv')
                self.assertGreater(report['coverage'],.8)
                self.assertLess(report['center_rmse_px'],3)

    def test_train_and_evaluate_on_separate_synthetic_groups(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); manifest=[]
            for split,groups in [('train',range(6)),('val',range(6,8)),('test',range(8,10))]:
                for group in groups:
                    for label in (0,1):
                        ident=f'{group}_{label}';source=synthetic_source(seed=40+group,made=bool(label))
                        write_json(root/f'{ident}.json',source);replay(root/f'{ident}.json',root/ident)
                        manifest.append(dict(id=ident,group=str(group),split=split,label=label,
                                             result=f'{ident}/result.json',release_t=0.,contact_t=source['truth']['contact_t']))
            write_json(root/'manifest.json',manifest)
            report=train_manifest(root/'manifest.json',root/'model.npz',epochs=80)
            self.assertEqual(report['unique_shots'],{'train':12,'val':4,'test':4})
            self.assertEqual(report['test']['30']['n'],4)
            self.assertTrue(np.isfinite(report['test']['30']['log_loss']))


if __name__=='__main__':
    unittest.main()
