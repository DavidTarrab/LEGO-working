"""Checks study design and strict source generation, independent of model weights."""
import importlib.util
from pathlib import Path
import sqlite3
import tempfile
import unittest

from measure_dream_execution import balanced_orders, selected_cases, CONDITIONS
from summarize_dream_execution import distribution, union_ns, paired_bootstrap, profile_sqlite

class DreamMeasurementsTests(unittest.TestCase):
    def test_interval_union_and_nested_tail_conventions(self):
        self.assertEqual(union_ns([(4,9),(1,5),(12,13),(2,3)]),9)
        self.assertEqual(union_ns([]),0)
        with self.assertRaises(ValueError):union_ns([(2,1)])
        d=distribution(list(range(1,101)))
        self.assertEqual((d['p50'],d['p95'],d['p99_descriptive']),(50,95,99))

    def test_bootstrap_resamples_paired_blocks(self):
        d=paired_bootstrap([1,2,3],[2,4,6])
        self.assertAlmostEqual(d['percent_change'],100)
        self.assertEqual(d['paired_round_bootstrap_95_percentile_interval'],[100,100])

    def test_trace_excludes_warmup_other_pid_and_unions_overlap(self):
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'trace.sqlite';db=sqlite3.connect(path)
            db.executescript('''
              CREATE TABLE StringIds(id INTEGER,value TEXT);
              CREATE TABLE NVTX_EVENTS(start INTEGER,end INTEGER,text TEXT,textId INTEGER,globalTid INTEGER);
              CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL(start INTEGER,end INTEGER,globalPid INTEGER,shortName INTEGER);
              CREATE TABLE CUPTI_ACTIVITY_KIND_MEMCPY(start INTEGER,end INTEGER,globalPid INTEGER,copyKind INTEGER,bytes INTEGER);
              CREATE TABLE CUPTI_ACTIVITY_KIND_RUNTIME(nameId INTEGER);
              INSERT INTO StringIds VALUES(1,'cudaGraphLaunch'),(2,'kernel');
              INSERT INTO CUPTI_ACTIVITY_KIND_RUNTIME VALUES(1);
            ''')
            pid=123<<24;tid=pid+77
            for sequence in range(1,5):
                start=sequence*2000000000
                db.execute('insert into NVTX_EVENTS values(?,?,?,?,?)',(start,start+1800000000,'request:'+str(sequence),None,tid))
                for step in range(32):
                    a=start+step*50000000
                    db.execute('insert into NVTX_EVENTS values(?,?,?,?,?)',(a,a+20000000,'forward',None,tid))
                    db.execute('insert into CUPTI_ACTIVITY_KIND_KERNEL values(?,?,?,?)',(a+1000000,a+8000000,pid,2))
                    db.execute('insert into CUPTI_ACTIVITY_KIND_KERNEL values(?,?,?,?)',(a,a+15000000,124<<24,2))
                    db.execute('insert into CUPTI_ACTIVITY_KIND_MEMCPY values(?,?,?,?,?)',(a+4000000,a+10000000,pid,2,608256))
            db.commit();db.close()
            result=profile_sqlite(path)
            self.assertEqual(result['forward_count'],96)
            self.assertEqual(result['kernel_ms_nested']['n'],96)
            self.assertEqual(result['forward_gpu_busy_union_ms']['mean'],9)
            self.assertEqual(result['copy_groups']['2']['bytes'],96*608256)
            self.assertEqual(result['cuda_graph_launch_calls_full_trace'],1)

    def test_counterbalance(self):
        orders=balanced_orders();names={c[0] for c in CONDITIONS}
        self.assertEqual(len(orders),6)
        for order in orders:self.assertEqual(set(order),names)
        for position in zip(*orders):self.assertEqual(set(position),names)
        pairs=[(a,b) for order in orders for a,b in zip(order,order[1:])]
        self.assertEqual(len(set(pairs)),30)

    def test_selection_is_two_per_action_in_original_order(self):
        cases=[{'case_id':str(i),'expected_action':str(i%3)} for i in range(18)]
        self.assertEqual(selected_cases(cases),cases[:6])
        with self.assertRaises(ValueError):selected_cases(cases[:4])

    def test_generator_pin_and_disabled_control(self):
        root=Path(__file__).resolve().parents[1]
        path=root/'tools/native-dream-measurements/generate.py'
        spec=importlib.util.spec_from_file_location('generate_dream_measurements',path)
        module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
        source=(root/'tools/native-diffusion/LegoDiffusionWorker.cpp').read_bytes()
        output=module.generate(source)
        self.assertIn('cp.cb_eval=MeasurementHooks::evaluate',output)
        self.assertIn('if(measurement.observer!="none")',output)
        self.assertIn('diffusion["measurement"]=measurement.result()',output)
        with self.assertRaises(ValueError):module.generate(source+b'\n')

if __name__=='__main__':unittest.main()
