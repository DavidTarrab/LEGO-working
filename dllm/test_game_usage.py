import unittest
from contextlib import closing
import json
from pathlib import Path
import sqlite3
import tempfile
from analyze_game_usage import merge_intervals,complement,analyze

class GameUsageIntervalsTests(unittest.TestCase):
    def test_gpu_union_never_counts_overlapping_queues_twice(self):
        self.assertEqual(merge_intervals([(4,8),(1,5),(8,9),(12,12)]),[(1,9)])
    def test_candidate_gaps_clip_to_genuine_window(self):
        self.assertEqual(complement([(-4,2),(4,7),(6,8),(12,18)],0,15),[(2,4),(8,12)])
        self.assertEqual(complement([],10,20),[(10,20)])

class GraphTraceWindowTests(unittest.TestCase):
    def setUp(self):
        self.directory=tempfile.TemporaryDirectory();self.addCleanup(self.directory.cleanup)
        self.root=Path(self.directory.name);(self.root/'render').mkdir()
        self.native={'complete':True,'focus_gate_satisfied':True,'qpc_frequency':1000000000,
                     'start_qpc_ticks':'100','end_qpc_ticks':'300'}
        self.window=self.native|{'start_qpc_ticks':'150','end_qpc_ticks':'250'}
        (self.root/'render/measurement.json').write_text(json.dumps(self.native),encoding='utf-8')
        (self.root/'experiment.json').write_text(json.dumps({'game_process_id':7}),encoding='utf-8')
        self.selected=self.root/'active.json';self.selected.write_text(json.dumps(self.window),encoding='utf-8')
        with closing(sqlite3.connect(self.root/'gpu-timeline.sqlite')) as db:
            db.executescript('''
                create table TARGET_INFO_SESSION_START_TIME(systemClockNs integer);
                insert into TARGET_INFO_SESSION_START_TIME values(0);
                create table StringIds(id integer,value text);
                insert into StringIds values(1,'IDXGISwapChain::Present');
                create table DX12_WORKLOAD(start integer,end integer,globalTid integer);
                create table DXGI_API(start integer,globalTid integer,nameId integer);
                create table CUPTI_ACTIVITY_KIND_GRAPH_TRACE(start integer,end integer,globalPid integer);
            ''')
            db.executemany('insert into DX12_WORKLOAD values(?,?,?)',[(160,170,7<<24),(210,230,7<<24)])
            db.executemany('insert into DXGI_API values(?,?,1)',[(t,7<<24) for t in (155,190,245)])
            db.execute('insert into CUPTI_ACTIVITY_KIND_GRAPH_TRACE values(140,270,?)',(11<<24,))
            db.commit()

    def test_graph_only_model_is_accepted_and_union_clips_to_real_subset(self):
        result,intervals=analyze(self.root,model_pid=11,window_file=self.selected)
        self.assertEqual(result['model_graph_count'],1)
        self.assertEqual(result['model_kernel_count'],0)
        self.assertEqual(result['model_kernel_ms_nested'],{'n':0})
        self.assertEqual(intervals['model_intervals_ns'],[(150,250)])
        self.assertAlmostEqual(result['model_recorded_gpu_union_ms'],.0001)
        self.assertEqual(json.loads((self.root/'render/measurement.json').read_text()),self.native)

    def test_other_process_graphs_cannot_qualify_actual_model(self):
        with self.assertRaisesRegex(ValueError,'Actual model PID'):
            analyze(self.root,model_pid=12,window_file=self.selected)

    def test_selected_window_requires_native_frequency(self):
        self.selected.write_text(json.dumps(self.window|{'qpc_frequency':10000000}),encoding='utf-8')
        with self.assertRaisesRegex(ValueError,'same frequency'):
            analyze(self.root,model_pid=11,window_file=self.selected)

    def test_selected_window_cannot_extend_beyond_native_record(self):
        self.selected.write_text(json.dumps(self.window|{'end_qpc_ticks':'400'}),encoding='utf-8')
        with self.assertRaisesRegex(ValueError,'contained'):
            analyze(self.root,model_pid=11,window_file=self.selected)

    def test_profiler_errors_are_preserved_and_rejected(self):
        with closing(sqlite3.connect(self.root/'gpu-timeline.sqlite')) as db:
            db.executescript("create table DIAGNOSTIC_EVENT(severity integer,text text); insert into DIAGNOSTIC_EVENT values(3,'CUPTI graph-ID failure');")
            db.commit()
        with self.assertRaisesRegex(ValueError,'Profiler error diagnostics'):
            analyze(self.root,model_pid=11,window_file=self.selected)
        self.assertEqual(json.loads((self.root/'trace-diagnostics-private.json').read_text())[0]['severity'],3)

if __name__=='__main__':unittest.main()
