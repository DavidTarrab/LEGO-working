from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from types import SimpleNamespace

from measure_http import game_origin, validate_warmup_record


class MeasurementTests(unittest.TestCase):
    def test_idle_lead_in_moves_arrivals_without_changing_native_origin(self):
        from measure_http import shifted_arrival_origin
        origin=1234567890123
        self.assertEqual(shifted_arrival_origin(origin,10000000,15,has_game_window=True),origin+150000000)
        self.assertEqual(shifted_arrival_origin(origin,10000000,0,has_game_window=False),origin)
        for offset in (-1,31,float('nan'),float('inf')):
            with self.assertRaises(ValueError):shifted_arrival_origin(origin,10000000,offset,has_game_window=True)
        with self.assertRaises(ValueError):shifted_arrival_origin(origin,10000000,15,has_game_window=False)

    def test_arrival_case_trace_is_balanced_reproducible_and_preserves_legacy_default(self):
        from measure_http import arrival_case_order
        self.assertEqual(arrival_case_order(8,3),[0,1,2,0,1,2,0,1])
        order=arrival_case_order(18,6,1729)
        self.assertEqual(order,arrival_case_order(18,6,1729))
        self.assertNotEqual(order,arrival_case_order(18,6,1730))
        for index in range(0,18,6):self.assertEqual(sorted(order[index:index+6]),list(range(6)))

    def test_delayed_arrivals_keep_real_native_origin_and_never_dispatch_early(self):
        from measure_http import measure
        clock=SimpleNamespace(frequency=1000,ticks=1000);clock.now=lambda:clock.ticks
        dispatched=[]
        def sleep(seconds):clock.ticks+=round(seconds*1000)
        def http(uri,value=None,**kwargs):
            if uri.endswith('/health'):return {'status':'ok','model':'unit-test-no-GPU'}
            dispatched.append(clock.ticks);clock.ticks+=10
            return {'content':'x','timings':{'prompt_n':1,'prompt_ms':0,'predicted_n':1,'predicted_ms':10,'predicted_per_second':100}}
        with tempfile.TemporaryDirectory() as temporary:
            out=Path(temporary)/'offset'
            with patch('measure_http.QpcClock',return_value=clock),patch('measure_http.http_json',side_effect=http),patch('measure_http.time.sleep',side_effect=sleep),patch('measure_http.game_origin',return_value=1000):
                measure(SimpleNamespace(output_dir=out,server='http://unit-test',tokens=1,steps=None,prompt='x',warmup=0,
                    window_file=Path(temporary)/'genuine-window-unit-fixture.json',seconds=1,apm=60,arrival_offset_seconds=15))
            config=json.loads((out/'config.json').read_text());window=json.loads((out/'measurement.json').read_text())
            self.assertEqual(config['native_window_start_qpc_ticks'],'1000')
            self.assertEqual(window['start_qpc_ticks'],'16000')
            self.assertEqual(dispatched,[16000])

    def test_fixed_deadline_does_not_shrink_when_offered_rate_exceeds_service(self):
        from measure_http import measure
        clock=SimpleNamespace(frequency=1000,ticks=0)
        clock.now=lambda:clock.ticks
        def sleep(seconds):clock.ticks+=round(seconds*1000)
        def http(uri,value=None,**kwargs):
            if uri.endswith('/health'):return {'status':'ok','model':{'model_id':'stub-not-performance-evidence'},'timing_source':'diffusion-host-wall-v1'}
            clock.ticks+=150
            return {'content':'dodge','timings':{'prompt_n':1,'prompt_ms':0,'predicted_n':1,'predicted_ms':150,'predicted_per_second':6.67}}
        with tempfile.TemporaryDirectory() as temporary:
            out=Path(temporary)/'fixed'
            with patch('measure_http.QpcClock',return_value=clock),patch('measure_http.http_json',side_effect=http),patch('measure_http.time.sleep',side_effect=sleep):
                measure(SimpleNamespace(output_dir=out,server='http://stub',tokens=16,steps=None,prompt='stub',
                    workload_file=None,prompt_format='legacy-compat',warmup=0,window_file=None,seconds=1,apm=600,deadline_ms=300))
            result=json.loads((out/'summary.json').read_text());config=json.loads((out/'config.json').read_text())
            self.assertGreater(result['skipped_arrivals'],0)
            self.assertEqual(result['deadline_misses'],0)
            self.assertEqual(config['deadline_ms'],300)
            self.assertEqual(config['deadline_mode'],'fixed-application')

    def test_native_gate_required_and_old_packages_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary)/'measurement.json'
            clock = SimpleNamespace(frequency=1000, now=lambda: 1100)
            value = {'qpc_frequency': 1000, 'start_qpc_ticks': '1000', 'complete': False}
            path.write_text(json.dumps(value))
            with self.assertRaisesRegex(ValueError, 'foreground gate'):
                game_origin(path, clock, require_focus_gate=True)
            value.update(schema_version=2, focus_gate_satisfied=True, focus_lead_in_seconds=2)
            path.write_text(json.dumps(value))
            with self.assertRaisesRegex(ValueError, 'foreground gate'):
                game_origin(path, clock, require_focus_gate=True)
            value.update(schema_version=3, focus_visibility_checked=True)
            path.write_text(json.dumps(value))
            self.assertEqual(game_origin(path, clock, require_focus_gate=True), 1000)
            payload=path.read_text()
            with patch.object(Path,'read_text',side_effect=[PermissionError('writer holds file'),payload]):
                self.assertEqual(game_origin(path, clock, require_focus_gate=True),1000)
            value['complete'] = True
            path.write_text(json.dumps(value))
            with self.assertRaisesRegex(ValueError, 'already complete'):
                game_origin(path, clock, require_focus_gate=True)

    def test_warmup_evidence_must_match_request_and_server(self):
        body = {'prompt': 'test', 'n_predict': 16}
        self.assertEqual(validate_warmup_record(None, body, 'http://localhost:1'), (0, None))
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary)/'warmup.json'
            value = {'schema_version': 1, 'server': 'http://localhost:1', 'request': body,
                     'response': {'content': 'done', 'timings': {}},
                     'completed_utc': (datetime.now(timezone.utc)-timedelta(seconds=1)).isoformat()}
            path.write_text(json.dumps(value))
            count, sha = validate_warmup_record(path, body, 'http://localhost:1/')
            self.assertEqual(count, 1)
            self.assertEqual(len(sha), 64)
            with self.assertRaisesRegex(ValueError, 'does not match'):
                validate_warmup_record(path, {**body, 'n_predict': 32}, 'http://localhost:1')
            with self.assertRaisesRegex(ValueError, 'does not match'):
                validate_warmup_record(path, body, 'http://localhost:2')
            value['completed_utc'] = (datetime.now(timezone.utc)+timedelta(hours=1)).isoformat()
            path.write_text(json.dumps(value))
            with self.assertRaisesRegex(ValueError, 'timestamp'):
                validate_warmup_record(path, body, 'http://localhost:1')
