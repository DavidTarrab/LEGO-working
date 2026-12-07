"""Regression: metadata setup must not consume the offered-arrival window."""
import csv
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import measure_http as module


class Clock:
    frequency=1_000_000
    def __init__(self,start=0):self.ticks=start
    def now(self):return self.ticks
    def sleep(self,seconds):self.ticks+=round(seconds*self.frequency)


class MeasurementOriginTests(unittest.TestCase):
    def trial(self,root,game):
        clock=Clock(8_000_000 if game else 0)
        args=SimpleNamespace(server='http://fixture',output_dir=root/'trial',seconds=2,apm=60,warmup=0,
            window_file=Path('native-game-window.json') if game else None,tokens=1)
        plan=dict(cases=[dict(case_id='case',expected_action='attack',request={'prompt':'fixture'})],
            workload_contract=None,workload_sha256=None,prompt_format='raw',template_date=None,first_user_prompt='fixture')
        def snapshot():
            clock.sleep(2)  # Expensive Git/hash work; would consume the entire window.
            return dict(git_revision='fixture',dirty=False,source_sha256={})
        def http(uri,*args,**kwargs):
            if uri.endswith('/health'):return dict(status='ok',timing_source='fixture')
            clock.sleep(.1)
            return dict(content='fixture',stop_type='eos',timings=dict(prompt_n=1,prompt_ms=0,
                predicted_n=1,predicted_ms=100,predicted_per_second=10))
        def origin(*args,**kwargs):
            self.assertEqual(clock.now(),10_000_000,'Source setup must finish before waiting for the native game origin')
            return 10_000_000
        with patch.object(module,'QpcClock',return_value=clock),patch.object(module,'source_manifest',side_effect=snapshot),\
             patch.object(module,'http_json',side_effect=http),patch.object(module,'request_plan',return_value=plan),\
             patch.object(module.time,'sleep',side_effect=clock.sleep),patch.object(module,'game_origin',side_effect=origin):
            module.measure(args)
        measurement=json.loads((args.output_dir/'measurement.json').read_text())
        summary=json.loads((args.output_dir/'summary.json').read_text())
        with (args.output_dir/'llm.csv').open(newline='',encoding='utf-8') as stream:rows=list(csv.DictReader(stream))
        self.assertEqual(summary['actions'],2)
        self.assertEqual(summary['skipped_arrivals'],0)
        self.assertEqual(summary['elapsed_seconds'],2)
        self.assertEqual([float(r['arrival_lateness_ms']) for r in rows],[0,0])
        self.assertEqual(int(measurement['start_qpc_ticks']),10_000_000 if game else 2_000_000)

    def test_standalone_setup_does_not_skip_offered_requests(self):
        with tempfile.TemporaryDirectory() as directory:self.trial(Path(directory),False)

    def test_native_game_origin_remains_authoritative(self):
        with tempfile.TemporaryDirectory() as directory:self.trial(Path(directory),True)


if __name__=='__main__':unittest.main()
