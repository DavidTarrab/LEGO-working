import unittest
from pathlib import Path
import tempfile
from types import SimpleNamespace
from unittest.mock import patch
from measure_http import measure
from summarize_controlled_baseline import distribution,wilson
from summarize_controlled_baseline import load_trial


class ControlledStatisticsTests(unittest.TestCase):
    def test_report_reads_the_actual_measurement_client_csv_and_validates_row_accounting(self):
        clock=SimpleNamespace(frequency=1000,ticks=0);clock.now=lambda:clock.ticks
        def sleep(seconds):clock.ticks+=round(seconds*1000)
        def http(uri,body=None,**kwargs):
            if uri.endswith('/health'):return {'status':'ok'}
            clock.ticks+=150
            return {'content':'synthetic-test-only','timings':{'prompt_n':1,'prompt_ms':0,'predicted_n':1,'predicted_ms':150,'predicted_per_second':6.67}}
        with tempfile.TemporaryDirectory() as directory:
            block=Path(directory);out=block/'measurement'
            with patch('measure_http.QpcClock',return_value=clock),patch('measure_http.http_json',side_effect=http),patch('measure_http.time.sleep',side_effect=sleep),\
                 patch('measure_http.source_manifest',return_value={'dirty':False,'git_revision':'synthetic-not-performance'}):
                measure(SimpleNamespace(output_dir=out,server='http://synthetic',tokens=16,steps=None,prompt='synthetic',
                    workload_file=None,prompt_format='legacy-compat',warmup=0,window_file=None,seconds=1,apm=600,deadline_ms=300))
            with patch('summarize_controlled_baseline.gpu_summary',return_value={'scope':'synthetic-test-only'}):
                result=load_trial(block,{'architecture':'synthetic'},'+0000')
            self.assertEqual(result['latency_ms']['n'],result['actions'])
            self.assertGreater(result['actions'],0)
            self.assertEqual(result['output_tokens']['mean'],1)

    def test_run_variation_and_interpolated_quantiles(self):
        d=distribution([1,2,3])
        self.assertEqual(d['sample_sd'],1)
        self.assertEqual(d['p50'],2)
        self.assertAlmostEqual(d['p95'],2.9)
        self.assertIsNone(distribution([1])['sample_sd'])
        self.assertEqual(distribution([]),{'n':0})

    def test_wilson_interval_exposes_uncertainty_even_with_no_observed_errors(self):
        lower,upper=wilson(96,96)
        self.assertAlmostEqual(lower,.961524,places=5)
        self.assertAlmostEqual(upper,1)
        low,high=wilson(48,96)
        self.assertAlmostEqual(low+high,1)
        with self.assertRaises(ValueError):wilson(2,1)


if __name__=='__main__':unittest.main()
