from collections import Counter
from copy import deepcopy
from pathlib import Path
import unittest
from unittest.mock import patch

from controlled_baseline import paired_cells,performance_subset,verify_launch,verify_offered_pair
from response_contract import load_workload
from controlled_baseline import fixed_service_continuation


class ControlledPlanTests(unittest.TestCase):
    def test_posttest_orchestration_repair_cannot_change_models_service_or_inference_code(self):
        keys=('contract','quality_target','heldout_sha256','calibration_sha256','performance_workload_sha256',
              'performance_case_ids','subset_seed','deadline_ms','template_date','context','threads',
              'outstanding_requests','cross_request_prompt_cache','environment','cache_dir','gpu',
              'gpu_sampler_sha256','rates','seconds','repetitions','preconditioning_seconds')
        base={key:None for key in keys};base.update(native={'tokens':35},ar={'tokens':64},source={'source_sha256':{name:'same' for name in
            ('ar_backend.py','native_backend.py','measure_http.py','response_contract.py','runtime.py','moe_routing.py','benchmark_native_migration.py')}})
        code=Path(__file__).with_name('controlled_baseline.py').read_text()
        with patch('controlled_baseline.subprocess.check_output',return_value=code):
            fixed_service_continuation(base,deepcopy(base),'test-only')
            changed=deepcopy(base);changed['native']['tokens']=40
            with self.assertRaises(ValueError):fixed_service_continuation(base,changed,'test-only')
            changed=deepcopy(base);changed['source']['source_sha256']['measure_http.py']='changed'
            with self.assertRaises(ValueError):fixed_service_continuation(base,changed,'test-only')

    def test_adjacent_pairs_are_counterbalanced_and_share_arrival_seed(self):
        plan=paired_cells([12,48,96,192,384],3)
        self.assertEqual(len(plan),30)
        first=Counter()
        for a,b in zip(plan[::2],plan[1::2]):
            self.assertEqual(a['apm'],b['apm'])
            self.assertEqual(a['case_order_seed'],b['case_order_seed'])
            self.assertEqual({a['architecture'],b['architecture']},{'ar','native'})
            first[a['architecture']]+=1
        self.assertEqual(sorted(first.values()),[7,8])
        for rate in (12,48,96,192,384):
            starts=[r['architecture'] for r in plan if r['apm']==rate and r['order_in_pair']==0]
            self.assertEqual(set(starts),{'ar','native'})
            self.assertEqual(starts[0],starts[2])
            self.assertNotEqual(starts[0],starts[1])
        for repeat in (1,2,3):
            self.assertEqual(Counter((r['apm'],r['architecture']) for r in plan if r['round']==repeat),
                             Counter((r,a) for r in [12,48,96,192,384] for a in ('ar','native')))
        for rates in ([],[12,12],[0],[1.5]):
            with self.assertRaises(ValueError):paired_cells(rates,3)

    def test_performance_inputs_are_balanced_and_do_not_depend_on_outputs(self):
        workload,_=load_workload(Path(__file__).parent/'workloads/fighter_controlled_heldout_v3.json')
        subset=performance_subset(workload)
        self.assertEqual(Counter(r['expected_action'] for r in subset['cases']),{'attack':4,'dodge':4,'retreat':4})
        self.assertEqual(subset,performance_subset(workload))
        self.assertEqual(len({r['id'] for r in subset['cases']}),12)

    def test_trace_and_artifact_mismatches_are_rejected(self):
        trace={'requested_apm':96,'seconds':120,'deadline_ms':5000,'offered_case_ids':['a','b'],'case_order_seed':4}
        verify_offered_pair(trace,deepcopy(trace))
        for key in trace:
            changed=deepcopy(trace);changed[key]=None
            with self.assertRaises(ValueError):verify_offered_pair(trace,changed)
        binding={'executable_sha256':'exe','model_weight_sha256':'model','runtime_file_sha256':{'a.dll':'a'}}
        verify_launch(binding,deepcopy(binding))
        for key in binding:
            changed=deepcopy(binding);changed[key]=None
            with self.assertRaises(ValueError):verify_launch(binding,changed)


if __name__=='__main__':unittest.main()
