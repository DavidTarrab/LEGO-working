from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch
from measure_http import request_plan


class RequestPlanTests(unittest.TestCase):
    def args(self):
        return SimpleNamespace(server='http://localhost:1',tokens=64,steps=None,prompt='test',
            workload_file=Path(__file__).parent/'workloads/fighter_action_reason_v1.json',prompt_format=None)

    def test_ar_uses_same_system_user_messages_and_model_template(self):
        with patch('measure_http.http_json',return_value={'prompt':'<model-chat-prompt>'}) as apply:
            plan=request_plan(self.args(),{'status':'ok'})
        self.assertEqual(len(plan['cases']),6)
        self.assertEqual(apply.call_count,6)
        self.assertTrue(apply.call_args.args[0].endswith('/apply-template'))
        self.assertEqual([r['role'] for r in apply.call_args.args[1]['messages']],['system','user'])
        self.assertEqual(plan['prompt_format'],'model-chat')
        self.assertEqual(len(plan['workload_sha256']),64)
        self.assertEqual(plan['cases'][0]['request']['prompt'],'<model-chat-prompt>')
        self.assertTrue(plan['cases'][0]['request']['return_tokens'])
        self.assertEqual(plan['cases'][0]['request']['top_k'],0)
        self.assertEqual(plan['cases'][0]['request']['top_p'],1)

    def test_diffusion_keeps_user_prompt_for_its_pinned_server_template(self):
        with patch('measure_http.http_json') as apply:
            plan=request_plan(self.args(),{'timing_source':'diffusion-host-wall-v1'})
        apply.assert_not_called()
        self.assertIn('Benchmark policy:',plan['cases'][0]['request']['prompt'])
        self.assertEqual(plan['cases'][0]['expected_action'],'attack')

    def test_failed_template_does_not_fall_back_to_raw_ar(self):
        with patch('measure_http.http_json',return_value={'error':'not implemented'}):
            with self.assertRaises(ValueError):
                request_plan(self.args(),{'status':'ok'})

    def test_native_template_preparation_matches_ar_timing_boundary_when_supported(self):
        with patch('measure_http.http_json',return_value={'formatted_prompt':'<native-chat>'}) as apply:
            plan=request_plan(self.args(),{'timing_source':'diffusion-host-wall-v1','model':{'supports_rendered_prompt':True}})
        self.assertEqual(apply.call_count,6)
        self.assertEqual(plan['cases'][0]['request']['prompt'],'<native-chat>')
        self.assertEqual(plan['cases'][0]['request']['prompt_format'],'rendered-instruct-template')
        self.assertNotIn('return_tokens',plan['cases'][0]['request'])
