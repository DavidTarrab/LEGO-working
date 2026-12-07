import unittest
import csv
import json
from pathlib import Path
import re
import tempfile
import threading
from types import SimpleNamespace
from response_contract import evaluate_response, expected_action


class ResponseContractTests(unittest.TestCase):
    def test_shared_examples_are_identical_across_splits_and_not_heldout_labels(self):
        from response_contract import load_workload,calibration_examples_prompt
        root=Path(__file__).parent/'workloads'
        cal,_=load_workload(root/'fighter_controlled_calibration_v4_three_shot.json')
        held,_=load_workload(root/'fighter_controlled_heldout_v4_three_shot.json')
        self.assertEqual(cal['calibration_examples'],held['calibration_examples'])
        self.assertEqual(len(cal['calibration_examples']),3)
        states=[r['state'] for r in cal['cases']]
        self.assertTrue(all(r in states for r in cal['calibration_examples']))
        self.assertTrue(all(r not in [v['state'] for v in held['cases']] for r in cal['calibration_examples']))
        self.assertIn('Worked examples',held['cases'][0]['prompt'])
        self.assertEqual(held['cases'][0]['prompt'],calibration_examples_prompt(held['cases'][0]['state'],cal['calibration_examples']))

    def test_controlled_explanation_must_match_actual_branch_and_not_just_action(self):
        from response_contract import CONTROLLED_CONTRACT,CONTROLLED_REASONS
        response={'content':'ACTION: attack\nREASON: '+CONTROLLED_REASONS['retreat'],'stop_type':'eos'}
        result=evaluate_response(response,'attack',CONTROLLED_CONTRACT)
        self.assertTrue(result['complete']);self.assertTrue(result['policy_correct'])
        self.assertFalse(result['valid']);self.assertFalse(result['explanation_correct'])
        response['content']='ACTION: attack\nREASON: '+CONTROLLED_REASONS['attack']
        self.assertTrue(evaluate_response(response,'attack',CONTROLLED_CONTRACT)['valid'])
        response['stop_type']='limit'
        self.assertFalse(evaluate_response(response,'attack',CONTROLLED_CONTRACT)['valid'])

    def test_controlled_test_split_does_not_reuse_policy_relevant_calibration_states(self):
        from create_controlled_workloads import datasets
        values=datasets()
        pairs=lambda rows:{(r['state']['health'],r['state']['distance_m']) for r in rows}
        self.assertFalse(pairs(values['calibration']['cases']) & pairs(values['heldout']['cases']))
        self.assertEqual(len(values['heldout']['cases']),96)
        for action in ('retreat','attack','dodge'):
            self.assertEqual(sum(r['expected_action']==action for r in values['heldout']['cases']),32)

    def test_paced_ledger_keeps_invalid_completions_out_of_valid_apm(self):
        from runtime import CooperativeGate, GenerationResult
        from dllm_server import LegoServer
        from measure_http import measure
        count=[0]
        def generate(prompt,**kwargs):
            count[0]+=1
            state={'health':int(re.search(r'Health: (\d+)',prompt)[1]),
                   'distance_m':float(re.search(r'Enemy distance: ([0-9.]+)',prompt)[1])}
            action=expected_action(state)
            text=f'ACTION: {action}\nREASON: This action follows the stated policy.'
            return GenerationResult(text,[1],[1],10,64,1,[1],[64],1,0,0,0,
                                    'eos' if count[0]%2==0 else 'length')
        server=LegoServer(('127.0.0.1',0),SimpleNamespace(metadata={'model_id':'stub-not-performance-evidence'},
            gate=CooperativeGate(),generate=generate),steps=1)
        serving=threading.Thread(target=server.serve_forever,daemon=True)
        serving.start()
        try:
            with tempfile.TemporaryDirectory() as temporary:
                output=Path(temporary)/'trial'
                measure(SimpleNamespace(output_dir=output,server=f'http://127.0.0.1:{server.server_port}',
                    prompt='unused',tokens=64,steps=1,warmup=0,window_file=None,seconds=1,apm=600,
                    workload_file=Path(__file__).parent/'workloads/fighter_action_reason_v1.json',prompt_format='model-chat'))
                summary=json.loads((output/'summary.json').read_text())
                self.assertEqual(json.loads((output/'config.json').read_text())['response_evaluator_version'],'1')
                responses=[json.loads(line) for line in (output/'responses.jsonl').read_text().splitlines()]
                valid=sum(row['evaluation']['valid'] for row in responses)
                self.assertGreater(valid,0)
                self.assertGreater(summary['invalid_responses'],0)
                self.assertEqual(summary['valid_responses'],valid)
                self.assertEqual(summary['valid_responses']+summary['invalid_responses'],summary['actions'])
                self.assertLess(summary['valid_response_apm'],summary['achieved_apm'])
                self.assertFalse(summary['complete_response_comparison_eligible'])
        finally:
            server.shutdown();server.server_close();serving.join(3)

    def test_full_sentence_at_token_limit_is_not_accepted_as_complete(self):
        response={'content':'ACTION: attack\nREASON: The enemy is within attack range.','stop_type':'limit'}
        check=evaluate_response(response,'attack')
        self.assertTrue(check['format_valid'])
        self.assertFalse(check['valid'])
        response['stop_type']='eos'
        self.assertTrue(evaluate_response(response,'attack')['valid'])

    def test_format_policy_and_mask_completion_are_separate(self):
        for text in ('Iodge.','ACTION: attack\nREASON: The enemy is',
                     'ACTION: attack\nREASON: Yes.','```ACTION: attack\nREASON: The enemy is near.```'):
            self.assertFalse(evaluate_response({'content':text,'stop_type':'eos'},'attack')['valid'])
        value={'content':'ACTION: retreat\nREASON: Our health is dangerously low.',
               'diffusion':{'stop_reason':'eos','unresolved_masks':0}}
        self.assertTrue(evaluate_response(value,'retreat')['valid'])
        self.assertFalse(evaluate_response(value,'attack')['valid'])
        value['diffusion']['unresolved_masks']=1
        self.assertFalse(evaluate_response(value,'retreat')['valid'])

    def test_policy_boundaries_and_legacy_scope(self):
        self.assertEqual(expected_action({'health':25,'distance_m':1}),'retreat')
        self.assertEqual(expected_action({'health':26,'distance_m':3}),'attack')
        self.assertEqual(expected_action({'health':26,'distance_m':3.1}),'dodge')
        self.assertIsNone(evaluate_response({'content':'attack','stop_type':'eos'})['valid'])

    def test_v2_normalizes_line_whitespace_without_hiding_policy_errors(self):
        response={'content':'ACTION: retreat  \nREASON: Health is low.  ','stop_type':'eos'}
        self.assertTrue(evaluate_response(response,'retreat')['valid'])
        response['content']='action: retreat  \nreason: Health is low.'
        self.assertTrue(evaluate_response(response,'retreat')['complete'])
        self.assertTrue(evaluate_response(response,'retreat')['valid'])
        self.assertFalse(evaluate_response(response,'attack')['valid'])
        response['content']='ACTION: retreat\nREASON: unfinished'
        result=evaluate_response(response,'retreat')
        self.assertTrue(result['policy_correct'])
        self.assertFalse(result['format_valid'])

    def test_completion_is_separate_from_task_accuracy_and_requested_style(self):
        reason=' '.join(['explanation']*41)+'.'
        response={'content':'ACTION: retreat\nREASON: '+reason,'stop_type':'eos'}
        result=evaluate_response(response,'attack')
        self.assertTrue(result['complete'])
        self.assertFalse(result['policy_correct'])
        self.assertFalse(result['valid'])
        self.assertFalse(result['requested_word_style_met'])
