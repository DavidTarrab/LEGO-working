from copy import deepcopy
import unittest
from controlled_game import verify_model_control


class MatchedGameControlTests(unittest.TestCase):
    def test_equal_total_warmup_accepts_internal_versus_retained_external_warmup(self):
        config={'requested_apm':48,'seconds':120,'deadline_ms':5000,'offered_case_ids':['a','b'],'case_order_seed':3,
                'tokens':35,'diffusion_steps':35,'template_date':'frozen','workload_sha256':'workload',
                'workload_contract':'contract','response_evaluator_version':'version','request_plan':[{'prompt':'same'}],
                'prompt_format':'model-chat','warmup_actions':1,'cache_prompt':False,'parallel_requests':1,'timing_source':'same',
                'client_warmup_actions':1,'external_warmup_actions':0}
        game=deepcopy(config);game.update(client_warmup_actions=0,external_warmup_actions=1)
        verify_model_control(config,game)
        for key in ('tokens','diffusion_steps','request_plan','workload_sha256','warmup_actions','cache_prompt','timing_source'):
            changed=deepcopy(game);changed[key]='different'
            with self.assertRaises(ValueError):verify_model_control(config,changed)


if __name__=='__main__':unittest.main()
