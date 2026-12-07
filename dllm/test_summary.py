import json
from pathlib import Path
import tempfile
import unittest
from summarize_profile import load_batch


class SummaryTests(unittest.TestCase):
    def fixture(self,root):
        def write(relative,value):
            path=root/relative;path.parent.mkdir(parents=True,exist_ok=True)
            path.write_text(json.dumps(value))
        write('status.json',{'success':True})
        write('profile/config.json',{'source':{'dirty':False,'git_revision':'test-only','source_sha256':{}},
            'steps':[32,64],'tokens':64,'prompts':[{'prompt':'test'}],'skip_layers':[0],'model':{}})
        row={'unresolved_masks':0,'request_wall_ms':1,'generated_tokens':1,
            'peak_allocated_bytes':1,'peak_reserved_bytes':1,'content':'test','canvas_ids':[1]}
        (root/'profile/samples.jsonl').write_text('\n'.join(json.dumps(dict(row,steps=steps))
            for steps in (32,64) for _ in range(3)))
        for steps in (32,64):
            write(f'correctness-{steps}/reference-checks.json',[{'match':True}]*3)
        write('correctness-32/control-checks.json',{'pause_resume_output_match':True,
            'stop_while_paused':True,'recovery_after_stop':True})
        return write

    def test_controls_follow_first_validated_budget_instead_of_four_steps(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary);self.fixture(root)
            data=load_batch(root)
            self.assertEqual([r['steps'] for r in data['reference_checks']],[32,64])
            self.assertEqual(data['requested_output_tokens'],64)

    def test_failed_reference_or_controls_are_never_exported(self):
        for name in ('reference','controls'):
            with self.subTest(name=name),tempfile.TemporaryDirectory() as temporary:
                root=Path(temporary);write=self.fixture(root)
                if name=='reference':
                    write('correctness-64/reference-checks.json',[{'match':True}]*2+[{'match':False}])
                else:
                    write('correctness-32/control-checks.json',{'pause_resume_output_match':True,
                        'stop_while_paused':False,'recovery_after_stop':True})
                with self.assertRaises(ValueError):
                    load_batch(root)
