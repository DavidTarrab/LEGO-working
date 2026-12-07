import json
from pathlib import Path
import tempfile
import unittest

from moe_routing import BACKENDS
from summarize_backend_comparison import load_comparison


class BackendSummaryTests(unittest.TestCase):
    def test_export_refuses_duplicate_missing_or_non_equivalent_samples(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary)
            (root/'status.json').write_text(json.dumps({'success':True}))
            (root/'config.json').write_text(json.dumps({
                'source':{'dirty':False,'git_revision':'fixture'},'variants':list(BACKENDS),
                'same_weight_residency':True,'repetitions':2,'steps':[4],
                'model':{'kind':'fixture-not-performance'},'prompt':'test','tokens':1}))
            rows=[{'repetition':repeat,'steps':4,'variant':variant,'backend_variant':variant,
                   'request_wall_ms':100 if variant==BACKENDS[0] else 80,
                   'canvas_ids_match':True,'unresolved_masks':0,'step_wall_ms':[20]*4,
                   'generated_tokens':1,'canvas_ids':[42],'output_ids':[42],'content':'test',
                   'peak_allocated_bytes':1,'peak_reserved_bytes':1}
                  for repeat in (1,2) for variant in BACKENDS]
            def save(values):
                (root/'samples.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in values))
            save(rows)
            self.assertEqual(load_comparison(root)['conditions'][0]['mean_paired_ratio'],1.25)
            for invalid in (rows[:-1],rows+[rows[0]],
                            [{**rows[0],'canvas_ids':[43]},*rows[1:]],
                            [{**rows[0],'backend_variant':BACKENDS[1]},*rows[1:]]):
                save(invalid)
                with self.assertRaises(ValueError):
                    load_comparison(root)
