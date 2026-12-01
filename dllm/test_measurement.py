from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from types import SimpleNamespace

from measure_http import game_origin, validate_warmup_record


class MeasurementTests(unittest.TestCase):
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
