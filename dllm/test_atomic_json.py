import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from profile_dllm import atomic_json


class AtomicStatusTests(unittest.TestCase):
    def test_transient_windows_reader_conflicts_preserve_atomic_replacement(self):
        original=Path.replace
        calls=[]
        conflict=PermissionError('Windows sharing violation');conflict.winerror=32
        with tempfile.TemporaryDirectory() as temporary:
            target=Path(temporary)/'status.json';target.write_text('{"old":true}')
            def replace(source,destination):
                calls.append(1)
                if len(calls)<=2:
                    self.assertEqual(json.loads(target.read_text()),{'old':True})
                    raise conflict
                return original(source,destination)
            with patch.object(Path,'replace',autospec=True,side_effect=replace),patch('profile_dllm.time.sleep') as sleep:
                atomic_json(target,{'success':True})
            self.assertEqual(json.loads(target.read_text()),{'success':True})
            self.assertEqual(sleep.call_count,2)
            self.assertFalse(target.with_suffix('.json.tmp').exists())

    def test_permanent_or_nonsharing_failures_are_never_suppressed(self):
        for windows_error,expected_calls in ((32,25),(None,1)):
            conflict=PermissionError('Cannot replace')
            if windows_error is not None:conflict.winerror=windows_error
            with tempfile.TemporaryDirectory() as temporary:
                target=Path(temporary)/'status.json';target.write_text('{"old":true}')
                with patch.object(Path,'replace',side_effect=conflict) as replace,patch('profile_dllm.time.sleep'):
                    with self.assertRaises(PermissionError):atomic_json(target,{'success':True})
                self.assertEqual(replace.call_count,expected_calls)
                self.assertEqual(json.loads(target.read_text()),{'old':True})
                self.assertTrue(target.with_suffix('.json.tmp').exists())


if __name__=='__main__':unittest.main()
