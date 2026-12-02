from pathlib import Path
import socket
import tempfile
import unittest
from native_backend import native_server,prepare

class NativeLaunchTests(unittest.TestCase):
    def test_occupied_port_is_rejected_before_creating_output_or_launching(self):
        with tempfile.TemporaryDirectory() as temporary,socket.socket() as listener:
            listener.bind(('127.0.0.1',0));listener.listen(1)
            target=Path(temporary)/'not-created'
            with self.assertRaisesRegex(RuntimeError,'Port occupied'):
                with native_server(Path('unused'),Path('unused'),target,port=listener.getsockname()[1]):
                    self.fail('Unrelated server was reused')
            self.assertFalse(target.exists())

    def test_invalid_capacity_and_demand_cannot_create_launch_artifacts(self):
        with tempfile.TemporaryDirectory() as temporary:
            target=Path(temporary)/'not-created'
            for options in ({'tokens':16,'steps':64},{'port':1},{'threads':0},{'max_total_tokens':32}):
                with self.subTest(options=options),self.assertRaises(ValueError):
                    prepare(Path('unused'),Path('unused'),target,**options)
                self.assertFalse(target.exists())
