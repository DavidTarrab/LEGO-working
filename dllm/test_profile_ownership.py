"""Cleanup must act only on the verified owned Windows process object."""
import os
from pathlib import Path
import subprocess
import sys
import unittest

from profile_primary_gpu import OwnedTarget

@unittest.skipUnless(os.name=='nt','Windows process handles')
class ProfileOwnershipTests(unittest.TestCase):
    def child(self):
        process=subprocess.Popen([sys.executable,'-c','import time; time.sleep(60)'],creationflags=subprocess.CREATE_NO_WINDOW)
        def cleanup():
            if process.poll() is None:process.terminate()
            process.wait(timeout=10)
        self.addCleanup(cleanup)
        return process

    def test_owned_cleanup_leaves_another_process_running(self):
        owned=self.child();other=self.child()
        handle=OwnedTarget(owned.pid,Path(sys.executable))
        handle.close();owned.wait(timeout=10)
        self.assertIsNotNone(owned.returncode)
        self.assertIsNone(other.poll())

    def test_wrong_executable_is_rejected_without_terminating_process(self):
        owned=self.child()
        with self.assertRaisesRegex(RuntimeError,'identity changed'):
            OwnedTarget(owned.pid,Path(sys.executable).with_name('not-the-owned-executable.exe'))
        self.assertIsNone(owned.poll())

if __name__=='__main__':unittest.main()
