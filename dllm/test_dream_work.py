import unittest
from dream_work import expected_work


class DreamWorkTests(unittest.TestCase):
    def test_skip_only_unused_forwards_and_keep_probe_observation(self):
        self.assertEqual(expected_work([0,0,0,2],'skip-no-transfer'),([3],[0,1,2],[]))
        self.assertEqual(expected_work([0,0,0,2],'skip-no-transfer',True),([0,3],[1,2],[0]))
        self.assertEqual(expected_work([0,0,0,2],'preserve'),([0,1,2,3],[],[]))
        self.assertEqual(expected_work([1,1],'skip-no-transfer'),([0,1],[],[]))

    def test_malformed_schedule_and_policy_rejected(self):
        for schedule,policy in [([], 'preserve'),([True], 'preserve'),([-1,2], 'preserve'),([1], 'unknown')]:
            with self.assertRaises(ValueError):expected_work(schedule,policy)
