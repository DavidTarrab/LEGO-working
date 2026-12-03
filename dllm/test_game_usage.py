import unittest
from analyze_game_usage import merge_intervals,complement

class GameUsageIntervalsTests(unittest.TestCase):
    def test_gpu_union_never_counts_overlapping_queues_twice(self):
        self.assertEqual(merge_intervals([(4,8),(1,5),(8,9),(12,12)]),[(1,9)])
    def test_candidate_gaps_clip_to_genuine_window(self):
        self.assertEqual(complement([(-4,2),(4,7),(6,8),(12,18)],0,15),[(2,4),(8,12)])
        self.assertEqual(complement([],10,20),[(10,20)])

if __name__=='__main__':unittest.main()
