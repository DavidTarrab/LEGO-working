import unittest
from model_profiles import PROFILES, dream_transfer_schedule


class DenseProfilesTests(unittest.TestCase):
    def test_dream_keeps_zero_transfer_forward_and_final_remainder(self):
        self.assertEqual(dream_transfer_schedule(8,4),[1,2,2,3])
        self.assertEqual(dream_transfer_schedule(8,8),[0,1,1,1,1,1,1,2])
        self.assertEqual(dream_transfer_schedule(1,1),[1])

    def test_pinned_alignment_and_special_tokens_are_model_specific(self):
        self.assertEqual(PROFILES['dream']['logit_shift'],1)
        self.assertEqual(PROFILES['dream']['mask_id'],151666)
        self.assertEqual(PROFILES['dream']['eos_ids'],[151643])
        self.assertEqual(PROFILES['llada-moe']['logit_shift'],0)
        for tokens,steps in [(0,1),(8,2049),(2049,8),(True,1),(8,True),(8,0)]:
            with self.assertRaises(ValueError):dream_transfer_schedule(tokens,steps)

    def test_more_passes_than_positions_keeps_zero_updates_and_final_fill(self):
        self.assertEqual(dream_transfer_schedule(2,4),[0,0,0,2])
        self.assertEqual(dream_transfer_schedule(1,4),[0,0,0,1])
        schedule=dream_transfer_schedule(24,32)
        self.assertEqual((len(schedule),sum(schedule)),(32,24))
        self.assertTrue(all(c>=0 for c in schedule))
