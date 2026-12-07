"""Disjoint selection inputs and response accounting, not model-quality tests."""
import unittest
from create_controlled_workloads import datasets
from optimize_dream_budget import splits,CANDIDATES

class DreamBudgetTests(unittest.TestCase):
    def test_disjoint_balanced_deterministic_splits(self):
        old=datasets();excluded={(r['state']['health'],r['state']['distance_m']) for x in old.values() for r in x['cases']}
        generated=splits(old['calibration'],excluded)
        self.assertEqual(generated,splits(old['calibration'],excluded))
        seen=set(excluded)
        for name,n in [('development',54),('blind',96)]:
            cases=generated[name]['cases'];self.assertEqual(len(cases),n)
            for action in ('attack','dodge','retreat'):self.assertEqual(sum(r['expected_action']==action for r in cases),n//3)
            for r in cases:
                key=(r['state']['health'],r['state']['distance_m']);self.assertNotIn(key,seen);seen.add(key)

    def test_budget_screen_has_reference_and_separates_positions_steps(self):
        self.assertIn((64,32),CANDIDATES);self.assertIn((32,32),CANDIDATES);self.assertIn((32,16),CANDIDATES)
        self.assertEqual(len(set(CANDIDATES)),len(CANDIDATES));self.assertTrue(all(1<=s<=n for n,s in CANDIDATES))

if __name__=='__main__':unittest.main()
