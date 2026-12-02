import unittest
from summarize_controlled_baseline import distribution,wilson


class ControlledStatisticsTests(unittest.TestCase):
    def test_run_variation_and_interpolated_quantiles(self):
        d=distribution([1,2,3])
        self.assertEqual(d['sample_sd'],1)
        self.assertEqual(d['p50'],2)
        self.assertAlmostEqual(d['p95'],2.9)
        self.assertIsNone(distribution([1])['sample_sd'])
        self.assertEqual(distribution([]),{'n':0})

    def test_wilson_interval_exposes_uncertainty_even_with_no_observed_errors(self):
        lower,upper=wilson(96,96)
        self.assertAlmostEqual(lower,.961524,places=5)
        self.assertAlmostEqual(upper,1)
        low,high=wilson(48,96)
        self.assertAlmostEqual(low+high,1)
        with self.assertRaises(ValueError):wilson(2,1)


if __name__=='__main__':unittest.main()
