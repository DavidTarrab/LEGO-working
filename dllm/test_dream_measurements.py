"""Checks study design and strict source generation, independent of model weights."""
import importlib.util
from pathlib import Path
import unittest

from measure_dream_execution import balanced_orders, selected_cases, CONDITIONS

class DreamMeasurementsTests(unittest.TestCase):
    def test_counterbalance(self):
        orders=balanced_orders();names={c[0] for c in CONDITIONS}
        self.assertEqual(len(orders),6)
        for order in orders:self.assertEqual(set(order),names)
        for position in zip(*orders):self.assertEqual(set(position),names)
        pairs=[(a,b) for order in orders for a,b in zip(order,order[1:])]
        self.assertEqual(len(set(pairs)),30)

    def test_selection_is_two_per_action_in_original_order(self):
        cases=[{'case_id':str(i),'expected_action':str(i%3)} for i in range(18)]
        self.assertEqual(selected_cases(cases),cases[:6])
        with self.assertRaises(ValueError):selected_cases(cases[:4])

    def test_generator_pin_and_disabled_control(self):
        root=Path(__file__).resolve().parents[1]
        path=root/'tools/native-dream-measurements/generate.py'
        spec=importlib.util.spec_from_file_location('generate_dream_measurements',path)
        module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
        source=(root/'tools/native-diffusion/LegoDiffusionWorker.cpp').read_bytes()
        output=module.generate(source)
        self.assertIn('cp.cb_eval=MeasurementHooks::evaluate',output)
        self.assertIn('if(measurement.observer!="none")',output)
        self.assertIn('diffusion["measurement"]=measurement.result()',output)
        with self.assertRaises(ValueError):module.generate(source+b'\n')

if __name__=='__main__':unittest.main()
