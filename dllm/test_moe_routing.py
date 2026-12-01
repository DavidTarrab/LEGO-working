import types
import unittest

from moe_routing import build_route_plan, moe_backend


class RoutingTests(unittest.TestCase):
    def test_slot_then_token_order_and_empty_experts(self):
        tokens, slots, offsets = build_route_plan([[2, 0], [0, 2], [2, 1]], 4)
        self.assertEqual(tokens, [1, 0, 2, 0, 2, 1])
        self.assertEqual(slots, [0, 1, 1, 0, 0, 1])
        self.assertEqual(offsets, [0, 2, 3, 6, 6])

    def test_invalid_routing_is_rejected(self):
        for selection, count in (([], 4), ([[]], 4), ([[0], [1, 2]], 4),
                                 ([[4]], 4), ([[True]], 4), ([[0]], 0)):
            with self.assertRaises(ValueError):
                build_route_plan(selection, count)

    def test_patch_restored_after_failure_and_hook_rejected(self):
        block_type = type('LLaDAMoESparseMoeBlock', (), {'forward': lambda self, x: x})
        block = block_type()
        model = types.SimpleNamespace(modules=lambda: [block], config=types.SimpleNamespace(num_hidden_layers=1))
        original = block.forward
        with self.assertRaises(RuntimeError):
            with moe_backend(model, 'cpu-route-plan-v1'):
                self.assertNotEqual(block.forward, original)
                raise RuntimeError('inference failure')
        self.assertEqual(block.forward, original)
        self.assertNotIn('forward', block.__dict__)
        model.config.num_hidden_layers = 2
        with self.assertRaises(ValueError):
            with moe_backend(model, 'cpu-route-plan-v1'):
                self.fail('wrong layer count accepted')
        self.assertNotIn('forward', block.__dict__)
        model.config.num_hidden_layers = 1
        block._hf_hook = object()
        with self.assertRaises(ValueError):
            with moe_backend(model, 'cpu-route-plan-v1'):
                self.fail('Accelerate hook bypassed')


if __name__ == '__main__':
    unittest.main()
