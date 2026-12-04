import unittest
from ar_backend import command,startup_metadata

class ArConfigurationTests(unittest.TestCase):
    def test_runtime_does_not_silently_fit_or_shift_context(self):
        argv=command('server','model',context=512,threads=8)
        self.assertEqual(argv[argv.index('--fit')+1],'off')
        self.assertIn('--no-context-shift',argv)
        self.assertEqual(argv[argv.index('-ngl')+1],'999')
        self.assertEqual(argv[argv.index('-ctk')+1],'f16')
        for kwargs in ({'context':0},{'threads':0},{'flash_attention':'unknown'},{'port':1}):
            with self.assertRaises(ValueError):command('server','model',**kwargs)

    def test_partial_or_missing_placement_is_rejected(self):
        for text in ('','offloaded 32/33 layers to GPU','offloaded 0/0 layers to GPU'):
            with self.assertRaises(RuntimeError):startup_metadata(text)
        actual=startup_metadata('offloaded 33/33 layers to GPU\nllama_context: flash_attn = enabled\n')
        self.assertEqual(actual['placement'],('33','33'))
        self.assertEqual(actual['flash_attention_effective'],'enabled')
