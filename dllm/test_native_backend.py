from pathlib import Path
import socket
import tempfile
import unittest
from native_backend import native_server,prepare

class NativeLaunchTests(unittest.TestCase):
    def test_saved_logit_reference_rejects_wrong_confidence_and_transfer(self):
        import math
        import numpy as np
        from validate_native import validate_sampler
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary)
            first=np.full(157184,-100,dtype='<f4');first[4]=5;first[5]=np.float32(4.9)
            second=np.full(157184,-100,dtype='<f4');second[7]=3;second[8]=-3
            first.tofile(root/'a.f32');second.tofile(root/'b.f32')
            probability0=1/(1+math.exp(float(first[5])-5))
            probability1=1/(1+math.exp(-6))
            value={'diffusion':{'first_pass_predictions':[
                {'position':0,'token':4,'confidence':probability0,'logits_file':'a.f32'},
                {'position':1,'token':7,'confidence':probability1,'logits_file':'b.f32'}],
                'transfer_counts':[1,1],'first_step_canvas_ids':[156895,7]}}
            self.assertTrue(validate_sampler(value,root)['first_step_transfer_match'])
            value['diffusion']['first_step_canvas_ids']=[4,156895]
            with self.assertRaisesRegex(AssertionError,'confidence transfer'):validate_sampler(value,root)
            value['diffusion']['first_step_canvas_ids']=[156895,7]
            value['diffusion']['first_pass_predictions'][1]['confidence']-=.1
            with self.assertRaisesRegex(AssertionError,'sampler differs'):validate_sampler(value,root)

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
