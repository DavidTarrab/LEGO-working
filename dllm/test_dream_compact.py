"""Runtime dispatch and measurement invariants; not synthetic GPU qualification."""
import importlib.util
import itertools
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

from measure_dream_compact import orders
from measure_primary_contention import options
from native_backend import sha
from primary_pair import diffusion_server
from profile_dllm import atomic_json
from process_cpu import ProcessCpu

class CompactDispatchTests(unittest.TestCase):
    def manifest(self,root):
        binary=root/'worker.exe';binary.write_bytes(b'qualification dispatch fixture')
        gate=root/'gate';gate.mkdir();atomic_json(gate/'status.json',{'success':True});atomic_json(gate/'config.json',{'positions':32,'steps':16})
        return {'settings':{'context':512,'threads':8,'diffusion':{'positions':32,'steps':16,'flash_attention':'on','logits_mode':'masked','confidence_backend':'cuda-f64'}},
            'optimization':{'qualified':True,'binary':str(binary),'worker_sha256':sha(binary),'qualification':str(gate),'qualification_status_sha256':sha(gate/'status.json')}}

    def test_primary_dispatch_binds_selected_budget_and_port(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);manifest=self.manifest(root)
            with patch('dream_compact_backend.compact_server',return_value='owned-context') as mock:
                self.assertEqual(diffusion_server(manifest,root/'output',port=8091),'owned-context')
                self.assertEqual(mock.call_args.kwargs,{'positions':32,'steps':16,'port':8091})

    def test_changed_budget_gate_executable_and_attention_are_refused(self):
        for mutation in ('budget','qualification','binary','attention'):
            with self.subTest(mutation=mutation),tempfile.TemporaryDirectory() as d:
                root=Path(d);manifest=self.manifest(root)
                if mutation=='budget':manifest['settings']['diffusion']['steps']=8
                if mutation=='qualification':atomic_json(root/'gate/status.json',{'success':False})
                if mutation=='binary':(root/'worker.exe').write_bytes(b'changed executable')
                if mutation=='attention':manifest['settings']['diffusion']['flash_attention']='off'
                with self.assertRaises(ValueError):diffusion_server(manifest,root/'output')

    def test_actual_game_client_budget_comes_from_frozen_settings(self):
        plan={'seconds':120,'apm':48,'workload':'fixture.json','settings':{'diffusion':{'positions':32,'steps':16}}}
        dream=options(plan,'dream','http://localhost:8087',Path('out'),7);ar=options(plan,'qwen','http://localhost:8087',Path('out'),7)
        self.assertEqual((dream.tokens,dream.steps),(32,16));self.assertEqual((ar.tokens,ar.steps),(64,None))

    def test_balanced_order_covers_every_directed_adjacent_pair_once(self):
        rows=orders();pairs={}
        for row in rows:
            self.assertEqual(sorted(row),list(range(6)))
            for a,b in zip(row,row[1:]):pairs[a,b]=pairs.get((a,b),0)+1
        self.assertEqual(pairs,{pair:1 for pair in itertools.permutations(range(6),2)})

    def test_source_generator_rejects_an_unreviewed_primary(self):
        file=Path(__file__).resolve().parents[1]/'tools/native-dream-optimized/generate.py'
        spec=importlib.util.spec_from_file_location('compact_generator',file);module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
        with self.assertRaises(ValueError):module.generate(b'changed reference source')
        primary=file.parents[1]/'native-diffusion/LegoDiffusionWorker.cpp';before=primary.read_bytes();generated=module.generate(before)
        self.assertEqual(primary.read_bytes(),before);self.assertIn('compact.predict_into(predictions)',generated)

    @unittest.skipUnless(os.name=='nt','Windows process CPU accounting')
    def test_cpu_counter_uses_actual_process_identity(self):
        cpu=ProcessCpu(os.getpid(),Path(sys.executable))
        try:self.assertGreaterEqual(cpu.milliseconds(),0)
        finally:cpu.close()
        with self.assertRaises(ValueError):ProcessCpu(os.getpid(),Path(sys.executable).with_name('unrelated.exe'))

if __name__=='__main__':unittest.main()
