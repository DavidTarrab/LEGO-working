"""Reject stale experiment inputs and undeclared mixed-source measurements."""
import json
from pathlib import Path
import tempfile
import unittest

from audit_dream_optimization import frozen_inputs
from native_backend import sha


def write(path,value):path.write_text(json.dumps(value),encoding='utf-8')


class DreamAuditBindingTests(unittest.TestCase):
    def fixture(self,root):
        manifest=root/'manifest.json';write(manifest,{})
        worker=root/'worker.bin';worker.write_bytes(b'compiled fixture')
        workloads=[]
        for label in ('calibration','development','blind'):
            path=root/(label+'.json');write(path,{'fixture':label});workloads.append(str(path))
        study=dict(reference_manifest=str(manifest),binary=str(worker),workloads=workloads)
        for key in ('qualification64','qualification_selected','step_qualification','timing','paced','blind'):
            gate=root/key;gate.mkdir();write(gate/'status.json',{'success':True})
            config=dict(manifest_sha256=sha(manifest),worker_sha256=sha(worker),environment={},
                source=dict(git_revision='original',dirty=False,source_sha256={'measure_http.py':'old-client'}),
                workload_sha256=sha(Path(workloads[2 if key=='blind' else 0])))
            if key=='step_qualification':config.update(positions=32,default_steps=32,supported_steps=[4,8,16,32])
            write(gate/'config.json',config);study[key]=str(gate)
        selection=root/'selection.json';write(selection,dict(compact_worker_sha256=sha(worker),
            qualification_sha256=sha(Path(study['qualification_selected'])/'status.json'),
            step_qualification_sha256=sha(Path(study['step_qualification'])/'status.json'),
            selected=dict(positions=32,steps=32),supported_steps=[4,8,16,32]))
        study['selection']=str(selection)
        self.change(study,'blind',lambda c:c.update(selection_sha256=sha(selection)))
        return study

    def change(self,study,stage,mutation):
        path=Path(study[stage])/'config.json';config=json.loads(path.read_text());mutation(config);write(path,config)

    def test_complete_frozen_bindings_are_accepted(self):
        with tempfile.TemporaryDirectory() as directory:
            study=self.fixture(Path(directory));self.assertEqual(set(frozen_inputs(study).values()),{'original'})

    def test_changed_input_gate_source_or_pass_set_is_rejected(self):
        for mutation in ('blind-input','numerical-gate','dirty-source','pass-set'):
            with self.subTest(mutation=mutation),tempfile.TemporaryDirectory() as directory:
                study=self.fixture(Path(directory))
                if mutation=='blind-input':write(Path(study['workloads'][2]),{'fixture':'changed'})
                if mutation=='numerical-gate':write(Path(study['qualification_selected'])/'status.json',{'success':False})
                if mutation=='dirty-source':self.change(study,'paced',lambda c:c['source'].update(dirty=True))
                if mutation=='pass-set':self.change(study,'step_qualification',lambda c:c.update(supported_steps=[8,16,32]))
                with self.assertRaises(ValueError):frozen_inputs(study)

    def test_corrected_client_requires_a_hash_bound_amendment(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);study=self.fixture(root)
            def update(c):c['source'].update(git_revision='corrected',source_sha256={'measure_http.py':'corrected-client'})
            self.change(study,'paced',update)
            with self.assertRaises(ValueError):frozen_inputs(study)
            amendment=root/'amendment.json';write(amendment,dict(old_measure_http_sha256='old-client',planned_measure_http_sha256='corrected-client'))
            study.update(measurement_amendment=str(amendment),measurement_amendment_sha256=sha(amendment))
            self.assertEqual(frozen_inputs(study)['paced'],'corrected')
            write(amendment,dict(old_measure_http_sha256='old-client',planned_measure_http_sha256='different-client'))
            with self.assertRaises(ValueError):frozen_inputs(study)

    def test_undeclared_corrected_client_is_rejected_even_with_new_source_revision(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);study=self.fixture(root)
            self.change(study,'paced',lambda c:c['source'].update(git_revision='corrected'))
            amendment=root/'amendment.json';write(amendment,dict(old_measure_http_sha256='old-client',planned_measure_http_sha256='corrected-client'))
            study.update(measurement_amendment=str(amendment),measurement_amendment_sha256=sha(amendment))
            with self.assertRaises(ValueError):frozen_inputs(study)


if __name__=='__main__':unittest.main()
