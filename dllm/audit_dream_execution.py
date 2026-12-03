"""Independently audit retained Dream responses and current runtime bindings."""
import argparse
from pathlib import Path

from native_backend import sha
from primary_pair import read, bindings
from profile_dllm import atomic_json

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('root','migration-qualification','manifest','output'):p.add_argument('--'+key,type=Path,required=True)
    a=p.parse_args()
    if a.output.exists():raise ValueError('Preserve earlier audit output')
    refs={r['case_id']:r['response'] for r in read(a.migration_qualification/'dream/responses.json')}
    shapes=read(a.root/'shape-01/shape-reference-ids.json');counts={};holds=0;initial_shapes=0
    def check(row,phase):
        response=row['response'];d=response['diffusion'];case=row['case_id']
        if not (len(d['canvas_ids'])==64 and d['requested_tokens']==64 and d['steps_requested']==32 and d['executed_forwards']==32):
            raise ValueError('Changed generation budget')
        if d['unresolved_masks']!=0 or 151666 in d['canvas_ids']:raise ValueError('Unresolved masks')
        if any(len(d[k])!=32 for k in ('step_wall_ms','forward_wall_ms','sampling_wall_ms','logits_rows_per_forward')):raise ValueError('Missing forward records')
        if sum(d['transfer_counts'])!=64 or d['logical_logit_readback_bytes']!=sum(d['logits_rows_per_forward'])*152064*4:raise ValueError('Transfer/readback accounting changed')
        if d['generation_wall_ms']+.1<sum(d['step_wall_ms'])+d['admission_wait_ms']:raise ValueError('Inconsistent host timing accounting')
        expected=shapes[case] if case.startswith('shape-') else refs[case]['diffusion']['canvas_ids']
        if d['canvas_ids']!=expected:raise ValueError('Canvas differs: '+case)
        if case in refs and (d['output_ids']!=refs[case]['diffusion']['output_ids'] or response['content']!=refs[case]['content']):raise ValueError('Visible response differs: '+case)
        counts[phase]=counts.get(phase,0)+1
    for phase in ('qualification-01','timing-01','ranges-01','pause-01','shape-01','profile-02','transport-01','pause-direct-01'):
        if read(a.root/phase/'status.json')['success'] is not True:raise ValueError('Incomplete phase: '+phase)
        for file in (a.root/phase).glob('r*/responses.json'):
            for row in read(file):check(row,phase)
        for file in (a.root/phase).glob('r*/pause-trials.json'):
            for row in read(file):
                check(row['completion'],phase);holds+=1
                if not row['pause']['paused'] or not row['held']['paused'] or row['pause']['completed_chunks']!=row['held']['completed_chunks']:raise ValueError('Hold was not frozen')
                d=row['completion']['response']['diffusion']
                wait=d['admission_wait_ms']+d.get('measurement',{}).get('inner_admission_wait_ms',0)
                if wait+.5<row['hold_ms']:raise ValueError('Hold duration not accounted for')
    for mode in ('layer-off','nodes8-off'):
        block=a.root/'qualification-01'/('r01-'+mode);trial=read(block/'pause.json')
        check(trial['completion'],'qualification-01');holds+=1
        if not trial['success'] or not read(block/'control-gate.json')['success']:raise ValueError('Control qualification missing')
    for file in (a.root/'shape-01').glob('r*/shape-*-reference.json'):
        if read(file)['diffusion']['canvas_ids']!=shapes[file.name.replace('-reference.json','')]:raise ValueError('Shape reference differs')
        initial_shapes+=1
    manifest=read(a.manifest)
    if bindings(Path(manifest['binary_dir']),Path(manifest['models_root']))!=manifest['bindings']:raise ValueError('Primary runtime/model bytes changed')
    atomic_json(a.output,{'success':True,'saved_complete_responses_checked':counts,'initial_shape_references_checked':initial_shapes,
        'pause_holds_checked':holds,'primary_runtime_and_models_unchanged':True,
        'canvas_and_visible_ids_and_contents_checked_independently':True,
        'forward_counts_budget_masks_schedule_and_readback_accounting_checked':True,'auditor_sha256':sha(Path(__file__)),
        'scope':'Independent retained-response audit; excludes incomplete profiler01 and cancelled requests; not fresh blind quality'})

if __name__=='__main__':main()
