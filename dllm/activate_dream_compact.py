"""Publish a new private primary manifest only from completed optimized gates."""
import argparse
from copy import deepcopy
import json
from pathlib import Path
import statistics

from controlled_baseline import require_clean
from dream_compact_backend import verify_build
from native_backend import sha
from primary_pair import read,bindings,SETTINGS
from profile_dllm import atomic_json

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('reference-manifest','selection','qualification64','qualification-selected','step-qualification','blind','timing','paced','binary','qualification-output','manifest','study','audit'):
        p.add_argument('--'+key,type=Path,required=True)
    a=p.parse_args();source=require_clean();reference=read(a.reference_manifest);selection=read(a.selection)
    study=read(a.study)
    for field in ('reference_manifest','selection','qualification64','qualification_selected','step_qualification','blind','timing','paced','binary'):
        if getattr(a,field).resolve()!=Path(study[field]).resolve():raise ValueError('Activation input differs from independently audited study: '+field)
    n,s=selection['selected']['positions'],selection['selected']['steps'];settings=read(SETTINGS)
    expected=deepcopy(reference['settings']);expected['diffusion'].update(positions=n,steps=s,confidence_backend='cuda-f64',budget_status=settings['diffusion']['budget_status'],
        supported_steps=selection['supported_steps'],step_budget_policy='scheduler-selected-before-request')
    if expected!=settings:raise ValueError('Activation changes settings outside selected budget/confidence backend')
    if bindings(Path(reference['binary_dir']),Path(reference['models_root']))!=reference['bindings']:raise ValueError('Reference runtime/model bytes changed')
    verify_build(a.binary,reference)
    if selection['compact_worker_sha256']!=sha(a.binary) or selection['qualification_sha256']!=sha(a.qualification_selected/'status.json') or selection['step_qualification_sha256']!=sha(a.step_qualification/'status.json'):raise ValueError('Selected numerical implementation changed')
    gates=[a.qualification64,a.qualification_selected,a.step_qualification,a.blind,a.timing,a.paced]
    for gate in gates:
        if read(gate/'status.json')['success'] is not True or read(gate/'config.json')['worker_sha256']!=sha(a.binary):raise ValueError('Required optimized gate incomplete or stale')
    if read(a.audit)['success'] is not True or read(a.audit)['study_sha256']!=sha(a.study):raise ValueError('Independent optimized-study audit missing or stale')
    if read(a.blind/'config.json')['selection_sha256']!=sha(a.selection):raise ValueError('Selection changed after blind evaluation')
    qual_config=read(a.qualification_selected/'config.json')
    if (qual_config['positions'],qual_config['steps'])!=(n,s):raise ValueError('Selected qualification budget differs')
    step_config=read(a.step_qualification/'config.json')
    if (step_config['positions'],step_config['default_steps'],step_config['supported_steps'])!=(n,s,selection['supported_steps']):raise ValueError('Static canvas/adjustable pass qualification differs')
    for gate in (a.paced,a.blind):
        cfg=read(gate/'config.json')
        if (cfg['positions'],cfg['steps'])!=(n,s):raise ValueError('Selected measurement budget differs')
    if any((c['positions'],c['steps'])!=(n,s) for c in read(a.timing/'config.json')['conditions'] if c['label'].endswith('selected')):raise ValueError('Selected timing budget differs')
    controls=read(a.qualification_selected/'cuda-f64/controls.json');probes=read(a.qualification_selected/'cuda-f64/probes.json')
    if controls['success'] is not True or len(probes)!=3 or not all(r['actual_logit_check']['success'] for r in probes):raise ValueError('Independent sampler/control gates missing')
    blind=read(a.blind/'status.json')
    if [r['condition'] for r in blind['completed']]!=['qwen','dream64','dream-selected-cpu','dream-selected-cuda'] or not all(r['shared_input_ids_exact'] for r in blind['completed']):raise ValueError('Blind paired/shared-input gate failed')
    by_condition={r['condition']:r for r in blind['completed']};selected_score=by_condition['dream-selected-cpu'];old_score=by_condition['dream64']
    if selected_score['eos_terminated']!=96 or selected_score['structurally_finished']!=96 or selected_score['valid']<old_score['valid'] or selected_score['contract_complete']<old_score['contract_complete']:
        raise ValueError('Frozen selected budget failed deployment acceptance; preserve blind outcomes and do not retune on them')
    before={r['case_id']:r['response'] for r in read(a.blind/'dream-selected-cpu/responses.json')}
    after={r['case_id']:r['response'] for r in read(a.blind/'dream-selected-cuda/responses.json')}
    if set(before)!=set(after) or len(before)!=96 or any(any(before[k]['diffusion'][field]!=after[k]['diffusion'][field] for field in ('canvas_ids','output_ids')) or before[k]['content']!=after[k]['content'] for k in before):raise ValueError('Blind numerical output IDs differ')
    calibration=[r for r in read(a.qualification_selected/'cuda-f64/responses.json') if r['case_id'].startswith('cal-')]
    if len(calibration)!=18 or not all(r['evaluation']['complete'] for r in calibration):raise ValueError('Selected calibration responses are not all contract-complete')
    if a.manifest.exists() or a.qualification_output.exists():raise ValueError('Preserve previous activation/qualification')
    root=a.qualification_output;root.mkdir(parents=True);original=Path(reference['qualification'])
    for name in ('qwen','dream'):
        (root/name/'server').mkdir(parents=True)
        # Tokenizer and Qwen records are reused only because their code/model/runtime
        # are unchanged; the blind evaluation independently rechecks shared IDs.
        for file in ('tokenizer-checks.json','request-plan.json'):
            value=read(original/name/file)
            if name=='dream' and file=='request-plan.json':
                for case in value['cases']:case['request'].update(n_predict=n,steps=s)
            atomic_json(root/name/file,value)
    qwen=read(original/'qwen/responses.json');atomic_json(root/'qwen/responses.json',qwen)
    atomic_json(root/'qwen/server/server-launch.json',read(original/'qwen/server/server-launch.json'))
    atomic_json(root/'dream/responses.json',calibration)
    atomic_json(root/'dream/server/server-launch.json',read(a.qualification_selected/'cuda-f64/server/server-launch.json'))
    atomic_json(root/'dream/controls.json',controls)
    atomic_json(root/'dream/sampler-validation.json',{'success':True,'actual_logit_probe_sha256':sha(a.qualification_selected/'cuda-f64/probes.json'),
        'all_step_verification_gate_sha256':sha(a.qualification_selected/'status.json'),'scope':'Actual native CUDA logits/FP64 CPU reference and complete canvas parity; no universal probability bit-equivalence claim'})
    scores=[deepcopy(reference['calibration_scores'][0]),{'architecture':'dream','actions':18,'complete':18,
        'valid':sum(r['evaluation']['valid'] for r in calibration),'repeat_ids_match':True,'shared_prompt_ids_match':True,
        'diagnostic_mean_generation_ms':statistics.mean(r['response']['diffusion']['generation_wall_ms'] for r in calibration),'model_sha256':reference['bindings']['models']['dream']}]
    atomic_json(root/'config.json',{'source':source,'settings':settings,'reference_manifest_sha256':sha(a.reference_manifest),
        'selected_qualification_sha256':sha(a.qualification_selected/'status.json'),'qwen_records_reused_unchanged':True,'blind_independent_shared_input_recheck_sha256':sha(a.blind/'status.json')})
    atomic_json(root/'status.json',{'success':True,'phase':'complete','completed':scores,'scope':'Selected calibration index assembled from retained gates; Qwen records explicitly reused, no new Qwen calibration run claimed'})
    result=deepcopy(reference);result.update(settings_sha256=sha(SETTINGS),settings=settings,activation_source=source,
        qualification=str(root.resolve()),qualification_status_sha256=sha(root/'status.json'),calibration_scores=scores,
        heldout_quality_qualified=all(r['target_95_percent_met'] for r in blind['completed'] if r['condition'] in ('qwen','dream-selected-cpu')),
        paper_ready=False,blind_quality_scores=blind['completed'],scope='Development-selected Dream budget and independently qualified compact predictions; fresh blind quality retained, game/scheduled evidence separate')
    result['optimization']={'qualified':True,'binary':str(a.binary.resolve()),'worker_sha256':sha(a.binary),'reference_manifest_sha256':sha(a.reference_manifest),
        'qualification':str(a.qualification_selected.resolve()),'qualification_status_sha256':sha(a.qualification_selected/'status.json'),'qualification_config_sha256':sha(a.qualification_selected/'config.json'),
        'step_qualification':str(a.step_qualification.resolve()),'step_qualification_status_sha256':sha(a.step_qualification/'status.json'),'step_qualification_config_sha256':sha(a.step_qualification/'config.json'),
        'selection_sha256':sha(a.selection),'blind_status_sha256':sha(a.blind/'status.json'),'timing_status_sha256':sha(a.timing/'status.json'),'paced_status_sha256':sha(a.paced/'status.json'),
        'numerical_scope':'Scoped full-canvas/visible/content equivalence on calibration/development/blind states; GPU FP64 reduction plus conservative near-boundary CPU fallback'}
    atomic_json(a.manifest,result);print(json.dumps({'activated_manifest_created':True,'positions':n,'steps':s,'confidence_backend':'cuda-f64','paper_ready':False}))

if __name__=='__main__':main()
