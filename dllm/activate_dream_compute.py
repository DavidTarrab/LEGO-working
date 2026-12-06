"""Create an audited compute-elision manifest; active pointer replacement is separate."""
import argparse
from copy import deepcopy
import json
from pathlib import Path
import statistics
import sys


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('source-root','study','audit','qualification-output','manifest'):p.add_argument('--'+key,type=Path,required=True)
    a=p.parse_args();sys.path.insert(0,str(a.source_root/'dllm'))
    from controlled_baseline import require_clean
    from dream_compact_backend import verify_build
    from native_backend import sha
    from primary_pair import read,bindings,SETTINGS
    from profile_dllm import atomic_json
    source=require_clean();study=read(a.study);audit=read(a.audit);baseline=read(Path(study['manifest']))
    settings=read(SETTINGS);expected=deepcopy(baseline['settings'])
    expected['diffusion'].update(forward_policy='skip-no-transfer',budget_status=settings['diffusion']['budget_status'])
    if settings!=expected:raise ValueError('Activation may only add the qualified forward policy and its description')
    if audit['success'] is not True or audit['study_sha256']!=sha(a.study) or audit['timing_cells']!=18 or audit['timing_responses']!=108:raise ValueError('Completed matching independent audit required')
    if bindings(Path(baseline['binary_dir']),Path(baseline['models_root']))!=baseline['bindings']:raise ValueError('Protected runtime/model bytes changed')
    binary=Path(study['new_binary']);verify_build(binary,baseline);gate=Path(study['qualification']);cfg=read(gate/'config.json');status=read(gate/'status.json')
    if status['success'] is not True or cfg['worker_sha256']!=sha(binary) or (cfg['positions'],cfg['steps'],cfg['forward_policy'])!=(32,32,'skip-no-transfer'):raise ValueError('Execution qualification differs')
    if cfg['supported_steps']!=settings['diffusion']['supported_steps'] or cfg['default_steps']!=settings['diffusion']['steps']:raise ValueError('Mixed budget qualification differs')
    if [r['mode'] for r in status['completed']]!=['cpu-preserve','gpu-verify-elide','gpu-elide','mixed-elide','diagnostic24-cpu','diagnostic24-verify','diagnostic24-elide']:raise ValueError('Incomplete qualification modes')
    if a.manifest.exists() or a.qualification_output.exists():raise ValueError('Preserve prior activation targets')
    root=a.qualification_output;root.mkdir(parents=True);original=Path(baseline['qualification'])
    for name in ('qwen','dream'):
        (root/name/'server').mkdir(parents=True)
        for file in ('tokenizer-checks.json','request-plan.json'):atomic_json(root/name/file,read(original/name/file))
    for file in ('responses.json','server/server-launch.json'):atomic_json(root/'qwen'/file,read(original/'qwen'/file))
    rows=[r for r in read(gate/'gpu-elide/responses.json') if r['case_id'].startswith('cal-')]
    if len(rows)!=18 or not all(r['evaluation']['complete'] for r in rows):raise ValueError('Incomplete calibrated primary replies')
    atomic_json(root/'dream/responses.json',rows)
    atomic_json(root/'dream/server/server-launch.json',read(gate/'gpu-elide/server/server-launch.json'))
    atomic_json(root/'dream/controls.json',read(gate/'gpu-elide/controls.json'))
    atomic_json(root/'dream/sampler-validation.json',dict(success=True,execution_gate_status_sha256=sha(gate/'status.json'),
        actual_logit_probes_sha256=sha(gate/'gpu-elide/probes.json'),scope='Unchanged native output regression with independently verified actual-forward logit samples; no universal probability claim'))
    scores=[deepcopy(baseline['calibration_scores'][0]),dict(architecture='dream',actions=18,complete=18,valid=sum(r['evaluation']['valid'] for r in rows),
        repeat_ids_match=True,shared_prompt_ids_match=True,diagnostic_mean_generation_ms=statistics.mean(r['response']['diffusion']['generation_wall_ms'] for r in rows),model_sha256=baseline['bindings']['models']['dream'])]
    atomic_json(root/'config.json',dict(source=source,settings=settings,reference_manifest_sha256=sha(Path(study['manifest'])),
        execution_qualification_sha256=sha(gate/'status.json'),qwen_records_reused_unchanged=True,
        scope='Actual new Dream regression/calibration rows; old Qwen/tokenizer records explicitly reused because runtime/weights/inputs are unchanged'))
    atomic_json(root/'status.json',dict(success=True,phase='complete',completed=scores))
    result=deepcopy(baseline);result.update(settings=settings,settings_sha256=sha(SETTINGS),activation_source=source,
        qualification=str(root.resolve()),qualification_status_sha256=sha(root/'status.json'),calibration_scores=scores,paper_ready=False,
        scope='Same fixed32 canvas and publisher schedule; qualified unused-forward elision. Previous quality counts retained through exact output regression, not a fresh evaluation. No new game/admission result.')
    result['optimization']=dict(qualified=True,binary=str(binary.resolve()),worker_sha256=sha(binary),reference_manifest_sha256=sha(Path(study['manifest'])),
        qualification=str(gate.resolve()),qualification_status_sha256=sha(gate/'status.json'),qualification_config_sha256=sha(gate/'config.json'),
        step_qualification=str(gate.resolve()),step_qualification_status_sha256=sha(gate/'status.json'),step_qualification_config_sha256=sha(gate/'config.json'),
        execution_qualification=str(gate.resolve()),execution_qualification_status_sha256=sha(gate/'status.json'),execution_qualification_config_sha256=sha(gate/'config.json'),
        parent_selection_sha256=baseline['optimization'].get('selection_sha256'),study_sha256=sha(a.study),audit_sha256=sha(a.audit),
        forward_policy='skip-no-transfer',numerical_scope='All168 known32 outputs plus mixed budgets and short-canvas diagnostics match retained CPU references. Probe observations retain their diagnostic forward.')
    atomic_json(a.manifest,result)
    print(json.dumps(dict(success=True,new_manifest_created=True,positions=32,scheduled_passes=32,normal_actual_forwards=31,paper_ready=False)))


if __name__=='__main__':main()
