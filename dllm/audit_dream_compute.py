"""Audit saved actual-work, numerical and ordinary timing evidence after GPU jobs finish."""
import argparse
import json
from pathlib import Path
import sys


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('source-root','study','output'):p.add_argument('--'+key,type=Path,required=True)
    p.add_argument('--baseline-source-override',type=Path)
    a=p.parse_args();sys.path.insert(0,str(a.source_root/'dllm'))
    from dream_compact_backend import verify_build
    from dream_work import check_work,same_output
    from model_profiles import dream_transfer_schedule
    from native_backend import sha
    from primary_pair import read,bindings
    from profile_dllm import atomic_json
    from qualify_dense_pair import check_sampler
    from response_contract import load_workload,evaluate_response
    if a.output.exists():raise ValueError('Preserve previous audit')
    study=read(a.study);manifest=read(Path(study['manifest']));binary=Path(study['new_binary']);verify_build(binary,manifest)
    if bindings(Path(manifest['binary_dir']),Path(manifest['models_root']))!=manifest['bindings']:raise ValueError('Protected runtime/models changed')
    plan=read(Path(study['plan']))
    if sha(Path(study['manifest']))!=plan['baseline_manifest_sha256']:raise ValueError('Frozen baseline manifest changed')
    old_build=read(Path(study['baseline_binary']).parent/'build-info.json')['optimization'];old_root=a.baseline_source_override or Path(study['baseline_source'])
    if sha(old_root/'tools/Build-DreamCompact.ps1')!=old_build['builder_sha256']:raise ValueError('Baseline builder changed')
    for name,digest in old_build['source_inputs'].items():
        if sha(old_root/'tools/native-dream-optimized'/name)!=digest:raise ValueError('Baseline source bytes changed: '+name)
    previous=Path(study['previous_study_root']);gate=Path(study['qualification']);config=read(gate/'config.json')
    if read(gate/'status.json')['success'] is not True or config['worker_sha256']!=sha(binary) or config['plan_sha256']!=sha(Path(study['plan'])):raise ValueError('Qualification incomplete or stale')
    cases={};contracts={};refs={}
    for path,digest,ref_path,ref_digest in zip(config['workload_files'],config['workload_sha256'],config['reference_files'],config['reference_sha256']):
        if sha(Path(path))!=digest or sha(Path(ref_path))!=ref_digest:raise ValueError('Frozen qualification inputs changed')
        workload,_=load_workload(Path(path))
        for case in workload['cases']:cases[case['id']]=case;contracts[case['id']]=workload['contract']
        refs.update({r['case_id']:r['response'] for r in read(Path(ref_path))})
    if len(cases)!=168 or len(refs)!=168:raise ValueError('Regression corpus differs')
    counts={};probes_checked=0;files={}
    def check_rows(rows,label,n,s,policy,reference,verify=False):
        for row in rows:
            response=row['response'];case=cases[row['case_id']]
            check_work(response,n,s,dream_transfer_schedule(n,s),policy,verified=verify)
            if not same_output(reference[row['case_id']],response):raise ValueError('Reference output changed in '+label)
            if evaluate_response(response,case['expected_action'],contracts[case['id']])!=row['evaluation']:raise ValueError('Saved quality differs in '+label)
        counts[label]=len(rows)
    for mode,nrows,policy,verify in [('cpu-preserve',18,'preserve',False),('gpu-verify-elide',72,'skip-no-transfer',True),('gpu-elide',168,'skip-no-transfer',False)]:
        rows=read(gate/mode/'responses.json')
        if len(rows)!=nrows or len({r['case_id'] for r in rows})!=nrows:raise ValueError('Incomplete qualification mode')
        check_rows(rows,mode,32,32,policy,refs,verify)
        files[mode]=sha(gate/mode/'responses.json')
    step_refs={int(s):{r['case_id']:r['response'] for r in read(Path(path))} for s,path in config['step_reference_files'].items()}
    for s,path in config['step_reference_files'].items():
        if sha(Path(path))!=config['step_reference_sha256'][s]:raise ValueError('Mixed-budget CPU references changed')
    mixed=read(gate/'mixed-elide/responses.json')
    if len(mixed)!=72 or len({(r['case_id'],r['steps']) for r in mixed})!=72:raise ValueError('Mixed-budget matrix incomplete')
    for row in mixed:check_rows([row],'mixed-elide',32,row['steps'],'skip-no-transfer',step_refs[row['steps']])
    counts['mixed-elide']=72;refs24={r['case_id']:r['response'] for r in read(gate/'diagnostic24-cpu/responses.json')}
    for mode,policy,verify in [('diagnostic24-cpu','preserve',False),('diagnostic24-verify','skip-no-transfer',True),('diagnostic24-elide','skip-no-transfer',False)]:
        rows=read(gate/mode/'responses.json')
        if len(rows)!=18 or len({r['case_id'] for r in rows})!=18:raise ValueError('Incomplete short-canvas diagnostic')
        check_rows(rows,mode,24,32,policy,refs24,verify)
        files[mode]=sha(gate/mode/'responses.json')
    for mode,n,reference in [('gpu-elide',32,refs),('mixed-elide',32,refs),('diagnostic24-elide',24,refs24)]:
        controls=read(gate/mode/'controls.json');paused=controls['pause'];held=controls['held']
        if controls['success'] is not True or not paused['paused'] or not held['paused'] or paused['completed_chunks']!=held['completed_chunks'] or paused['completed_chunks']<controls['first_actual_forward_completed_step']:raise ValueError('Control progress gate failed')
        case_id=next(c for c in cases if c.startswith('cal-'))
        for key in ('resumed','recovered'):
            check_work(controls[key],n,32,dream_transfer_schedule(n,32),'skip-no-transfer')
            if not same_output(reference[case_id],controls[key]):raise ValueError('Control recovery output changed')
    for probe in read(gate/'gpu-elide/probes.json'):
        check_work(probe['response'],32,32,dream_transfer_schedule(32,32),'skip-no-transfer',probe=True)
        if not check_sampler(probe['response'],gate/'gpu-elide/server/probes')['success']:raise ValueError('Actual-logit FP64 probe failed')
        if not same_output(refs[probe['case_id']],probe['response']):raise ValueError('Probe output changed')
        probes_checked+=1
    if probes_checked!=3:raise ValueError('Missing independent actual-logit probes')
    default=read(gate/'gpu-elide/default-response.json');check_work(default,32,32,dream_transfer_schedule(32,32),'skip-no-transfer')
    if not same_output(refs[next(c for c in cases if c.startswith('cal-'))],default):raise ValueError('Default request changed output')
    if read(gate/'gpu-elide/input-ids.json')!=read(previous/'blind-02/qwen/input-ids.json'):raise ValueError('Input token IDs changed')
    timing=Path(study['timing']);runner=read(Path(study['config']));cells=[]
    if len(runner['orders'])!=6:raise ValueError('Missing balanced rounds')
    for round,order in enumerate(runner['orders'],1):
        for index in order:
            label=runner['conditions'][index];block=timing/(f'r{round:02d}-'+label)
            if read(block/'status.json')['success'] is not True:raise ValueError('Incomplete timed cell')
            cfg=read(block/'config.json');rows=read(block/'responses.json')
            if cfg['source']['dirty'] or cfg['manifest_sha256']!=sha(Path(study['manifest'])) or cfg['case_order']!=runner['case_orders'][round-1]:raise ValueError('Timed source/inputs/order changed')
            if cfg['binary_sha256']!=sha(Path(study['baseline_binary']) if index==0 else binary):raise ValueError('Timed executable changed')
            implementation=old_root if index==0 else a.source_root
            for name,digest in cfg['source']['source_sha256'].items():
                if sha(implementation/'dllm'/name)!=digest:raise ValueError('Timed implementation source bytes changed: '+name)
            if cfg['cell_script_sha256']!=sha(a.source_root/'dllm/measure_dream_compute_cell.py'):raise ValueError('Timed cell caller changed')
            if len(rows)!=6 or {r['case_id'] for r in rows}!=set(cfg['case_ids']):raise ValueError('Timed cases differ')
            for row in rows:
                if not same_output(refs[row['case_id']],row['response']):raise ValueError('Timed output changed')
                if evaluate_response(row['response'],cases[row['case_id']]['expected_action'],contracts[row['case_id']])!=row['evaluation']:raise ValueError('Timed quality differs')
                elapsed=(int(row['end_qpc_ticks'])-int(row['start_qpc_ticks']))*1000/row['qpc_frequency']
                if abs(elapsed-row['http_ms'])>1e-6 or row['process_cpu_ms']<0:raise ValueError('Timed QPC/CPU arithmetic differs')
                if index==0:
                    if row['response']['diffusion']['executed_forwards']!=32:raise ValueError('Baseline work count changed')
                else:check_work(row['response'],32,32,dream_transfer_schedule(32,32),'skip-no-transfer' if index==2 else 'preserve')
            cells.append(dict(round=round,condition=label,rows_sha256=sha(block/'responses.json')))
    atomic_json(a.output,dict(success=True,study_sha256=sha(a.study),auditor_sha256=sha(Path(__file__)),qualification_rows_checked=counts,
        independent_actual_logit_probes=probes_checked,timing_cells=len(cells),timing_responses=6*len(cells),cells=cells,
        retained_files=files,protected_runtime_models_rehashed=True,old_evaluation_reused_for_numerical_regression_only=True,paper_ready=False,
        scope='Actual-forward accounting, complete canvases/visible IDs/content, saved quality, controls, input IDs, actual logits, and ordinary QPC/worker CPU; no APM/game or universal numerical claim'))
    print(json.dumps(dict(success=True,timing_responses=6*len(cells),qualification_rows=sum(counts.values()))))


if __name__=='__main__':main()
