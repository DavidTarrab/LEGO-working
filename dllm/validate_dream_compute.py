"""Qualify unused-forward elision against retained native outputs; no fresh quality claim."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import sys
import time
import urllib.error

sys.path.insert(0,str(Path(__file__).resolve().parent))
from controlled_baseline import require_clean
from dream_compact_backend import compact_server,verify_build
from dream_work import check_work,same_output
from measure_http import http_json
from model_profiles import dream_transfer_schedule
from native_backend import sha
from primary_pair import read,bindings
from profile_dllm import atomic_json
from qualify_dense_pair import check_sampler,wait_control
from response_contract import load_workload,evaluate_response

for _name in ('controlled_baseline','dream_compact_backend','dream_work','native_backend','profile_dllm'):
    if Path(sys.modules[_name].__file__).resolve().parent!=Path(__file__).resolve().parent:raise RuntimeError('Wrong implementation import: '+_name)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('binary','manifest','previous-study-root','plan','output-dir'):p.add_argument('--'+key,type=Path,required=True)
    a=p.parse_args();source=require_clean();manifest=read(a.manifest);verify_build(a.binary,manifest)
    if bindings(Path(manifest['binary_dir']),Path(manifest['models_root']))!=manifest['bindings']:raise ValueError('Protected primary runtime/models changed')
    previous=a.previous_study_root
    workload_paths=[previous/'canvas32-reference-inputs-02/selected-workload.json',previous/'budget-plan-01/blind.json']
    reference_paths=[previous/'canvas32-reference-inputs-02/selected-references.json',previous/'blind-02/dream-selected-cpu/responses.json']
    cases=[];contracts={};references={}
    for path,ref_path in zip(workload_paths,reference_paths):
        workload,_=load_workload(path)
        for case in workload['cases']:cases.append(case);contracts[case['id']]=workload['contract']
        references.update({r['case_id']:r['response'] for r in read(ref_path)})
    if len(cases)!=168 or len(references)!=168 or len({c['id'] for c in cases})!=168:raise ValueError('Expected 168 unchanged-canvas regression states')
    known=cases[:72];cal=[c for c in known if c['id'].startswith('cal-')]
    step_files=read(previous/'canvas32-reference-inputs-02/step-references.json')
    step_refs={int(s):{r['case_id']:r['response'] for r in read(Path(path))} for s,path in step_files.items()}
    schedules={str(s):dream_transfer_schedule(32,s) for s in (4,8,16,32)}
    a.output_dir.mkdir(parents=True,exist_ok=False);status=dict(success=None,phase='starting',completed=[])
    atomic_json(a.output_dir/'config.json',dict(source=source,worker_sha256=sha(a.binary),manifest_sha256=sha(a.manifest),
        plan_sha256=sha(a.plan),positions=32,steps=32,forward_policy='skip-no-transfer',default_steps=32,supported_steps=[4,8,16,32],
        workload_files=[str(p.resolve()) for p in workload_paths],workload_sha256=[sha(p) for p in workload_paths],
        reference_files=[str(p.resolve()) for p in reference_paths],reference_sha256=[sha(p) for p in reference_paths],
        step_reference_files=step_files,step_reference_sha256={s:sha(Path(f)) for s,f in step_files.items()},
        schedules=schedules,diagnostic24_steps=32,
        scope='Existing evaluated inputs reused only for exact unchanged-output regression at32; no new quality/canvas selection.'))
    atomic_json(a.output_dir/'status.json',status)
    def body(case,n=32,s=32):return dict(prompt=case['prompt'],n_predict=n,steps=s,temperature=0,seed=1,cache_prompt=False,stream=False)
    def save_rows(block,rows):atomic_json(block/'responses.json',rows)
    def evaluate(response,case):return evaluate_response(response,case['expected_action'],contracts[case['id']])
    def check(response,case,n,s,policy,reference,*,probe=False,verify=False):
        check_work(response,n,s,dream_transfer_schedule(n,s),policy,probe=probe,verified=verify)
        if not same_output(reference,response) or response['timings']['prompt_n']!=reference['timings']['prompt_n']:raise ValueError('Numerical output/input count differs from retained reference: '+case['id'])
    def controls(uri,case,reference,n=32,s=32,allowed=None):
        schedule=dream_transfer_schedule(n,s);first_real=next(i for i,c in enumerate(schedule) if c)+1
        with ThreadPoolExecutor(max_workers=1) as pool:
            active=pool.submit(http_json,uri+'/completion',body(case,n,s))
            wait_control(uri,lambda c:c['running'] and c['completed_chunks']>=first_real)
            paused=http_json(uri+'/control',{'action':'pause','wait_ms':5000})
            if not paused['paused'] or paused['completed_chunks']<first_real:raise ValueError('Pause not after a synchronized actual forward')
            time.sleep(.2);held=http_json(uri+'/status')['control']
            if not held['paused'] or held['completed_chunks']!=paused['completed_chunks']:raise ValueError('Progress advanced while paused')
            http_json(uri+'/control',{'action':'resume'});resumed=active.result(timeout=180)
            check(resumed,case,n,s,'skip-no-transfer',reference)
            http_json(uri+'/control',{'action':'pause'});pending=pool.submit(http_json,uri+'/completion',body(case,n,s))
            wait_control(uri,lambda c:c['paused']);http_json(uri+'/control',{'action':'stop'})
            try:pending.result(timeout=20)
            except urllib.error.HTTPError as exc:
                if exc.code!=409:raise
            else:raise ValueError('Cancelled request completed')
            recovered=http_json(uri+'/completion',body(case,n,s));check(recovered,case,n,s,'skip-no-transfer',reference)
            return dict(success=True,pause=paused,held=held,resumed=resumed,recovered=recovered,first_actual_forward_completed_step=first_real,
                scope='Manual controls at scheduled-pass checkpoints; actual forward finished before pause, no renderer admission claim')
    try:
        modes=[('cpu-preserve',cal,'cpu','preserve',False),('gpu-verify-elide',known,'cuda-f64','skip-no-transfer',True),
               ('gpu-elide',cases,'cuda-f64','skip-no-transfer',False)]
        for name,selected,backend,policy,verify in modes:
            if (a.output_dir/'STOP').exists():raise RuntimeError('Stop requested; retained completed rows')
            block=a.output_dir/name;block.mkdir();status['phase']=name;atomic_json(a.output_dir/'status.json',status);rows=[]
            with compact_server(a.binary,manifest,block/'server',positions=32,steps=32,backend=backend,verify=verify,forward_policy=policy) as (uri,health):
                for case in selected:
                    if (a.output_dir/'STOP').exists():raise RuntimeError('Stop requested at completed request boundary')
                    response=http_json(uri+'/completion',body(case));check(response,case,32,32,policy,references[case['id']],verify=verify)
                    rows.append(dict(case_id=case['id'],response=response,evaluation=evaluate(response,case),reference_exact=True));save_rows(block,rows)
                if name=='gpu-elide':
                    expected_inputs=read(previous/'blind-02/qwen/input-ids.json');inputs={}
                    for case in cases[72:]:
                        inputs[case['id']]=http_json(uri+'/tokenize',{'prompt':case['prompt']})['input_ids']
                    if inputs!=expected_inputs:raise ValueError('Unchanged-canvas regression input IDs differ')
                    atomic_json(block/'input-ids.json',inputs)
                    atomic_json(block/'controls.json',controls(uri,cal[0],references[cal[0]['id']]))
                    default=body(cal[0]);default.pop('steps');default.pop('n_predict')
                    response=http_json(uri+'/completion',default);check(response,cal[0],32,32,policy,references[cal[0]['id']]);atomic_json(block/'default-response.json',response)
                    for request in [body(cal[0])|{'n_predict':31},body(cal[0])|{'steps':True},body(cal[0])|{'steps':0},body(cal[0])|{'steps':2049},body(cal[0])|{'steps':33}]:
                        try:http_json(uri+'/completion',request)
                        except urllib.error.HTTPError as exc:
                            if exc.code!=400:raise
                        else:raise ValueError('Invalid or unsupported budget accepted')
                    probes=[]
                    for action in ('attack','retreat','dodge'):
                        case=next(c for c in cal if c['expected_action']==action)
                        response=http_json(uri+'/completion',body(case)|{'probe':True});check(response,case,32,32,policy,references[case['id']],probe=True)
                        actual=check_sampler(response,block/'server/probes')
                        probes.append(dict(case_id=case['id'],response=response,actual_logit_check=actual));atomic_json(block/'probes.json',probes)
            status['completed'].append(dict(mode=name,actions=len(rows),full_reference_canvases_ids_contents_match=True,
                actual_forwards=sorted({r['response']['diffusion']['executed_forwards'] for r in rows}),
                maximum_confidence_abs_error=max(r['response']['diffusion']['compact_prediction']['maximum_confidence_abs_error'] for r in rows)))
            atomic_json(a.output_dir/'status.json',status)
        block=a.output_dir/'mixed-elide';block.mkdir();rows=[];status['phase']='mixed-elide';atomic_json(a.output_dir/'status.json',status)
        with compact_server(a.binary,manifest,block/'server',positions=32,steps=32,allowed_steps=[4,8,16,32],forward_policy='skip-no-transfer') as (uri,health):
            for index,case in enumerate(cal):
                budgets=[4,8,16,32];order=budgets[index%4:]+budgets[:index%4]
                for s in order:
                    response=http_json(uri+'/completion',body(case,s=s));check(response,case,32,s,'skip-no-transfer',step_refs[s][case['id']])
                    rows.append(dict(case_id=case['id'],steps=s,response=response,evaluation=evaluate(response,case),reference_exact=True));save_rows(block,rows)
            atomic_json(block/'controls.json',controls(uri,cal[0],step_refs[32][cal[0]['id']]))
        status['completed'].append(dict(mode='mixed-elide',actions=len(rows),full_reference_canvases_ids_contents_match=True));atomic_json(a.output_dir/'status.json',status)
        refs24={};schedule24=dream_transfer_schedule(24,32)
        for name,backend,policy,verify in [('diagnostic24-cpu','cpu','preserve',False),('diagnostic24-verify','cuda-f64','skip-no-transfer',True),('diagnostic24-elide','cuda-f64','skip-no-transfer',False)]:
            block=a.output_dir/name;block.mkdir();rows=[];status['phase']=name;atomic_json(a.output_dir/'status.json',status)
            with compact_server(a.binary,manifest,block/'server',positions=24,steps=32,backend=backend,verify=verify,forward_policy=policy) as (uri,health):
                for case in cal:
                    response=http_json(uri+'/completion',body(case,24,32))
                    if name=='diagnostic24-cpu':refs24[case['id']]=response
                    check(response,case,24,32,policy,refs24[case['id']],verify=verify)
                    rows.append(dict(case_id=case['id'],response=response,evaluation=evaluate(response,case),reference_exact=True));save_rows(block,rows)
                if name=='diagnostic24-elide':atomic_json(block/'controls.json',controls(uri,cal[0],refs24[cal[0]['id']],24,32))
            status['completed'].append(dict(mode=name,actions=len(rows),complete=sum(r['evaluation']['complete'] for r in rows),valid=sum(r['evaluation']['valid'] for r in rows),
                actual_forwards=sorted({r['response']['diffusion']['executed_forwards'] for r in rows}),full_reference_canvases_ids_contents_match=True))
            atomic_json(a.output_dir/'status.json',status)
        status.update(success=True,phase='complete',paper_ready=False,old_evaluation_reused_for_numerical_regression_only=True)
    except BaseException as exc:status.update(success=False,error=f'{type(exc).__name__}: {exc}');raise
    finally:atomic_json(a.output_dir/'status.json',status)


if __name__=='__main__':main()
