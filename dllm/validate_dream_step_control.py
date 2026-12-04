"""Fixed canvas, adjustable passes between requests; numerical/control qualification."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import subprocess
import time
import urllib.error

from controlled_baseline import require_clean
from dream_compact_backend import compact_server,verify_build,schedule_table
from measure_http import http_json
from native_backend import sha
from primary_pair import read
from profile_dllm import atomic_json
from qualify_dense_pair import wait_control
from response_contract import load_workload,evaluate_response

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('binary','manifest','workload','references','output-dir'):p.add_argument('--'+key,type=Path,required=True)
    p.add_argument('--positions',type=int,default=32);p.add_argument('--default-steps',type=int,default=32)
    p.add_argument('--supported-steps',type=int,nargs='+',default=[4,8,16,32]);a=p.parse_args()
    source=require_clean();manifest=read(a.manifest);verify_build(a.binary,manifest)
    schedules=schedule_table(a.positions,a.default_steps,a.supported_steps);workload,_=load_workload(a.workload)
    paths=read(a.references);references={}
    if set(paths)!=set(schedules):raise ValueError('Reference pass budgets differ from enabled budgets')
    for steps,path in paths.items():
        refs={r['case_id']:r['response'] for r in read(Path(path))}
        if set(refs)!={c['id'] for c in workload['cases']}:raise ValueError('Reference cases differ')
        if any((r['diffusion']['requested_tokens'],r['diffusion']['steps_requested'])!=(a.positions,int(steps)) for r in refs.values()):raise ValueError('Reference canvas/pass budget differs')
        references[int(steps)]=refs
    a.output_dir.mkdir(parents=True,exist_ok=False);status={'success':None,'completed':[]}
    atomic_json(a.output_dir/'config.json',{'source':source,'manifest_sha256':sha(a.manifest),'worker_sha256':sha(a.binary),
        'positions':a.positions,'default_steps':a.default_steps,'supported_steps':sorted(a.supported_steps),'workload':str(a.workload.resolve()),'workload_sha256':sha(a.workload),
        'reference_files':paths,'reference_sha256':{s:sha(Path(f)) for s,f in paths.items()},'schedules':schedules,
        'gpu':subprocess.check_output(['nvidia-smi','--query-gpu=name,driver_version,memory.total','--format=csv,noheader'],text=True).strip(),
        'environment':{k:os.environ.get(k) for k in ('GGML_CUDA_DISABLE_GRAPHS','GGML_CUDA_CUBLAS_COMPUTE_TYPE','NVIDIA_TF32_OVERRIDE')},
        'scope':'Numerical equivalence of mixed pass counts on a fixed canvas; not pass-count optimization or mid-generation rescheduling'})
    atomic_json(a.output_dir/'status.json',status)
    try:
        for mode in ('cuda-verify','cuda-f64'):
            block=a.output_dir/mode;block.mkdir();rows=[];status['phase']=mode;atomic_json(a.output_dir/'status.json',status)
            with compact_server(a.binary,manifest,block/'server',positions=a.positions,steps=a.default_steps,
                backend='cuda-f64',verify=mode=='cuda-verify',allowed_steps=a.supported_steps) as (uri,health):
                def body(case,steps):return {'prompt':case['prompt'],'n_predict':a.positions,'steps':steps,'temperature':0,'seed':1,'cache_prompt':False,'stream':False}
                def check(response,case,steps):
                    d=response['diffusion'];ref=references[steps][case['id']]
                    if (d['requested_tokens'],d['steps_requested'],d['executed_forwards'])!=(a.positions,steps,steps) or d['transfer_counts']!=schedules[str(steps)]:raise ValueError('Pass schedule/canvas did not follow this request')
                    if any(d[k]!=ref['diffusion'][k] for k in ('canvas_ids','output_ids')) or response['content']!=ref['content']:raise ValueError('Changing passes between requests changed the matching CPU reference output')
                    if mode=='cuda-verify' and d['compact_prediction']['verified_steps']!=steps:raise ValueError('Incomplete actual-logit verification')
                for index,case in enumerate(workload['cases']):
                    order=a.supported_steps[index%len(a.supported_steps):]+a.supported_steps[:index%len(a.supported_steps)]
                    for steps in order:
                        response=http_json(uri+'/completion',body(case,steps));check(response,case,steps)
                        rows.append({'case_id':case['id'],'steps':steps,'response':response,'evaluation':evaluate_response(response,case['expected_action'],workload['contract'])})
                        atomic_json(block/'responses.json',rows)
                if mode=='cuda-f64':
                    case=workload['cases'][0];default_body=body(case,a.default_steps);default_body.pop('steps')
                    response=http_json(uri+'/completion',default_body);check(response,case,a.default_steps);atomic_json(block/'default-response.json',response)
                    invalid=[body(case,a.default_steps)|{'n_predict':a.positions+1},body(case,0),body(case,True),body(case,a.positions+1)]
                    unsupported=next((s for s in range(1,a.positions+1) if s not in a.supported_steps),None)
                    if unsupported is not None:invalid.append(body(case,unsupported))
                    for request in invalid:
                        try:http_json(uri+'/completion',request)
                        except urllib.error.HTTPError as exc:
                            if exc.code!=400:raise
                        else:raise ValueError('Mutable canvas or unsupported pass budget accepted')
                    with ThreadPoolExecutor(max_workers=1) as pool:
                        active=pool.submit(http_json,uri+'/completion',body(case,a.default_steps));wait_control(uri,lambda c:c['running'] and c['completed_chunks']>=1)
                        paused=http_json(uri+'/control',{'action':'pause','wait_ms':5000})
                        if not paused['paused']:raise ValueError('No synchronized adjustable-pass pause')
                        time.sleep(.2);held=http_json(uri+'/status')['control']
                        if not held['paused'] or held['completed_chunks']!=paused['completed_chunks']:raise ValueError('Progress changed while paused')
                        http_json(uri+'/control',{'action':'resume'});resumed=active.result(timeout=180);check(resumed,case,a.default_steps)
                        http_json(uri+'/control',{'action':'pause'});pending=pool.submit(http_json,uri+'/completion',body(case,min(a.supported_steps)));wait_control(uri,lambda c:c['paused'])
                        http_json(uri+'/control',{'action':'stop'})
                        try:pending.result(timeout=20)
                        except urllib.error.HTTPError as exc:
                            if exc.code!=409:raise
                        else:raise ValueError('Cancelled request completed')
                        recovered=http_json(uri+'/completion',body(case,max(a.supported_steps)));check(recovered,case,max(a.supported_steps))
                        atomic_json(block/'controls.json',{'success':True,'pause':paused,'held':held,'resumed':resumed,'recovered':recovered,'stop_while_paused':True,'fixed_positions':a.positions})
                status['completed'].append({'mode':mode,'requests':len(rows),'full_reference_ids_and_contents_exact':True,'maximum_confidence_abs_error':max(r['response']['diffusion']['compact_prediction']['maximum_confidence_abs_error'] for r in rows)})
                atomic_json(a.output_dir/'status.json',status)
        status.update(success=True,phase='complete',paper_ready=False)
    except BaseException as exc:status.update(success=False,error=f'{type(exc).__name__}: {exc}');raise
    finally:atomic_json(a.output_dir/'status.json',status)

if __name__=='__main__':main()
