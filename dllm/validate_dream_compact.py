"""Qualify compact predictions against retained complete reference canvases."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
import subprocess
from pathlib import Path
import time
import urllib.error

from controlled_baseline import require_clean
from dream_compact_backend import compact_server,verify_build
from measure_http import http_json
from native_backend import sha
from primary_pair import read,bindings
from profile_dllm import atomic_json
from qualify_dense_pair import check_sampler,wait_control
from response_contract import evaluate_response,load_workload

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('binary','manifest','workload','references','output-dir'):p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--positions',type=int,required=True);p.add_argument('--steps',type=int,required=True);a=p.parse_args()
    source=require_clean();manifest=read(a.manifest);verify_build(a.binary,manifest)
    if bindings(Path(manifest['binary_dir']),Path(manifest['models_root']))!=manifest['bindings']:raise ValueError('Primary bindings changed')
    workload,_=load_workload(a.workload);reference={r['case_id']:r['response'] for r in read(a.references)}
    if set(reference)!={r['id'] for r in workload['cases']}:raise ValueError('Reference/workload cases differ')
    for r in reference.values():
        if r['diffusion']['requested_tokens']!=a.positions or r['diffusion']['steps_requested']!=a.steps:raise ValueError('Reference budget changed')
    a.output_dir.mkdir(parents=True,exist_ok=False);status={'success':None,'phase':'starting','completed':[]}
    atomic_json(a.output_dir/'config.json',{'source':source,'gpu':subprocess.check_output(['nvidia-smi','--query-gpu=name,driver_version,memory.total','--format=csv,noheader'],text=True).strip(),'environment':{k:os.environ.get(k) for k in ('NVIDIA_TF32_OVERRIDE','GGML_CUDA_CUBLAS_COMPUTE_TYPE','GGML_CUDA_DISABLE_GRAPHS','GGML_CUDA_GRAPH_DEBUG','OMP_WAIT_POLICY')},'manifest_sha256':sha(a.manifest),'workload_sha256':sha(a.workload),
        'reference_sha256':sha(a.references),'reference_file':str(a.references.resolve()),'worker_sha256':sha(a.binary),'positions':a.positions,'steps':a.steps,
        'rule':'Every full canvas/visible ID/content must equal retained primary reference; actual-logit CPU FP64 and controls are independent gates; no blind outputs here'})
    try:
        for mode in ('cpu','cpu-observer','cuda-verify','cuda-f64'):
            block=a.output_dir/mode;block.mkdir();rows=[];backend='cuda-f64' if mode=='cuda-verify' else mode
            status['phase']=mode;atomic_json(a.output_dir/'status.json',status)
            with compact_server(a.binary,manifest,block/'server',positions=a.positions,steps=a.steps,backend=backend,verify=mode=='cuda-verify') as (uri,health):
                def request(case):return {'prompt':case['prompt'],'n_predict':a.positions,'steps':a.steps,'temperature':0,'seed':1,'cache_prompt':False,'stream':False}
                for case in workload['cases']:
                    response=http_json(uri+'/completion',request(case));d=response['diffusion'];expected=reference[case['id']]
                    match=all(d[k]==expected['diffusion'][k] for k in ('canvas_ids','output_ids','transfer_counts')) and response['content']==expected['content']
                    row={'case_id':case['id'],'response':response,'reference_exact':match,'evaluation':evaluate_response(response,case['expected_action'],workload['contract'])}
                    rows.append(row);atomic_json(block/'responses.json',rows)
                    if not match:raise ValueError('Compact optimization changes reference output: '+mode+'/'+case['id'])
                    c=d['compact_prediction']
                    if mode!='cpu' and c['observed_output_callbacks']!=a.steps:raise ValueError('Missing output boundary callbacks')
                    if mode=='cuda-verify' and c['verified_steps']!=a.steps:raise ValueError('Incomplete actual-logit verification')
                    if backend=='cuda-f64' and d['logical_logit_readback_bytes']!=c['raw_logit_d2h_bytes']:raise ValueError('Compact fallback readback accounting differs')
                if mode=='cuda-f64':
                    case=workload['cases'][0];body=request(case);expected=reference[case['id']]['diffusion']['canvas_ids']
                    repeated=http_json(uri+'/completion',body);atomic_json(block/'repeat.json',repeated)
                    if repeated['diffusion']['canvas_ids']!=expected:raise ValueError('Repeated compact canvas changed')
                    prepared=http_json(uri+'/tokenize',{'prompt':case['prompt']})
                    rendered=http_json(uri+'/completion',body|{'prompt':prepared['formatted_prompt'],'prompt_format':'rendered-instruct-template'})
                    atomic_json(block/'rendered.json',rendered)
                    if rendered['diffusion']['canvas_ids']!=expected:raise ValueError('Rendered compact prompt differs')
                    # One retained actual first-pass logit probe per action.
                    probes=[]
                    for action in ('attack','dodge','retreat'):
                        probe_case=next(c for c in workload['cases'] if c['expected_action']==action)
                        response=http_json(uri+'/completion',request(probe_case)|{'probe':True})
                        check=check_sampler(response,block/'server/probes')
                        if response['diffusion']['canvas_ids']!=reference[probe_case['id']]['diffusion']['canvas_ids']:raise ValueError('Probe changed compact canvas')
                        probes.append({'case_id':probe_case['id'],'response':response,'actual_logit_check':check});atomic_json(block/'probes.json',probes)
                    with ThreadPoolExecutor(max_workers=1) as pool:
                        active=pool.submit(http_json,uri+'/completion',body);wait_control(uri,lambda c:c['running'] and c['completed_chunks']>=1)
                        paused=http_json(uri+'/control',{'action':'pause','wait_ms':5000});atomic_json(block/'pause.json',paused)
                        if not paused['paused']:raise ValueError('No synchronized compact pause')
                        time.sleep(.2);held=http_json(uri+'/status')['control'];atomic_json(block/'hold.json',held)
                        if not held['paused'] or held['completed_chunks']!=paused['completed_chunks']:raise ValueError('Compact progress advanced while paused')
                        http_json(uri+'/control',{'action':'resume'});resumed=active.result(timeout=180);atomic_json(block/'resumed.json',resumed)
                        if resumed['diffusion']['canvas_ids']!=expected:raise ValueError('Resume changed compact canvas')
                        http_json(uri+'/control',{'action':'pause'});pending=pool.submit(http_json,uri+'/completion',body);wait_control(uri,lambda c:c['paused'])
                        http_json(uri+'/control',{'action':'stop'})
                        try:pending.result(timeout=20)
                        except urllib.error.HTTPError as exc:
                            if exc.code!=409:raise
                        else:raise ValueError('Stopped compact request completed')
                        recovery=http_json(uri+'/completion',body);atomic_json(block/'recovery.json',recovery)
                        if recovery['diffusion']['canvas_ids']!=expected:raise ValueError('Recovery changed compact canvas')
                        atomic_json(block/'controls.json',{'success':True,'frozen_progress':True,'resume_exact':True,'stop_while_paused':True,'recovery_exact':True})
                    for invalid in [body|{'n_predict':a.positions-1},body|{'logits_mode':'full-sequence'},body|{'steps':0}]:
                        try:http_json(uri+'/completion',invalid)
                        except urllib.error.HTTPError as exc:
                            if exc.code!=400:raise
                        else:raise ValueError('Invalid compact request accepted')
            result={'mode':mode,'actions':len(rows),'all_reference_canvases_visible_ids_and_contents_match':True,
                'maximum_confidence_abs_error':max(r['response']['diffusion']['compact_prediction']['maximum_confidence_abs_error'] for r in rows),
                'fallback_steps':sum(r['response']['diffusion']['compact_prediction']['near_boundary_fallback_steps'] for r in rows)}
            status['completed'].append(result);atomic_json(a.output_dir/'status.json',status);print(json.dumps(result),flush=True)
        status.update(success=True,phase='complete',paper_ready=False)
    except BaseException as exc:status.update(success=False,error=f'{type(exc).__name__}: {exc}');raise
    finally:atomic_json(a.output_dir/'status.json',status)

if __name__=='__main__':main()
