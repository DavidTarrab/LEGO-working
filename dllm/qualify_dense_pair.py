"""Dream/Qwen migration qualification, not a performance matrix or blind quality test."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import statistics
import time
import urllib.error

from ar_backend import ar_server
from native_backend import native_server, sha
from measure_http import http_json, request_plan
from profile_dllm import atomic_json, source_manifest
from response_contract import SYSTEM, evaluate_response, load_workload
from model_profiles import dream_transfer_schedule
from types import SimpleNamespace
from benchmark_native_migration import gpu_trace


def wait_control(uri, predicate, seconds=20):
    deadline=time.monotonic()+seconds
    while time.monotonic()<deadline:
        value=http_json(uri+'/status')['control']
        if predicate(value):return value
        time.sleep(.02)
    raise TimeoutError('Control state was not reached')


def check_sampler(response, probes):
    import numpy as np
    import torch
    d=response['diffusion'];predictions=[]
    for row in d['first_pass_predictions']:
        if row['logit_row']!=d['prompt_tokens']+row['position']-1:raise AssertionError('Dream prediction row was not shifted')
        logits=torch.from_numpy(np.fromfile(probes/row['logits_file'],dtype='<f4')).double()
        token=int(logits.argmax());probability=float(logits.softmax(-1)[token])
        if token!=row['token'] or abs(probability-row['confidence'])>1e-8:raise AssertionError('Native sampler differs from independent actual-logit reference')
        predictions.append((row['position'],token,probability))
    canvas=[151666]*len(predictions)
    for position,token,_ in sorted(predictions,key=lambda r:(-r[2],r[0]))[:d['transfer_counts'][0]]:canvas[position]=token
    if canvas!=d['first_step_canvas_ids']:raise AssertionError('Dream first-step confidence selection differs')
    if d['transfer_counts']!=dream_transfer_schedule(d['requested_tokens'],d['steps_requested']):raise AssertionError('Dream schedule differs from pinned publisher rule')
    return {'success':True,'positions':len(predictions),'preceding_logit_rows_checked':True,
            'fp64_actual_cuda_logit_reference':True,'publisher_f32_timestep_schedule':True,
            'scope':'Sampling/row alignment/transfer from actual native CUDA logits; not HF/native model probability equivalence'}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('binary-dir','models-root','sources-root','output-dir','gpu-sampler'):p.add_argument('--'+key,type=Path,required=True)
    p.add_argument('--workload-file',type=Path,default=Path(__file__).parent/'workloads/fighter_controlled_calibration_v4_three_shot.json')
    args=p.parse_args();args.output_dir.mkdir(parents=True,exist_ok=False)
    status={'success':None,'phase':'starting','completed':[],'paper_ready':False}
    atomic_json(args.output_dir/'status.json',status)
    try:
        from transformers import AutoTokenizer
        source=source_manifest()
        if source['dirty']:raise ValueError('Commit source before migration qualification')
        settings=json.loads((Path(__file__).parent/'configs/primary_pair.json').read_text())
        atomic_json(args.output_dir/'config.json',{'source':source,'settings':settings,'workload_sha256':sha(args.workload_file),
            'gpu_sampler_sha256':sha(args.gpu_sampler),
            'purpose':'Calibration/correctness qualification only; no held-out evaluation or comparative throughput claim'})
        workload,_=load_workload(args.workload_file)
        for architecture in ('qwen','dream'):
            status.update(phase=architecture,actions=0);atomic_json(args.output_dir/'status.json',status)
            block=args.output_dir/architecture;block.mkdir()
            tokenizer=AutoTokenizer.from_pretrained(str(args.sources_root/architecture),local_files_only=True,trust_remote_code=True)
            model=args.models_root/architecture/(architecture+'-Q4_K_M.gguf')
            launch=(ar_server(args.binary_dir/'llama-server.exe',model,block/'server',flash_attention='on') if architecture=='qwen'
                    else native_server(args.binary_dir/'lego-diffusion-worker.exe',model,block/'server',profile='dream',
                        tokenizer_dir=args.sources_root/'dream',tokens=settings['diffusion']['positions'],steps=settings['diffusion']['steps'],
                        flash_attention=settings['diffusion']['flash_attention'],logits_mode='masked'))
            with gpu_trace(args.gpu_sampler,block), launch as (uri,health):
                options=SimpleNamespace(server=uri,tokens=64,steps=None if architecture=='qwen' else settings['diffusion']['steps'],
                    workload_file=args.workload_file,prompt_format='model-chat',prompt='unused',template_date='02 Dec 2026')
                plan=request_plan(options,health);atomic_json(block/'request-plan.json',plan)
                checks=[];rows=[]
                for case,prepared in zip(workload['cases'],plan['cases']):
                    expected=tokenizer.apply_chat_template([{'role':'system','content':SYSTEM},{'role':'user','content':case['prompt']}],tokenize=True,add_generation_prompt=True)
                    if architecture=='qwen':actual=http_json(uri+'/tokenize',{'content':prepared['request']['prompt'],'add_special':True,'parse_special':True})['tokens']
                    else:actual=http_json(uri+'/tokenize',{'prompt':case['prompt']})['input_ids']
                    checks.append({'case_id':case['id'],'hf_ids':expected,'native_ids':actual,'match':expected==actual})
                    atomic_json(block/'tokenizer-checks.json',checks)
                    if expected!=actual:raise AssertionError('Pinned HF/native template/token IDs differ')
                if architecture=='dream':
                    ar_checks=json.loads((args.output_dir/'qwen/tokenizer-checks.json').read_text())
                    if [(r['case_id'],r['hf_ids']) for r in ar_checks]!=[(r['case_id'],r['hf_ids']) for r in checks]:
                        raise AssertionError('The primary pair does not receive identical rendered input IDs')
                    status['completed'][0]['shared_prompt_ids_match']=True
                request=plan['cases'][0]['request']
                warmup=http_json(uri+'/completion',request);atomic_json(block/'warmup.json',warmup)
                for case in plan['cases']:
                    started=time.perf_counter_ns();response=http_json(uri+'/completion',case['request'])
                    if architecture=='qwen' and (response['timings'].get('cache_n')!=0 or not response.get('tokens')):raise AssertionError('Missing AR IDs or reused prompt cache')
                    rows.append({'case_id':case['case_id'],'response':response,'application_latency_ms':(time.perf_counter_ns()-started)/1e6,
                                 'evaluation':evaluate_response(response,case['expected_action'],plan['workload_contract'])})
                    if architecture=='dream':
                        full_case=http_json(uri+'/completion',case['request']|{'logits_mode':'full-sequence'})
                        if full_case['diffusion']['canvas_ids']!=response['diffusion']['canvas_ids']:
                            raise AssertionError('Full/masked Dream readback differs: '+case['case_id'])
                        rows[-1].update(full_readback_ids_match=True,full_readback_response=full_case)
                    status['actions']=len(rows);atomic_json(block/'responses.json',rows);atomic_json(args.output_dir/'status.json',status)
                repeated=http_json(uri+'/completion',request)
                ids=lambda r:r['tokens'] if architecture=='qwen' else r['diffusion']['canvas_ids']
                if ids(repeated)!=ids(rows[0]['response']):raise AssertionError('Repeated greedy IDs differ')
                atomic_json(block/'repeat.json',{'match':True,'response':repeated})
                if architecture=='dream':
                    probed=http_json(uri+'/completion',request|{'probe':True})
                    atomic_json(block/'probed-response.json',probed)
                    atomic_json(block/'sampler-validation.json',check_sampler(probed,block/'server/probes'))
                    full=http_json(uri+'/completion',request|{'logits_mode':'full-sequence'})
                    atomic_json(block/'full-readback-response.json',full)
                    if ids(full)!=ids(repeated):raise AssertionError('Full/masked shifted-row readback changes IDs')
                    with ThreadPoolExecutor(max_workers=1) as pool:
                        future=pool.submit(http_json,uri+'/completion',request)
                        wait_control(uri,lambda c:c['running'] and c['completed_chunks']>=1)
                        paused=http_json(uri+'/control',{'action':'pause','wait_ms':5000})
                        if paused['paused'] is not True:raise AssertionError('No acknowledged mid-generation pause')
                        time.sleep(.2);held=http_json(uri+'/status')['control']
                        if held['completed_chunks']!=paused['completed_chunks']:raise AssertionError('Progress continued while paused')
                        http_json(uri+'/control',{'action':'resume'})
                        resumed=future.result(timeout=180)
                        if ids(resumed)!=ids(repeated):raise AssertionError('Resume changed canvas')
                        http_json(uri+'/control',{'action':'pause'})
                        stopped=pool.submit(http_json,uri+'/completion',request)
                        wait_control(uri,lambda c:c['paused'])
                        http_json(uri+'/control',{'action':'stop'})
                        try:stopped.result(timeout=20)
                        except urllib.error.HTTPError as exc:
                            if exc.code!=409:raise
                        else:raise AssertionError('Cancelled request completed normally')
                        recovered=http_json(uri+'/completion',request)
                        if ids(recovered)!=ids(repeated):raise AssertionError('Recovery changed IDs')
                        atomic_json(block/'controls.json',{'success':True,'pause':paused,'held':held,'resumed_ids_match':True,'stop_while_paused':True,'recovery_ids_match':True})
                    try:http_json(uri+'/completion',request|{'n_predict':63})
                    except urllib.error.HTTPError as exc:
                        if exc.code!=400:raise
                    else:raise AssertionError('Unqualified Dream budget accepted')
                result={'architecture':architecture,'actions':len(rows),'complete':sum(r['evaluation']['complete'] for r in rows),
                        'valid':sum(r['evaluation']['valid'] for r in rows),'tokenizer_checks':len(checks),
                        'repeat_ids_match':True,'diagnostic_mean_application_ms':statistics.mean(r['application_latency_ms'] for r in rows),
                        'shared_prompt_ids_match':True if architecture=='dream' else None,
                        'model_sha256':sha(model)}
                status['completed'].append(result);atomic_json(args.output_dir/'status.json',status)
        status.update(success=True,phase='complete',interpretation='Migration execution/correctness qualification; calibration scores remain descriptive, not a blind quality gate')
    except BaseException as exc:status.update(success=False,error=f'{type(exc).__name__}: {exc}');raise
    finally:atomic_json(args.output_dir/'status.json',status)


if __name__=='__main__':main()
