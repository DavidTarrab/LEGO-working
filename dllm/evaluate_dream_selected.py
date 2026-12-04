"""One frozen blind state evaluation after development and numerical selection."""
import argparse
import json
import os
import re
import subprocess
from pathlib import Path
from types import SimpleNamespace

from ar_backend import ar_server
from controlled_baseline import require_clean
from dream_compact_backend import compact_server,verify_build
from measure_http import http_json,request_plan
from native_backend import native_server,sha
from primary_pair import read,bindings
from profile_dllm import atomic_json
from response_contract import load_workload,evaluate_response

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('binary','manifest','workload','selection','qualification-selected','output-dir'):p.add_argument('--'+key,type=Path,required=True)
    a=p.parse_args();source=require_clean();manifest=read(a.manifest);selection=read(a.selection);verify_build(a.binary,manifest)
    if selection['blind_evaluated'] is not False:raise ValueError('Selection must be frozen before blind evaluation')
    n,s=selection['selected']['positions'],selection['selected']['steps']
    gate=read(a.qualification_selected/'config.json')
    if read(a.qualification_selected/'status.json')['success'] is not True or gate['worker_sha256']!=sha(a.binary) or (gate['positions'],gate['steps'])!=(n,s):raise ValueError('Selected compact qualification binding failed')
    if selection['compact_worker_sha256']!=sha(a.binary) or selection['qualification_sha256']!=sha(a.qualification_selected/'status.json'):raise ValueError('Numerical selection changed before blind evaluation')
    if bindings(Path(manifest['binary_dir']),Path(manifest['models_root']))!=manifest['bindings']:raise ValueError('Primary bytes changed')
    workload,_=load_workload(a.workload)
    if len(workload['cases'])!=96 or workload['split']!='blind':raise ValueError('Expected frozen 96-state blind split')
    a.output_dir.mkdir(parents=True,exist_ok=False);status={'success':None,'completed':[]}
    atomic_json(a.output_dir/'config.json',{'source':source,'gpu':subprocess.check_output(['nvidia-smi','--query-gpu=name,driver_version,memory.total','--format=csv,noheader'],text=True).strip(),'environment':{k:os.environ.get(k) for k in ('NVIDIA_TF32_OVERRIDE','GGML_CUDA_CUBLAS_COMPUTE_TYPE','GGML_CUDA_DISABLE_GRAPHS','GGML_CUDA_GRAPH_DEBUG','OMP_WAIT_POLICY')},'manifest_sha256':sha(a.manifest),'workload_sha256':sha(a.workload),
        'selection_sha256':sha(a.selection),'worker_sha256':sha(a.binary),'positions':n,'steps':s,
        'condition_order':['qwen','dream64','dream-selected-cpu','dream-selected-cuda'],
        'target':.95,'scope':'One quality observation per blind state/system; CPU/GPU repeats are numerical equivalence checks, not extra independent examples; no retuning after these outputs'})
    atomic_json(a.output_dir/'status.json',status);input_reference=None;cpu_reference={}
    try:
        for name in ('qwen','dream64','dream-selected-cpu','dream-selected-cuda'):
            block=a.output_dir/name;block.mkdir();rows=[];tokens=64 if name in ('qwen','dream64') else n;steps=32 if name=='dream64' else s
            status['phase']=name;atomic_json(a.output_dir/'status.json',status)
            server=(ar_server(Path(manifest['binary_dir'])/'llama-server.exe',Path(manifest['models_root'])/'qwen/qwen-Q4_K_M.gguf',block/'server',flash_attention='on') if name=='qwen' else
                compact_server(a.binary,manifest,block/'server',positions=n,steps=s) if name=='dream-selected-cuda' else
                native_server(Path(manifest['binary_dir'])/'lego-diffusion-worker.exe',Path(manifest['models_root'])/'dream/dream-Q4_K_M.gguf',block/'server',
                    profile='dream',tokenizer_dir=Path(manifest['sources_root'])/'dream',tokens=tokens,steps=steps,flash_attention='on',logits_mode='masked'))
            with server as (uri,health):
                args=SimpleNamespace(server=uri,tokens=tokens,steps=None if name=='qwen' else steps,workload_file=a.workload,prompt_format='model-chat',template_date='02 Dec 2026')
                plan=request_plan(args,health);atomic_json(block/'request-plan.json',plan)
                inputs={}
                for raw,case in zip(workload['cases'],plan['cases']):
                    ids=(http_json(uri+'/tokenize',{'content':case['request']['prompt'],'add_special':True,'parse_special':True})['tokens'] if name=='qwen' else
                         http_json(uri+'/tokenize',{'prompt':raw['prompt']})['input_ids'])
                    inputs[raw['id']]=ids
                atomic_json(block/'input-ids.json',inputs)
                if input_reference is None:input_reference=inputs
                elif inputs!=input_reference:raise ValueError('Blind shared input token IDs differ')
                for case in plan['cases']:
                    response=http_json(uri+'/completion',case['request']);evaluation=evaluate_response(response,case['expected_action'],plan['workload_contract'])
                    row={'case_id':case['case_id'],'response':response,'evaluation':evaluation};rows.append(row);atomic_json(block/'responses.json',rows)
                    if name=='qwen' and response['timings'].get('cache_n')!=0:raise ValueError('Blind AR reused prompt cache')
                    if name=='dream-selected-cpu':cpu_reference[case['case_id']]=response
                    if name=='dream-selected-cuda':
                        expected=cpu_reference[case['case_id']]
                        if any(response['diffusion'][k]!=expected['diffusion'][k] for k in ('canvas_ids','output_ids')) or response['content']!=expected['content']:raise ValueError('Blind compact numerical equivalence failed')
            result={'condition':name,'states':len(rows),'contract_complete':sum(r['evaluation']['complete'] for r in rows),
                'eos_terminated':sum(r['evaluation']['terminated_by_eos'] for r in rows),'valid':sum(r['evaluation']['valid'] for r in rows),
                'structurally_finished':sum(r['evaluation']['terminated_by_eos'] and not r['evaluation']['length_limited'] and bool(re.fullmatch(r'ACTION: (?:dodge|attack|retreat)\r?\nREASON: [^\r\n]+\.',r['response']['content'].strip(),re.IGNORECASE)) for r in rows),
                'target_95_percent_met':sum(r['evaluation']['valid'] for r in rows)/len(rows)>=.95,
                'numerical_repeat_only':name=='dream-selected-cuda','shared_input_ids_exact':True}
            status['completed'].append(result);atomic_json(a.output_dir/'status.json',status);print(json.dumps(result),flush=True)
        status.update(success=True,phase='complete',blind_evaluated=True,paper_ready=False)
    except BaseException as exc:status.update(success=False,error=f'{type(exc).__name__}: {exc}');raise
    finally:atomic_json(a.output_dir/'status.json',status)

if __name__=='__main__':main()
