"""Calibration-only AR attention selection with tokenizer/BOS, cold-prompt and repeat checks."""
import argparse
import json
from pathlib import Path
import statistics
import time
from types import SimpleNamespace

from ar_backend import ar_server
from measure_http import http_json,request_plan
from native_backend import sha
from profile_dllm import atomic_json,source_manifest
from response_contract import SYSTEM,evaluate_response,load_workload

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--binary',type=Path,required=True);p.add_argument('--model',type=Path,required=True)
    p.add_argument('--tokenizer-dir',type=Path,required=True);p.add_argument('--output-dir',type=Path,required=True)
    p.add_argument('--workload-file',type=Path,default=Path(__file__).parent/'workloads/fighter_controlled_calibration_v3.json')
    args=p.parse_args();args.output_dir.mkdir(parents=True,exist_ok=False)
    status={'success':None,'completed':[]};atomic_json(args.output_dir/'status.json',status)
    try:
        source=source_manifest()
        if source['dirty']:raise ValueError('Commit source before AR qualification')
        from transformers import AutoTokenizer
        tokenizer=AutoTokenizer.from_pretrained(str(args.tokenizer_dir),local_files_only=True)
        workload_path=args.workload_file
        workload,digest=load_workload(workload_path)
        atomic_json(args.output_dir/'config.json',{'source':source,'model_sha256':sha(args.model),
            'tokenizer_json_sha256':sha(args.tokenizer_dir/'tokenizer.json'),'tokenizer_config_sha256':sha(args.tokenizer_dir/'tokenizer_config.json'),
            'workload_sha256':digest,'template_date':'02 Dec 2026','context':512,'threads':8,'max_output_tokens':64,
            'selection_rule':'Highest accepted calibration count; tie chooses lower mean calibrated application latency; no held-out access'})
        for attention in ('on','off'):
            directory=args.output_dir/attention;directory.mkdir()
            status.update(phase=attention,actions=0);atomic_json(args.output_dir/'status.json',status)
            with ar_server(args.binary,args.model,directory/'server',flash_attention=attention) as (uri,health):
                plan=request_plan(SimpleNamespace(server=uri,tokens=64,steps=None,workload_file=workload_path,
                    prompt_format='model-chat',prompt='unused',template_date='02 Dec 2026'),health)
                atomic_json(directory/'request-plan.json',plan)
                checks=[]
                for case,prepared in zip(workload['cases'],plan['cases']):
                    expected=tokenizer.apply_chat_template([{'role':'system','content':SYSTEM},{'role':'user','content':case['prompt']}],
                        tokenize=True,add_generation_prompt=True,date_string='02 Dec 2026')
                    actual=http_json(uri+'/tokenize',{'content':prepared['request']['prompt'],'add_special':True,'parse_special':True})['tokens']
                    checks.append({'case_id':case['id'],'match':expected==actual,'hf_ids':expected,'native_ids':actual})
                    atomic_json(directory/'tokenizer-checks.json',checks)
                    if expected!=actual:raise AssertionError('AR native/HF tokenizer/template/BOS mismatch')
                warmup=http_json(uri+'/completion',plan['cases'][0]['request'])
                atomic_json(directory/'warmup.json',{'request':plan['cases'][0]['request'],'response':warmup})
                rows=[]
                for case in plan['cases']:
                    started=time.perf_counter_ns();response=http_json(uri+'/completion',case['request']);elapsed=(time.perf_counter_ns()-started)/1e6
                    if not response.get('tokens'):raise AssertionError('AR raw output IDs were not returned')
                    if response['timings'].get('cache_n')!=0:raise AssertionError('Unexpected AR prompt reuse')
                    rows.append({'case_id':case['case_id'],'request':case['request'],'response':response,
                        'evaluation':evaluate_response(response,case['expected_action'],plan['workload_contract']),
                        'application_latency_ms':elapsed})
                    atomic_json(directory/'responses.json',rows);status['actions']=len(rows);atomic_json(args.output_dir/'status.json',status)
                repeated=http_json(uri+'/completion',plan['cases'][0]['request'])
                if repeated['tokens']!=rows[0]['response']['tokens']:raise AssertionError('AR repeated greedy output IDs differ')
                atomic_json(directory/'repeat.json',{'match':True,'response':repeated})
                result={'flash_attention':attention,'actions':len(rows),'complete':sum(r['evaluation']['complete'] for r in rows),
                    'valid':sum(r['evaluation']['valid'] for r in rows),'mean_application_latency_ms':statistics.mean(r['application_latency_ms'] for r in rows),
                    'tokenizer_checks':len(checks),'repeat_output_ids_match':True,'cold_prompt_cache_confirmed':True}
                status['completed'].append(result);atomic_json(args.output_dir/'status.json',status);print(json.dumps(result),flush=True)
        selected=min(status['completed'],key=lambda r:(-r['valid'],r['mean_application_latency_ms']))
        status.update(success=True,phase='complete',selected=selected,heldout_evaluated=False,paper_ready=False)
    except BaseException as exc:
        status.update(success=False,error=f'{type(exc).__name__}: {exc}');raise
    finally:atomic_json(args.output_dir/'status.json',status)

if __name__=='__main__':main()
