"""Calibration-only canvas/step screen with retained texts and no automatic quality promotion."""
import argparse
import json
from pathlib import Path
import random
import statistics
import time

from measure_http import http_json
from native_backend import native_server
from profile_dllm import atomic_json,source_manifest
from response_contract import evaluate_response,load_workload

def candidates(specifications):
    result=[]
    for value in specifications:
        parts=value.split(':')
        if len(parts)!=2:raise ValueError('Use positions:steps')
        tokens,steps=map(int,parts)
        if not 1<=steps<=tokens<=2048:raise ValueError('Require 1 <= steps <= positions <= 2048')
        if (tokens,steps) in result:raise ValueError('Duplicate candidate')
        result.append((tokens,steps))
    return result

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--binary',type=Path,required=True);p.add_argument('--model',type=Path,required=True)
    p.add_argument('--cache-dir',required=True);p.add_argument('--output-dir',type=Path,required=True)
    p.add_argument('--workload',type=Path,default=Path(__file__).parent/'workloads/fighter_action_reason_v2.json')
    p.add_argument('--candidates',nargs='+',default=['35:35','40:40','48:48','64:64','35:24','40:24','48:32','64:32'])
    p.add_argument('--repetitions',type=int,default=2)
    p.add_argument('--logits-mode',choices=['full-sequence','canvas','masked'],default='full-sequence')
    args=p.parse_args();choices=candidates(args.candidates)
    if not 1<=args.repetitions<=5:raise ValueError('Invalid repetition count')
    source=source_manifest()
    if source['dirty']:raise ValueError('Commit source before screening')
    args.output_dir.mkdir(parents=True,exist_ok=False)
    status={'success':None,'completed':[],'scope':'calibration only; manual semantic review required'}
    atomic_json(args.output_dir/'status.json',status)
    try:
        workload,workload_hash=load_workload(args.workload)
        order=[]
        for repeat in range(args.repetitions):
            selected=choices.copy();random.Random(32001+repeat).shuffle(selected)
            order.append(selected)
        atomic_json(args.output_dir/'config.json',{'source':source,'candidates':choices,'orders':order,
            'workload_sha256':workload_hash,'repetitions':args.repetitions,'flash_attention':'off',
            'logits_mode':args.logits_mode,'warmups_per_candidate_per_round':1,'quality_gate':'No automatic promotion; require natural termination, correct action, factual grammatical explanation review; no held-out access during selection',
            'selection_rule':'Report complete/correct/semantic-review frontier; fastest configuration meeting the declared final quality target wins, not just a parser pass'})
        with native_server(args.binary,args.model,args.output_dir/'server',cache_dir=args.cache_dir,
                           tokens=64,steps=64,flash_attention='off',logits_mode=args.logits_mode) as (uri,health):
            for repeat,selected in enumerate(order,1):
                for tokens,steps in selected:
                    directory=args.output_dir/f'round-{repeat:02d}-canvas-{tokens}-steps-{steps}'
                    directory.mkdir();status.update(phase=directory.name,actions=0)
                    atomic_json(args.output_dir/'status.json',status)
                    def body(case):return {'prompt':case['prompt'],'n_predict':tokens,'steps':steps,
                        'temperature':0,'seed':1,'cache_prompt':False,'stream':False}
                    warmup=http_json(uri+'/completion',body(workload['cases'][0]))
                    atomic_json(directory/'warmup.json',{'request':body(workload['cases'][0]),'response':warmup})
                    rows=[]
                    for case in workload['cases']:
                        request=body(case);start=time.perf_counter_ns()
                        response=http_json(uri+'/completion',request)
                        evaluation=evaluate_response(response,case['expected_action'],workload['contract'])
                        elapsed=(time.perf_counter_ns()-start)/1e6
                        rows.append({'case_id':case['id'],'state':case['state'],'request':request,'response':response,
                            'evaluation':evaluation,'application_latency_ms':elapsed,'manual_explanation_review':None})
                        atomic_json(directory/'responses.json',rows)
                        status['actions']=len(rows);atomic_json(args.output_dir/'status.json',status)
                    result={'round':repeat,'tokens':tokens,'steps':steps,'actions':len(rows),
                        'complete':sum(r['evaluation']['complete'] for r in rows),
                        'correct_action':sum(r['evaluation']['policy_correct'] for r in rows),
                        'valid':sum(r['evaluation']['valid'] for r in rows),
                        'requested_style':sum(r['evaluation']['requested_word_style_met'] for r in rows),
                        'mean_application_latency_ms':statistics.mean(r['application_latency_ms'] for r in rows),
                        'quality_qualified':False,'reason':'Requires separately retained explanation review and held-out validation'}
                    status['completed'].append(result);atomic_json(args.output_dir/'status.json',status)
                    print(json.dumps(result),flush=True)
        status.update(success=True,phase='complete',paper_ready=False)
    except BaseException as exc:
        status.update(success=False,error=f'{type(exc).__name__}: {exc}');raise
    finally:atomic_json(args.output_dir/'status.json',status)

if __name__=='__main__':main()
