"""Calibration-only shared worked-example screen; identical service for both models."""
import argparse
import json
from pathlib import Path
import statistics
import time
from types import SimpleNamespace

from ar_backend import ar_server
from measure_http import http_json, request_plan
from native_backend import native_server
from profile_dllm import atomic_json, source_manifest
from response_contract import evaluate_response, load_workload


def example_workloads(calibration):
    # Explicitly choose far-from-boundary examples from calibration only. All
    # variants and the selection rule are saved before any model is launched.
    choices={}
    for action in ('retreat','attack','dodge'):
        choices[action]=[r['state'] for r in calibration['cases'] if r['expected_action']==action]
    return [('zero-shot',[]),('three-shot',[choices[a][0] for a in ('retreat','attack','dodge')]),
            ('six-shot',[choices[a][i] for i in (0,1) for a in ('retreat','attack','dodge')])]


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('native-binary','native-model','ar-model','cache-dir','output-dir'):
        p.add_argument('--'+name,type=Path,required=True)
    args=p.parse_args();args.output_dir.mkdir(parents=True,exist_ok=False)
    status={'success':None,'completed':[]};atomic_json(args.output_dir/'status.json',status)
    try:
        source=source_manifest()
        if source['dirty']:raise ValueError('Commit common-prompt screen before launch')
        calibration,_=load_workload(Path(__file__).parent/'workloads/fighter_controlled_calibration_v3.json')
        plans=[]
        for name,examples in example_workloads(calibration):
            workload={k:v for k,v in calibration.items() if k!='calibration_examples'}
            if examples:workload['calibration_examples']=examples
            path=args.output_dir/(name+'.json');atomic_json(path,workload)
            plans.append({'name':name,'workload':str(path),'examples':examples})
        atomic_json(args.output_dir/'config.json',{'source':source,'variants':plans,'selection_rule':
            'Maximize lesser accepted count of the two systems; then total accepted count; then fewer demonstrations. No held-out outputs used.',
            'native_tokens':35,'native_steps':35,'native_logits_mode':'masked','ar_tokens':64,'context':512})
        for architecture in ('ar','native'):
            directory=args.output_dir/architecture;directory.mkdir()
            context=(ar_server(args.native_binary.with_name('llama-server.exe'),args.ar_model,directory/'server',flash_attention='off') if architecture=='ar' else
                native_server(args.native_binary,args.native_model,directory/'server',cache_dir=str(args.cache_dir),tokens=35,steps=35,logits_mode='masked'))
            with context as (uri,health):
                for variant in plans:
                    block=directory/variant['name'];block.mkdir()
                    status.update(phase=architecture+'-'+variant['name'],actions=0);atomic_json(args.output_dir/'status.json',status)
                    plan=request_plan(SimpleNamespace(server=uri,tokens=35 if architecture=='native' else 64,
                        steps=35 if architecture=='native' else None,workload_file=Path(variant['workload']),
                        prompt_format='model-chat',template_date='02 Dec 2026'),health)
                    atomic_json(block/'request-plan.json',plan)
                    inputs,_=load_workload(Path(variant['workload']))
                    counts=[]
                    for case,raw_case in zip(plan['cases'],inputs['cases']):
                        if architecture=='ar':count=len(http_json(uri+'/tokenize',{'content':case['request']['prompt'],'add_special':True,'parse_special':True})['tokens'])
                        else:count=len(http_json(uri+'/tokenize',{'prompt':raw_case['prompt']})['input_ids'])
                        counts.append(count)
                    atomic_json(block/'prompt-token-counts.json',counts)
                    if max(counts)+(35 if architecture=='native' else 64)>512:
                        status['completed'].append({'architecture':architecture,'variant':variant['name'],'eligible':False,
                            'reason':'Prompt plus requested output exceeds the common context','maximum_prompt_tokens':max(counts)})
                        atomic_json(args.output_dir/'status.json',status);continue
                    rows=[]
                    for case in plan['cases']:
                        started=time.perf_counter_ns();response=http_json(uri+'/completion',case['request'])
                        rows.append({'case_id':case['case_id'],'response':response,'evaluation':evaluate_response(response,case['expected_action'],plan['workload_contract']),
                            'application_latency_ms':(time.perf_counter_ns()-started)/1e6})
                        atomic_json(block/'responses.json',rows);status['actions']=len(rows);atomic_json(args.output_dir/'status.json',status)
                    result={'architecture':architecture,'variant':variant['name'],'eligible':True,'actions':len(rows),
                        'valid':sum(r['evaluation']['valid'] for r in rows),'complete':sum(r['evaluation']['complete'] for r in rows),
                        'mean_application_latency_ms':statistics.mean(r['application_latency_ms'] for r in rows),'maximum_prompt_tokens':max(counts)}
                    status['completed'].append(result);atomic_json(args.output_dir/'status.json',status);print(json.dumps(result),flush=True)
        pairs=[]
        for index,variant in enumerate(plans):
            rows=[r for r in status['completed'] if r['variant']==variant['name']]
            if len(rows)==2 and all(r['eligible'] for r in rows):
                pairs.append({'variant':variant['name'],'lesser_valid':min(r['valid'] for r in rows),
                    'total_valid':sum(r['valid'] for r in rows),'examples':len(variant['examples']),'index':index})
        selected=max(pairs,key=lambda r:(r['lesser_valid'],r['total_valid'],-r['examples']))
        status.update(success=True,phase='complete',selected=selected,heldout_evaluated=False,paper_ready=False)
    except BaseException as exc:status.update(success=False,error=f'{type(exc).__name__}: {exc}');raise
    finally:atomic_json(args.output_dir/'status.json',status)


if __name__=='__main__':main()
