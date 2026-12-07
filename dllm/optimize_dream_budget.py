"""Development-only Dream budget selection; preserve the 64/32 reference."""
import argparse
from copy import deepcopy
import json
from pathlib import Path
import random
import statistics
import subprocess
import time

from ar_backend import startup_metadata
from benchmark_native_migration import gpu_trace
from controlled_baseline import require_clean
from measure_http import http_json
from model_profiles import dream_transfer_schedule
from native_backend import native_server, sha
from primary_pair import bindings, read
from profile_dllm import atomic_json
from response_contract import evaluate_response, expected_action, load_workload

ROOT=Path(__file__).resolve().parents[1]
CANDIDATES=[(n,s) for n in (24,28,32,40,48,64) for s in (16,24,32) if s<=n]
ENV_KEYS=('NVIDIA_TF32_OVERRIDE','GGML_CUDA_CUBLAS_COMPUTE_TYPE','GGML_CUDA_DISABLE_GRAPHS','OMP_WAIT_POLICY')

def hardware():
    return subprocess.check_output(['nvidia-smi','--query-gpu=name,driver_version,memory.total','--format=csv,noheader'],text=True).strip()

def splits(calibration,excluded,seed=2026120301):
    rng=random.Random(seed);used=set(excluded);result={}
    for name,count in [('development',18),('blind',32)]:
        value={k:deepcopy(v) for k,v in calibration.items() if k!='cases'}
        value.update(split=name,generation_seed=seed,scope='New disjoint states; same inspected controlled-language task, not open-ended quality')
        rows=[]
        for action in ('retreat','attack','dodge'):
            for i in range(count):
                while True:
                    health=rng.randint(0,25) if action=='retreat' else rng.randint(26,100)
                    distance=rng.randint(0,2000)/100
                    if action=='attack':distance=rng.randint(0,300)/100
                    if action=='dodge':distance=rng.randint(301,2000)/100
                    # Deliberately retain threshold cases, disjoint from old pairs.
                    if i%4==0:health=25 if action=='retreat' else 26
                    if i%4==1 and action!='retreat':distance=3 if action=='attack' else 3.01
                    if (health,distance) not in used:break
                used.add((health,distance));state={'health':health,'enemy_health':rng.randint(0,100),'distance_m':distance}
                assert expected_action(state)==action
                rows.append({'id':f'{name}-{action}-{i+1:03d}','state':state,'expected_action':action})
        rng.shuffle(rows);value['cases']=rows;result[name]=value
    return result

def summarize(rows):
    return {'actions':len(rows),'complete':sum(r['evaluation']['complete'] for r in rows),
        'valid':sum(r['evaluation']['valid'] for r in rows),
        'valid_case_ids':sorted(r['case_id'] for r in rows if r['evaluation']['valid']),
        'mean_application_ms':statistics.mean(r['application_ms'] for r in rows),
        'mean_generation_ms':statistics.mean(r['response']['diffusion']['generation_wall_ms'] for r in rows),
        'mean_logical_logit_bytes':statistics.mean(r['response']['diffusion']['logical_logit_readback_bytes'] for r in rows)}

def prepare(a):
    source=require_clean();manifest=read(a.manifest)
    if bindings(Path(manifest['binary_dir']),Path(manifest['models_root']))!=manifest['bindings']:raise ValueError('Reference bytes changed')
    calibration=read(ROOT/'dllm/workloads/fighter_controlled_calibration_v4_three_shot.json')
    excluded=set()
    for p in (ROOT/'dllm/workloads').glob('fighter_controlled_*.json'):
        for row in read(p)['cases']:excluded.add((row['state']['health'],row['state']['distance_m']))
    generated=splits(calibration,excluded);a.output_dir.mkdir(parents=True,exist_ok=False)
    atomic_json(a.output_dir/'calibration.json',calibration)
    for name,value in generated.items():atomic_json(a.output_dir/(name+'.json'),value)
    rng=random.Random(384013);order=CANDIDATES.copy();rng.shuffle(order)
    import os
    plan={'source':source,'manifest':str(a.manifest.resolve()),'manifest_sha256':sha(a.manifest),'bindings':manifest['bindings'],
        'gpu':hardware(),'gpu_sampler':str(a.gpu_sampler.resolve()),'gpu_sampler_sha256':sha(a.gpu_sampler),
        'environment':{key:os.environ.get(key) for key in ENV_KEYS},
        'candidates':CANDIDATES,'screen_order':order,'reference':[64,32],
        'workload_sha256':{n:sha(a.output_dir/(n+'.json')) for n in ('calibration','development','blind')},
        'screen_rule':'Calibration only; all complete and valid-case superset of 64/32. Confirm up to three fastest eligible alternatives plus reference on development, three balanced repetitions.',
        'selection_rule':'Among development candidates with every response complete and no regression on any baseline-correct development state, choose minimum mean round generation time; reference is eligible. Blind outputs remain unopened until selected settings are frozen.',
        'limits':'Task already inspected; no 95%/equal-quality claim from baseline preservation. Timing screen is diagnostic. No active manifest change in this tool.',
        'server_settings':{'flash_attention':'on','logits_mode':'masked','threads':8,'max_total_tokens':512,'profile':'dream'}}
    atomic_json(a.output_dir/'plan.json',plan);atomic_json(a.output_dir/'status.json',{'success':True,'phase':'prepared-not-run','plan_sha256':sha(a.output_dir/'plan.json')})

def execute_cell(plan,manifest,workload_path,tokens,steps,out):
    out.mkdir();workload,_=load_workload(workload_path);rows=[]
    with gpu_trace(Path(plan['gpu_sampler']),out),native_server(Path(manifest['binary_dir'])/'lego-diffusion-worker.exe',Path(manifest['models_root'])/'dream/dream-Q4_K_M.gguf',out/'server',
        tokenizer_dir=Path(manifest['sources_root'])/'dream',tokens=tokens,steps=steps,**plan['server_settings']) as (uri,health):
        actual=startup_metadata((out/'server/stderr.log').read_text(encoding='utf-8',errors='replace'))
        if tuple(actual['placement'])!=('29','29') or actual['flash_attention_effective']!='enabled':raise ValueError('Reference CUDA settings changed')
        def request(case):return {'prompt':case['prompt'],'n_predict':tokens,'steps':steps,'temperature':0,'seed':1,'cache_prompt':False,'stream':False}
        atomic_json(out/'warmup.json',{'response':http_json(uri+'/completion',request(workload['cases'][0]))})
        for case in workload['cases']:
            before=time.perf_counter_ns();response=http_json(uri+'/completion',request(case));elapsed=(time.perf_counter_ns()-before)/1e6
            d=response['diffusion']
            if d['executed_forwards']!=steps or d['unresolved_masks'] or len(d['canvas_ids'])!=tokens or d['transfer_counts']!=dream_transfer_schedule(tokens,steps):raise ValueError('Invalid execution/budget')
            rows.append({'case_id':case['id'],'request':request(case),'response':response,'application_ms':elapsed,
                'evaluation':evaluate_response(response,case['expected_action'],workload['contract'])})
            atomic_json(out/'responses.json',rows)
    result=summarize(rows)|{'positions':tokens,'steps':steps};atomic_json(out/'summary.json',result);return result

def run(a):
    import os
    source=require_clean();plan=read(a.plan_dir/'plan.json');state=read(a.plan_dir/'status.json');manifest=read(Path(plan['manifest']))
    if state['plan_sha256']!=sha(a.plan_dir/'plan.json') or sha(Path(plan['manifest']))!=plan['manifest_sha256']:raise ValueError('Frozen plan/manifest changed')
    for n,d in plan['workload_sha256'].items():
        if sha(a.plan_dir/(n+'.json'))!=d:raise ValueError('Frozen split changed')
    if source['source_sha256']!=plan['source']['source_sha256'] or bindings(Path(manifest['binary_dir']),Path(manifest['models_root']))!=plan['bindings']:raise ValueError('Frozen source/runtime changed')
    if hardware()!=plan['gpu'] or sha(Path(plan['gpu_sampler']))!=plan['gpu_sampler_sha256'] or {key:os.environ.get(key) for key in ENV_KEYS}!=plan['environment']:raise ValueError('Hardware/environment/sampler changed')
    a.output_dir.mkdir(parents=True,exist_ok=False);status={'success':None,'phase':a.phase,'completed':[]};atomic_json(a.output_dir/'config.json',{'plan':plan,'source':source})
    try:
        if a.phase=='screen':cells=[(1,n,s) for n,s in plan['screen_order']];workload='calibration'
        else:
            screen=read(a.screen/'status.json')
            if screen['success'] is not True:raise ValueError('Screen incomplete')
            baseline=next(r for r in screen['completed'] if (r['positions'],r['steps'])==(64,32))
            eligible=[r for r in screen['completed'] if r['complete']==r['actions'] and set(r['valid_case_ids'])>=set(baseline['valid_case_ids']) and (r['positions'],r['steps'])!=(64,32)]
            chosen=[(64,32)]+[(r['positions'],r['steps']) for r in sorted(eligible,key=lambda r:r['mean_generation_ms'])[:3]]
            # Deterministic rotated/reversed order, frozen before development outputs.
            cells=[]
            for repeat in range(3):
                order=chosen[repeat%len(chosen):]+chosen[:repeat%len(chosen)]
                if repeat%2:order=list(reversed(order))
                cells.extend((repeat+1,n,s) for n,s in order)
            workload='development';atomic_json(a.output_dir/'confirmation-plan.json',{'cells':cells,'screen_status_sha256':sha(a.screen/'status.json'),'selected_before_development_outputs':True})
        repeated_ids={}
        for repeat,n,s in cells:
            if (a.output_dir/'STOP').exists():raise RuntimeError('Stop marker; completed cells preserved')
            label=f'r{repeat:02d}-p{n}-s{s}';status['current']=label;atomic_json(a.output_dir/'status.json',status)
            result=execute_cell(plan,manifest,a.plan_dir/(workload+'.json'),n,s,a.output_dir/label)|{'round':repeat}
            ids={r['case_id']:r['response']['diffusion']['canvas_ids'] for r in read(a.output_dir/label/'responses.json')}
            if (n,s) in repeated_ids and repeated_ids[n,s]!=ids:raise ValueError('Repeated deterministic canvases changed')
            repeated_ids[n,s]=ids
            status['completed'].append(result);atomic_json(a.output_dir/'status.json',status);print(json.dumps(result),flush=True)
        if a.phase=='confirm':
            baseline_correct=set.intersection(*(set(r['valid_case_ids']) for r in status['completed'] if (r['positions'],r['steps'])==(64,32)))
            frontier=[]
            for n,s in sorted({(r['positions'],r['steps']) for r in status['completed']}):
                rows=[r for r in status['completed'] if (r['positions'],r['steps'])==(n,s)]
                frontier.append({'positions':n,'steps':s,'eligible':all(r['complete']==r['actions'] and set(r['valid_case_ids'])>=baseline_correct for r in rows),
                    'round_generation_ms':[r['mean_generation_ms'] for r in rows],'mean_generation_ms':statistics.mean(r['mean_generation_ms'] for r in rows),'valid_per_round':[r['valid'] for r in rows]})
            eligible=[r for r in frontier if r['eligible']]
            selected=min(eligible,key=lambda r:r['mean_generation_ms']) if eligible else None
            atomic_json(a.output_dir/'selection.json',{'selected':selected,'frontier':frontier,'baseline_correct_development_ids':sorted(baseline_correct),'blind_evaluated':False,'paper_ready':False})
        status.update(success=True,current='complete',paper_ready=False)
    except BaseException as exc:status.update(success=False,error=f'{type(exc).__name__}: {exc}');raise
    finally:atomic_json(a.output_dir/'status.json',status)

def main():
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest='command',required=True)
    q=sub.add_parser('prepare');q.add_argument('--manifest',type=Path,required=True);q.add_argument('--gpu-sampler',type=Path,required=True);q.add_argument('--output-dir',type=Path,required=True);q.set_defaults(function=prepare)
    q=sub.add_parser('run');q.add_argument('--plan-dir',type=Path,required=True);q.add_argument('--output-dir',type=Path,required=True);q.add_argument('--phase',choices=['screen','confirm'],required=True);q.add_argument('--screen',type=Path);q.set_defaults(function=run)
    a=p.parse_args()
    if a.command=='run' and a.phase=='confirm' and not a.screen:p.error('Confirmation requires --screen')
    a.function(a)

if __name__=='__main__':main()
