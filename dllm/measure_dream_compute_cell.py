"""One warmed Dream compute cell; select the implementation root before importing it."""
import argparse
import hashlib
import http.client
import json
from pathlib import Path
import statistics
import sys


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('source-root','binary','manifest','workload','references','gpu-sampler','output-dir'):p.add_argument('--'+key,type=Path,required=True)
    p.add_argument('--condition',choices=('baseline-v2','new-preserve','new-elide'),required=True)
    p.add_argument('--round',type=int,required=True);p.add_argument('--case-order',type=int,nargs=6,required=True);a=p.parse_args()
    if sorted(a.case_order)!=list(range(6)):raise ValueError('Expected six-case permutation')
    sys.path.insert(0,str(a.source_root/'dllm'))
    from benchmark_native_migration import gpu_trace
    from controlled_baseline import require_clean
    from dream_compact_backend import compact_server
    from measure_http import QpcClock
    from native_backend import sha
    from primary_pair import read
    from process_cpu import ProcessCpu
    from profile_dllm import atomic_json
    from response_contract import load_workload,evaluate_response
    for name in ('controlled_baseline','dream_compact_backend','native_backend','profile_dllm'):
        if Path(sys.modules[name].__file__).resolve().parent!=(a.source_root/'dllm').resolve():raise RuntimeError('Wrong cell implementation import: '+name)
    if a.condition!='baseline-v2':
        from dream_work import check_work
        from model_profiles import dream_transfer_schedule
    source=require_clean();manifest=read(a.manifest);workload,_=load_workload(a.workload)
    references={r['case_id']:r['response'] for r in read(a.references)}
    cases=[case for action in ('attack','dodge','retreat') for case in [c for c in workload['cases'] if c['expected_action']==action][:2]]
    if len(cases)!=6:raise ValueError('Expected two timed cases per action')
    a.output_dir.mkdir(parents=True,exist_ok=False);policy='skip-no-transfer' if a.condition=='new-elide' else 'preserve'
    atomic_json(a.output_dir/'config.json',dict(source=source,condition=a.condition,round=a.round,case_order=a.case_order,case_ids=[c['id'] for c in cases],
        positions=32,steps=32,forward_policy=policy,binary_sha256=sha(a.binary),manifest_sha256=sha(a.manifest),
        workload_sha256=sha(a.workload),reference_sha256=sha(a.references),cell_script_sha256=sha(Path(__file__)),
        warmup='One retained completed request per distinct prompt length',scope='Ordinary standalone wall/worker CPU; no offered APM or game timing'))
    status=dict(success=None,phase='starting');atomic_json(a.output_dir/'status.json',status)
    extra={} if a.condition=='baseline-v2' else dict(forward_policy=policy)
    rows=[];warmups=[];clock=QpcClock()
    try:
        with gpu_trace(a.gpu_sampler,a.output_dir),compact_server(a.binary,manifest,a.output_dir/'server',positions=32,steps=32,**extra) as (uri,health):
            connection=http.client.HTTPConnection('127.0.0.1',8087,timeout=180)
            cpu=ProcessCpu(read(a.output_dir/'server/status.json')['pid'],a.binary)
            def post(path,body):
                connection.request('POST',path,json.dumps(body).encode('utf-8'),{'Content-Type':'application/json'})
                response=connection.getresponse();payload=response.read()
                if response.status!=200:raise RuntimeError('Owned HTTP request failed: '+str(response.status))
                return json.loads(payload)
            def body(case):return dict(prompt=case['prompt'],n_predict=32,steps=32,temperature=0,seed=1,cache_prompt=False,stream=False)
            def check(response,case):
                reference=references[case['id']]
                if response['content']!=reference['content'] or any(response['diffusion'][k]!=reference['diffusion'][k] for k in ('canvas_ids','output_ids','transfer_counts','stop_reason','unresolved_masks')):raise ValueError('Timed output differs from saved reference')
                if a.condition=='baseline-v2':
                    if response['diffusion']['executed_forwards']!=32:raise ValueError('Baseline forward count changed')
                else:check_work(response,32,32,dream_transfer_schedule(32,32),policy)
            try:
                lengths=set()
                for case in cases:
                    length=len(post('/tokenize',dict(prompt=case['prompt']))['input_ids'])
                    if length in lengths:continue
                    lengths.add(length);response=post('/completion',body(case));check(response,case)
                    warmups.append(dict(case_id=case['id'],prompt_tokens=length,response=response));atomic_json(a.output_dir/'warmups.json',warmups)
                status['phase']='timing';atomic_json(a.output_dir/'status.json',status)
                for index in a.case_order:
                    case=cases[index];begin_cpu=cpu.milliseconds();begin=clock.now();response=post('/completion',body(case));end=clock.now();cpu_ms=cpu.milliseconds()-begin_cpu
                    check(response,case)
                    rows.append(dict(case_id=case['id'],start_qpc_ticks=str(begin),end_qpc_ticks=str(end),qpc_frequency=clock.frequency,
                        http_ms=(end-begin)*1000/clock.frequency,process_cpu_ms=cpu_ms,response=response,evaluation=evaluate_response(response,case['expected_action'],workload['contract'])))
                    atomic_json(a.output_dir/'responses.json',rows)
            finally:connection.close();cpu.close()
        result=dict(condition=a.condition,round=a.round,actions=len(rows),
            generation_ms=statistics.mean(r['response']['diffusion']['generation_wall_ms'] for r in rows),
            http_ms=statistics.mean(r['http_ms'] for r in rows),process_cpu_ms=statistics.mean(r['process_cpu_ms'] for r in rows),
            actual_forwards=sorted({r['response']['diffusion']['executed_forwards'] for r in rows}))
        atomic_json(a.output_dir/'result.json',result);status.update(success=True,phase='complete',result=result)
    except BaseException as exc:status.update(success=False,error=f'{type(exc).__name__}: {exc}');raise
    finally:atomic_json(a.output_dir/'status.json',status)


if __name__=='__main__':main()
