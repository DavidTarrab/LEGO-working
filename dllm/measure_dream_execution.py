"""Standalone Dream execution study. Retains failures, IDs and all request timings."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import random
import socket
import subprocess
import time
import urllib.error
from dream_control_transport import ControlTransport, MODES

from benchmark_native_migration import gpu_trace
from measure_http import http_json
from native_backend import sha
from primary_pair import read, bindings
from profile_dllm import atomic_json, source_manifest
from response_contract import evaluate_response

CONDITIONS=[('original-on',False,False,'none'),('original-off',False,True,'none'),
            ('diagnostic-on',True,False,'none'),('diagnostic-off',True,True,'none'),
            ('layer-off',True,True,'layer'),('nodes8-off',True,True,'nodes8')]

def balanced_orders():
    # Six-condition Williams design; every condition occurs once per position,
    # every directed adjacent pair occurs once across the six rounds.
    base=[0,1,5,2,4,3]
    return [[CONDITIONS[(n+r)%6][0] for n in base] for r in range(6)]

def selected_cases(cases):
    counts={};selected=[]
    for c in cases:
        action=c['expected_action']
        if counts.get(action,0)<2:selected.append(c);counts[action]=counts.get(action,0)+1
    if len(selected)!=6 or sorted(counts.values())!=[2,2,2]:raise ValueError('Need two cases for each of three actions')
    return selected

@contextmanager
def launch(args,condition,directory,*,retain=False,nvtx=False,profiler=None):
    directory.mkdir(parents=True,exist_ok=False)
    _,diagnostic,disabled,observer=next(c for c in CONDITIONS if c[0]==condition)
    with socket.socket() as s:
        if s.connect_ex(('127.0.0.1',8087))==0:raise RuntimeError('Port already occupied; do not reuse another server')
    config=read(args.qualification/'dream/server/native-config.json')
    config['probe_directory']=str(directory/'probes');(directory/'probes').mkdir()
    if diagnostic:config.update(measurement_observer=observer,measurement_retain_ranges=retain,measurement_nvtx=nvtx)
    atomic_json(directory/'native-config.json',config)
    executable=args.diagnostic_bin/'lego-dream-measurements.exe' if diagnostic else args.primary_bin/'lego-diffusion-worker.exe'
    command=[str(executable),'--config',str(directory/'native-config.json')]
    env=os.environ.copy();env.pop('GGML_CUDA_DISABLE_GRAPHS',None)
    if disabled:env['GGML_CUDA_DISABLE_GRAPHS']='1'
    actual=command if profiler is None else [str(args.nsys),'profile','--trace=cuda,nvtx','--cuda-graph-trace=node',
        '--sample=none','--cpuctxsw=none','--duration=60','--stop-on-exit=false','--kill=true','--output='+str(profiler),*command]
    atomic_json(directory/'launch.json',{'condition':condition,'command':actual,'target_command':command,'config':config,
        'cuda_graphs_disabled':disabled,'executable_sha256':sha(executable),
        'dll_sha256':{p.name:sha(p) for p in sorted(executable.parent.glob('*.dll'))}})
    with (directory/'stdout.log').open('x') as out,(directory/'stderr.log').open('x') as err:
        process=subprocess.Popen(actual,env=env,stdout=out,stderr=err)
        try:
            deadline=time.monotonic()+180
            while True:
                try:
                    health=http_json('http://127.0.0.1:8087/health',timeout=2)
                    if health.get('status')=='ok':break
                except (OSError,ValueError):pass
                if process.poll() is not None or time.monotonic()>deadline:raise RuntimeError('Owned worker did not become ready')
                time.sleep(.5)
            atomic_json(directory/'health.json',health)
            yield 'http://127.0.0.1:8087',health
        finally:
            if profiler is not None:
                try:process.wait(90)
                except subprocess.TimeoutExpired:process.terminate();process.wait(15)
            elif process.poll() is None:process.terminate();process.wait(15)
            atomic_json(directory/'process-exit.json',{'returncode':process.returncode,'profile':profiler is not None})

def completion(uri,case,reference,contract):
    start=time.perf_counter_ns();response=http_json(uri+'/completion',case['request'],timeout=180)
    row={'case_id':case['case_id'],'start_qpc_ns':start,'end_qpc_ns':time.perf_counter_ns(),
         'response':response,'evaluation':evaluate_response(response,case['expected_action'],contract)}
    row['http_ms']=(row['end_qpc_ns']-start)/1e6
    row['ids_match']=response['diffusion']['canvas_ids']==reference[case['case_id']]
    if not row['ids_match']:
        # Caller writes before raising so numerical disagreements remain inspectable.
        row['error']='Canvas IDs differ from qualified primary reference'
    return row

def wait_running(uri):
    deadline=time.monotonic()+10
    while time.monotonic()<deadline:
        state=http_json(uri+'/status')['control']
        if state['running'] and state['completed_chunks']>=1:return state
        time.sleep(.01)
    raise TimeoutError('No active denoising request')

def pause_trial(uri,case,reference,contract,delay):
    with ThreadPoolExecutor(max_workers=1) as pool:
        future=pool.submit(completion,uri,case,reference,contract)
        try:
            active=wait_running(uri);time.sleep(delay)
            start=time.perf_counter_ns();paused=http_json(uri+'/control',{'action':'pause','wait_ms':5000})
            ack=time.perf_counter_ns();time.sleep(.1);held=http_json(uri+'/status')['control']
            resume_start=time.perf_counter_ns();resumed=http_json(uri+'/control',{'action':'resume'});resume_end=time.perf_counter_ns()
            response=future.result(timeout=180)
            return {'delay_s':delay,'active':active,'pause':paused,'held':held,'resume':resumed,
                    'control_start_qpc_ns':start,'control_ack_qpc_ns':ack,
                    'resume_start_qpc_ns':resume_start,'resume_end_qpc_ns':resume_end,
                    'ack_ms':(ack-start)/1e6,'hold_ms':(resume_start-ack)/1e6,'resume_rtt_ms':(resume_end-resume_start)/1e6,
                    'success':paused['paused'] and held['paused'] and paused['completed_chunks']==held['completed_chunks'] and response['ids_match'],
                    'completion':response}
        finally:http_json(uri+'/control',{'action':'resume'})

def main():
    global http_json
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('manifest','qualification','diagnostic-bin','output-dir','gpu-sampler'):p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--phase',choices=('qualify','timing','ranges','pause','profile','shape','transport','pause-direct'),required=True)
    p.add_argument('--gate',type=Path);p.add_argument('--nsys',type=Path)
    args=p.parse_args();args.output_dir.mkdir(parents=True,exist_ok=False)
    state={'success':None,'phase':args.phase,'completed':[]};atomic_json(args.output_dir/'status.json',state)
    control_client=None
    try:
        source=source_manifest()
        if source['dirty']:raise ValueError('Commit measurement source before running')
        m=read(args.manifest);args.primary_bin=Path(m['binary_dir'])
        if bindings(args.primary_bin,Path(m['models_root']))!=m['bindings']:raise ValueError('Primary binding changed')
        primary_dlls={p.name:sha(p) for p in args.primary_bin.glob('*.dll')}
        diagnostic_dlls={p.name:sha(p) for p in args.diagnostic_bin.glob('*.dll')}
        if primary_dlls!=diagnostic_dlls:raise ValueError('Diagnostic DLLs differ')
        build=read(args.diagnostic_bin/'measurement-build.json')
        if any(sha(args.diagnostic_bin/name)!=value for name,value in build['files'].items()):
            raise ValueError('Diagnostic executable/library differs from its build record')
        plan=read(args.qualification/'dream/request-plan.json');cases=plan['cases']
        references={r['case_id']:r['response']['diffusion']['canvas_ids'] for r in read(args.qualification/'dream/responses.json')}
        chosen=selected_cases(cases)
        shapes=[]
        if args.phase=='shape':
            from transformers import AutoTokenizer
            tokenizer=AutoTokenizer.from_pretrained(str(Path(m['sources_root'])/'dream'),local_files_only=True,trust_remote_code=True)
            for n in (64,128,256,448):
                prompt=' x'*n;ids=tokenizer.encode(prompt,add_special_tokens=False)
                if len(ids)!=n:raise ValueError('Synthetic shape does not have exact requested input count')
                shapes.append({'case_id':'shape-'+str(n),'expected_action':'attack','synthetic_prompt_tokens':n,
                               'input_ids':ids,'request':cases[0]['request']|{'prompt':prompt}})
        record={'source':source,'primary_manifest_sha256':sha(args.manifest),'qualification_plan_sha256':sha(args.qualification/'dream/request-plan.json'),
                'diagnostic_build':read(args.diagnostic_bin/'measurement-build.json'),'conditions':CONDITIONS,'orders':balanced_orders(),
                'selected_cases':[c['case_id'] for c in chosen],'gpu':subprocess.check_output(['nvidia-smi','--query-gpu=name,driver_version,memory.total','--format=csv,noheader'],text=True).strip(),
                'utc_start':datetime.now(timezone.utc).isoformat(),'phase':args.phase,
                'shapes':shapes,'settings':m['settings'],'model_bindings':m['bindings']['models'],
                'control_transport':'http-persistent' if args.phase=='pause-direct' else 'urllib-default'}
        atomic_json(args.output_dir/'config.json',record)
        if args.phase!='qualify':
            if args.gate is None or read(args.gate/'status.json')['success'] is not True:raise ValueError('Require successful all-condition qualification')
            gate=read(args.gate/'config.json')
            if gate['diagnostic_build']!=record['diagnostic_build'] or gate['primary_manifest_sha256']!=record['primary_manifest_sha256']:
                raise ValueError('Runtime changed since qualification')
        if args.phase=='qualify':jobs=[(0,c[0],cases) for c in CONDITIONS]
        elif args.phase=='timing':
            jobs=[]
            for r,order in enumerate(balanced_orders()):
                shuffled=chosen.copy();random.Random(20261202+r).shuffle(shuffled)
                jobs.extend((r,c,shuffled) for c in order)
        elif args.phase=='shape':
            jobs=[(r,c,shapes) for r in range(3) for c in (('original-on','layer-off') if r%2==0 else ('layer-off','original-on'))]
        elif args.phase=='transport':jobs=[(0,'diagnostic-on',chosen[:3])]
        elif args.phase=='pause-direct':
            control_client=ControlTransport('http-persistent');http_json=control_client
            jobs=[(0,c,chosen[:3]) for c in ('diagnostic-on','layer-off','nodes8-off')]
        else:jobs=[(0,c,chosen[:3]) for c in ('diagnostic-on','diagnostic-off','layer-off','nodes8-off')]
        with gpu_trace(args.gpu_sampler,args.output_dir):
            for r,condition,items in jobs:
                block=args.output_dir/f'r{r+1:02}-{condition}'
                state.update(current=block.name);atomic_json(args.output_dir/'status.json',state)
                profile=block/'trace' if args.phase=='profile' else None
                with launch(args,condition,block,retain=args.phase=='ranges',nvtx=args.phase=='profile',profiler=profile) as (uri,health):
                    rows=[]
                    def take(case,kind):
                        if args.phase=='shape' and case['case_id'] not in references:
                            if condition!='original-on':raise ValueError('Establish each shape reference with unchanged original worker first')
                            response=http_json(uri+'/completion',case['request'])
                            atomic_json(block/(case['case_id']+'-reference.json'),response)
                            references[case['case_id']]=response['diffusion']['canvas_ids']
                            atomic_json(args.output_dir/'shape-reference-ids.json',{k:v for k,v in references.items() if k.startswith('shape-')})
                        row=completion(uri,case,references,plan['workload_contract']);row['kind']=kind
                        rows.append(row);atomic_json(block/'responses.json',rows)
                        if not row['ids_match']:raise AssertionError(row['error']+': '+case['case_id'])
                        if 'synthetic_prompt_tokens' in case and row['response']['diffusion']['prompt_tokens']!=case['synthetic_prompt_tokens']:
                            raise AssertionError('Server synthetic prompt length differs')
                        return row
                    if args.phase=='qualify':
                        for c in items:take(c,'qualification')
                        if condition in ('layer-off','nodes8-off'):
                            trial=pause_trial(uri,items[0],references,plan['workload_contract'],.02)
                            atomic_json(block/'pause.json',trial)
                            if not trial['success']:raise AssertionError('Pause/resume qualification failed')
                            with ThreadPoolExecutor(max_workers=1) as pool:
                                future=pool.submit(http_json,uri+'/completion',items[0]['request'])
                                wait_running(uri);paused=http_json(uri+'/control',{'action':'pause','wait_ms':5000})
                                if not paused['paused']:raise AssertionError('Cancellation did not reach paused boundary')
                                http_json(uri+'/control',{'action':'stop'})
                                try:future.result(timeout=30)
                                except urllib.error.HTTPError as exc:
                                    if exc.code!=409:raise
                                else:raise AssertionError('Cancellation returned success')
                            take(items[0],'post-cancellation-recovery')
                            atomic_json(block/'control-gate.json',{'success':True,'stop_http_code':409,'recovery_ids_match':True})
                    elif args.phase=='timing':
                        for i in range(2):take(items[i],'warmup')
                        deadline=time.monotonic()+10
                        while time.monotonic()<deadline:take(items[0],'precondition')
                        for c in items:take(c,'timed')
                    elif args.phase in ('ranges','profile'):
                        take(items[0],'warmup')
                        for c in items:take(c,'diagnostic')
                    elif args.phase=='shape':
                        take(chosen[0],'warmup')
                        for c in items:take(c,'synthetic-shape')
                    elif args.phase=='transport':
                        take(items[0],'warmup');trials=[]
                        for repeat in range(4):
                            for index in (0,1,3,2):
                                mode=MODES[(index+repeat)%4];client=ControlTransport(mode)
                                try:
                                    for i in range(100):
                                        t=time.perf_counter_ns();response=client(uri+'/control',{'action':'resume'})
                                        trials.append({'round':repeat+1,'mode':mode,'index':i,'rtt_ms':(time.perf_counter_ns()-t)/1e6,
                                                       'idle':not response['running'] and not response['paused']})
                                        if not trials[-1]['idle']:raise AssertionError('Transport test found active generation')
                                finally:client.close()
                                atomic_json(block/'transport-trials.json',trials)
                    elif args.phase in ('pause','pause-direct'):
                        warmup=take(items[0],'warmup')
                        idle=[]
                        for _ in range(100):
                            t=time.perf_counter_ns();http_json(uri+'/control',{'action':'resume'});idle.append((time.perf_counter_ns()-t)/1e6)
                        atomic_json(block/'idle-rtt.json',idle)
                        trials=[];rng=random.Random(20261202)
                        fractions=[(i+rng.random())/30 for i in range(30)];rng.shuffle(fractions)
                        # Span the request rather than sampling only its first few
                        # steps. A margin retains a live request even with jitter.
                        delay_window=max(.05,warmup['response']['diffusion']['generation_wall_ms']/1000-.25)
                        for i,fraction in enumerate(fractions):
                            trials.append(pause_trial(uri,items[i%3],references,plan['workload_contract'],fraction*delay_window))
                            trials[-1].update(stratified_phase_fraction=fraction,delay_window_s=delay_window)
                            atomic_json(block/'pause-trials.json',trials)
                            if not trials[-1]['success']:raise AssertionError('Manual pause did not freeze progress or changed output')
                if control_client is not None:control_client.close()
                if args.phase=='profile':
                    report=block/'trace.nsys-rep'
                    if not report.exists():raise RuntimeError('Profiler report missing')
                    if not (block/'trace.sqlite').exists():
                        subprocess.run([str(args.nsys),'export','--type=sqlite','--output='+str(block/'trace.sqlite'),str(report)],check=True,stdout=subprocess.DEVNULL)
                state['completed'].append(block.name);atomic_json(args.output_dir/'status.json',state)
        state.update(success=True,finished_utc=datetime.now(timezone.utc).isoformat())
    except BaseException as exc:state.update(success=False,error=f'{type(exc).__name__}: {exc}');raise
    finally:
        if control_client is not None:control_client.close()
        atomic_json(args.output_dir/'status.json',state)

if __name__=='__main__':main()
