"""Counterbalanced standalone HTTP migration pilot; no inferred achieved APM or game scheduling."""
import argparse
from contextlib import contextmanager
import ctypes
from datetime import datetime,timezone
import json
import os
from pathlib import Path
import socket
import statistics
import subprocess
import sys
import time
from types import SimpleNamespace
import uuid

from measure_http import QpcClock,http_json,request_plan
from native_backend import native_server,sha
from profile_dllm import atomic_json,source_manifest
from response_contract import evaluate_response

@contextmanager
def server(command,directory,*,model=None):
    directory.mkdir(parents=True,exist_ok=False)
    with socket.socket() as check:
        if check.connect_ex(('127.0.0.1',8087))==0:raise RuntimeError('Do not reuse another server')
    atomic_json(directory/'server-launch.json',{'command':command,'source':source_manifest(),
        'executable_sha256':sha(Path(command[0])),'model_weight_sha256':sha(model) if model else None})
    with (directory/'stdout.log').open('x') as out,(directory/'stderr.log').open('x') as err:
        process=subprocess.Popen(command,stdout=out,stderr=err)
        try:
            deadline=time.monotonic()+180
            while True:
                try:
                    health=http_json('http://127.0.0.1:8087/health',timeout=2)
                    if health.get('status')=='ok':break
                except Exception:pass
                if process.poll() is not None or time.monotonic()>deadline:raise RuntimeError('Owned server startup failed')
                time.sleep(.5)
            atomic_json(directory/'health.json',health)
            yield 'http://127.0.0.1:8087',health
        finally:
            if process.poll() is None:process.terminate()
            try:process.wait(15)
            except subprocess.TimeoutExpired:process.kill();process.wait()

@contextmanager
def gpu_trace(executable,directory):
    if os.name!='nt':raise RuntimeError('This pilot requires the Windows NVML sampler (local timestamps)')
    kernel=ctypes.WinDLL('kernel32',use_last_error=True)
    kernel.CreateEventW.argtypes=[ctypes.c_void_p,ctypes.c_int,ctypes.c_int,ctypes.c_wchar_p]
    kernel.CreateEventW.restype=ctypes.c_void_p
    kernel.SetEvent.argtypes=[ctypes.c_void_p];kernel.CloseHandle.argtypes=[ctypes.c_void_p]
    name='Local\\LEGO-native-pilot-'+uuid.uuid4().hex
    handle=kernel.CreateEventW(None,True,False,name)
    if not handle:raise ctypes.WinError(ctypes.get_last_error())
    with (directory/'gpu.stdout.log').open('x') as out,(directory/'gpu.stderr.log').open('x') as err:
        process=subprocess.Popen([str(executable),'--output',str(directory/'gpu.csv'),
            '--stop-event',name,'--interval-ms','200'],stdout=out,stderr=err)
        try:
            time.sleep(.3)
            if process.poll() is not None:raise RuntimeError('GPU sampler exited before timing')
            yield
        finally:
            kernel.SetEvent(handle)
            try:process.wait(10)
            except subprocess.TimeoutExpired:process.terminate();process.wait()
            kernel.CloseHandle(handle)
            if process.returncode:raise RuntimeError('GPU sampler failed; retain run')

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--binary',type=Path,required=True)
    parser.add_argument('--model',type=Path,required=True)
    parser.add_argument('--native-validation',type=Path,required=True)
    parser.add_argument('--pytorch-validation',type=Path,required=True)
    parser.add_argument('--ar-model',type=Path,required=True)
    parser.add_argument('--gpu-sampler',type=Path,required=True)
    parser.add_argument('--cache-dir',required=True)
    parser.add_argument('--output-dir',type=Path,required=True)
    parser.add_argument('--repetitions',type=int,default=3)
    parser.add_argument('--native-steps',type=int,default=64)
    args=parser.parse_args();args.output_dir.mkdir(parents=True,exist_ok=False)
    status={'success':None,'completed':[]}
    atomic_json(args.output_dir/'status.json',status)
    try:
        source=source_manifest()
        if source['dirty']:raise ValueError('Commit source before matched characterization')
        native=json.loads((args.native_validation/'validation.json').read_text())
        if native['success'] is not True or native['source']['dirty'] or native['steps']!=args.native_steps or native['tokens']!=64:
            raise ValueError('Native configuration lacks matching clean validation')
        if native['model_weight_sha256']!=sha(args.model) or native['executable_sha256']!=sha(args.binary):
            raise ValueError('Native model/binary changed after validation')
        old=json.loads((args.pytorch_validation/'profile/config.json').read_text())
        if not json.loads((args.pytorch_validation/'status.json').read_text())['success'] or old['source']['dirty'] or old['tokens']!=64 or 64 not in old['steps']:
            raise ValueError('Preserved PyTorch gate is not valid')
        for name in ('runtime.py','moe_routing.py','dllm_server.py'):
            if source['source_sha256'][name]!=old['source']['source_sha256'][name]:raise ValueError('PyTorch inference source changed')
        if not 1<=args.repetitions<=5:raise ValueError('Invalid repetition count')
        root=Path(__file__).parent
        orders=[['pytorch','native','ar'],['native','ar','pytorch'],['ar','pytorch','native']]
        clock=QpcClock()
        atomic_json(args.output_dir/'config.json',{'source':source,'tokens':64,'pytorch_steps':64,
            'native_steps':args.native_steps,'repetitions':args.repetitions,'model_orders':orders,
            'native_validation':native,'latency_origin':'HTTP dispatch to validated completion; unpaced',
            'kind':'counterbalanced-separate-residency-standalone-pilot','warmups_per_block':1,
            'gpu_utc_offset':datetime.now().astimezone().strftime('%z'),
            'gpu_scope':'whole-device 200-ms NVML samples during warmup and requests; not GPU kernel timing',
            'gpu':subprocess.check_output(['nvidia-smi','--query-gpu=name,driver_version,memory.total','--format=csv,noheader'],text=True).strip()})
        for repeat in range(args.repetitions):
            for architecture in orders[repeat%3]:
                label=f'round-{repeat+1:02d}-{architecture}';directory=args.output_dir/label;directory.mkdir()
                status.update(phase=label,actions=0);atomic_json(args.output_dir/'status.json',status)
                if architecture=='native':
                    context=native_server(args.binary,args.model,directory/'server',cache_dir=args.cache_dir,
                        steps=args.native_steps,flash_attention='off')
                elif architecture=='pytorch':
                    context=server([sys.executable,'-u',str(root/'dllm_server.py'),'--cache-dir',args.cache_dir,
                        '--local-files-only','--tokens','64','--steps','64','--backend-variant','publisher-eager','--port','8087'],directory/'server')
                else:
                    context=server([str(args.binary.with_name('llama-server.exe')),'-m',str(args.ar_model),'-ngl','99',
                        '-c','2048','-np','1','--host','127.0.0.1','--port','8087'],directory/'server',model=args.ar_model)
                with context as (uri,health),gpu_trace(args.gpu_sampler,directory):
                    plan=request_plan(SimpleNamespace(server=uri,tokens=64,steps=(args.native_steps if architecture=='native' else 64) if architecture!='ar' else None,
                        workload_file=root/'workloads/fighter_action_reason_v2.json',prompt_format='model-chat',prompt='unused'),health)
                    atomic_json(directory/'request-plan.json',plan)
                    warmup=http_json(uri+'/completion',plan['cases'][0]['request'])
                    atomic_json(directory/'warmup.json',{'request':plan['cases'][0]['request'],'response':warmup})
                    rows=[]
                    for case in plan['cases']:
                        start=clock.now();started=datetime.now(timezone.utc).isoformat()
                        response=http_json(uri+'/completion',case['request'])
                        evaluation=evaluate_response(response,case['expected_action'],plan['workload_contract'])
                        end=clock.now()
                        rows.append({'round':repeat+1,'architecture':architecture,'case_id':case['case_id'],
                            'dispatch_qpc_ticks':str(start),'completion_qpc_ticks':str(end),'qpc_frequency':clock.frequency,
                            'dispatch_utc':started,'latency_ms':1000*(end-start)/clock.frequency,
                            'request':case['request'],'response':response,'evaluation':evaluation})
                        atomic_json(directory/'responses.json',rows)
                        status['actions']=len(rows);atomic_json(args.output_dir/'status.json',status)
                    result={'round':repeat+1,'architecture':architecture,'actions':len(rows),
                        'complete':sum(r['evaluation']['complete'] for r in rows),
                        'policy_correct':sum(r['evaluation']['policy_correct'] for r in rows),
                        'mean_latency_ms':statistics.mean(r['latency_ms'] for r in rows)}
                    status['completed'].append(result);atomic_json(args.output_dir/'status.json',status)
                    print(json.dumps(result),flush=True)
        status.update(success=True,phase='complete',paper_ready=False,
            all_responses_complete=all(r['complete']==r['actions'] for r in status['completed']))
    except BaseException as exc:
        status.update(success=False,error=f'{type(exc).__name__}: {exc}');raise
    finally:atomic_json(args.output_dir/'status.json',status)

if __name__=='__main__':main()
