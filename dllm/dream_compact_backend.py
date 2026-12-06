"""Owned experimental compact worker with exact primary DLL/source bindings."""
from contextlib import contextmanager
import json
from pathlib import Path
import subprocess
import time

from ar_backend import startup_metadata
from measure_http import http_json
from native_backend import prepare,sha
from primary_pair import read
from model_profiles import dream_transfer_schedule,MAX_DREAM_STEPS
from profile_dllm import atomic_json

ROOT=Path(__file__).resolve().parents[1]

def verify_build(binary,manifest):
    build=read(binary.parent/'build-info.json');feature=build['optimization']
    if sha(ROOT/'tools/Build-DreamCompact.ps1')!=feature['builder_sha256']:raise ValueError('Compact builder changed after compilation')
    for name,digest in feature['source_inputs'].items():
        if sha(ROOT/'tools/native-dream-optimized'/name)!=digest:raise ValueError('Compact source changed after build: '+name)
    for name,digest in feature['generated_source']['files'].items():
        if sha(binary.parent.parent/'source'/name)!=digest:raise ValueError('Generated compact source changed: '+name)
    dlls={p.name:sha(p) for p in binary.parent.glob('*.dll')}
    expected={k:v for k,v in manifest['bindings']['files'].items() if k.endswith('.dll')}
    if dlls!=expected or dlls!=feature['primary_dll_sha256']:raise ValueError('Compact runtime DLLs differ from primary')
    status=read(binary.parent.parent/'status.json')
    if status['success'] is not True or status['worker_sha256']!=sha(binary):raise ValueError('Compact executable changed')
    return build

def schedule_table(positions,steps,allowed_steps):
    if type(positions) is not int or type(steps) is not int:raise ValueError('Integer positions/steps required')
    allowed=list(allowed_steps)
    if not allowed or any(type(s) is not int or not 1<=s<=MAX_DREAM_STEPS for s in allowed) or len(set(allowed))!=len(allowed) or steps not in allowed:
        raise ValueError('Require unique bounded integer step budgets including the default')
    return {str(s):dream_transfer_schedule(positions,s) for s in sorted(allowed)}

@contextmanager
def compact_server(binary,manifest,directory,*,positions,steps,backend='cuda-f64',verify=False,port=8087,allowed_steps=None,forward_policy='preserve'):
    import socket
    with socket.socket() as check:
        if check.connect_ex(('127.0.0.1',port))==0:raise RuntimeError('Port occupied; refusing unrelated server')
    build=verify_build(binary,manifest)
    if forward_policy not in ('preserve','skip-no-transfer'):raise ValueError('Unknown forward policy')
    if forward_policy!='preserve' and forward_policy not in build['optimization'].get('forward_policies',[]):raise ValueError('Executable does not support this forward policy')
    command=prepare(binary,Path(manifest['models_root'])/'dream/dream-Q4_K_M.gguf',directory,
        profile='dream',tokenizer_dir=Path(manifest['sources_root'])/'dream',tokens=positions,steps=steps,
        flash_attention='on',threads=8,max_total_tokens=512,logits_mode='masked',port=port)
    config=read(directory/'native-config.json');config.update(confidence_backend=backend,verify_compact=verify,forward_policy=forward_policy)
    if allowed_steps is not None:config['step_schedules']=schedule_table(positions,steps,allowed_steps)
    atomic_json(directory/'native-config.json',config)
    launch=read(directory/'server-launch.json');launch.update(configuration=config,compact_implementation=build['optimization'])
    atomic_json(directory/'server-launch.json',launch)
    status={'success':None,'phase':'starting'};atomic_json(directory/'status.json',status)
    with (directory/'stdout.log').open('x') as stdout,(directory/'stderr.log').open('x') as stderr:
        process=subprocess.Popen(command,stdout=stdout,stderr=stderr);uri=f'http://127.0.0.1:{port}'
        try:
            deadline=time.monotonic()+180
            while True:
                try:
                    health=http_json(uri+'/health',timeout=2)
                    if health.get('status')=='ok':break
                except Exception:pass
                if process.poll() is not None or time.monotonic()>deadline:raise RuntimeError('Compact worker startup failed')
                time.sleep(.2)
            runtime=startup_metadata((directory/'stderr.log').read_text(encoding='utf-8',errors='replace'))
            if tuple(runtime['placement'])!=('29','29') or runtime['flash_attention_effective']!='enabled':raise ValueError('Compact placement/attention changed')
            if health['model']['confidence_reduction']!=backend:raise ValueError('Actual confidence backend changed')
            if health['model'].get('forward_policy','preserve')!=forward_policy:raise ValueError('Actual forward policy differs')
            expected_steps=sorted(allowed_steps) if allowed_steps is not None else [steps]
            if health['model']['fixed_positions']!=positions or health['model']['allowed_steps']!=expected_steps or health['model']['step_change_boundary']!='between-requests':raise ValueError('Static position/dynamic step contract differs')
            status.update(phase='ready',pid=process.pid,runtime=runtime);atomic_json(directory/'status.json',status)
            atomic_json(directory/'health.json',health);yield uri,health
            status.update(success=True,phase='complete')
        except BaseException as exc:status.update(success=False,error=f'{type(exc).__name__}: {exc}');raise
        finally:
            if process.poll() is None:
                try:http_json(uri+'/control',{'action':'stop'},timeout=2)
                except Exception:pass
                process.terminate()
            try:process.wait(10)
            except subprocess.TimeoutExpired:process.kill();process.wait()
            atomic_json(directory/'status.json',status)
