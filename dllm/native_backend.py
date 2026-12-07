"""Owned native llama.cpp diffusion server; pinned tokenizer and byte-level provenance."""
import argparse
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import re
import socket
import subprocess
import time

from measure_http import http_json
from profile_dllm import atomic_json,source_manifest
from runtime import MODEL_ID,MODEL_REVISION,transfer_schedule
from model_profiles import PROFILES, dream_transfer_schedule,validate_dream_budget

UPSTREAM='0a1ef309cdbb9f2024f58a38fb4c42352c5db569'

def sha(path):
    with path.open('rb') as file:return hashlib.file_digest(file,'sha256').hexdigest()

def prepare(binary,model,directory,*,cache_dir=None,tokens=64,steps=64,port=8087,
            flash_attention='off',threads=8,cpu_only=False,max_total_tokens=512,logits_mode='full-sequence',
            profile='llada-moe',tokenizer_dir=None):
    if profile=='dream':validate_dream_budget(tokens,steps)
    else:transfer_schedule(tokens,steps)
    if not 1024<=port<=65535 or not 1<=threads<=64 or not tokens<=max_total_tokens<=8192:
        raise ValueError('Invalid native capacity/port/thread settings')
    directory.mkdir(parents=True,exist_ok=False)
    binary,model=binary.resolve(),model.resolve()
    build=json.loads((binary.parent/'build-info.json').read_text(encoding='utf-8-sig'))
    if profile=='dream' and steps>tokens and not build.get('optimization',{}).get('independent_dream_pass_budget'):
        raise ValueError('This native executable has not enabled independent Dream pass budgets')
    if build['upstream_commit']!=UPSTREAM or build['cuda_graphs_compiled'] is not True:
        raise ValueError('Expected pinned optimized native build')
    native=Path(__file__).resolve().parents[1]/'tools/native-diffusion'
    if build.get('source_archive'):
        native=(binary.parent/build['source_archive']).resolve()
        if not native.is_relative_to(binary.parent.parent):raise ValueError('Build source archive must remain beside its owned build')
    if logits_mode not in ('full-sequence','canvas','masked') or (logits_mode!='full-sequence' and build.get('selective_encoder_outputs') is not True):
        raise ValueError('Selected output-row mode requires its declared optimized build')
    for name,digest in build['source_sha256'].items():
        if sha(native/name).lower()!=digest.lower():raise ValueError('Native source changed after build: '+name)
    selected=PROFILES[profile]
    from transformers import AutoTokenizer
    tokenizer=AutoTokenizer.from_pretrained(str(tokenizer_dir) if tokenizer_dir else selected['model_id'],
        revision=None if tokenizer_dir else selected['revision'],
        cache_dir=cache_dir,local_files_only=True,trust_remote_code=True)
    if tokenizer.mask_token_id!=selected['mask_id']:
        raise ValueError('Pinned profile/tokenizer mask mismatch')
    probe_directory=directory/'probes';probe_directory.mkdir()
    config={'model_path':str(model),'weight_sha256':sha(model),'port':port,'tokens':tokens,'steps':steps,
        'threads':threads,'flash_attention':flash_attention,'validation_cpu_only':cpu_only,
        'max_total_tokens':max_total_tokens,'logits_mode':logits_mode,'special_token_ids':tokenizer.all_special_ids,'probe_directory':str(probe_directory.resolve())}
    config.update(model_id=selected['model_id'],model_revision=selected['revision'],
                  architecture=selected['architecture'],mask_token_id=selected['mask_id'],
                  eos_token_ids=selected['eos_ids'],logit_shift=selected['logit_shift'],sampler=selected['sampler'])
    if profile=='dream':config['transfer_counts']=dream_transfer_schedule(tokens,steps)
    atomic_json(directory/'native-config.json',config)
    command=[str(binary),'--config',str(directory/'native-config.json')]
    atomic_json(directory/'server-launch.json',{'command':command,'source':source_manifest(),
        'build':build,'model_weight_sha256':config['weight_sha256'],
        'runtime_file_sha256':{p.name:sha(p) for p in sorted(binary.parent.glob('*.dll'))},
        'executable_sha256':sha(binary),'configuration':config,
        'runtime_environment':{key:os.environ.get(key) for key in ('NVIDIA_TF32_OVERRIDE','GGML_CUDA_CUBLAS_COMPUTE_TYPE','GGML_CUDA_DISABLE_GRAPHS','GGML_CUDA_GRAPH_DEBUG','OMP_WAIT_POLICY')},
        'scope':'CPU validation only' if cpu_only else 'native standalone/co-location backend; not renderer-controlled admission'})
    return command

@contextmanager
def native_server(binary,model,directory,**options):
    port=options.get('port',8087)
    with socket.socket() as check:
        if check.connect_ex(('127.0.0.1',port))==0:raise RuntimeError('Port occupied; refusing an unrelated server')
    command=prepare(binary,model,directory,**options)
    status={'success':None,'phase':'starting'}
    atomic_json(directory/'status.json',status)
    with (directory/'stdout.log').open('x') as out,(directory/'stderr.log').open('x') as err:
        process=subprocess.Popen(command,stdout=out,stderr=err)
        uri=f'http://127.0.0.1:{port}'
        try:
            deadline=time.monotonic()+180
            while True:
                try:
                    health=http_json(uri+'/health',timeout=2)
                    if health.get('status')=='ok':break
                except Exception:pass
                if process.poll() is not None or time.monotonic()>deadline:raise RuntimeError('Native server startup failed; inspect retained logs')
                time.sleep(.5)
            log=(directory/'stderr.log').read_text(errors='replace')
            placement=re.findall(r'offloaded (\d+)/(\d+) layers to GPU',log)
            if not options.get('cpu_only',False) and (not placement or placement[-1][0]!=placement[-1][1] or int(placement[-1][0])<1):
                raise RuntimeError('Complete native CUDA layer placement was not confirmed')
            atomic_json(directory/'health.json',health)
            status.update(phase='ready',pid=process.pid,placement_confirmed=placement)
            atomic_json(directory/'status.json',status)
            yield uri,health
            status.update(success=True,phase='complete')
        except BaseException as exc:
            status.update(success=False,error=f'{type(exc).__name__}: {exc}')
            raise
        finally:
            if process.poll() is None:
                try:
                    http_json(uri+'/control',{'action':'stop'},timeout=2)
                    deadline=time.monotonic()+10
                    while http_json(uri+'/status',timeout=2)['control']['running'] and time.monotonic()<deadline:time.sleep(.1)
                except Exception:pass
                process.terminate()
            try:process.wait(10)
            except subprocess.TimeoutExpired:process.kill();process.wait()
            atomic_json(directory/'status.json',status)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--binary',type=Path,required=True)
    parser.add_argument('--model',type=Path,required=True)
    parser.add_argument('--output-dir',type=Path,required=True)
    parser.add_argument('--cache-dir')
    parser.add_argument('--tokens',type=int,default=64)
    parser.add_argument('--steps',type=int,default=64)
    parser.add_argument('--port',type=int,default=8087)
    parser.add_argument('--threads',type=int,default=8)
    parser.add_argument('--flash-attention',choices=['auto','on','off'],default='off')
    parser.add_argument('--prepare-only',action='store_true')
    parser.add_argument('--profile',choices=tuple(PROFILES),default='dream')
    parser.add_argument('--tokenizer-dir',type=Path)
    parser.add_argument('--logits-mode',choices=['full-sequence','canvas','masked'],default='full-sequence')
    args=parser.parse_args()
    options={key:getattr(args,key) for key in ('cache_dir','tokens','steps','port','threads','flash_attention','logits_mode','profile','tokenizer_dir')}
    if args.prepare_only:
        print(json.dumps(prepare(args.binary,args.model,args.output_dir,**options)))
    else:
        with native_server(args.binary,args.model,args.output_dir,**options) as (uri,health):
            print(json.dumps({'ready':True,'server':uri,'health':health}),flush=True)
            try:
                while True:time.sleep(30)
            except KeyboardInterrupt:pass

if __name__=='__main__':main()
