"""Owned AR server with explicit limits, placement and runtime provenance."""
from contextlib import contextmanager
import json
import os
from pathlib import Path
import re
import socket
import subprocess
import time

from measure_http import http_json
from native_backend import UPSTREAM,sha
from profile_dllm import atomic_json,source_manifest

def command(binary,model,*,port=8087,context=512,threads=8,flash_attention='auto'):
    if not 1024<=port<=65535 or not 1<=threads<=64 or not 256<=context<=8192 or flash_attention not in ('auto','on','off'):
        raise ValueError('Invalid AR capacity/thread/attention settings')
    return [str(binary),'-m',str(model),'-ngl','999','-c',str(context),'-b',str(context),'-ub',str(context),
        '-t',str(threads),'-tb',str(threads),'-np','1','--fit','off','--no-context-shift',
        '-fa',flash_attention,'-ctk','f16','-ctv','f16','-lv','4','--host','127.0.0.1','--port',str(port)]

def startup_metadata(text):
    placement=re.findall(r'offloaded (\d+)/(\d+) layers to GPU',text)
    if not placement or int(placement[-1][0])<1 or placement[-1][0]!=placement[-1][1]:
        raise RuntimeError('Complete AR CUDA layer placement was not confirmed')
    attention=re.findall(r'flash_attn\s*=\s*([^\r\n]+)',text)
    return {'placement':placement[-1],'flash_attention_effective':attention[-1].strip() if attention else None}

@contextmanager
def ar_server(binary,model,directory,**options):
    binary,model=Path(binary).resolve(),Path(model).resolve()
    port=options.get('port',8087)
    argv=command(binary,model,**options)
    with socket.socket() as check:
        if check.connect_ex(('127.0.0.1',port))==0:raise RuntimeError('Port occupied; do not reuse another server')
    build=json.loads((binary.parent/'build-info.json').read_text(encoding='utf-8-sig'))
    if build['upstream_commit']!=UPSTREAM:raise ValueError('Unexpected AR build revision')
    directory.mkdir(parents=True,exist_ok=False)
    atomic_json(directory/'server-launch.json',{'command':argv,'source':source_manifest(),'build':build,
        'executable_sha256':sha(binary),'model_weight_sha256':sha(model),
        'runtime_file_sha256':{p.name:sha(p) for p in sorted(binary.parent.glob('*.dll'))},
        'runtime_environment':{key:os.environ.get(key) for key in ('NVIDIA_TF32_OVERRIDE','GGML_CUDA_CUBLAS_COMPUTE_TYPE','GGML_CUDA_DISABLE_GRAPHS','GGML_CUDA_GRAPH_DEBUG','OMP_WAIT_POLICY')},
        'cache_policy':'cold requests; within-request causal KV reuse retained',
        'scope':'optimized standalone/unrestricted AR; not integrated renderer admission'})
    status={'success':None,'phase':'starting'};atomic_json(directory/'status.json',status)
    with (directory/'stdout.log').open('x') as out,(directory/'stderr.log').open('x') as err:
        process=subprocess.Popen(argv,stdout=out,stderr=err)
        uri=f'http://127.0.0.1:{port}'
        try:
            deadline=time.monotonic()+180
            while True:
                try:
                    health=http_json(uri+'/health',timeout=2)
                    if health.get('status')=='ok':break
                except Exception:pass
                if process.poll() is not None or time.monotonic()>deadline:raise RuntimeError('AR startup failed; inspect retained logs')
                time.sleep(.5)
            text=(directory/'stdout.log').read_text(errors='replace')+'\n'+(directory/'stderr.log').read_text(errors='replace')
            actual=startup_metadata(text)
            if not actual['flash_attention_effective']:raise RuntimeError('AR effective Flash Attention setting was not recorded')
            properties=http_json(uri+'/props')
            atomic_json(directory/'properties.json',properties)
            atomic_json(directory/'health.json',health)
            atomic_json(directory/'runtime.json',actual)
            status.update(phase='ready',pid=process.pid,**actual);atomic_json(directory/'status.json',status)
            yield uri,health
            status.update(success=True,phase='complete')
        except BaseException as exc:
            status.update(success=False,error=f'{type(exc).__name__}: {exc}');raise
        finally:
            if process.poll() is None:process.terminate()
            try:process.wait(15)
            except subprocess.TimeoutExpired:process.kill();process.wait()
            status['exit_code']=process.returncode;atomic_json(directory/'status.json',status)
