"""GPU-only origin sampler bucket, hold/resume, abort and recovery checks."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sys
import time
import urllib.error

sys.path.insert(0,str(Path(__file__).resolve().parent))
from controlled_baseline import require_clean
from dream_editor_backend import BUCKETS,bucket_for,check_edit_response,editor_server,make_edit_request
from dream_work import same_output
from measure_http import http_json
from model_profiles import PROFILES
from native_backend import sha
from primary_pair import read
from profile_dllm import atomic_json
from qualify_dense_pair import wait_control


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('binary','manifest','dataset','output-dir'):p.add_argument('--'+key,type=Path,required=True)
    a=p.parse_args();source=require_clean();manifest=read(a.manifest)
    from transformers import AutoTokenizer
    tokenizer=AutoTokenizer.from_pretrained(str(Path(manifest['sources_root'])/'dream'),trust_remote_code=True,local_files_only=True)
    a.output_dir.mkdir(parents=True,exist_ok=False);state=dict(success=None,phase='starting')
    atomic_json(a.output_dir/'config.json',dict(source=source,worker_sha256=sha(a.binary),manifest_sha256=sha(a.manifest),gpu_only=True,cpu_model_reference_run=False))
    atomic_json(a.output_dir/'status.json',state)
    def check(request,response):return check_edit_response(request,response,set(PROFILES['dream']['eos_ids']),terminal_eos=False)
    try:
        with editor_server(a.binary,manifest,a.output_dir/'server',terminal_eos=False) as (uri,health):
            rows=[]
            for bucket in BUCKETS:
                for repetitions in range(1,40):
                    text=('The forest gate opens at dawn. '*repetitions).strip()
                    try:chosen=bucket_for(len(tokenizer.encode(text,add_special_tokens=False)))
                    except ValueError:continue
                    if chosen==bucket:break
                request=make_edit_request(tokenizer,text,'Rewrite the line in a stern tone. Return only the dialogue.\n'+text,
                    steps=24,protected_ranges=((0,1),),temperature=.6,top_p=.95,sampling_alg='origin',seed=11)
                response=http_json(uri+'/completion',request)
                rows.append(dict(request=request,response=response,check=check(request,response)))
                atomic_json(a.output_dir/'bucket-responses.json',rows)
            case=next(c for c in read(a.dataset/'editing-workload.json')['cases'] if c['id']=='oot-saria-0876-angry')
            request=make_edit_request(tokenizer,case['original_dialogue'],case['prompt'],steps=24,
                temperature=.6,top_p=.95,sampling_alg='origin',seed=11)
            reference=http_json(uri+'/completion',request);check(request,reference)
            atomic_json(a.output_dir/'reference-response.json',dict(request=request,response=reference))
            first_real=next(i for i,n in enumerate(reference['diffusion']['transfer_counts']) if n)+1
            with ThreadPoolExecutor(max_workers=1) as pool:
                active=pool.submit(http_json,uri+'/completion',request)
                wait_control(uri,lambda c:c['running'] and c['completed_chunks']>=first_real)
                paused=http_json(uri+'/control',{'action':'pause','wait_ms':5000})
                time.sleep(.2);held=http_json(uri+'/status')['control']
                if not paused['paused'] or not held['paused'] or paused['completed_chunks']!=held['completed_chunks']:raise ValueError('Origin advanced while held')
                http_json(uri+'/control',{'action':'resume'});resumed=active.result(timeout=180)
                check(request,resumed)
                if not same_output(reference,resumed):raise ValueError('Pause/resume changed origin sample')
                http_json(uri+'/control',{'action':'pause'});pending=pool.submit(http_json,uri+'/completion',request)
                wait_control(uri,lambda c:c['paused']);http_json(uri+'/control',{'action':'stop'})
                try:pending.result(timeout=20)
                except urllib.error.HTTPError as exc:
                    if exc.code!=409:raise
                else:raise ValueError('Stopped origin request returned success')
            recovered=http_json(uri+'/completion',request);check(request,recovered)
            if not same_output(reference,recovered):raise ValueError('Origin recovery changed output')
            atomic_json(a.output_dir/'controls.json',dict(success=True,pause=paused,held=held,resumed=resumed,recovered=recovered,stop_while_paused_http=409))
        state.update(success=True,phase='complete',buckets=list(BUCKETS),sampling='origin',render_admission=False)
    except BaseException as exc:state.update(success=False,error=f'{type(exc).__name__}: {exc}');raise
    finally:atomic_json(a.output_dir/'status.json',state)


if __name__=='__main__':main()
