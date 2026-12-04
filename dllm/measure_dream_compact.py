"""Counterbalanced ordinary Dream budget/sampler timings after exact-output gates."""
import argparse
from contextlib import contextmanager
import http.client
import json
import os
import subprocess
from pathlib import Path
import random
import statistics
import time

from ar_backend import startup_metadata
from benchmark_native_migration import gpu_trace
from controlled_baseline import require_clean
from dream_compact_backend import compact_server,verify_build
from measure_http import QpcClock,http_json
from native_backend import native_server,sha
from primary_pair import read,bindings
from process_cpu import ProcessCpu
from profile_dllm import atomic_json
from response_contract import load_workload,evaluate_response

def orders():
    first=[0,1,5,2,4,3]
    return [[(x+r)%6 for x in first] for r in range(6)]

class Connection:
    def __init__(self):self.connection=http.client.HTTPConnection('127.0.0.1',8087,timeout=300)
    def post(self,path,body):
        self.connection.request('POST',path,json.dumps(body).encode('utf-8'),{'Content-Type':'application/json'})
        response=self.connection.getresponse();raw=response.read()
        if response.status!=200:raise RuntimeError('Owned request failed '+str(response.status)+' '+raw.decode(errors='replace')[:200])
        return json.loads(raw)
    def close(self):self.connection.close()

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('binary','manifest','workload','qualification64','qualification-selected','gpu-sampler','output-dir'):p.add_argument('--'+key,type=Path,required=True)
    p.add_argument('--positions',type=int,required=True);p.add_argument('--steps',type=int,required=True);a=p.parse_args()
    if os.environ.get('GGML_CUDA_DISABLE_GRAPHS') not in (None,'','0'):raise ValueError('Ordinary timing requires graph replay enabled')
    source=require_clean();manifest=read(a.manifest);verify_build(a.binary,manifest)
    if bindings(Path(manifest['binary_dir']),Path(manifest['models_root']))!=manifest['bindings']:raise ValueError('Primary bytes changed')
    for gate,n,s in [(a.qualification64,64,32),(a.qualification_selected,a.positions,a.steps)]:
        if read(gate/'status.json')['success'] is not True:raise ValueError('Correctness gate incomplete')
        config=read(gate/'config.json')
        if config['worker_sha256']!=sha(a.binary) or (config['positions'],config['steps'])!=(n,s):raise ValueError('Gate binding/budget differs')
    workload,_=load_workload(a.workload)
    cases=[c for action in ('attack','dodge','retreat') for c in [r for r in workload['cases'] if r['expected_action']==action][:2]]
    if len(cases)!=6:raise ValueError('Require two timed known states per action')
    conditions=[{'label':'primary64','backend':'primary','positions':64,'steps':32},
        {'label':'cuda64','backend':'cuda-f64','positions':64,'steps':32},
        {'label':'primary-selected','backend':'primary','positions':a.positions,'steps':a.steps},
        {'label':'cpu-selected','backend':'cpu','positions':a.positions,'steps':a.steps},
        {'label':'observer-selected','backend':'cpu-observer','positions':a.positions,'steps':a.steps},
        {'label':'cuda-selected','backend':'cuda-f64','positions':a.positions,'steps':a.steps}]
    case_orders=[]
    for r in range(6):
        indices=list(range(6));random.Random(772013+r).shuffle(indices);case_orders.append(indices)
    a.output_dir.mkdir(parents=True,exist_ok=False)
    atomic_json(a.output_dir/'config.json',{'source':source,'gpu':subprocess.check_output(['nvidia-smi','--query-gpu=name,driver_version,memory.total','--format=csv,noheader'],text=True).strip(),'environment':{k:os.environ.get(k) for k in ('NVIDIA_TF32_OVERRIDE','GGML_CUDA_CUBLAS_COMPUTE_TYPE','GGML_CUDA_DISABLE_GRAPHS','GGML_CUDA_GRAPH_DEBUG','OMP_WAIT_POLICY')},'manifest_sha256':sha(a.manifest),'workload_sha256':sha(a.workload),
        'worker_sha256':sha(a.binary),'conditions':conditions,'orders':orders(),'case_orders':case_orders,'case_ids':[c['id'] for c in cases],
        'warmup':'One retained completed request per distinct prompt token length among timed cases, per owned server',
        'client':'Persistent direct HTTP; one outstanding request, no retries','scope':'Ordinary standalone generation/request wall times, six balanced rounds; not achieved offered-load APM or blind quality'})
    status={'success':None,'completed':[]};clock=QpcClock();atomic_json(a.output_dir/'status.json',status)
    try:
        for round,order in enumerate(orders(),1):
            for index in order:
                if (a.output_dir/'STOP').exists():raise RuntimeError('Stop marker; completed cells retained')
                c=conditions[index];label=f'r{round:02d}-'+c['label'];block=a.output_dir/label;block.mkdir()
                status['phase']=label;atomic_json(a.output_dir/'status.json',status)
                launch=(native_server(Path(manifest['binary_dir'])/'lego-diffusion-worker.exe',Path(manifest['models_root'])/'dream/dream-Q4_K_M.gguf',block/'server',
                    profile='dream',tokenizer_dir=Path(manifest['sources_root'])/'dream',tokens=c['positions'],steps=c['steps'],flash_attention='on',logits_mode='masked') if c['backend']=='primary' else
                    compact_server(a.binary,manifest,block/'server',positions=c['positions'],steps=c['steps'],backend=c['backend']))
                with gpu_trace(a.gpu_sampler,block),launch as (uri,health):
                    runtime=startup_metadata((block/'server/stderr.log').read_text(encoding='utf-8',errors='replace'))
                    if tuple(runtime['placement'])!=('29','29') or runtime['flash_attention_effective']!='enabled':raise ValueError('Timed runtime placement/attention changed')
                    def body(case):return {'prompt':case['prompt'],'n_predict':c['positions'],'steps':c['steps'],'temperature':0,'seed':1,'stream':False,'cache_prompt':False}
                    expected_gate=a.qualification64 if c['positions']==64 and c['steps']==32 else a.qualification_selected
                    refs={r['case_id']:r['response']['diffusion']['canvas_ids'] for r in read(expected_gate/'cuda-f64/responses.json')}
                    connection=Connection();cpu=ProcessCpu(read(block/'server/status.json')['pid'],read(block/'server/server-launch.json')['command'][0])
                    try:
                        warmups=[];lengths=set()
                        for case in cases:
                            length=len(connection.post('/tokenize',{'prompt':case['prompt']})['input_ids'])
                            if length in lengths:continue
                            lengths.add(length);response=connection.post('/completion',body(case))
                            if response['diffusion']['canvas_ids']!=refs[case['id']]:raise ValueError('Warmup canvas differs')
                            warmups.append({'case_id':case['id'],'prompt_tokens':length,'response':response});atomic_json(block/'warmups.json',warmups)
                        rows=[]
                        for case_index in case_orders[round-1]:
                            case=cases[case_index];cpu_begin=cpu.milliseconds();begin=clock.now();response=connection.post('/completion',body(case));end=clock.now();cpu_elapsed=cpu.milliseconds()-cpu_begin
                            if cpu_elapsed<0:raise ValueError('Process CPU time decreased')
                            row={'case_id':case['id'],'start_qpc_ticks':str(begin),'end_qpc_ticks':str(end),'qpc_frequency':clock.frequency,
                                'http_ms':(end-begin)*1000/clock.frequency,'process_cpu_ms':cpu_elapsed,'response':response,'evaluation':evaluate_response(response,case['expected_action'],workload['contract'])}
                            rows.append(row);atomic_json(block/'responses.json',rows)
                            if response['diffusion']['canvas_ids']!=refs[case['id']]:raise ValueError('Timed canvas differs from qualification')
                    finally:connection.close();cpu.close()
                result={'round':round,**c,'actions':len(rows),'mean_generation_ms':statistics.mean(r['response']['diffusion']['generation_wall_ms'] for r in rows),
                    'mean_http_ms':statistics.mean(r['http_ms'] for r in rows),'mean_sampling_ms':statistics.mean(sum(r['response']['diffusion']['sampling_wall_ms']) for r in rows),
                    'mean_process_cpu_ms':statistics.mean(r['process_cpu_ms'] for r in rows),
                    'mean_raw_logit_bytes':statistics.mean(r['response']['diffusion']['logical_logit_readback_bytes'] for r in rows),
                    'mean_compact_d2h_bytes':statistics.mean(r['response']['diffusion'].get('compact_prediction',{}).get('compact_prediction_d2h_bytes',0) for r in rows),
                    'fallback_steps':sum(r['response']['diffusion'].get('compact_prediction',{}).get('near_boundary_fallback_steps',0) for r in rows)}
                status['completed'].append(result);atomic_json(a.output_dir/'status.json',status);print(json.dumps(result),flush=True)
        status.update(success=True,phase='complete',paper_ready=False)
    except BaseException as exc:status.update(success=False,error=f'{type(exc).__name__}: {exc}');raise
    finally:atomic_json(a.output_dir/'status.json',status)

if __name__=='__main__':main()
