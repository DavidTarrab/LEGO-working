"""Actual offered-load throughput, original 64/32 versus selected compact Dream."""
import argparse
import json
import os
import subprocess
from pathlib import Path

from benchmark_native_migration import gpu_trace
from controlled_baseline import require_clean
from dream_compact_backend import compact_server,verify_build
from measure_http import measure
from measure_primary_contention import options
from native_backend import native_server,sha
from primary_pair import read,bindings
from profile_dllm import atomic_json

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('binary','manifest','workload','qualification64','qualification-selected','gpu-sampler','output-dir'):p.add_argument('--'+key,type=Path,required=True)
    p.add_argument('--positions',type=int,required=True);p.add_argument('--steps',type=int,required=True);a=p.parse_args()
    if os.environ.get('GGML_CUDA_DISABLE_GRAPHS') not in (None,'','0'):raise ValueError('Ordinary timing requires graph replay enabled')
    source=require_clean();manifest=read(a.manifest);verify_build(a.binary,manifest)
    if bindings(Path(manifest['binary_dir']),Path(manifest['models_root']))!=manifest['bindings']:raise ValueError('Reference bytes changed')
    reference={}
    for label,gate in [('primary64',a.qualification64),('cuda-selected',a.qualification_selected)]:
        if read(gate/'status.json')['success'] is not True or read(gate/'config.json')['worker_sha256']!=sha(a.binary):raise ValueError('Qualification binding failed')
        cfg=read(gate/'config.json');expected=(64,32) if label=='primary64' else (a.positions,a.steps)
        if (cfg['positions'],cfg['steps'])!=expected:raise ValueError('Paced qualification budget differs')
        reference[label]={r['case_id']:r['response']['diffusion']['canvas_ids'] for r in read(gate/'cuda-f64/responses.json')}
    cells=[{'round':r,'label':label,'seed':2026120305+r} for r in range(1,4) for label in (['primary64','cuda-selected'] if r%2 else ['cuda-selected','primary64'])]
    a.output_dir.mkdir(parents=True,exist_ok=False);status={'success':None,'completed':[]}
    atomic_json(a.output_dir/'config.json',{'source':source,'gpu':subprocess.check_output(['nvidia-smi','--query-gpu=name,driver_version,memory.total','--format=csv,noheader'],text=True).strip(),'environment':{k:os.environ.get(k) for k in ('NVIDIA_TF32_OVERRIDE','GGML_CUDA_CUBLAS_COMPUTE_TYPE','GGML_CUDA_DISABLE_GRAPHS','GGML_CUDA_GRAPH_DEBUG','OMP_WAIT_POLICY')},'manifest_sha256':sha(a.manifest),'workload_sha256':sha(a.workload),'worker_sha256':sha(a.binary),
        'positions':a.positions,'steps':a.steps,'seconds':120,'offered_apm':48,'deadline_ms':5000,'warmup':1,'cells':cells,
        'scope':'Actual standalone arrivals and drain, one outstanding request, busy arrivals skipped; known states, no game or scheduler'})
    atomic_json(a.output_dir/'status.json',status)
    try:
        for cell in cells:
            if (a.output_dir/'STOP').exists():raise RuntimeError('Stop marker; completed cells preserved')
            label=f"r{cell['round']:02d}-"+cell['label'];block=a.output_dir/label;block.mkdir();status['phase']=label;atomic_json(a.output_dir/'status.json',status)
            n,s=(64,32) if cell['label']=='primary64' else (a.positions,a.steps)
            server=(native_server(Path(manifest['binary_dir'])/'lego-diffusion-worker.exe',Path(manifest['models_root'])/'dream/dream-Q4_K_M.gguf',block/'server',
                profile='dream',tokenizer_dir=Path(manifest['sources_root'])/'dream',tokens=n,steps=s,flash_attention='on',logits_mode='masked') if cell['label']=='primary64' else
                compact_server(a.binary,manifest,block/'server',positions=n,steps=s))
            with gpu_trace(a.gpu_sampler,block),server as (uri,health):
                cfg=options({'seconds':120,'apm':48,'workload':str(a.workload)},'dream',uri,block/'requests',cell['seed']);cfg.tokens=n;cfg.steps=s
                measure(cfg)
                replies=[json.loads(x) for x in (block/'requests/responses.jsonl').read_text().splitlines()]
                for row in replies:
                    if row['response']['diffusion']['canvas_ids']!=reference[cell['label']][row['case_id']]:raise ValueError('Paced output differs from qualification')
                summary=read(block/'requests/summary.json')
                status['completed'].append({**cell,'positions':n,'steps':s,'summary':summary,'reference_ids_exact':True})
                atomic_json(a.output_dir/'status.json',status);print(json.dumps(status['completed'][-1]),flush=True)
        status.update(success=True,phase='complete',paper_ready=False)
    except BaseException as exc:status.update(success=False,error=f'{type(exc).__name__}: {exc}');raise
    finally:atomic_json(a.output_dir/'status.json',status)

if __name__=='__main__':main()
