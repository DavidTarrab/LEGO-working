"""Serialize compute qualification and balanced ordinary cells using owned children."""
import argparse
import itertools
import json
import os
from pathlib import Path
import random
import subprocess
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
from controlled_baseline import require_clean
from native_backend import sha
from primary_pair import read
from profile_dllm import atomic_json

for _name in ('controlled_baseline','native_backend','primary_pair','profile_dllm'):
    if Path(sys.modules[_name].__file__).resolve().parent!=Path(__file__).resolve().parent:raise RuntimeError('Wrong implementation import: '+_name)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('binary','manifest','baseline-source','previous-study-root','plan','gpu-sampler','output-dir'):p.add_argument('--'+key,type=Path,required=True)
    a=p.parse_args();source=require_clean();root=Path(__file__).resolve().parents[1];previous=a.previous_study_root
    if os.environ.get('GGML_CUDA_DISABLE_GRAPHS') not in (None,'','0'):raise ValueError('Ordinary study requires graphs enabled')
    a.output_dir.mkdir(parents=True,exist_ok=False);status=dict(success=None,phase='prepared',completed=[])
    baseline=read(a.manifest);old_binary=Path(baseline['optimization']['binary']);orders=list(itertools.permutations(range(3)));conditions=['baseline-v2','new-preserve','new-elide']
    case_orders=[]
    for r in range(6):
        order=list(range(6));random.Random(2026120501+r).shuffle(order);case_orders.append(order)
    config=dict(source=source,plan_sha256=sha(a.plan),manifest_sha256=sha(a.manifest),new_worker_sha256=sha(a.binary),baseline_worker_sha256=sha(old_binary),
        runner_sha256=sha(Path(__file__)),conditions=conditions,orders=orders,case_orders=case_orders,positions=32,scheduled_passes=32,
        environment={k:os.environ.get(k) for k in ('NVIDIA_TF32_OVERRIDE','GGML_CUDA_CUBLAS_COMPUTE_TYPE','GGML_CUDA_DISABLE_GRAPHS','GGML_CUDA_GRAPH_DEBUG','OMP_WAIT_POLICY')},
        gpu=subprocess.check_output(['nvidia-smi','--query-gpu=name,driver_version,memory.total','--format=csv,noheader'],text=True).strip())
    atomic_json(a.output_dir/'config.json',config);atomic_json(a.output_dir/'status.json',status)
    def stage(label,arguments):
        if (a.output_dir/'STOP').exists():raise RuntimeError('Stop requested at completed stage boundary')
        # This executable exclusion runs outside each timed cell, never mid-request.
        check=subprocess.run(['powershell.exe','-NoProfile','-Command',"if(Get-Process -Name SurvivalGame,lego-diffusion-worker,lego-dream-measurements,lego-dream-optimized,llama-server,nsys,cl,link -ErrorAction SilentlyContinue){exit 1}"],capture_output=True)
        if check.returncode:raise RuntimeError('Conflicting model/GPU/build process before stage')
        status['phase']=label;atomic_json(a.output_dir/'status.json',status)
        with (a.output_dir/(label+'.stdout.log')).open('x') as out,(a.output_dir/(label+'.stderr.log')).open('x') as err:
            process=subprocess.run([sys.executable,'-u',*map(str,arguments)],stdout=out,stderr=err,cwd=root)
        if process.returncode:raise RuntimeError('Owned compute stage failed: '+label)
        status['completed'].append(label);atomic_json(a.output_dir/'status.json',status)
    try:
        qualification=a.output_dir/'qualification'
        stage('qualification',[root/'dllm/validate_dream_compute.py','--binary',a.binary,'--manifest',a.manifest,'--previous-study-root',previous,'--plan',a.plan,'--output-dir',qualification])
        timing=a.output_dir/'timing';timing.mkdir()
        workload=previous/'budget-plan-01/calibration.json';references=previous/'canvas32-reference-inputs-02/selected-references.json'
        for r,order in enumerate(orders,1):
            for index in order:
                condition=conditions[index];label=f'r{r:02d}-'+condition
                source_root=a.baseline_source if index==0 else root;binary=old_binary if index==0 else a.binary
                stage(label,[root/'dllm/measure_dream_compute_cell.py','--source-root',source_root,'--binary',binary,'--manifest',a.manifest,
                    '--workload',workload,'--references',references,'--gpu-sampler',a.gpu_sampler,'--output-dir',timing/label,
                    '--condition',condition,'--round',r,'--case-order',*case_orders[r-1]])
        study=dict(manifest=str(a.manifest.resolve()),new_binary=str(a.binary.resolve()),baseline_source=str(a.baseline_source.resolve()),
            baseline_binary=str(old_binary.resolve()),previous_study_root=str(previous.resolve()),plan=str(a.plan.resolve()),
            config=str((a.output_dir/'config.json').resolve()),qualification=str(qualification.resolve()),timing=str(timing.resolve()))
        atomic_json(a.output_dir/'completed-study.json',study)
        status.update(success=True,phase='measurements-complete-analysis-pending',paper_ready=False)
    except BaseException as exc:status.update(success=False,error=f'{type(exc).__name__}: {exc}');raise
    finally:atomic_json(a.output_dir/'status.json',status)


if __name__=='__main__':main()
