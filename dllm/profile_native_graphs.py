"""Separate Nsight CUDA API diagnostic; never use profiled timings as benchmark data."""
import argparse
import json
import os
from pathlib import Path
import sqlite3
import socket
import subprocess
import time

from measure_http import http_json
from native_backend import prepare,sha
from profile_dllm import atomic_json,source_manifest
from response_contract import load_workload


def api_counts(database):
    with sqlite3.connect(database) as connection:
        tables={row[0] for row in connection.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        counts={}
        for table in ('CUPTI_ACTIVITY_KIND_RUNTIME','CUPTI_ACTIVITY_KIND_DRIVER'):
            if table not in tables:continue
            counts[table]=dict(connection.execute(f'SELECT s.value,COUNT(*) FROM {table} a JOIN StringIds s ON s.id=a.nameId GROUP BY s.value'))
        kernels=sum(connection.execute(f'SELECT COUNT(*) FROM {table}').fetchone()[0] for table in
                    ('CUPTI_ACTIVITY_KIND_KERNEL','CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL') if table in tables)
        return counts,kernels


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('binary','model','cache-dir','workload-file','output-dir'):p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--nsys',type=Path,required=True);args=p.parse_args()
    args.output_dir.mkdir(parents=True,exist_ok=False)
    status={'success':None};atomic_json(args.output_dir/'status.json',status)
    try:
        source=source_manifest()
        if source['dirty']:raise ValueError('Commit profiler before diagnostic execution')
        report=args.output_dir/'cuda-api'
        with socket.socket() as check:
            if check.connect_ex(('127.0.0.1',8087))==0:raise RuntimeError('Stop existing model jobs first')
        os.environ['GGML_CUDA_GRAPH_DEBUG']='1'
        command=prepare(args.binary,args.model,args.output_dir/'worker',cache_dir=str(args.cache_dir),
            tokens=35,steps=35,logits_mode='masked',flash_attention='off')
        # Profile the worker directly. On Windows a Python target did not inject
        # into its separately launched native worker; startup APIs were insufficient.
        # The profiler owns/terminates this target after a bounded diagnostic window.
        argv=[str(args.nsys),'profile','--trace=cuda,nvtx','--sample=none','--cpuctxsw=none',
              '--duration=45','--stop-on-exit=false','--kill=true','--output='+str(report),*command]
        atomic_json(args.output_dir/'config.json',{'source':source,'command':argv,'nsys_sha256':sha(args.nsys),
            'scope':'CUDA API/graph-use diagnostic; not request-latency or kernel-overlap benchmark'})
        with (args.output_dir/'profile.log').open('x') as log:
            process=subprocess.Popen(argv,stdout=log,stderr=subprocess.STDOUT)
            try:
                deadline=time.monotonic()+50
                while True:
                    try:
                        health=http_json('http://127.0.0.1:8087/health',timeout=2)
                        if health.get('status')=='ok':break
                    except Exception:pass
                    if process.poll() is not None or time.monotonic()>deadline:raise RuntimeError('Profiled worker failed readiness')
                    time.sleep(.2)
                atomic_json(args.output_dir/'health.json',health)
                workload,_=load_workload(args.workload_file);rows=[]
                for _ in range(3):
                    response=http_json('http://127.0.0.1:8087/completion',{'prompt':workload['cases'][0]['prompt'],'n_predict':35,'steps':35})
                    rows.append(response);atomic_json(args.output_dir/'responses.json',rows)
                if not all(r['diffusion']['canvas_ids']==rows[0]['diffusion']['canvas_ids'] for r in rows):
                    raise AssertionError('Profiled repeated outputs changed')
            finally:
                # Let Nsight finish its bounded capture and terminate its own
                # target even when an HTTP check fails. Do not orphan the worker.
                process.wait(timeout=180)
            if process.returncode:raise RuntimeError('Nsight profile failed; inspect retained log')
        database=args.output_dir/'cuda-api.sqlite'
        # Some versions auto-export sqlite. Preserve it rather than overwrite it.
        if not database.exists():
            with (args.output_dir/'export.log').open('x') as log:
                subprocess.run([str(args.nsys),'export','--type=sqlite','--output='+str(database),str(report)+'.nsys-rep'],
                    stdout=log,stderr=subprocess.STDOUT,check=True)
        counts,kernels=api_counts(database)
        if not counts or not kernels:raise ValueError('No inference GPU kernels: trace did not establish worker execution')
        graph={table:{name:count for name,count in rows.items() if 'Graph' in name} for table,rows in counts.items()}
        launches={table:sum(count for name,count in rows.items() if name.startswith(('cudaGraphLaunch','cuGraphLaunch'))) for table,rows in counts.items()}
        atomic_json(args.output_dir/'api-counts.json',counts)
        status.update(success=True,kernel_records=kernels,graph_api_counts=graph,graph_launch_calls=launches,
            graph_launch_observed=any(launches.values()),scope='Observed CUDA APIs in a separate profiled run; not timing or numerical-equivalence evidence')
    except BaseException as exc:status.update(success=False,error=f'{type(exc).__name__}: {exc}');raise
    finally:atomic_json(args.output_dir/'status.json',status)


if __name__=='__main__':main()
