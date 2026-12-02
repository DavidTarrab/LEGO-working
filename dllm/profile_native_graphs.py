"""Separate Nsight CUDA API diagnostic; never use profiled timings as benchmark data."""
import argparse
from collections import Counter
import json
import os
from pathlib import Path
import sqlite3
import subprocess
import sys

from measure_http import http_json
from native_backend import native_server,sha
from profile_dllm import atomic_json,source_manifest
from response_contract import load_workload


def child(args):
    args.output_dir.mkdir(parents=True,exist_ok=False)
    workload,_=load_workload(args.workload_file)
    os.environ['GGML_CUDA_GRAPH_DEBUG']='1'
    with native_server(args.binary,args.model,args.output_dir/'server',cache_dir=str(args.cache_dir),
        tokens=35,steps=35,logits_mode='masked',flash_attention='off') as (uri,health):
        rows=[]
        for i in range(3):
            response=http_json(uri+'/completion',{'prompt':workload['cases'][0]['prompt'],'n_predict':35,'steps':35})
            rows.append(response);atomic_json(args.output_dir/'responses.json',rows)
        if not all(r['diffusion']['canvas_ids']==rows[0]['diffusion']['canvas_ids'] for r in rows):
            raise AssertionError('Profiled repeated outputs changed')
    atomic_json(args.output_dir/'status.json',{'success':True,'scope':'Diagnostic only; profiler changes overhead'})


def api_counts(database):
    with sqlite3.connect(database) as connection:
        tables={row[0] for row in connection.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        counts={}
        for table in ('CUPTI_ACTIVITY_KIND_RUNTIME','CUPTI_ACTIVITY_KIND_DRIVER'):
            if table not in tables:continue
            counts[table]=dict(connection.execute(f'SELECT s.value,COUNT(*) FROM {table} a JOIN StringIds s ON s.id=a.nameId GROUP BY s.value'))
        return counts


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('binary','model','cache-dir','workload-file','output-dir'):p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--nsys',type=Path);p.add_argument('--child',action='store_true');args=p.parse_args()
    if args.child:return child(args)
    if not args.nsys:p.error('--nsys is required')
    args.output_dir.mkdir(parents=True,exist_ok=False)
    status={'success':None};atomic_json(args.output_dir/'status.json',status)
    try:
        source=source_manifest()
        if source['dirty']:raise ValueError('Commit profiler before diagnostic execution')
        report=args.output_dir/'cuda-api'
        argv=[str(args.nsys),'profile','--trace=cuda,nvtx','--sample=none','--cpuctxsw=none','--output='+str(report),
              sys.executable,'-u',str(Path(__file__).resolve()),'--child']
        for key in ('binary','model','cache_dir','workload_file'):
            argv.extend(['--'+key.replace('_','-'),str(getattr(args,key))])
        argv.extend(['--output-dir',str(args.output_dir/'child')])
        atomic_json(args.output_dir/'config.json',{'source':source,'command':argv,'nsys_sha256':sha(args.nsys),
            'scope':'CUDA API/graph-use diagnostic; not request-latency or kernel-overlap benchmark'})
        with (args.output_dir/'profile.log').open('x') as log:
            subprocess.run(argv,stdout=log,stderr=subprocess.STDOUT,check=True)
        database=args.output_dir/'cuda-api.sqlite'
        # Some versions auto-export sqlite. Preserve it rather than overwrite it.
        if not database.exists():
            with (args.output_dir/'export.log').open('x') as log:
                subprocess.run([str(args.nsys),'export','--type=sqlite','--output='+str(database),str(report)+'.nsys-rep'],
                    stdout=log,stderr=subprocess.STDOUT,check=True)
        counts=api_counts(database)
        if not counts:raise ValueError('No CUDA API trace tables: profiling did not establish graph use')
        graph={table:{name:count for name,count in rows.items() if 'Graph' in name} for table,rows in counts.items()}
        launches={table:sum(count for name,count in rows.items() if name.startswith(('cudaGraphLaunch','cuGraphLaunch'))) for table,rows in counts.items()}
        atomic_json(args.output_dir/'api-counts.json',counts)
        status.update(success=True,graph_api_counts=graph,graph_launch_calls=launches,
            graph_launch_observed=any(launches.values()),scope='Observed CUDA APIs in a separate profiled run; not timing or numerical-equivalence evidence')
    except BaseException as exc:status.update(success=False,error=f'{type(exc).__name__}: {exc}');raise
    finally:atomic_json(args.output_dir/'status.json',status)


if __name__=='__main__':main()
