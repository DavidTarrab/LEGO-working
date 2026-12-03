"""Refuse unexplained profiler errors before collecting the next trace."""
import bisect
import argparse
import json
import os
from pathlib import Path
import sqlite3
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[1]
STORAGE=Path(os.environ.get('LEGO_STORAGE_ROOT',ROOT/'local'))
from primary_pair import read
from native_backend import sha
from profile_dllm import atomic_json
from ar_backend import startup_metadata

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('profile',type=Path)
    p.add_argument('--manifest',type=Path,default=STORAGE/'models/primary-pair.json')
    p.add_argument('--output',type=Path,help='New audit output; default PROFILE/integrity-01.json');a=p.parse_args()
    root=a.profile.resolve();output=a.output.resolve() if a.output else root/'integrity-01.json'
    if output.exists():raise ValueError('Preserve earlier integrity audit')
    cfg=read(root/'config.json');status=read(root/'status.json')
    combined=cfg['mode']=='combined'
    if status['success'] is not True:raise ValueError('Profile execution failed')
    if sha(root/'driver-source.py')!=cfg['driver_script_sha256']:raise ValueError('Driver source changed')
    manifest=read(a.manifest);architecture=cfg['architecture']
    if cfg['bindings']!=manifest['bindings']:raise ValueError('Primary bindings changed')
    reference={r['case_id']:r['response']['tokens'] if architecture=='qwen' else r['response']['diffusion']['canvas_ids'] for r in read(Path(manifest['qualification'])/architecture/'responses.json')}
    responses=[json.loads(x) for x in (root/'responses.jsonl').read_text().splitlines()]
    warmups=read(root/'warmups.json')
    if len(responses)!=status['requests'] or len(warmups)!=3:raise ValueError('Unexpected response/warmup count')
    for r in responses+warmups:
        ids=r['response']['tokens'] if architecture=='qwen' else r['response']['diffusion']['canvas_ids']
        if ids!=reference[r['case_id']]:raise ValueError('Output IDs differ')
        if architecture=='qwen' and r['response']['timings']['cache_n']!=0:raise ValueError('Cross-request cache reused')
        if architecture=='dream' and (r['response']['diffusion']['steps_requested']!=32 or r['response']['diffusion']['executed_forwards']!=32):raise ValueError('Dream execution budget changed')
    target_text=('\n'.join((root/('server.'+stream+'.log')).read_text(encoding='utf-8',errors='replace') for stream in ['stdout','stderr']) if combined
                 else (root/'target-output-private.log').read_text(encoding='utf-8'))
    runtime=startup_metadata(target_text)
    if tuple(runtime['placement'])!=('29','29') or runtime['flash_attention_effective']!='enabled':raise ValueError('Actual placement/attention changed')
    pid=read(root/('processes.json' if combined else 'target-process.json'))['model_pid'];window=read(root/'active-window.json')
    dbfile=root/'trial/gpu-timeline.sqlite' if combined else root/'trace.sqlite'
    db=sqlite3.connect(dbfile.as_uri()+'?mode=ro',uri=True);db.row_factory=sqlite3.Row
    origin=db.execute('select systemClockNs from TARGET_INFO_SESSION_START_TIME').fetchone()[0]
    ns=lambda t:int(t)*1000000000//window['qpc_frequency']-origin
    begin,end=ns(window['start_qpc_ticks']),ns(window['end_qpc_ticks'])
    diagnostics=[dict(r) for r in db.execute('select * from DIAGNOSTIC_EVENT')]
    allowed={'Not all NVTX events might have been collected.','Not all CUDA events might have been collected.',
      'No NVTX events collected. Does the process use NVTX?'}
    graphics_allowed={'NVTX profiling might have not been started correctly.','CUDA profiling might have not been started correctly.',
      'OS runtime libraries profiling might have not been started correctly.','DX12 profiling might have not been started correctly.',
      'System profiling might have not been started correctly.','No CUDA events collected. Does the process use CUDA?',
      'No OS runtime libraries events collected. Does the process use OS runtime libraries?','No DX12 events collected. Does the process use DX12?'}
    def expected_graphics_warning(text):
        return combined and (text in graphics_allowed or text.startswith('No MMAP events were received for process with pid ') or
            'Windows Performance Toolkit be installed' in text)
    bad=[r for r in diagnostics if r['severity']>=3 or (r['severity']==2 and r['text'] not in allowed and not expected_graphics_warning(r['text']))]
    if bad:
        atomic_json(root/'integrity-rejection-01.json',{'success':False,'unexpected_diagnostics':bad})
        raise ValueError('Unexplained profiler diagnostics; next trace refused')
    stopped=[r['timestamp'] for r in diagnostics if r['text']=='Profiling has stopped.']
    if len(stopped)!=1 or stopped[0]-end<2e9:raise ValueError('Require completed active interval and two-second idle collection tail')
    tables={r[0] for r in db.execute("select name from sqlite_master where type='table'")};strings=dict(db.execute('select id,value from StringIds'))
    activities={}
    for table,label in [('CUPTI_ACTIVITY_KIND_KERNEL','kernel'),('CUPTI_ACTIVITY_KIND_GRAPH_TRACE','graph')]:
        if table not in tables:activities[label]=[];continue
        activities[label]=sorted((r['start'],r['end']) for r in db.execute('select start,end from '+table+' where ((globalPid>>24)&16777215)=? and start>=? and end<=?',(pid,begin,end)))
    starts_by_label={label:[x[0] for x in rows] for label,rows in activities.items()}
    request_counts=[]
    for r in responses:
        a,b=ns(r['start_qpc_ticks']),ns(r['end_qpc_ticks']);counts={}
        for label,rows in activities.items():
            starts=starts_by_label[label]
            counts[label]=sum(y<=b for x,y in rows[bisect.bisect_left(starts,a):bisect.bisect_right(starts,b)])
        request_counts.append({'case_id':r['case_id'],**counts})
    if not sum(len(v) for v in activities.values()):raise ValueError('No actual target GPU activities')
    per_case={}
    for case in sorted({r['case_id'] for r in request_counts}):
        values={(r['kernel'],r['graph']) for r in request_counts if r['case_id']==case}
        if len(values)!=1:raise ValueError('Per-case repeated GPU activity counts differ')
        per_case[case]=dict(zip(['kernels_per_request','graphs_per_request'],next(iter(values))))
    forward_count=None
    if architecture=='dream':
        forward_count=sum((r['text'] or strings.get(r['textId'],''))=='forward' for r in db.execute('select * from NVTX_EVENTS where end is not null and ((globalTid>>24)&16777215)=? and start>=? and end<=?',(pid,begin,end))) if 'NVTX_EVENTS' in tables else 0
        if forward_count!=32*len(responses) and not (combined and forward_count==0):raise ValueError('Incomplete synchronized forward ranges')
        # A shape transition can execute the first forward directly before
        # replaying the remaining 31. Account for each complete 985-kernel
        # forward rather than incorrectly require 32 replay graphs.
        if cfg['graph_granularity']=='graph' and any(r['kernel']%985 or r['graph']+r['kernel']//985!=32 for r in request_counts):raise ValueError('Graph/direct-kernel forward accounting is incomplete')
        if cfg['graphs_disabled'] and any(r['kernel']!=985*32 or r['graph'] for r in request_counts):raise ValueError('Expected unchanged 985-kernel forward shape without graph replay')
    capture_audit=None
    if combined:
        trial=root/'trial';meta=read(trial/'experiment.json')
        for table,column in [('DX12_WORKLOAD','globalTid'),('DXGI_API','globalTid')]:
            if table not in tables or not db.execute('select count(*) from '+table+' where (('+column+'>>24)&16777215)=? and start>=? and start<=?',(meta['game_process_id'],begin,end)).fetchone()[0]:raise ValueError('Actual game PID graphics trace coverage missing')
        focus_output=output.with_name(output.stem+'-window.json')
        subprocess.run(['node',str(ROOT/'tools/Audit-LegoProfileWindow.mjs'),str(trial),str(root/'active-window.json'),str(focus_output)],check=True,capture_output=True,text=True)
        capture_audit=read(focus_output)
        if not capture_audit['eligible']:raise ValueError('Profile active frame/foreground coverage failed')
    result={'success':True,'scope':'Actual target PID, complete request/forward accounting, repeated per-case GPU counts and profiler diagnostics; not certified zero trace loss',
      'requests':len(responses),'warmups':len(warmups),'exact_reference_ids':True,'source_snapshot_sha256':sha(root/'driver-source.py'),
      'unexpected_profiler_errors':0,'retained_generic_stop_warnings':[r['text'] for r in diagnostics if r['severity']==2],
      'idle_collection_tail_seconds':(stopped[0]-end)/1e9,'forward_count':forward_count,'per_case_gpu_counts':per_case,
      'graph_granularity':cfg['graph_granularity'],'graphs_disabled':cfg['graphs_disabled'],'sqlite_sha256':sha(dbfile),
      'runtime':runtime,'active_frame_focus_audit':capture_audit,'forward_nvtx_coverage_complete':forward_count==32*len(responses) if architecture=='dream' else None,
      'diagnostic_scope_limit':'System-wide CUDA may omit model NVTX; complete GPU graph/direct-kernel work accounting is required regardless. Graphics helper-domain/symbol/merged-ETL warnings remain visible.' if combined else 'Standalone profiling'}
    db.close();atomic_json(output,result);print(json.dumps(result,indent=2))

if __name__=='__main__':main()
