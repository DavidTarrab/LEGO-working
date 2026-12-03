"""QPC-aligned model activity, with nested observations explicitly labeled."""
import argparse
import bisect
import json
import math
import os
from pathlib import Path
import sqlite3
import statistics
import sys
import shutil

ROOT=Path(__file__).resolve().parents[1]
STORAGE=Path(os.environ.get('LEGO_STORAGE_ROOT',ROOT/'local'))
from primary_pair import read,bindings
from native_backend import sha
from profile_dllm import atomic_json

def dist(values):
    values=sorted(values)
    if not values:return None
    return {'n':len(values),'mean':statistics.mean(values),'sd_sample':statistics.stdev(values) if len(values)>1 else None,
      'min':values[0],'p50':values[math.ceil(.5*len(values))-1],'p95':values[math.ceil(.95*len(values))-1],
      'p99_nested_descriptive':values[math.ceil(.99*len(values))-1],'max':values[-1]}

def union_ms(spans):
    total=0;start=end=None
    for a,b in sorted(spans):
        if b<a:raise ValueError('Negative GPU activity')
        if start is None:start,end=a,b
        elif a<=end:end=max(end,b)
        else:total+=end-start;start,end=a,b
    return (total+(end-start if start is not None else 0))/1e6

def analyze(directory,manifest,manifest_path=None):
    cfg=read(directory/'config.json');status=read(directory/'status.json')
    if status['success'] is not True:raise ValueError('Require successfully completed profile, no implicit recovery promotion')
    integrity=read(directory/'integrity-01.json')
    if integrity['success'] is not True:raise ValueError('Independent trace integrity gate failed')
    if cfg['manifest_sha256']!=sha(manifest_path or STORAGE/'models/primary-pair.json') or cfg['bindings']!=manifest['bindings']:raise ValueError('Primary binding changed')
    if sha(directory/'driver-source.py')!=cfg['driver_script_sha256']:raise ValueError('Driver snapshot changed')
    combined=cfg['mode']=='combined'
    runtime=read(directory/('runtime.json' if combined else 'runtime-verified.json'))
    if runtime['placement']!=['29','29']:raise ValueError('Full GPU placement missing')
    name=cfg['architecture'];pid=read(directory/('processes.json' if combined else 'target-process.json'))['model_pid']
    window=read(directory/'active-window.json');frequency=window['qpc_frequency']
    responses=[json.loads(x) for x in (directory/'responses.jsonl').read_text().splitlines()]
    warmups=read(directory/'warmups.json')
    if [r['case_id'] for r in warmups]!=cfg['warmup_cases']:raise ValueError('Warmup sequence differs')
    refs={r['case_id']:r['response']['tokens'] if name=='qwen' else r['response']['diffusion']['canvas_ids'] for r in read(Path(manifest['qualification'])/name/'responses.json')}
    for r in warmups+responses:
        ids=r['response']['tokens'] if name=='qwen' else r['response']['diffusion']['canvas_ids']
        if ids!=refs[r['case_id']]:raise ValueError('Reference output mismatch')
        if name=='qwen' and r['response']['timings']['cache_n']!=0:raise ValueError('AR cache reused')
    dbfile=directory/'trial/gpu-timeline.sqlite' if combined else directory/'trace.sqlite'
    db=sqlite3.connect(dbfile.as_uri()+'?mode=ro',uri=True);db.row_factory=sqlite3.Row
    db.execute('pragma temp_store=MEMORY')
    tables={r[0] for r in db.execute("select name from sqlite_master where type='table'")}
    origin=db.execute('select systemClockNs from TARGET_INFO_SESSION_START_TIME').fetchone()[0]
    ns=lambda tick:int(tick)*1000000000//frequency-origin
    begin,end=ns(window['start_qpc_ticks']),ns(window['end_qpc_ticks'])
    strings=dict(db.execute('select id,value from StringIds'))
    activities=[]
    for table,kind in [('CUPTI_ACTIVITY_KIND_KERNEL','kernel'),('CUPTI_ACTIVITY_KIND_GRAPH_TRACE','graph'),('CUPTI_ACTIVITY_KIND_MEMCPY','copy'),('CUPTI_ACTIVITY_KIND_MEMSET','memset')]:
        if table not in tables:continue
        for r in db.execute('select * from '+table+' where ((globalPid>>24)&16777215)=? and end>? and start<?',(pid,begin,end)):
            label=strings.get(r['shortName'],'unknown') if kind=='kernel' else str(r['copyKind']) if kind=='copy' else 'cudaGraph' if kind=='graph' else 'memset'
            activities.append((r['start'],r['end'],kind,label,r['bytes'] if kind=='copy' else 0))
    activities.sort();starts=[r[0] for r in activities]
    if not any(r[2] in ('kernel','graph') for r in activities):raise ValueError('Actual target PID has no compute activities')
    def inside(a,b):return [r for r in activities[bisect.bisect_left(starts,a):bisect.bisect_right(starts,b)] if r[1]<=b]
    def activity_summary(rows):
        kernels=[r for r in rows if r[2]=='kernel'];copies=[r for r in rows if r[2]=='copy']
        return {'gpu_union_ms':union_ms([(r[0],r[1]) for r in rows]),'kernel_union_ms':union_ms([(r[0],r[1]) for r in kernels]),
          'gpu_envelope_ms':(max(r[1] for r in rows)-min(r[0] for r in rows))/1e6 if rows else None,
          'kernels':len(kernels),'graphs':sum(r[2]=='graph' for r in rows),'copies':len(copies),'copy_bytes':sum(r[4] for r in copies)}
    request_rows=[]
    for r in responses:
        a,b=ns(r['start_qpc_ticks']),ns(r['end_qpc_ticks']);acts=inside(a,b)
        if not acts:raise ValueError('Request has no target GPU activity')
        request_rows.append({'case_id':r['case_id'],'http_ms':(b-a)/1e6,**activity_summary(acts)})
    forwards=[];request_spans=[(ns(r['start_qpc_ticks']),ns(r['end_qpc_ticks']),r['case_id']) for r in responses]
    if name=='dream':
        spans=[]
        if 'NVTX_EVENTS' in tables:
            for r in db.execute('select * from NVTX_EVENTS where end is not null and ((globalTid>>24)&16777215)=? and start>=? and end<=?',(pid,begin,end)):
                label=r['text'] or strings.get(r['textId'],'')
                if label=='forward':spans.append((r['start'],r['end']))
        if len(spans)!=32*len(responses) and not (combined and not spans):raise ValueError('Missing complete synchronized Dream forward ranges')
        request_starts=[r[0] for r in request_spans];step_counts={}
        for a,b in sorted(spans):
            acts=inside(a,b)
            if not acts:raise ValueError('Forward has no GPU activity')
            request_index=bisect.bisect_right(request_starts,a)-1
            if request_index<0 or b>request_spans[request_index][1]:raise ValueError('Forward outside client request interval')
            step=step_counts.get(request_index,0);step_counts[request_index]=step+1
            forwards.append({'case_id':request_spans[request_index][2],'request_index':request_index,'step_index':step,'host_ms':(b-a)/1e6,**activity_summary(acts)})
        if spans and sorted(step_counts.values())!=[32]*len(responses):raise ValueError('Per-request forward counts differ')
    groups={};copies={}
    for a,b,kind,label,size in activities:
        if kind=='kernel':groups.setdefault(label,[]).append((b-a)/1e6)
        elif kind=='copy':
            group=copies.setdefault(label,{'count':0,'bytes':0,'summed_ms':0});group['count']+=1;group['bytes']+=size;group['summed_ms']+=(b-a)/1e6
    warnings=[dict(r) for r in db.execute('select * from DIAGNOSTIC_EVENT')] if 'DIAGNOSTIC_EVENT' in tables else []
    atomic_json(directory/'trace-diagnostics-private-analysis-01.json',warnings)
    copy_labels={str(r['id']):r['label'] if 'label' in r.keys() else r['name'] for r in db.execute('select * from ENUM_CUDA_MEMCPY_OPER')} if 'ENUM_CUDA_MEMCPY_OPER' in tables else {}
    result={'architecture':name,'trace':directory.name,'ordinary_performance':False,'requests':len(responses),'warmup_requests':len(warmups),
      'graph_granularity':cfg['graph_granularity'],'graphs_disabled':cfg['graphs_disabled'],'integrity_audit':integrity,
      'mode':cfg['mode'],'forward_nvtx_coverage_complete':bool(forwards) if name=='dream' else None,
      'kernel_statistics_scope':'Direct launches outside replay graphs only' if cfg['graph_granularity']=='graph' else 'All individual kernels in the graph-disabled diagnostic',
      'copy_traffic_scope':'Separately traced copies only; replay graph internals are opaque' if cfg['graph_granularity']=='graph' else 'Individual-kernel/copy diagnostic with graph replay disabled',
      'active_seconds_with_drain':(end-begin)/1e9,'reference_ids_exact':True,'runtime':runtime,'requests_gpu':request_rows,
      'request_http_ms':dist([r['http_ms'] for r in request_rows]),'request_gpu_union_ms':dist([r['gpu_union_ms'] for r in request_rows]),
      'request_kernel_union_ms':dist([r['kernel_union_ms'] for r in request_rows]),
      'model_recorded_gpu_union_fraction':union_ms([(r[0],r[1]) for r in activities])/((end-begin)/1e6),
      'kernel_ms_nested':dist([(r[1]-r[0])/1e6 for r in activities if r[2]=='kernel']),
      'longest_kernel_names':sorted([{'name':n,'ms':dist(v)} for n,v in groups.items()],key=lambda r:r['ms']['max'],reverse=True)[:12],
      'copy_groups':copies,'copy_kind_labels':copy_labels,'forwards':forwards,
      'forward_gpu_envelope_ms':dist([r['gpu_envelope_ms'] for r in forwards]),'forward_host_ms':dist([r['host_ms'] for r in forwards]),
      'forward_step_index':{str(i):{key:dist([r[key] for r in forwards if r['step_index']==i]) for key in ['host_ms','gpu_envelope_ms','gpu_union_ms','copy_bytes']} for i in range(32)} if forwards else {},
      'per_case':{case:{key:dist([r[key] for r in request_rows if r['case_id']==case]) for key in ['http_ms','gpu_union_ms','kernel_union_ms','kernels','copy_bytes']} for case in sorted({r['case_id'] for r in request_rows})},
      'source_revision':cfg['source']['git_revision'],'driver_sha256':cfg['driver_script_sha256'],'sqlite_sha256':sha(dbfile),
      'diagnostic_events':len(warnings),'diagnostic_max_severity':max((r.get('severity',0) for r in warnings),default=0),
      'limitations':['Profile-only stress with persistent HTTP; not ordinary APM.','Nested kernel/forward observations are not independent request repetitions.','Recorded GPU intervals include stalls and cannot establish SM occupancy or hard bounds.']}
    db.close();return result

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--profiles',nargs='+',type=Path,required=True);p.add_argument('--output-dir',type=Path,required=True)
    p.add_argument('--manifest',type=Path,default=STORAGE/'models/primary-pair.json');a=p.parse_args()
    a.output_dir.mkdir(exist_ok=False)
    shutil.copyfile(Path(__file__),a.output_dir/'analyzer-source.py')
    manifest=read(a.manifest)
    if bindings(Path(manifest['binary_dir']),Path(manifest['models_root']))!=manifest['bindings']:raise ValueError('Primary bytes changed')
    results=[]
    for profile in a.profiles:
        value=analyze(profile.resolve(),manifest,a.manifest);atomic_json(a.output_dir/(profile.name+'.json'),value);results.append(value)
        print(json.dumps({'trace':value['trace'],'requests':value['requests'],'kernel_ms':value['kernel_ms_nested'],'forward_gpu_ms':value['forward_gpu_envelope_ms']}),flush=True)
    atomic_json(a.output_dir/'summary.json',{'success':True,'traces':results,'primary_bytes_reverified':True})

if __name__=='__main__':main()
