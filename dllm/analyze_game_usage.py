"""Game-only/combined Nsight workload intervals on the genuine Windows QPC window."""
import argparse
import bisect
import csv
import json
import math
from pathlib import Path
import sqlite3

from native_backend import sha
from primary_pair import read
from profile_dllm import atomic_json
from summarize_dream_execution import distribution

def merge_intervals(intervals):
    result=[]
    for a,b in sorted(intervals):
        if b<=a:continue
        if result and a<=result[-1][1]:result[-1]=(result[-1][0],max(result[-1][1],b))
        else:result.append((a,b))
    return result

def complement(intervals,start,end):
    result=[];cursor=start
    for a,b in merge_intervals((max(start,a),min(end,b)) for a,b in intervals):
        if a>cursor:result.append((cursor,a))
        cursor=max(cursor,b)
    if cursor<end:result.append((cursor,end))
    return result

def analyze(trial,*,model_pid=None,window_file=None):
    metadata=read(trial/'experiment.json');native=read(trial/'render/measurement.json')
    if not native['complete'] or not native['focus_gate_satisfied']:raise ValueError('Incomplete native game/focus window')
    window=read(window_file) if window_file is not None else native
    if (not window['complete'] or window['qpc_frequency']!=native['qpc_frequency'] or
        not int(native['start_qpc_ticks'])<=int(window['start_qpc_ticks'])<int(window['end_qpc_ticks'])<=int(native['end_qpc_ticks'])):
        raise ValueError('Selected QPC window must be complete and contained in the genuine native window with the same frequency')
    dbpath=trial/'gpu-timeline.sqlite'
    db=sqlite3.connect(dbpath.as_uri()+'?mode=ro',uri=True);db.row_factory=sqlite3.Row
    tables={r[0] for r in db.execute("select name from sqlite_master where type='table'")}
    required={'TARGET_INFO_SESSION_START_TIME','DX12_WORKLOAD','DXGI_API','StringIds'}
    if not required.issubset(tables):raise ValueError('Missing graphics trace tables: '+str(required-tables))
    origin=db.execute('select systemClockNs from TARGET_INFO_SESSION_START_TIME').fetchone()[0]
    start=int(window['start_qpc_ticks'])*1000000000//int(window['qpc_frequency'])-origin
    end=int(window['end_qpc_ticks'])*1000000000//int(window['qpc_frequency'])-origin
    if end<=start:raise ValueError('Invalid aligned native window')
    pid=int(metadata['game_process_id'])
    rows=[dict(r) for r in db.execute('select * from DX12_WORKLOAD where ((globalTid>>24)&16777215)=? and end>? and start<?',(pid,start,end))]
    if not rows:raise ValueError('No actual game GPU workload in capture')
    spans=merge_intervals((max(start,r['start']),min(end,r['end'])) for r in rows)
    gaps=complement(spans,start,end);length=lambda s:sum(b-a for a,b in s)/1e6
    strings=dict(db.execute('select id,value from StringIds'))
    presents=[r['start'] for r in db.execute('select * from DXGI_API where ((globalTid>>24)&16777215)=? and start>=? and start<=? order by start',(pid,start,end))
              if strings.get(r['nameId']) in ('IDXGISwapChain::Present','IDXGISwapChain1::Present1')]
    if len(presents)<2:raise ValueError('Missing game Present API records')
    result={'alignment':'Windows QPC to Nsight systemClockNs','seconds':(end-start)/1e9,'profiled':True,
        'selection_scope':'Explicit QPC subset; native record preserved' if window_file is not None else 'Complete native window',
        'game_workloads':len(rows),'game_recorded_gpu_union_ms':length(spans),
        'game_recorded_gpu_union_fraction':length(spans)/((end-start)/1e6),
        'game_workload_ms_nested':distribution([(r['end']-r['start'])/1e6 for r in rows]),
        'game_busy_union_span_ms':distribution([(b-a)/1e6 for a,b in spans]),
        'gaps_without_recorded_game_work_ms':distribution([(b-a)/1e6 for a,b in gaps]),
        'internal_gaps_ms':distribution([(b-a)/1e6 for a,b in gaps if a>start and b<end]),
        'candidate_gap_thresholds':[{'minimum_ms':threshold,'count':sum((b-a)/1e6>=threshold for a,b in gaps),
            'total_gap_ms':sum((b-a)/1e6 for a,b in gaps if (b-a)/1e6>=threshold)} for threshold in (.5,1,2.3,5,8.33,16.67)],
        'present_api_interval_ms':distribution([(b-a)/1e6 for a,b in zip(presents,presents[1:])]),
        'workload_columns':list(rows[0]),'sqlite_sha256':sha(dbpath),
        'limitations':['Profiled diagnostic; not unprofiled frame performance.','No recorded game work is not proof of hardware idle; other processes/engines and waits may remain.','Union spans include stalls and do not measure SM occupancy.','Present API intervals are not displayed-frame proof.']}
    groups={}
    for row in rows:
        if row['end']<row['start']:raise ValueError('Invalid negative GPU activity duration')
        key=(row.get('gpu'),row.get('commandListType'),row.get('shortContextId'),row.get('longContextId'))
        groups.setdefault(key,[]).append(row)
    result['recorded_context_groups']=[{'group':i,'gpu_ordinal':key[0],'command_list_type':key[1],
        'workloads':len(values),'union_ms':length(merge_intervals((max(start,r['start']),min(end,r['end'])) for r in values))}
        for i,(key,values) in enumerate(groups.items())]
    model_spans=[]
    if model_pid is not None:
        activities={}
        for kind,table in [('kernel','CUPTI_ACTIVITY_KIND_KERNEL'),('graph','CUPTI_ACTIVITY_KIND_GRAPH_TRACE'),
                           ('copy','CUPTI_ACTIVITY_KIND_MEMCPY'),('memset','CUPTI_ACTIVITY_KIND_MEMSET')]:
            activities[kind]=[dict(r) for r in db.execute('select * from '+table+' where ((globalPid>>24)&16777215)=? and end>? and start<?',
                (model_pid,start,end))] if table in tables else []
        if not activities['kernel'] and not activities['graph']:
            db.close();raise ValueError('Actual model PID has no traced CUDA kernel or graph activity')
        if any(r['end']<r['start'] for values in activities.values() for r in values):
            db.close();raise ValueError('Invalid negative model GPU activity duration')
        kernels=activities['kernel'];graphs=activities['graph']
        result['model_kernel_ms_nested']=distribution([(r['end']-r['start'])/1e6 for r in kernels])
        result['model_kernel_count']=len(kernels)
        result['model_graph_ms_nested']=distribution([(r['end']-r['start'])/1e6 for r in graphs])
        result['model_graph_count']=len(graphs)
        result['model_activity_counts']={kind:len(values) for kind,values in activities.items()}
        model_spans=merge_intervals((max(start,r['start']),min(end,r['end'])) for values in activities.values() for r in values)
        result['model_recorded_gpu_union_ms']=length(model_spans)
        result['limitations'].append('CUDA graph spans are elapsed envelopes; graph and direct-kernel observations are distinct and do not establish SM occupancy.')
    if 'DIAGNOSTIC_EVENT' in tables:
        diagnostics=[dict(r) for r in db.execute('select * from DIAGNOSTIC_EVENT')]
        diagnostic_file=trial/'trace-diagnostics-private.json'
        if diagnostic_file.exists():
            if read(diagnostic_file)!=diagnostics:raise ValueError('Preserved diagnostic export changed')
        else:atomic_json(diagnostic_file,diagnostics)
        result['diagnostic_event_count']=len(diagnostics)
        result['merged_nsight_etl_unavailable']=any('Windows Performance Toolkit' in str(r.get('text','')) for r in diagnostics)
        result['diagnostic_warning_count']=sum(r.get('severity',0)>=2 for r in diagnostics)
        result['diagnostic_error_count']=sum(r.get('severity',0)>=3 for r in diagnostics)
    db.close()
    if result.get('diagnostic_error_count',0):raise ValueError('Profiler error diagnostics present; preserved diagnostic export requires investigation')
    return result,{'start_ns':start,'end_ns':end,'game_intervals_ns':spans,'candidate_gaps_ns':gaps,'model_intervals_ns':model_spans}

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('trial',type=Path);p.add_argument('--output',type=Path,required=True);p.add_argument('--model-pid',type=int)
    p.add_argument('--window-file',type=Path,help='Explicit complete QPC subset inside the genuine native game window, such as active requests plus drain')
    a=p.parse_args()
    if a.output.exists():raise ValueError('Preserve earlier analysis')
    result,intervals=analyze(a.trial.resolve(),model_pid=a.model_pid,window_file=a.window_file)
    atomic_json(a.output,result);atomic_json(a.output.with_name(a.output.stem+'-intervals-private.json'),intervals)

if __name__=='__main__':main()
