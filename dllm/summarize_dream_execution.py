"""Portable aggregates for the Dream execution study; raw traces stay private."""
import argparse
import bisect
import csv
import json
import math
from pathlib import Path
import random
import re
import sqlite3
import statistics

from native_backend import sha
from primary_pair import read
from profile_dllm import atomic_json

def distribution(values):
    a=sorted(values)
    if not a:return {'n':0}
    def percentile(p):return a[max(0,math.ceil(p*len(a))-1)]
    return {'n':len(a),'mean':statistics.mean(a),'sd':statistics.stdev(a) if len(a)>1 else None,
            'min':a[0],'p50':percentile(.5),'p95':percentile(.95),'p99_descriptive':percentile(.99),'max':a[-1]}

def union_ns(intervals):
    total=0;end=None
    for a,b in sorted(intervals):
        if b<a:raise ValueError('Negative activity duration')
        if end is None or a>=end:total+=b-a;end=b
        elif b>end:total+=b-end;end=b
    return total

def paired_bootstrap(base,condition,seed=20261202):
    if len(base)!=len(condition) or len(base)<2:raise ValueError('Need paired blocks')
    rng=random.Random(seed);draws=[]
    for _ in range(10000):
        ix=[rng.randrange(len(base)) for _ in base]
        draws.append(100*(statistics.mean(condition[i] for i in ix)/statistics.mean(base[i] for i in ix)-1))
    draws.sort()
    return {'percent_change':100*(statistics.mean(condition)/statistics.mean(base)-1),
            'paired_round_bootstrap_95_percentile_interval':[draws[249],draws[9749]],'blocks':len(base),
            'scope':'Exploratory interval over paired round means; six blocks, not a hard latency bound'}

def summarize_timing(root):
    if read(root/'status.json')['success'] is not True:raise ValueError('Timing study incomplete')
    result={}
    for block in sorted(root.glob('r*')):
        if not block.is_dir():continue
        condition=block.name[4:];rows=[r for r in read(block/'responses.json') if r['kind']=='timed']
        if len(rows)!=6 or not all(r['ids_match'] for r in rows):raise ValueError('Incomplete/changed timed cell')
        log=(block/'stderr.log').read_text(encoding='utf-8',errors='replace')
        if 'offloaded 29/29 layers to GPU' not in log or not re.search(r'flash_attn\s*=\s*enabled',log):
            raise ValueError('Actual full CUDA placement/Flash Attention not confirmed: '+block.name)
        result.setdefault(condition,[]).append((block.name[:3],rows))
    output={}
    for condition,blocks in result.items():
        rows=[r for _,rs in blocks for r in rs];ds=[r['response']['diffusion'] for r in rows]
        output[condition]={
            'actual_cuda_layers':'29/29','actual_flash_attention':'enabled',
            'http_ms':distribution([r['http_ms'] for r in rows]),
            'generation_ms':distribution([d['generation_wall_ms'] for d in ds]),
            'forward_sum_ms':distribution([sum(d['forward_wall_ms']) for d in ds]),
            'sampling_sum_ms':distribution([sum(d['sampling_wall_ms']) for d in ds]),
            'step_ms_nested':distribution([v for d in ds for v in d['step_wall_ms']]),
            'forward_ms_nested':distribution([v for d in ds for v in d['forward_wall_ms']]),
            'sampling_ms_nested':distribution([v for d in ds for v in d['sampling_wall_ms']]),
            'logical_logit_readback_bytes':distribution([d['logical_logit_readback_bytes'] for d in ds]),
            'prompt_tokens':distribution([d['prompt_tokens'] for d in ds]),
            'visible_output_tokens':distribution([d['generated_tokens'] for d in ds]),
            'complete':sum(r['evaluation']['complete'] for r in rows),'valid':sum(r['evaluation']['valid'] for r in rows),
            'all_ids_match':all(r['ids_match'] for r in rows),
            'rounds':[{'round':name,'http_mean_ms':statistics.mean(r['http_ms'] for r in rs),
                       'generation_mean_ms':statistics.mean(r['response']['diffusion']['generation_wall_ms'] for r in rs)} for name,rs in blocks],
            'step_index':[{'step':i,'forward_ms':distribution([d['forward_wall_ms'][i] for d in ds]),
                           'sampling_ms':distribution([d['sampling_wall_ms'][i] for d in ds]),
                           'logit_rows':sorted({d['logits_rows_per_forward'][i] for d in ds})} for i in range(32)]}
    comparisons={}
    for a,b in [('original-on','original-off'),('original-on','diagnostic-on'),('original-off','diagnostic-off'),
                ('diagnostic-off','layer-off'),('diagnostic-off','nodes8-off'),('original-on','layer-off'),('original-on','nodes8-off')]:
        comparisons[a+' -> '+b]=paired_bootstrap([r['generation_mean_ms'] for r in output[a]['rounds']],
                                                [r['generation_mean_ms'] for r in output[b]['rounds']])
    return {'conditions':output,'paired_comparisons':comparisons}

def summarize_ranges(root):
    result={}
    for block in sorted(root.glob('r*')):
        if not block.is_dir():continue
        rows=[r for r in read(block/'responses.json') if r['kind']=='diagnostic']
        ranges=[x for r in rows for x in r['response']['diffusion']['measurement']['ranges']]
        by_name={}
        for x in ranges:by_name.setdefault(x['end_tensor'],[]).append(x['host_ms'])
        result[block.name[4:]]={'requests':len(rows),'host_range_ms_nested':distribution([x['host_ms'] for x in ranges]),
            'ranges_per_request':[r['response']['diffusion']['measurement']['completed_ranges'] for r in rows],
            'boundary_tensors':{k:distribution(v) for k,v in by_name.items()},'all_ids_match':all(r['ids_match'] for r in rows)}
    return result

def summarize_pauses(root):
    result={}
    for block in sorted(root.glob('r*')):
        if not block.is_dir():continue
        rows=read(block/'pause-trials.json')
        result[block.name[4:]]={'trials':len(rows),'successful':sum(bool(r['success']) for r in rows),
            'ack_ms':distribution([r['ack_ms'] for r in rows]),'resume_rtt_ms':distribution([r['resume_rtt_ms'] for r in rows]),
            'idle_resume_rtt_ms':distribution(read(block/'idle-rtt.json')),'hold_ms':distribution([r['hold_ms'] for r in rows]),
            'acknowledged_completed_outer_steps':[r['pause']['completed_chunks'] for r in rows],
            'inner_range_holds':sum(r['completion']['response']['diffusion'].get('measurement',{}).get('inner_admission_wait_ms',0)>50 for r in rows),
            'outer_step_holds':sum(r['completion']['response']['diffusion']['admission_wait_ms']>50 for r in rows),
            'all_ids_match':all(r['completion']['ids_match'] for r in rows)}
    return result

def summarize_transport(root):
    if read(root/'status.json')['success'] is not True:raise ValueError('Transport study incomplete')
    rows=read(root/'r01-diagnostic-on/transport-trials.json');result={}
    if not all(r['idle'] for r in rows):raise ValueError('Transport study was not idle')
    for mode in sorted({r['mode'] for r in rows}):
        subset=[r for r in rows if r['mode']==mode]
        result[mode]={'rtt_ms':distribution([r['rtt_ms'] for r in subset]),
            'first_call_per_block_ms':distribution([r['rtt_ms'] for r in subset if r['index']==0]),
            'subsequent_calls_ms':distribution([r['rtt_ms'] for r in subset if r['index']>0]),
            'round_mean_ms':[statistics.mean(r['rtt_ms'] for r in subset if r['round']==i) for i in range(1,5)]}
    return result

def profile_sqlite(path,expected_requests=4):
    """Containment is safe only because each forward ends with synchronization."""
    db=sqlite3.connect(path);db.row_factory=sqlite3.Row
    tables={r[0] for r in db.execute("select name from sqlite_master where type='table'")}
    if 'NVTX_EVENTS' not in tables:raise ValueError('Missing NVTX ranges')
    strings=dict(db.execute('select id,value from StringIds'))
    nvtx=[]
    for r in db.execute('select * from NVTX_EVENTS where end is not null'):
        r=dict(r);r['label']=r.get('text') or strings.get(r.get('textId'),'')
        if r['end']>=r['start']:nvtx.append(r)
    requests=sorted((r for r in nvtx if r['label'].startswith('request:')),key=lambda r:r['start'])
    if len(requests)!=expected_requests:raise ValueError(f'Expected {expected_requests} traced requests, got {len(requests)}')
    target_pids={r['globalTid']>>24 for r in requests}
    if len(target_pids)!=1:raise ValueError('Ambiguous NVTX target process')
    activities=[]
    for table,kind in [('CUPTI_ACTIVITY_KIND_KERNEL','kernel'),('CUPTI_ACTIVITY_KIND_MEMCPY','copy'),('CUPTI_ACTIVITY_KIND_MEMSET','memset')]:
        if table not in tables:continue
        for r in db.execute('select * from '+table):
            r=dict(r)
            if r['globalPid']>>24 not in target_pids:continue
            r['kind']=kind;r['name']=strings.get(r.get('shortName'),str(r.get('copyKind','memset')))
            activities.append(r)
    activities.sort(key=lambda r:r['start']);starts=[r['start'] for r in activities]
    def inside(a,b):
        return [r for r in activities[bisect.bisect_left(starts,a):bisect.bisect_right(starts,b)] if r['end']<=b]
    forwards=[];chunks=[];kernels=[];copies=[];requests_out=[]
    for request in requests:
        sequence=int(request['label'].split(':')[1])
        ranges=[r for r in nvtx if r['globalTid']==request['globalTid'] and request['start']<=r['start'] and r['end']<=request['end']]
        fs=sorted((r for r in ranges if r['label']=='forward'),key=lambda r:r['start'])
        if len(fs)!=32:raise ValueError('Trace lacks 32 complete forward ranges')
        for step,f in enumerate(fs):
            acts=inside(f['start'],f['end'])
            if not acts:raise ValueError('No GPU activity in forward range')
            ks=[r for r in acts if r['kind']=='kernel'];cs=[r for r in acts if r['kind']=='copy']
            if not ks:raise ValueError('Node-level kernels missing; graph-level trace is insufficient')
            cross=[r for r in activities[bisect.bisect_left(starts,f['start']):bisect.bisect_right(starts,f['end'])] if r['end']>f['end']]
            if cross:raise ValueError('Activity crosses synchronized forward end')
            row={'request_sequence':sequence,'step':step,'host_ms':(f['end']-f['start'])/1e6,
                 'gpu_busy_union_ms':union_ns([(r['start'],r['end']) for r in acts])/1e6,
                 'gpu_envelope_ms':(max(r['end'] for r in acts)-min(r['start'] for r in acts))/1e6,
                 'kernel_count':len(ks),'copy_bytes':sum(r.get('bytes',0) for r in cs),
                 'copy_sum_ms':sum(r['end']-r['start'] for r in cs)/1e6}
            forwards.append(row)
            if sequence>1:kernels.extend(ks);copies.extend(cs)
        if sequence>1:
            fstarts=[f['start'] for f in fs];ordinals={}
            for c in sorted((r for r in ranges if r['label']=='chunk'),key=lambda r:r['start']):
                step=bisect.bisect_right(fstarts,c['start'])-1
                if step<0 or c['end']>fs[step]['end']:raise ValueError('Chunk is outside a synchronized forward')
                ordinal=ordinals.get(step,0);ordinals[step]=ordinal+1
                acts=inside(c['start'],c['end'])
                if acts:chunks.append({'host_ms':(c['end']-c['start'])/1e6,
                    'request_sequence':sequence,'step':step,'range_index':ordinal,
                    'kernel_count':sum(r['kind']=='kernel' for r in acts),
                    'copy_bytes':sum(r.get('bytes',0) for r in acts if r['kind']=='copy'),
                    'gpu_busy_union_ms':union_ns([(r['start'],r['end']) for r in acts])/1e6,
                    'gpu_envelope_ms':(max(r['end'] for r in acts)-min(r['start'] for r in acts))/1e6})
            requests_out.append({'sequence':sequence,'nvtx_request_ms':(request['end']-request['start'])/1e6})
    fs=[r for r in forwards if r['request_sequence']>1]
    runtime_rows=[dict(r) for r in db.execute('select * from CUPTI_ACTIVITY_KIND_RUNTIME')]
    runtime_names=[strings.get(r['nameId'],'') for r in runtime_rows]
    measured_runtime=[strings.get(r['nameId'],'') for r in runtime_rows
                      if 'start' in r and any(q['label']!='request:1' and q['start']<=r['start'] and r['end']<=q['end']
                                            for q in requests)]
    groups={}
    for r in kernels:groups.setdefault(r['name'],[]).append((r['end']-r['start'])/1e6)
    copy_groups={}
    for r in copies:
        key=str(r['copyKind']);copy_groups.setdefault(key,[]).append(r)
    copy_labels={}
    if 'ENUM_CUDA_MEMCPY_OPER' in tables:
        copy_labels={str(r['id']):dict(r).get('label',dict(r).get('name')) for r in db.execute('select * from ENUM_CUDA_MEMCPY_OPER')}
    result={'requests':requests_out,'forward_count':len(fs),'forwards':fs,
        'forward_host_ms':distribution([r['host_ms'] for r in fs]),
        'forward_gpu_busy_union_ms':distribution([r['gpu_busy_union_ms'] for r in fs]),
        'forward_gpu_envelope_ms':distribution([r['gpu_envelope_ms'] for r in fs]),
        'kernel_ms_nested':distribution([(r['end']-r['start'])/1e6 for r in kernels]),
        'longest_kernel_names':sorted(({'name':name,'ms':distribution(v)} for name,v in groups.items()),key=lambda x:x['ms']['max'],reverse=True)[:12],
        'copy_groups':{k:{'label':copy_labels.get(k,'unavailable'),'count':len(v),'bytes':sum(r['bytes'] for r in v),'sum_ms':sum(r['end']-r['start'] for r in v)/1e6} for k,v in copy_groups.items()},
        'chunk_host_ms':distribution([r['host_ms'] for r in chunks]),
        'chunk_gpu_envelope_ms':distribution([r['gpu_envelope_ms'] for r in chunks]),
        'compute_containing_chunk_gpu_envelope_ms':distribution([r['gpu_envelope_ms'] for r in chunks if r['kernel_count']]),
        'copy_only_chunk_gpu_envelope_ms':distribution([r['gpu_envelope_ms'] for r in chunks if not r['kernel_count']]),
        'graph_kernel_count':sum(bool(r.get('graphId')) for r in kernels),
        'chunk_boundary_index':{str(i):{'gpu_envelope_ms':distribution([r['gpu_envelope_ms'] for r in chunks if r['range_index']==i]),
            'host_ms':distribution([r['host_ms'] for r in chunks if r['range_index']==i]),
            'contains_compute':any(r['kernel_count'] for r in chunks if r['range_index']==i)} for i in sorted({r['range_index'] for r in chunks})},
        'cuda_graph_launch_calls_full_trace':sum('cudaGraphLaunch' in s for s in runtime_names),
        'cuda_graph_launch_calls_measured_requests':sum('cudaGraphLaunch' in s for s in measured_runtime),
        'cuda_graph_instantiate_calls_full_trace':sum('cudaGraphInstantiate' in s for s in runtime_names),
        'scope':'Three requests after one warmup, profiled/node graph tracing, not benchmark timings',
        'sqlite_sha256':sha(path)}
    db.close();return result

def gpu_summary(path):
    rows=list(csv.DictReader(path.open(encoding='utf-8-sig')))
    result={}
    for key in ('utilization.gpu [%]','memory.used [MiB]','power.draw [W]','clocks.sm [MHz]','clocks.mem [MHz]','temperature.gpu [C]'):
        values=[]
        for r in rows:
            try:values.append(float(r[key]))
            except (ValueError,KeyError):pass
        result[key]=distribution(values)
    result['scope']='Whole-device 200 ms samples including startup, warmups and idle gaps; not model-only exact peaks'
    return result

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--profile-dir',type=Path)
    args=p.parse_args();out={'schema_version':1,'study':'Dream dense execution granularity; standalone only','timing':summarize_timing(args.root/'timing-01')}
    for phase,fn in [('ranges',summarize_ranges),('pause',summarize_pauses)]:
        root=args.root/(phase+'-01')
        if root.exists():
            if read(root/'status.json')['success'] is not True:raise ValueError(phase+' study incomplete')
            out[phase]=fn(root)
    if (args.root/'transport-01').exists():out['transport']=summarize_transport(args.root/'transport-01')
    if (args.root/'pause-direct-01').exists():
        if read(args.root/'pause-direct-01/status.json')['success'] is not True:raise ValueError('Direct pause study incomplete')
        out['pause_persistent']=summarize_pauses(args.root/'pause-direct-01')
    root=args.profile_dir or args.root/'profile-01'
    if root.exists():
        if read(root/'status.json')['success'] is not True:raise ValueError('Profile study incomplete')
        out['profiles']={b.name[4:]:profile_sqlite(b/'trace.sqlite') for b in sorted(root.glob('r*')) if b.is_dir()}
    config=read(args.root/'timing-01/config.json')
    out['provenance']={k:config[k] for k in ('source','primary_manifest_sha256','qualification_plan_sha256','gpu','orders','selected_cases','utc_start','settings','model_bindings') if k in config}
    out['provenance']['diagnostic_files']=config['diagnostic_build']['files']
    out['provenance']['diagnostic_source']=config['diagnostic_build']['source']
    out['provenance']['diagnostic_cmake_sha256']=config['diagnostic_build']['cmake_sha256']
    out['provenance']['phase_sources']={p.parent.name:read(p)['source']['git_revision'] for p in args.root.glob('*/config.json')}
    out['provenance']['selected_profile_directory']=root.name if 'profiles' in out else None
    exclusion=args.root/'profile01-orchestration-interruption.json'
    if exclusion.exists():out['excluded_runs']=[read(exclusion)]
    out['gpu_telemetry']=gpu_summary(args.root/'timing-01/gpu.csv')
    audit=args.root/'response-audit-02.json'
    if audit.exists():
        out['retained_response_audit']=read(audit)
        if out['retained_response_audit']['success'] is not True:raise ValueError('Retained-response audit failed')
    gate=args.root/'qualification-01'
    out['qualification']={'success':read(gate/'status.json')['success'],'conditions':{}}
    for block in sorted(gate.glob('r*')):
        if not block.is_dir():continue
        rows=read(block/'responses.json')
        out['qualification']['conditions'][block.name[4:]]={
            'calibration_cases':sum(r['kind']=='qualification' for r in rows),'all_ids_match':all(r['ids_match'] for r in rows),
            'controls':read(block/'control-gate.json') if (block/'control-gate.json').exists() else None}
    shape=args.root/'shape-01'
    if shape.exists():
        if read(shape/'status.json')['success'] is not True:raise ValueError('Shape study incomplete')
        groups={}
        for block in sorted(shape.glob('r*')):
            if not block.is_dir():continue
            for row in read(block/'responses.json'):
                if row['kind']!='synthetic-shape':continue
                key=block.name[4:]+'/'+row['case_id'];groups.setdefault(key,[]).append(row)
        out['shapes']={key:{'generation_ms':distribution([r['response']['diffusion']['generation_wall_ms'] for r in rows]),
            'step_ms_nested':distribution([v for r in rows for v in r['response']['diffusion']['step_wall_ms']]),
            'forward_sum_ms':distribution([sum(r['response']['diffusion']['forward_wall_ms']) for r in rows]),
            'all_ids_match':all(r['ids_match'] for r in rows),'synthetic_only':True} for key,rows in groups.items()}
    out['raw_file_hashes']={str(p.relative_to(args.root)).replace('\\','/'):sha(p) for p in args.root.rglob('*.json') if p.name in ('config.json','status.json','responses.json','pause-trials.json','idle-rtt.json','launch.json','process-exit.json','transport-trials.json')}
    args.output.parent.mkdir(parents=True,exist_ok=True);atomic_json(args.output,out)

if __name__=='__main__':main()
