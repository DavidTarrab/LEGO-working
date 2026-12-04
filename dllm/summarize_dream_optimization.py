"""Export audited fixed-pass Dream measurements as portable, reproducible evidence.

Run only after ordinary model jobs finish. Six round means are the units for
descriptive run variation; repeated known states are not independent quality data.
"""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import re
import statistics as st


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(1024*1024),b''):h.update(block)
    return h.hexdigest()


def digest(value):
    return hashlib.sha256(json.dumps(value,separators=(',',':')).encode()).hexdigest()


def output_ids(response,special,eos):
    if response.get('diffusion'):return response['diffusion']['output_ids']
    # Qwen's retained native IDs include its terminal token; Dream's output_ids
    # stop before EOS and filter tokenizer specials. Use that same convention.
    ids=[]
    for token in response['tokens']:
        if token in eos:break
        if token not in special:ids.append(token)
    return ids


def stats(values):
    x=sorted(values)
    if not x:raise ValueError('Empty evidence series')
    return dict(n=len(x),mean=st.mean(x),sd=st.stdev(x) if len(x)>1 else 0,
                min=x[0],p50=st.median(x),p95_descriptive=x[math.ceil(.95*len(x))-1],max=x[-1])


def score(rows):
    return dict(states=len(rows),eos_terminated=sum(r['evaluation']['terminated_by_eos'] for r in rows),
        length_limited=sum(r['evaluation']['length_limited'] for r in rows),
        structurally_finished=sum(bool(r['evaluation']['terminated_by_eos'] and not r['evaluation']['length_limited'] and
            re.fullmatch(r'ACTION: (?:dodge|attack|retreat)\r?\nREASON: [^\r\n]+\.',r['response']['content'].strip(),re.I)) for r in rows),
        contract_complete=sum(r['evaluation']['complete'] for r in rows),
        valid=sum(r['evaluation']['valid'] for r in rows))


def differences(before,after):
    b={r['case_id']:bool(r['evaluation']['valid']) for r in before}
    a={r['case_id']:bool(r['evaluation']['valid']) for r in after}
    if b.keys()!=a.keys():raise ValueError('Quality cases differ')
    return dict(gained=[k for k in b if not b[k] and a[k]],lost=[k for k in b if b[k] and not a[k]])


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('study','audit','output-dir'):p.add_argument('--'+key,type=Path,required=True)
    a=p.parse_args();study=read(a.study);audit=read(a.audit)
    if audit.get('success') is not True or audit['study_sha256']!=sha(a.study):raise ValueError('Require matching independent audit')
    paths={k:Path(v) for k,v in study.items() if isinstance(v,str)}
    selection=read(paths['selection']);reference=read(paths['reference_manifest'])
    if selection['selected']!={'positions':32,'steps':32} or selection['pass_count_optimized'] is not False:
        raise ValueError('This export requires static32/equal32-pass design')
    gates=['qualification64','qualification_selected','step_qualification','timing','paced','blind']
    if any(read(paths[g]/'status.json').get('success') is not True for g in gates):raise ValueError('Incomplete study')
    files={f'{g}/status':sha(paths[g]/'status.json') for g in gates}
    files.update({f'{g}/config':sha(paths[g]/'config.json') for g in gates})
    files.update(study=sha(a.study),audit=sha(a.audit),selection=sha(paths['selection']),reference_manifest=sha(paths['reference_manifest']),
        cuda_unit=sha(paths['cuda_unit']),guard_unit=sha(paths['guard_unit']),worker=sha(paths['binary']),exporter=sha(Path(__file__)))
    qwen_source=Path(reference['sources_root'])/'qwen'
    special={int(k) for k,v in read(qwen_source/'tokenizer_config.json')['added_tokens_decoder'].items() if v['special']}
    eos=read(qwen_source/'generation_config.json')['eos_token_id'];eos={eos} if isinstance(eos,int) else set(eos)
    files.update(qwen_tokenizer_config=sha(qwen_source/'tokenizer_config.json'),qwen_generation_config=sha(qwen_source/'generation_config.json'))
    historical_path=paths['selection'].parent/'selected-budget-01.json';historical=read(historical_path)
    if sha(historical_path)!=selection['historical_joint_selection_sha256']:raise ValueError('Historical development selection changed')
    development=[];dev_rows={}
    for cell in historical['frontier']:
        if cell['steps']!=32:continue
        rows=read(Path(cell['paths'][0])/'responses.json');dev_rows[cell['positions']]=rows
        measured=score(rows)
        if measured['valid']!=cell['valid'] or measured['contract_complete']!=cell['complete']:raise ValueError('Development aggregate differs')
        development.append(dict(positions=cell['positions'],passes=32,**measured,diagnostic_mean_generation_ms=cell['mean_generation_ms']))
        files[f'development/{cell["positions"]}-32']=sha(Path(cell['paths'][0])/'responses.json')
    timing_cfg=read(paths['timing']/'config.json');rounds=[];response_counts={};all_metrics={};telemetry={}
    for cell in read(paths['timing']/'status.json')['completed']:
        label=cell['label'];key=f"r{cell['round']:02d}-{label}"
        file=paths['timing']/key/'responses.json';rows=read(file);files['timing/'+key]=sha(file)
        gpu_file=file.parent/'gpu.csv';files['timing/'+key+'/nvml']=sha(gpu_file)
        for sample in csv.DictReader(gpu_file.open(encoding='utf-8-sig',newline='')):
            for metric in ('temperature.gpu [C]','clocks.sm [MHz]','power.draw [W]','memory.used [MiB]'):
                try:telemetry.setdefault(metric,[]).append(float(sample[metric]))
                except (ValueError,TypeError):pass
        if len(rows)!=6:raise ValueError('Incomplete ordinary cell')
        response_counts[label]=response_counts.get(label,0)+len(rows)
        samples=[]
        for r in rows:
            d=r['response']['diffusion'];c=d.get('compact_prediction',{})
            item=dict(generation_ms=d['generation_wall_ms'],http_ms=r['http_ms'],process_cpu_ms=r['process_cpu_ms'],
                forward_ms=sum(d['forward_wall_ms']),sampling_ms=sum(d['sampling_wall_ms']),
                raw_logit_d2h_bytes=d['logical_logit_readback_bytes'],compact_d2h_bytes=c.get('compact_prediction_d2h_bytes',0),
                row_id_h2d_bytes=c.get('compact_row_id_h2d_bytes',0),fallback_steps=c.get('near_boundary_fallback_steps',0),
                fallback_rows=c.get('fallback_prediction_rows',0),reduction_host_wall_ms=c.get('reduction_host_wall_ms',0),
                fallback_host_wall_ms=c.get('reference_fallback_or_verification_wall_ms',0),
                visible_tokens=len(d['output_ids']),executed_forwards=d['executed_forwards'])
            item['total_accounted_d2h_bytes']=item['raw_logit_d2h_bytes']+item['compact_d2h_bytes']
            if item['executed_forwards']!=32:raise ValueError('Pass count changed')
            samples.append(item)
        metrics={k:st.mean(r[k] for r in samples) for k in samples[0]}
        rounds.append(dict(round=cell['round'],condition=label,**metrics))
        for k in samples[0]:all_metrics.setdefault(label,{}).setdefault(k,[]).extend(r[k] for r in samples)
    conditions={label:dict(actions=response_counts[label],action_descriptive={k:stats(v) for k,v in metrics.items()},
        round_means={k:stats([r[k] for r in rounds if r['condition']==label]) for k in metrics}) for label,metrics in all_metrics.items()}
    contrasts={}
    for title,before,after in [('canvas_only','primary64','primary-selected'),('sampler_only','cpu-selected','cuda-selected'),
                              ('combined','primary64','cuda-selected'),('callback_overhead','cpu-selected','observer-selected')]:
        b={r['round']:r for r in rounds if r['condition']==before};c={r['round']:r for r in rounds if r['condition']==after}
        if len(b)!=6 or b.keys()!=c.keys():raise ValueError('Incomplete paired rounds')
        data={metric:[b[r][metric]-c[r][metric] for r in b] for metric in ['generation_ms','http_ms','process_cpu_ms']}
        contrasts[title]=dict(before=before,after=after,paired_round_reduction={})
        for metric,values in data.items():
            mean=st.mean(values);half=2.570581835636305*st.stdev(values)/math.sqrt(6)
            contrasts[title]['paired_round_reduction'][metric]=dict(**stats(values),t_interval_95_descriptive=[mean-half,mean+half])
        contrasts[title]['ratio_of_grand_mean_generation']=conditions[before]['round_means']['generation_ms']['mean']/conditions[after]['round_means']['generation_ms']['mean']
    paced=[]
    for cell in read(paths['paced']/'status.json')['completed']:
        key=f"r{cell['round']:02d}-"+cell['label'];root=paths['paced']/key/'requests';summary=read(root/'summary.json');window=read(root/'measurement.json')
        replies=[json.loads(line) for line in (root/'responses.jsonl').read_text().splitlines()]
        ledger=[json.loads(line) for line in (root/'arrivals.jsonl').read_text().splitlines()]
        for name in ['summary.json','measurement.json','responses.jsonl','arrivals.jsonl','llm.csv']:files['paced/'+key+'/'+name]=sha(root/name)
        elapsed=(int(window['end_qpc_ticks'])-int(window['start_qpc_ticks']))/window['qpc_frequency']
        if len(ledger)!=96 or summary['actions']+summary['skipped_arrivals']!=96:raise ValueError('Offered counts differ')
        if abs(summary['elapsed_seconds']-elapsed)>1e-8:raise ValueError('Elapsed paced window differs')
        paced.append(dict(round=cell['round'],condition=cell['label'],offered=len(ledger),**summary))
    paced_summary={}
    for label in ('primary64','cuda-selected'):
        cells=[r for r in paced if r['condition']==label]
        keys=('achieved_apm','valid_on_time_apm','skipped_arrivals','deadline_misses','actions')
        # summary schema is checked explicitly when exporting after measurements.
        paced_summary[label]={k:stats([r[k] for r in cells]) for k in keys}
    blind={};quality_cases=[];blind_rows={}
    for name in ('qwen','dream64','dream-selected-cpu','dream-selected-cuda'):
        file=paths['blind']/name/'responses.json';rows=read(file);files['blind/'+name]=sha(file);blind_rows[name]=rows
        measured=score(rows);record=next(r for r in read(paths['blind']/'status.json')['completed'] if r['condition']==name)
        for k in measured:
            if k!='length_limited' and record[k]!=measured[k]:raise ValueError('Blind aggregate does not reproduce')
        measured['visible_token_count']=stats([len(output_ids(r['response'],special,eos)) for r in rows])
        measured['token_count_scope']='Native output IDs before first EOS, excluding tokenizer special IDs. Qwen terminal generation counts remain distinct.'
        measured['target_95_percent_met']=measured['valid']/measured['states']>=.95
        measured['numerical_repeat_only']=name=='dream-selected-cuda';blind[name]=measured
        for row in rows:
            quality_cases.append(dict(condition=name,case_id=row['case_id'],content=row['response']['content'],evaluation=row['evaluation'],
                canvas_sha256=digest(row['response']['diffusion']['canvas_ids']) if name!='qwen' else None,
                visible_ids=output_ids(row['response'],special,eos)))
    acceptance=(blind['dream-selected-cpu']['eos_terminated']==96 and blind['dream-selected-cpu']['structurally_finished']==96 and
        all(blind['dream-selected-cpu'][k]>=blind['dream64'][k] for k in ('valid','contract_complete')))
    qualification={}
    for gate in ('qualification64','qualification_selected','step_qualification'):
        status=read(paths[gate]/'status.json');cfg=read(paths[gate]/'config.json')
        qualification[gate]=dict(completed=status['completed'],positions=cfg['positions'],steps=cfg.get('steps'),supported_steps=cfg.get('supported_steps'))
    result=dict(schema_version=1,study='Static Dream canvas and targeted compact CUDA prediction; standalone only',
        source=timing_cfg['source'],hardware=timing_cfg['gpu'],environment=timing_cfg['environment'],
        stage_source_revisions={g:read(paths[g]/'config.json')['source']['git_revision'] for g in gates},
        measurement_amendment=read(Path(study['measurement_amendment'])) if 'measurement_amendment' in study else None,
        reference_settings=reference['settings'],reference_runtime_and_model_sha256=reference['bindings'],
        design=dict(static_positions=32,reference_passes=32,pass_count_optimized=False,supported_steps=selection['supported_steps'],
            step_change_boundary='between-requests',ordinary_rounds=6,timed_states_per_cell=6,offered_apm=48,deadline_ms=5000,
            paced_repetitions=3,paced_arrival_window_seconds=120,blind_independent_states=96,
            inference_scope='Conditional FP64 guard plus actual-logit and full-canvas numerical checks; no universal probability bound'),
        qualification=qualification,cuda_unit=read(paths['cuda_unit']),guard_unit=read(paths['guard_unit']),
        coarse_nvml_context=dict(observed_ranges={k:[min(v),max(v)] for k,v in telemetry.items()},
            scope='Whole server lifetime including load/warmup/ordinary requests; local timestamps, not per-request QPC or GPU activity alignment. No inference duty/bandwidth/energy claim.'),
        development=dict(equal_pass_candidates=development,casewise_changes_64_to_32=differences(dev_rows[64],dev_rows[32]),
            scope='Already inspected development data; candidate selected before new blind evaluation. Historical joint-pass search retained separately; pass count not optimized in this continuation.'),
        ordinary=dict(conditions=conditions,paired_contrasts=contrasts,rounds=rounds,
            uncertainty_scope='Six paired round means; t intervals are descriptive repeated-run variation on six fixed known states. No independent-state quality inference or robust tail guarantee.'),
        paced=dict(conditions=paced_summary,rounds=paced,scope='Actually offered 48 APM; busy arrivals skipped, one outstanding request, completed drain included. Known calibration states; no game.'),
        blind=dict(conditions=blind,casewise_changes=differences(blind_rows['dream64'],blind_rows['dream-selected-cpu']),deployment_quality_accepted=acceptance,
            scope='New state pairs on the same inspected controlled task, not general language quality; GPU condition is numerical repeat only.'),
        hashes=files,paper_ready=False,game_or_renderer_scheduling_measured=False)
    a.output_dir.mkdir(parents=True,exist_ok=False)
    for name,value in [('dream-optimization.json',result),('blind-cases.json',quality_cases)]:
        (a.output_dir/name).write_text(json.dumps(value,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
    with (a.output_dir/'ordinary-rounds.csv').open('w',encoding='utf-8',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rounds[0]));writer.writeheader();writer.writerows(rounds)
    print(json.dumps(dict(success=True,ordinary_actions=sum(response_counts.values()),blind_deployment_quality_accepted=acceptance)))


if __name__=='__main__':main()
