"""Independent retained-row audit of budget, compact predictions and actual APM."""
import argparse
import csv
import json
from pathlib import Path

from dream_compact_backend import verify_build
from native_backend import sha
from primary_pair import read,bindings
from profile_dllm import atomic_json
from qualify_dense_pair import check_sampler
from response_contract import load_workload,evaluate_response

def require(value,message):
    if not value:raise ValueError(message)

def frozen_inputs(study):
    """Bind saved results to frozen inputs, including declared client amendments."""
    manifest_digest=sha(Path(study['reference_manifest']));worker_digest=sha(Path(study['binary']))
    selection=read(Path(study['selection']))
    require(selection['compact_worker_sha256']==worker_digest,'Frozen selected worker differs')
    for key,field in [('qualification_selected','qualification_sha256'),('step_qualification','step_qualification_sha256')]:
        require(selection[field]==sha(Path(study[key])/'status.json'),'Frozen numerical gate changed')
    configs={key:read(Path(study[key])/'config.json') for key in ('qualification64','qualification_selected','step_qualification','timing','paced','blind')}
    for config in configs.values():
        require(config['manifest_sha256']==manifest_digest and config['worker_sha256']==worker_digest,'Stage runtime binding differs')
        require(config['source']['dirty'] is False,'Stage source was dirty')
        require(config['environment'].get('GGML_CUDA_DISABLE_GRAPHS') in (None,'','0'),'Ordinary stage disabled CUDA graphs')
    calibration_digest=sha(Path(study['workloads'][0]));blind_digest=sha(Path(study['workloads'][2]))
    for key in ('qualification64','step_qualification','timing','paced'):
        require(configs[key]['workload_sha256']==calibration_digest,'Frozen calibration workload changed')
    require(configs['blind']['workload_sha256']==blind_digest and configs['blind']['selection_sha256']==sha(Path(study['selection'])),'Blind workload or selection changed')
    step=configs['step_qualification'];selected=selection['selected']
    require((step['positions'],step['default_steps'],step['supported_steps'])==(selected['positions'],selected['steps'],selection['supported_steps']),'Mixed-pass gate differs from selection')
    revisions={key:cfg['source']['git_revision'] for key,cfg in configs.items()}
    if len(set(revisions.values()))>1:require('measurement_amendment' in study,'Different source revisions need an explicit measurement amendment')
    if 'measurement_amendment' in study:
        file=Path(study['measurement_amendment']);require(sha(file)==study['measurement_amendment_sha256'],'Measurement amendment changed')
        amendment=read(file)
        require(configs['paced']['source']['source_sha256']['measure_http.py']==amendment['planned_measure_http_sha256'],'Corrected paced client differs from declared amendment')
        require(all(configs[key]['source']['source_sha256']['measure_http.py']==amendment['old_measure_http_sha256'] for key in ('timing','blind')),'Original study client differs from preserved amendment reference')
    return revisions

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--study',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    require(not a.output.exists(),'Preserve previous audit')
    study=read(a.study);revisions=frozen_inputs(study);manifest=read(Path(study['reference_manifest']));binary=Path(study['binary']);verify_build(binary,manifest)
    require(bindings(Path(manifest['binary_dir']),Path(manifest['models_root']))==manifest['bindings'],'Primary models/runtime changed')
    cases={};contracts={}
    for path in study['workloads']:
        workload,_=load_workload(Path(path))
        for c in workload['cases']:cases[c['id']]=c;contracts[c['id']]=workload['contract']
    counts={};probes_checked=0
    def check_rows(rows,label):
        for row in rows:
            case=cases[row['case_id']];evaluation=evaluate_response(row['response'],case['expected_action'],contracts[row['case_id']])
            require(evaluation==row['evaluation'],'Saved quality evaluation differs: '+label)
        counts[label]=counts.get(label,0)+len(rows)
    step_gate=Path(study['step_qualification']);require(read(step_gate/'status.json')['success'] is True,'Adjustable-pass gate incomplete')
    step_config=read(step_gate/'config.json');require(step_config['worker_sha256']==sha(binary),'Adjustable-pass executable differs')
    step_references={}
    for steps,path in step_config['reference_files'].items():
        require(sha(Path(path))==step_config['reference_sha256'][steps],'Pass reference file changed')
        step_references[int(steps)]={r['case_id']:r['response'] for r in read(Path(path))}
    for mode in ('cuda-verify','cuda-f64'):
        rows=read(step_gate/mode/'responses.json');check_rows(rows,'adjustable-passes/'+mode)
        require(len(rows)==len(step_references)*len(next(iter(step_references.values()))),'Mixed-budget request count differs')
        for row in rows:
            d=row['response']['diffusion'];steps=row['steps'];ref=step_references[steps][row['case_id']]
            require((d['requested_tokens'],d['steps_requested'],d['executed_forwards'])==(step_config['positions'],steps,steps),'Mixed request used stale step schedule')
            require(d['transfer_counts']==step_config['schedules'][str(steps)] and all(d[k]==ref['diffusion'][k] for k in ('canvas_ids','output_ids')) and row['response']['content']==ref['content'],'Adjustable passes changed reference outputs')
        if mode=='cuda-f64':require(read(step_gate/mode/'controls.json')['success'] is True,'Adjustable-pass control gate missing')
    qualifications={}
    for key in ('qualification64','qualification_selected'):
        gate=Path(study[key]);require(read(gate/'status.json')['success'] is True,'Incomplete qualification')
        cfg=read(gate/'config.json');require(cfg['worker_sha256']==sha(binary),'Qualification executable differs')
        reference_file=Path(cfg['reference_file']);require(sha(reference_file)==cfg['reference_sha256'],'Original reference rows changed')
        reference={r['case_id']:r['response'] for r in read(reference_file)}
        # Actual CPU path and all three alternatives must match complete canvases.
        baseline=reference
        for mode in ('cpu','cpu-observer','cuda-verify','cuda-f64'):
            rows=read(gate/mode/'responses.json');check_rows(rows,key+'/'+mode)
            require({r['case_id'] for r in rows}==set(baseline),'Qualification cases differ')
            for r in rows:
                ref=baseline[r['case_id']];d=r['response']['diffusion']
                require(all(d[k]==ref['diffusion'][k] for k in ('canvas_ids','output_ids','transfer_counts')) and r['response']['content']==ref['content'],'Qualification output parity differs')
                if mode=='cuda-verify':require(d['compact_prediction']['verified_steps']==cfg['steps'],'Actual-logit verification incomplete')
                if mode.startswith('cuda'):require(d['logical_logit_readback_bytes']==d['compact_prediction']['raw_logit_d2h_bytes'],'Raw fallback readback accounting differs')
            if mode=='cuda-f64':
                require(read(gate/mode/'controls.json')['success'] is True,'Missing control proof')
                for probe in read(gate/mode/'probes.json'):
                    require(check_sampler(probe['response'],gate/mode/'server/probes')['success'],'Independent actual-logit reference failed');probes_checked+=1
        qualifications[key]=baseline
    timing=Path(study['timing']);require(read(timing/'status.json')['success'] is True,'Ordinary timing incomplete');cfg=read(timing/'config.json')
    require(len(cfg['orders'])==6 and len(read(timing/'status.json')['completed'])==36,'Timing matrix incomplete')
    for cell in read(timing/'status.json')['completed']:
        block=timing/f"r{cell['round']:02d}-{cell['label']}";rows=read(block/'responses.json');check_rows(rows,'ordinary-timing')
        require(len(rows)==6,'Wrong timed case count')
        reference=qualifications['qualification64' if cell['positions']==64 and cell['steps']==32 else 'qualification_selected']
        for r in rows:
            require(r['response']['diffusion']['canvas_ids']==reference[r['case_id']]['diffusion']['canvas_ids'],'Timed output IDs differ')
            require(abs(r['http_ms']-(int(r['end_qpc_ticks'])-int(r['start_qpc_ticks']))*1000/r['qpc_frequency'])<1e-6,'Timed QPC arithmetic differs')
            require(r['process_cpu_ms']>=0,'Negative worker CPU time')
    paced=Path(study['paced']);require(read(paced/'status.json')['success'] is True,'Paced matrix incomplete');ledgers={}
    require(len(read(paced/'status.json')['completed'])==6,'Paced pairs incomplete')
    for cell in read(paced/'status.json')['completed']:
        block=paced/f"r{cell['round']:02d}-{cell['label']}"/'requests'
        replies=[json.loads(x) for x in (block/'responses.jsonl').read_text().splitlines()];check_rows(replies,'paced')
        rows=list(csv.DictReader((block/'llm.csv').open(encoding='utf-8-sig',newline='')))
        ledger=[json.loads(x) for x in (block/'arrivals.jsonl').read_text().splitlines()];window=read(block/'measurement.json');summary=read(block/'summary.json')
        require(len(rows)==len(replies)==summary['actions'],'Paced response count differs')
        require(len(ledger)==96 and summary['actions']+summary['skipped_arrivals']==96,'Offered accounting differs')
        ledgers[cell['round'],cell['label']]=[r['case_id'] for r in ledger]
        reference=qualifications['qualification64' if cell['label']=='primary64' else 'qualification_selected'];valid_on_time=late=0
        origin=int(window['start_qpc_ticks']);frequency=window['qpc_frequency']
        for row,reply in zip(rows,replies):
            require(row['case_id']==reply['case_id'],'Paced CSV/reply cases differ')
            require(reply['response']['diffusion']['canvas_ids']==reference[reply['case_id']]['diffusion']['canvas_ids'],'Paced IDs differ')
            scheduled=origin+reply['arrival']*60*frequency//48;dispatch=int(row['dispatch_qpc_ticks']);end=int(row['completion_qpc_ticks'])
            require(int(row['scheduled_qpc_ticks'])==scheduled and scheduled<=dispatch<=end,'Paced chronology differs')
            for key,value in [('service_ms',(end-dispatch)*1000/frequency),('latency_ms',(end-scheduled)*1000/frequency),('arrival_lateness_ms',(dispatch-scheduled)*1000/frequency)]:require(abs(float(row[key])-value)<1e-6,'Paced QPC arithmetic differs')
            missed=(end-scheduled)*1000/frequency>5000;late+=int(missed);valid_on_time+=int(reply['evaluation']['valid'] and not missed)
        require(int(window['end_qpc_ticks'])==max(origin+120*frequency,max(int(r['completion_qpc_ticks']) for r in rows)),'Paced drain endpoint differs')
        elapsed=(int(window['end_qpc_ticks'])-origin)/frequency
        require(summary['deadline_misses']==late and abs(summary['valid_on_time_apm']-60*valid_on_time/elapsed)<1e-8,'Paced useful APM differs')
    for r in range(1,4):require(ledgers[r,'primary64']==ledgers[r,'cuda-selected'],'Paired offered cases differ')
    blind=Path(study['blind']);require(read(blind/'status.json')['success'] is True,'Blind evaluation incomplete')
    cpu={r['case_id']:r['response'] for r in read(blind/'dream-selected-cpu/responses.json')}
    input_ids=read(blind/'qwen/input-ids.json')
    for name in ('qwen','dream64','dream-selected-cpu','dream-selected-cuda'):
        rows=read(blind/name/'responses.json');check_rows(rows,'blind/'+name);require(len(rows)==96,'Wrong blind count')
        require(read(blind/name/'input-ids.json')==input_ids,'Blind input IDs differ')
        for r in rows:
            if name=='qwen':require(r['response']['timings']['cache_n']==0,'Blind AR cache reused')
            if name=='dream-selected-cuda':require(all(r['response']['diffusion'][k]==cpu[r['case_id']]['diffusion'][k] for k in ('canvas_ids','output_ids')) and r['response']['content']==cpu[r['case_id']]['content'],'Blind optimized numerical parity failed')
    atomic_json(a.output,{'success':True,'retained_response_counts':counts,'independent_actual_logit_probes':probes_checked,
        'timing_cells':36,'paced_cells':6,'blind_independent_states_per_system':96,'study_sha256':sha(a.study),
        'reference_runtime_models_rehashed':True,'frozen_input_bindings_checked':True,'source_revisions':revisions,'auditor_sha256':sha(Path(__file__)),
        'paper_ready':False,'scope':'Independent saved quality/IDs/QPC/ledgers/logit probes; no hard bounds, universal probability equivalence or game/scheduler claim'})

if __name__=='__main__':main()
