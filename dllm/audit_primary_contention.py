"""Independent retained-row/QPC/reference audit; run after ordinary batch exits."""
import csv
import argparse
import json
import os
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
STORAGE=Path(os.environ.get('LEGO_STORAGE_ROOT',ROOT/'local'))
from profile_dllm import atomic_json
from primary_pair import read,bindings
from native_backend import sha
from response_contract import evaluate_response

def require(value,message):
    if not value:raise ValueError(message)

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('batch',nargs='?',type=Path)
    p.add_argument('--selection-manifest',type=Path);p.add_argument('--partial',action='store_true');p.add_argument('--output',type=Path)
    p.add_argument('--manifest',type=Path,help='Archived manifest with the exact frozen plan digest; useful after primary activation changes')
    a=p.parse_args()
    if not a.batch and not a.selection_manifest:p.error('Provide BATCH or --selection-manifest')
    batches={}
    def load_batch(directory):
        directory=Path(directory).resolve()
        if directory not in batches:batches[directory]={'root':directory,'state':read(directory/'status.json'),'config':read(directory/'config.json')}
        return batches[directory]
    if a.selection_manifest:
        selection=read(a.selection_manifest)
        configured=[(r['round'],load_batch(r['batch_dir'])) for r in selection['rounds']]
    else:
        selection=None;batch=load_batch(a.batch)
        configured=[(r,batch) for r in sorted({c['round'] for c in batch['config']['plan']['cells']})]
    require(configured and len({r for r,b in configured})==len(configured),'Selection must name each logical round once')
    root=configured[0][1]['root'];config=configured[0][1]['config'];plan=config['plan'];partial=a.partial
    destination=a.output.resolve() if a.output else root/('independent-partial-audit-01.json' if partial else 'independent-audit-01.json')
    require(not destination.exists(),'Preserve earlier audit')
    service_files=['measure_primary_contention.py','measure_http.py','ar_backend.py','native_backend.py','response_contract.py','runtime.py','primary_pair.py','benchmark_native_migration.py','profile_dllm.py']
    for b in batches.values():
        for key in ['manifest_sha256','workload_sha256','seconds','apm','deadline_ms','arrival_offset_seconds','settings','settings_game','game_package_bindings']:
            require(b['config']['plan'][key]==plan[key],'Selected configuration changed: '+key)
        require(all(b['config']['source']['source_sha256'][name]==config['source']['source_sha256'][name] for name in service_files),'Selected service source changed')
        capture=b['config']['plan']['capture_source_sha256'];original=plan['capture_source_sha256']
        changed={name for name in set(capture)|set(original) if capture.get(name)!=original.get(name)}
        allowed={'tools/Run-LegoTrial.ps1','tools/Audit-LegoProfileWindow.mjs','tools/Audit-LegoProfileWindow.test.mjs'}
        declared=selection.get('capture_metadata_continuation_bindings',{}) if selection else {}
        require(not changed or (changed<=allowed and selection and selection.get('allow_capture_metadata_continuation') and
                all(declared.get(name)=={'previous_sha256':original.get(name),'continuation_sha256':capture.get(name)} for name in changed)),
                'Only the explicitly hash-bound capture metadata/audit continuation may differ')
    complete_rounds=[r for r,b in configured if all(any(c['round']==r and c['architecture']==name and c['capture_audit']['eligible'] for c in b['state']['completed']) for name in ['ar','dream','render'])]
    require(complete_rounds and (partial or len(complete_rounds)==len(configured)),'Incomplete matched rounds')
    selected=[c for r,b in configured if r in complete_rounds for c in b['state']['completed'] if c['round']==r]
    require(len(selected)==3*len(complete_rounds) and len({(c['round'],c['architecture']) for c in selected})==len(selected),
            'Selected matched rounds must contain exactly one cell per architecture')
    round_roots={r:b['root'] for r,b in configured}
    manifest_path=a.manifest if a.manifest else Path(plan['manifest']);manifest=read(manifest_path)
    require(sha(manifest_path)==plan['manifest_sha256'],'Frozen manifest changed; supply its archived file explicitly')
    require(bindings(Path(manifest['binary_dir']),Path(manifest['models_root']))==manifest['bindings'],'Model/runtime bytes changed')
    expected={name:{r['case_id']:r['response']['tokens'] if name=='qwen' else r['response']['diffusion']['canvas_ids']
              for r in read(Path(manifest['qualification'])/name/'responses.json')} for name in ['qwen','dream']}
    result={'success':False,'complete_batch':len(complete_rounds)==len(configured),'primary_rounds':complete_rounds,'source_revision':config['source']['git_revision'],
      'source_revisions_by_round':{str(r):b['config']['source']['git_revision'] for r,b in configured},
      'selection_manifest_sha256':sha(a.selection_manifest) if a.selection_manifest else None,
      'cells':{},'scope':'Independent actual row arithmetic, reference IDs/cache, quality and presentation interval consistency; not trace-loss certification or blind quality'}
    offered={}
    for cell in selected:
        block=round_roots[cell['round']]/cell['label'];render=cell['architecture']=='render';trial=block if render else block/'concurrent/trial'
        require(cell['capture_audit']['eligible'] is True,'Capture audit failed')
        native=read(trial/'render/measurement.json');meta=read(trial/'experiment.json')
        focus_end=int(native['end_qpc_ticks']) if render else int(read(trial/'llm/external/measurement.json')['end_qpc_ticks'])
        relevant_losses=[t for t in native['focus_loss_qpc_ticks'] if int(t)<=focus_end]
        require(native['complete'] and native['focus_gate_satisfied'] and not relevant_losses,'Native focus/window failed')
        require(not meta['nsight_binary'],'Ordinary batch contains profiler')
        groups={}
        for row in csv.DictReader((trial/'frames-raw.csv').open(encoding='utf-8-sig',newline='')):
            if int(row['ProcessID'])==int(meta['game_process_id']):groups.setdefault(row['SwapChainAddress'],[]).append(row)
        require(groups,'Missing actual PID frames')
        discrepancies=[];duplicates=0;streamcounts=[]
        for rows in groups.values():
            rows.sort(key=lambda r:int(r['QPCTime']));streamcounts.append(len(rows))
            for previous,current in zip(rows,rows[1:]):
                delta=(int(current['QPCTime'])-int(previous['QPCTime']))*1000/native['qpc_frequency']
                duplicates+=int(delta<=0)
                reported=float(current.get('msBetweenPresents',current.get('MsBetweenPresents','nan')))
                discrepancies.append(abs(delta-reported))
        # This is a consistency check of saved intervals, not proof ETW lost no
        # events. Retain all discrepancies before deciding their significance.
        from datetime import datetime
        startup=(datetime.fromisoformat(native['start_utc'].replace('Z','+00:00'))-datetime.fromisoformat(meta['start_utc'].replace('Z','+00:00'))).total_seconds()
        rowaudit={'actual_pid_frame_stream_rows':streamcounts,'nonincreasing_qpc_pairs':duplicates,
                  'launch_to_native_origin_seconds':startup,'actors_at_native_end':native.get('actor_count_at_write'),'pawns_at_native_end':native.get('pawn_count_at_write'),
                  'unused_tail_native_focus_losses':len(native['focus_loss_qpc_ticks'])-len(relevant_losses),
                  'maximum_qpc_vs_reported_interval_disagreement_ms':max(discrepancies,default=None)}
        require(duplicates==0,'Nonincreasing same-stream presentation timestamps')
        rowaudit['model_runs']={}
        if not render:
            name='qwen' if cell['architecture']=='ar' else 'dream'
            server=read(block/'server/server-launch.json');exe='llama-server.exe' if name=='qwen' else 'lego-diffusion-worker.exe'
            expected_executable=(manifest['optimization']['worker_sha256'] if name=='dream' and manifest['settings']['diffusion'].get('confidence_backend')=='cuda-f64' else manifest['bindings']['files'][exe])
            require(server['model_weight_sha256']==manifest['bindings']['models'][name] and server['executable_sha256']==expected_executable,'Wrong runtime/model binding')
            if name=='dream':
                actual=server['configuration'];desired=manifest['settings']['diffusion']
                require((actual['tokens'],actual['steps'],actual.get('confidence_backend','cpu'))==(desired['positions'],desired['steps'],desired.get('confidence_backend','cpu')),'Dream budget/confidence backend changed')
            for tag,directory in [('model-only',block/'model-only'),('concurrent',trial/'llm/external')]:
                rows=list(csv.DictReader((directory/'llm.csv').open(encoding='utf-8-sig',newline='')))
                replies=[json.loads(x) for x in (directory/'responses.jsonl').read_text().splitlines()]
                ledger=[json.loads(x) for x in (directory/'arrivals.jsonl').read_text().splitlines()]
                cfg=read(directory/'config.json');summary=read(directory/'summary.json');window=read(directory/'measurement.json')
                require(len(rows)==len(replies)==summary['actions'],'Reply/CSV count differs')
                require(len(ledger)==96 and [x['arrival'] for x in ledger]==list(range(96)),'Offered ledger differs')
                require(summary['actions']+summary['skipped_arrivals']==96,'Offered accounting differs')
                frequency=window['qpc_frequency'];origin=int(window['start_qpc_ticks'])
                cases={x['case_id']:x for x in cfg['request_plan']};valid=complete=late=valid_on_time=0
                require(cfg['source']['dirty'] is False and cfg['warmup_actions']==1,'Source/warmup changed')
                for row,reply in zip(rows,replies):
                    require(row['case_id']==reply['case_id'],'Response/CSV case differs')
                    response=reply['response'];ids=response['tokens'] if name=='qwen' else response['diffusion']['canvas_ids']
                    require(ids==expected[name][reply['case_id']],'Output IDs differ')
                    if name=='qwen':require(response['timings']['cache_n']==0,'Cross-request AR cache reused')
                    scheduled=origin+reply['arrival']*60*frequency//48;dispatch=int(row['dispatch_qpc_ticks']);end=int(row['completion_qpc_ticks'])
                    require(int(row['scheduled_qpc_ticks'])==scheduled and scheduled<=dispatch<=end,'QPC chronology differs')
                    for key,value in [('latency_ms',(end-scheduled)*1000/frequency),('service_ms',(end-dispatch)*1000/frequency),('arrival_lateness_ms',(dispatch-scheduled)*1000/frequency)]:
                        require(abs(float(row[key])-value)<1e-6,'QPC arithmetic differs: '+key)
                    evaluation=evaluate_response(response,cases[row['case_id']]['expected_action'],cfg['workload_contract'])
                    require(evaluation==reply['evaluation'],'Saved quality evaluation differs')
                    missed=(end-scheduled)*1000/frequency>5000
                    valid+=int(evaluation['valid']);complete+=int(evaluation['complete']);late+=int(missed);valid_on_time+=int(evaluation['valid'] and not missed)
                require((valid,complete,late)==(summary['valid_responses'],summary['complete_responses'],summary['deadline_misses']),'Summary quality/deadline counts differ')
                seconds=(int(window['end_qpc_ticks'])-origin)/frequency
                require(abs(summary['valid_on_time_apm']-60*valid_on_time/seconds)<1e-8,'Useful APM differs')
                require(int(window['end_qpc_ticks'])==max(origin+120*frequency,max(int(r['completion_qpc_ticks']) for r in rows)),'Drain endpoint differs')
                offered[(cell['round'],cell['architecture'],tag)]=[r['case_id'] for r in ledger]
                rowaudit['model_runs'][tag]={'responses':len(rows),'reference_ids_exact':True,'cold_ar_cache_verified':name=='qwen','qpc_arithmetic_exact':True,'quality_counts_recomputed':True,'valid_on_time':valid_on_time,'all_cases_observed':summary['all_workload_cases_observed']}
        result['cells'][cell['label']]=rowaudit
    for round in complete_rounds:
        ledgers=[offered[(round,architecture,tag)] for architecture in ['ar','dream'] for tag in ['model-only','concurrent']]
        require(all(x==ledgers[0] for x in ledgers),'Cross-condition offered cases differ')
    result.update(success=True,all_selected_round_offered_ledgers_equal=True)
    atomic_json(destination,result);print(json.dumps(result,indent=2))

if __name__=='__main__':main()
