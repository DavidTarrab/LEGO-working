// Matched ordinary rounds only. Run after captures have stopped; keep raw data private.
import fs from 'node:fs';
import path from 'node:path';
import crypto from 'node:crypto';
import {fileURLToPath,pathToFileURL} from 'node:url';
const source=path.resolve(path.dirname(fileURLToPath(import.meta.url)),'..');
const {parseCsv,loadFrames}=await import(pathToFileURL(path.join(source,'tools/Analyze-ConcurrentRun.mjs')));
const {selectMeasurement}=await import(pathToFileURL(path.join(source,'tools/Select-LegoMeasurement.mjs')));
const read=p=>JSON.parse(fs.readFileSync(p,'utf8').replace(/^\uFEFF/,''));
const option=name=>{const i=process.argv.indexOf(name);if(i<0)return null;if(!process.argv[i+1]||process.argv[i+1].startsWith('--'))throw new Error('Missing '+name+' value');return process.argv[i+1];};
const partial=process.argv.includes('--partial'),selectionFile=option('--selection-manifest');
if(!selectionFile&&(!process.argv[2]||process.argv[2].startsWith('--')))throw new Error('Usage: summarize_primary_contention.mjs BATCH [--partial] [--output-dir NEW_DIR], or --selection-manifest FROZEN_JSON --output-dir NEW_DIR');
const selection=selectionFile?read(selectionFile):null,batches=new Map();
function batchData(directory){directory=path.resolve(directory);if(!batches.has(directory))batches.set(directory,{directory,status:read(path.join(directory,'status.json')),config:read(path.join(directory,'config.json'))});return batches.get(directory);}
const configured=selection?selection.rounds.map(r=>({round:r.round,batch:batchData(r.batch_dir)})):
  [...new Set(batchData(process.argv[2]).config.plan.cells.map(c=>c.round))].map(round=>({round,batch:batchData(process.argv[2])}));
if(!configured.length||new Set(configured.map(r=>r.round)).size!==configured.length)throw new Error('Selection must name each logical round once');
const config=configured[0].batch.config;
const serviceFiles=['measure_primary_contention.py','measure_http.py','ar_backend.py','native_backend.py','response_contract.py','runtime.py','primary_pair.py','benchmark_native_migration.py','profile_dllm.py'];
for(const b of batches.values()){
  for(const key of ['manifest_sha256','workload_sha256','seconds','apm','deadline_ms','arrival_offset_seconds','settings','settings_game','game_package_bindings'])
    if(JSON.stringify(b.config.plan[key])!==JSON.stringify(config.plan[key]))throw new Error('Selected rounds changed frozen configuration: '+key);
  for(const file of serviceFiles)if(b.config.source.source_sha256[file]!==config.source.source_sha256[file])throw new Error('Selected rounds changed service source: '+file);
  const capture=b.config.plan.capture_source_sha256,original=config.plan.capture_source_sha256;
  const changed=[...new Set([...Object.keys(capture),...Object.keys(original)])].filter(key=>capture[key]!==original[key]);
  const allowed=new Set(['tools/Run-LegoTrial.ps1','tools/Audit-LegoProfileWindow.mjs','tools/Audit-LegoProfileWindow.test.mjs']);
  const declared=selection?.capture_metadata_continuation_bindings??{};
  if(changed.length&&!(selection?.allow_capture_metadata_continuation&&changed.every(key=>allowed.has(key)&&
      declared[key]?.previous_sha256===(original[key]??null)&&declared[key]?.continuation_sha256===(capture[key]??null))))
    throw new Error('Only the explicitly hash-bound capture metadata/audit continuation may differ');
}
const completeRounds=configured.filter(r=>['ar','dream','render'].every(name=>r.batch.status.completed.some(c=>c.round===r.round&&c.architecture===name&&c.capture_audit.eligible))).map(r=>r.round);
if(!partial&&completeRounds.length!==configured.length)throw new Error('Selected matched rounds are incomplete; use --partial for an explicit interim analysis');
if(!completeRounds.length)throw new Error('No complete matched round');
const roundSource=new Map(configured.map(r=>[r.round,r.batch]));
const selected=configured.filter(r=>completeRounds.includes(r.round)).flatMap(r=>r.batch.status.completed.filter(c=>c.round===r.round).map(c=>({...c,batch_directory:r.batch.directory})));
if(selected.length!==3*completeRounds.length||new Set(selected.map(c=>`${c.round}:${c.architecture}`)).size!==selected.length)
  throw new Error('Selected matched rounds must contain exactly one cell per architecture');
const out=path.resolve(option('--output-dir')??path.join(configured[0].batch.directory,partial?'partial-phase-analysis-01':'phase-analysis-01'));fs.mkdirSync(out);
fs.copyFileSync(fileURLToPath(import.meta.url),path.join(out,'analyzer-source.mjs'),fs.constants.COPYFILE_EXCL);
function stats(values){values=values.filter(x=>x!==null&&x!==undefined&&x!=='').map(Number).filter(Number.isFinite).sort((a,b)=>a-b);if(!values.length)return null;const mean=values.reduce((a,b)=>a+b,0)/values.length;return {n:values.length,mean,p50:values[Math.ceil(.5*values.length)-1],p95:values[Math.ceil(.95*values.length)-1],p99:values[Math.ceil(.99*values.length)-1],max:values.at(-1),sd_sample:values.length>1?Math.sqrt(values.reduce((s,x)=>s+(x-mean)**2,0)/(values.length-1)):null};}
const quote=v=>'"'+String(v??'').replaceAll('"','""')+'"';
function frames(trial,window,label){
  const meta=read(path.join(trial,'experiment.json'));if(meta.nsight_binary)throw new Error('Profiler cannot be ordinary performance');
  const issues=[],raw=parseCsv(fs.readFileSync(path.join(trial,'frames-raw.csv'),'utf8'),e=>issues.push(e));if(issues.length)throw new Error('Malformed frame CSV');
  const selected=selectMeasurement(raw,window,{processId:meta.game_process_id,maxBoundaryGapSeconds:.25});
  const headers=Object.keys(selected.rows[0]),file=path.join(out,label+'.csv');
  fs.writeFileSync(file,[headers.map(quote).join(','),...selected.rows.map(row=>headers.map(k=>quote(row[k])).join(','))].join('\n')+'\n',{flag:'wx'});
  fs.writeFileSync(file.replace(/\.csv$/,'.window.json'),JSON.stringify(selected.metadata,null,2)+'\n',{flag:'wx'});
  const warnings=[],result=loadFrames(file,{pid:String(meta.game_process_id),fps:60},warnings);if(!result)throw new Error('Missing selected stream');
  return {metrics:result.metrics,selection:selected.metadata,warnings,intervals_ms:result.rows.map(r=>r.ms)};
}
function slice(window,offsetSeconds,seconds){
  const f=BigInt(window.qpc_frequency),start=BigInt(window.start_qpc_ticks)+BigInt(Math.round(offsetSeconds*Number(f)));
  const end=start+BigInt(Math.round(seconds*Number(f)));
  if(end>BigInt(window.end_qpc_ticks))throw new Error('Derived slice exceeds genuine native window');
  return {...window,start_qpc_ticks:String(start),end_qpc_ticks:String(end),start_utc:new Date(Date.parse(window.start_utc)+offsetSeconds*1000).toISOString(),scope:'Derived scene-phase slice; genuine native original preserved'};
}
const jsonl=p=>fs.readFileSync(p,'utf8').trim().split('\n').map(x=>JSON.parse(x));
function model(directory){
  const rows=parseCsv(fs.readFileSync(path.join(directory,'llm.csv'),'utf8'));
  const summary=read(path.join(directory,'summary.json')),cfg=read(path.join(directory,'config.json'));
  const ledger=jsonl(path.join(directory,'arrivals.jsonl'));
  if(summary.success!==true||rows.length!==summary.actions||ledger.length!==summary.offered_arrivals||summary.actions+summary.skipped_arrivals!==summary.offered_arrivals)throw new Error('Incomplete request accounting');
  if(cfg.source.dirty!==false||cfg.deadline_ms!==5000||cfg.requested_apm!==48||cfg.seconds!==120)throw new Error('Unexpected request protocol');
  for(let i=0;i<ledger.length;i++)if(ledger[i].arrival!==i)throw new Error('Arrival sequence changed');
  const by_case={};for(const id of new Set(rows.map(r=>r.case_id)))by_case[id]=stats(rows.filter(r=>r.case_id===id).map(r=>r.service_ms));
  return {summary,latency_ms:stats(rows.map(r=>r.latency_ms)),service_ms:stats(rows.map(r=>r.service_ms)),arrival_lateness_ms:stats(rows.map(r=>r.arrival_lateness_ms)),output_tokens:stats(rows.map(r=>r.generated_tokens)),case_service_ms:by_case,offered_cases:ledger.map(r=>r.case_id),completed_cases:rows.map(r=>r.case_id),rows};
}
function gpu(file,window,offset){
  const start=Date.parse(window.start_utc),seconds=Number(BigInt(window.end_qpc_ticks)-BigInt(window.start_qpc_ticks))/window.qpc_frequency;
  const rows=parseCsv(fs.readFileSync(file,'utf8')).map(r=>({...r,t:Date.parse(r.timestamp.replaceAll('/','-').replace(' ','T')+offset)})).filter(r=>r.index==='0'&&r.t>=start&&r.t<=start+seconds*1000);
  if(rows.length<2||rows[0].t-start>500||start+seconds*1000-rows.at(-1).t>500)throw new Error('NVML interval lacks boundary coverage');
  return Object.fromEntries(['utilization.gpu [%]','memory.used [MiB]','power.draw [W]','clocks.sm [MHz]','clocks.mem [MHz]','temperature.gpu [C]'].map(k=>[k,stats(rows.map(r=>r[k]))]));
}
const auxiliary=[...batches.values()].flatMap(b=>b.status.completed.filter(c=>!selected.some(s=>s.batch_directory===b.directory&&s.label===c.label)).map(c=>path.basename(b.directory)+'/'+c.label));
const result={scope:'Complete selected matched rounds only; ordinary unrestricted repetitions on known calibration states, not renderer admission or blind/equal-quality performance',
  complete_batch:completeRounds.length===configured.length,primary_rounds:completeRounds,incomplete_round_auxiliary_cells:auxiliary,source:config.source,plan:config.plan,
  source_revisions_by_round:Object.fromEntries(configured.map(r=>[r.round,r.batch.config.source.git_revision])),
  original_batch_success:Object.fromEntries([...batches.values()].map(b=>[path.basename(b.directory),b.status.success])),
  selection_manifest_sha256:selectionFile?crypto.createHash('sha256').update(fs.readFileSync(selectionFile)).digest('hex'):null,
  conditions:{},pooled:{},render_controls:{}};
for(const cell of selected){
  const block=path.join(cell.batch_directory,cell.label);if(!cell.capture_audit.eligible)throw new Error('Ineligible cell');
  if(cell.architecture==='render'){
    const win=read(path.join(block,'render/measurement.json'));
    result.render_controls[cell.label]={audit:cell.capture_audit,full_window:frames(block,win,cell.label+'-whole'),gpu:gpu(path.join(block,'gpu.csv'),win,read(path.join(block,'experiment.json')).gpu_utc_offset)};
    continue;
  }
  const trial=path.join(block,'concurrent/trial'),native=read(path.join(trial,'render/measurement.json')),win=read(path.join(trial,'llm/external/measurement.json'));
  const seconds=Number(BigInt(win.end_qpc_ticks)-BigInt(win.start_qpc_ticks))/win.qpc_frequency,offset=Number(BigInt(win.start_qpc_ticks)-BigInt(native.start_qpc_ticks))/win.qpc_frequency;
  if(offset!==15)throw new Error('Unexpected arrival phase');
  const control=path.join(roundSource.get(cell.round).directory,`r${String(cell.round).padStart(2,'0')}-render`),controlWindow=read(path.join(control,'render/measurement.json'));
  const baseline=model(path.join(block,'model-only')),concurrent=model(path.join(trial,'llm/external'));
  if(JSON.stringify(baseline.offered_cases)!==JSON.stringify(concurrent.offered_cases))throw new Error('Model-only/concurrent offered cases differ');
  const missingCases=[...new Set(concurrent.completed_cases.filter(id=>!baseline.case_service_ms[id]))];
  const reweighted=missingCases.length?null:concurrent.completed_cases.map(id=>baseline.case_service_ms[id].mean);
  const responseAudits=read(path.join(block,'response-audits.json'));if(!responseAudits.model_only.success||!responseAudits.concurrent.success)throw new Error('Response IDs/cache audit failed');
  const meta=read(path.join(trial,'experiment.json'));
  result.conditions[cell.label]={round:cell.round,architecture:cell.architecture,model_only:baseline,concurrent,case_mix_matched_baseline_service_ms:reweighted?stats(reweighted):null,
    case_adjustment_missing_standalone_cases:missingCases,
    service_inflation_case_mix_matched:reweighted?concurrent.service_ms.mean/stats(reweighted).mean:null,active_seconds_including_drain:seconds,
    active:frames(trial,win,cell.label+'-active'),phase_matched_control:frames(control,slice(controlWindow,15,seconds),cell.label+'-control'),
    resident_idle:frames(trial,slice(native,0,15),cell.label+'-resident-idle'),idle_phase_control:frames(control,slice(controlWindow,0,15),cell.label+'-idle-control'),
    gpu_active:gpu(path.join(trial,'gpu.csv'),win,meta.gpu_utc_offset),gpu_idle:gpu(path.join(trial,'gpu.csv'),slice(native,0,15),meta.gpu_utc_offset),
    capture_audit:cell.capture_audit,response_audits:responseAudits};
}
for(const round of completeRounds){
  const prefix=`r${String(round).padStart(2,'0')}-`;
  if(JSON.stringify(result.conditions[prefix+'ar'].concurrent.offered_cases)!==JSON.stringify(result.conditions[prefix+'dream'].concurrent.offered_cases))throw new Error('AR/Dream offered ledger differs');
}
for(const architecture of ['ar','dream']){
  const c=Object.values(result.conditions).filter(x=>x.architecture===architecture);
  const totalSeconds=c.reduce((s,x)=>s+x.concurrent.summary.elapsed_seconds,0),totalOffered=c.reduce((s,x)=>s+x.concurrent.summary.offered_arrivals,0);
  const rows=c.flatMap(x=>x.concurrent.rows),intervals=c.flatMap(x=>x.active.intervals_ms),controls=c.flatMap(x=>x.phase_matched_control.intervals_ms);
  const validOnTime=rows.filter(r=>r.response_valid==='True'&&r.deadline_missed==='False').length;
  result.pooled[architecture]={requests:rows.length,offered:totalOffered,skipped:totalOffered-rows.length,deadline_misses:rows.filter(r=>r.deadline_missed==='True').length,
    elapsed_seconds:totalSeconds,completed_apm:60*rows.length/totalSeconds,valid_on_time_apm:60*validOnTime/totalSeconds,
    valid_on_time_offered_fraction:validOnTime/totalOffered,service_ms:stats(rows.map(r=>r.service_ms)),latency_ms:stats(rows.map(r=>r.latency_ms)),
    frame_ms_pooled:stats(intervals),phase_control_frame_ms_pooled:stats(controls),
    frames_over_25_ms:intervals.filter(x=>x>25).length,frames_over_33_333_ms:intervals.filter(x=>x>1000/30).length,
    run_mean_service_ms:stats(c.map(x=>x.concurrent.service_ms.mean)),run_case_adjusted_inflation:stats(c.map(x=>x.service_inflation_case_mix_matched)),
    run_p99_frame_ms:stats(c.map(x=>x.active.metrics.interval_ms.p99)),
    interpretation:'Pooled distributions use actual observations; run p99 variation is separately labeled, never substituted for a pooled percentile.'};
}
fs.writeFileSync(path.join(out,'summary-private.json'),JSON.stringify(result,null,2)+'\n',{flag:'wx'});
console.log(JSON.stringify(result.pooled,null,2));
