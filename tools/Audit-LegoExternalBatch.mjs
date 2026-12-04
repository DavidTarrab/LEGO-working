import fs from 'node:fs';
import path from 'node:path';
import {fileURLToPath} from 'node:url';
import {parseCsv} from './Analyze-ConcurrentRun.mjs';

export function evaluateFocus(rows, startMs, endMs, {leadInMs=2000,maxGapMs=1500}={}) {
  if (!Number.isFinite(startMs)||!Number.isFinite(endMs)||endMs<=startMs) throw new Error('Invalid focus window');
  const samples=rows.map(r=>({t:Date.parse(r.time_utc),good:String(r.game_is_foreground).toLowerCase()==='true'&&String(r.game_is_minimized).toLowerCase()==='false'}))
    .filter(r=>Number.isFinite(r.t)&&r.t>=startMs-leadInMs&&r.t<=endMs).sort((a,b)=>a.t-b.t);
  const lead=samples.filter(r=>r.t<startMs), measured=samples.filter(r=>r.t>=startMs);
  const gaps=samples.slice(1).map((r,i)=>r.t-samples[i].t);
  const coverage=samples.length>0 && samples[0].t-(startMs-leadInMs)<=maxGapMs && endMs-samples.at(-1).t<=maxGapMs && gaps.every(g=>g<=maxGapMs);
  const result={lead_in_samples:lead.length,measurement_samples:measured.length,
    bad_lead_in_samples:lead.filter(r=>!r.good).length,bad_measurement_samples:measured.filter(r=>!r.good).length,
    coverage_complete:coverage,max_observed_gap_ms:gaps.length?Math.max(...gaps):null};
  result.eligible=coverage&&lead.length>=2&&measured.length>=2&&samples.every(r=>r.good);
  result.reasons=[];
  if(!coverage||lead.length<2||measured.length<2)result.reasons.push('focus sample coverage insufficient');
  if(result.bad_lead_in_samples)result.reasons.push('foreground/minimized failure during fixed lead-in');
  if(result.bad_measurement_samples)result.reasons.push('foreground/minimized failure during measurement');
  return result;
}

const read=p=>JSON.parse(fs.readFileSync(p,'utf8').replace(/^\uFEFF/,''));
const renderSettings=window=>Object.fromEntries(['map','seed','camera_initial_location','camera_initial_rotation',
  'camera_yaw_degrees_per_second','camera_fov_degrees','screen_percentage','viewport_width','viewport_height','time_of_day_hours_held']
  .filter(k=>window[k]!==undefined).map(k=>[k,window[k]]));
export function auditTrialFocus(trial, {requireNativeGate=false}={}) {
  const window=read(path.join(trial,'llm/external/measurement.json'));
  const game=read(path.join(trial,'render/measurement.json'));
  return auditWindowFocus(trial,window,game,{requireNativeGate});
}

export function auditWindowFocus(trial, window, game, {requireNativeGate=false}={}) {
  const start=Date.parse(window.start_utc);
  const end=start+Number(BigInt(window.end_qpc_ticks)-BigInt(window.start_qpc_ticks))/window.qpc_frequency*1000;
  const focus=evaluateFocus(parseCsv(fs.readFileSync(path.join(trial,'focus.csv'),'utf8')),start,end);
  focus.native_gate_satisfied=game.schema_version>=3&&game.focus_visibility_checked===true&&game.focus_gate_satisfied===true&&game.focus_lead_in_seconds>=2;
  focus.native_focus_loss_count=null;
  if(game.schema_version>=2) {
    // Include the short game-to-client start offset; ignore only the later game tail.
    focus.native_focus_loss_count=(game.focus_loss_qpc_ticks??[]).filter(t=>BigInt(t)>=BigInt(game.start_qpc_ticks)&&BigInt(t)<=BigInt(window.end_qpc_ticks)).length;
    if(focus.native_focus_loss_count)focus.reasons.push('native game tick observed foreground loss before inference drain ended');
  }
  if(requireNativeGate&&!focus.native_gate_satisfied)focus.reasons.push('required native foreground gate missing');
  focus.eligible=focus.reasons.length===0;
  return focus;
}

export function auditBatch(root) {
  root=path.resolve(root);
  const status=read(path.join(root,'status.json'));
  const trials=[];
  for(const item of status.completed??[]) {
    const directory=path.join(root,item.architecture,`concurrent-${String(item.repetition).padStart(2,'0')}`),trial=path.join(directory,'trial');
    const metrics=read(path.join(trial,'analysis/metrics.json')),config=read(path.join(trial,'llm/external/config.json'));
    const summary=read(path.join(trial,'llm/external/summary.json')),window=read(path.join(trial,'llm/external/measurement.json'));
    const game=read(path.join(trial,'render/measurement.json')),frameWindow=read(path.join(trial,'frames.window.json'));
    const focus=auditWindowFocus(trial,window,game,{requireNativeGate:config.require_native_focus_gate===true});
    const baseline=read(path.join(root,item.architecture,'model-only/config.json'));
    const settings=['prompt','prompt_format','workload_sha256','workload_contract','response_evaluator_version','request_plan','tokens','requested_apm','timing_source','latency_origin','model','model_revision','quantization','backend_variant','diffusion_steps','skip_layers','request','warmup_actions'];
    const mismatches=settings.filter(k=>JSON.stringify(config[k])!==JSON.stringify(baseline[k]));
    const stream=metrics.frames?.stream;
    const selectedCoverage=frameWindow.stream_coverage?.find(s=>s.stream===`${stream?.[1]}:${stream?.[2]}`);
    const capture=!!metrics.frames&&window.complete&&game.complete&&window.qpc_frequency===game.qpc_frequency&&
      BigInt(window.start_qpc_ticks)>=BigInt(game.start_qpc_ticks)&&BigInt(window.end_qpc_ticks)<=BigInt(game.end_qpc_ticks)&&
      !!selectedCoverage&&selectedCoverage.start_gap_seconds<=.25&&selectedCoverage.end_gap_seconds<=.25&&frameWindow.malformed_csv_records===0;
    const reasons=[...focus.reasons];
    if(config.source?.dirty!==false)reasons.push('measurement source not recorded clean');
    if(!capture)reasons.push('selected presentation stream/window coverage failed');
    if(mismatches.length)reasons.push(`baseline settings mismatch: ${mismatches.join(', ')}`);
    if(summary.success!==true)reasons.push('request run unsuccessful');
    const offeredAccounting=summary.actions+summary.skipped_arrivals===summary.offered_arrivals;
    if(!offeredAccounting)reasons.push('offered arrival accounting failed');
    if(config.workload_contract&&summary.complete_response_comparison_eligible!==true)reasons.push('incomplete/invalid responses or missing workload cases');
    trials.push({architecture:item.architecture,repetition:item.repetition,source_revision:config.source?.git_revision,
      render_settings:renderSettings(game),
      source_clean:config.source?.dirty===false,capture_complete:capture,focus,baseline_settings_mismatches:mismatches,
      eligible_for_frame_description:capture&&focus.eligible&&summary.success===true&&offeredAccounting,
      eligible_for_matched_comparison:reasons.length===0,exclusion_reasons:reasons,
      descriptive_only:{actions:summary.actions,offered_arrivals:summary.offered_arrivals,skipped_arrivals:summary.skipped_arrivals,
        deadline_misses:summary.deadline_misses,achieved_apm:summary.achieved_apm,
        latency_mean_ms:metrics.llm.latency_ms.mean,presentation_fps:metrics.frames?.average_present_rate_fps,
        frame_p99_ms:metrics.frames?.interval_ms.p99,peak_device_memory_mib:metrics.gpu?.[0]?.memory_used_mib.max}});
  }
  const renderPath=path.join(root,'render-only'),renderWindow=read(path.join(renderPath,'render/measurement.json'));
  const renderFocus=renderWindow.start_utc?auditWindowFocus(renderPath,renderWindow,renderWindow,{requireNativeGate:true}):
    {eligible:false,reasons:['render-only window lacks UTC focus anchor; eligibility unknown']};
  // A valid matched comparison also requires an eligible game-only control.
  for(const trial of trials)if(!renderFocus.eligible) {
    trial.eligible_for_matched_comparison=false;
    trial.exclusion_reasons.push('render-only foreground control not established');
  }
  for(const trial of trials)if(JSON.stringify(trial.render_settings)!==JSON.stringify(renderSettings(renderWindow))) {
    trial.eligible_for_matched_comparison=false;
    trial.exclusion_reasons.push('actual map/camera/render settings differ from rendering control');
  }
  return {schema_version:1,kind:'capture-eligibility-audit',execution_success:status.success===true,paper_ready:false,
    render_only_focus:renderFocus,
    criteria:{focus_lead_in_seconds:2,max_focus_gap_seconds:1.5,presentation_boundary_tolerance_seconds:.25},trials,
    eligible_frame_descriptions:trials.filter(t=>t.eligible_for_frame_description).length,
    eligible_matched_comparisons:trials.filter(t=>t.eligible_for_matched_comparison).length,
    limitations:['Fixed complete windows; no post-hoc trimming to remove focus failures',
      'Focus sampling cannot prove continuous visibility','Short preliminary requests do not establish latency tails or semantic quality']};
}

if(process.argv[1]&&path.resolve(process.argv[1])===fileURLToPath(import.meta.url)){
  try{
    const args=process.argv.slice(2),focusOnly=args[0]==='--focus';
    const [root,output]=focusOnly?args.slice(1):args;
    if(!root||!output)throw new Error('Usage: node tools/Audit-LegoExternalBatch.mjs BATCH NEW_OUTPUT_JSON');
    const result=focusOnly?auditTrialFocus(root,{requireNativeGate:true}):auditBatch(root);
    fs.writeFileSync(output,JSON.stringify(result,null,2)+'\n',{flag:'wx'});
    console.log(JSON.stringify(focusOnly?result:{eligible_frame_descriptions:result.eligible_frame_descriptions,eligible_matched_comparisons:result.eligible_matched_comparisons}));
  }catch(error){console.error(error.message);process.exitCode=1;}
}
