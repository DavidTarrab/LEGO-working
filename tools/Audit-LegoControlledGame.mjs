import fs from 'node:fs';
import path from 'node:path';
import {fileURLToPath} from 'node:url';
import {auditWindowFocus} from './Audit-LegoExternalBatch.mjs';

const read=p=>JSON.parse(fs.readFileSync(p,'utf8').replace(/^\uFEFF/,''));
export function auditControlledGame(trial,{renderOnly=false}={}) {
  const game=read(path.join(trial,'render/measurement.json'));
  const window=renderOnly?game:read(path.join(trial,'llm/external/measurement.json'));
  const focus=auditWindowFocus(trial,window,game,{requireNativeGate:true});
  const frameWindow=read(path.join(trial,'frames.window.json'));
  const meta=read(path.join(trial,'experiment.json'));
  // External analysis selects one PID/swap-chain presentation stream. A different
  // stream covering the boundary cannot qualify the actually reported stream.
  const metrics=renderOnly?null:read(path.join(trial,'analysis/metrics.json'));
  const stream=metrics?.frames?.stream;
  const coverages=frameWindow.stream_coverage.filter(s=>s.stream.startsWith(`${meta.game_process_id}:`));
  const coverage=renderOnly?coverages.find(s=>s.start_gap_seconds<=.25&&s.end_gap_seconds<=.25):
    coverages.find(s=>s.stream===`${stream?.[1]}:${stream?.[2]}`);
  const capture=!!coverage&&coverage.start_gap_seconds<=.25&&coverage.end_gap_seconds<=.25&&
    frameWindow.malformed_csv_records===0&&window.complete===true&&game.complete===true&&
    window.qpc_frequency===game.qpc_frequency&&BigInt(window.start_qpc_ticks)>=BigInt(game.start_qpc_ticks)&&
    BigInt(window.end_qpc_ticks)<=BigInt(game.end_qpc_ticks);
  const reasons=[...focus.reasons];
  if(!capture)reasons.push('selected PID/presentation stream lacks complete fixed-window frame coverage');
  if(!renderOnly) {
    const summary=read(path.join(trial,'llm/external/summary.json'));
    const config=read(path.join(trial,'llm/external/config.json'));
    if(config.source?.dirty!==false)reasons.push('measurement source is not clean');
    if(summary.success!==true||summary.actions+summary.skipped_arrivals!==summary.offered_arrivals)reasons.push('offered accounting/run failure');
    if(config.deadline_mode!=='fixed-application'||config.deadline_ms!==5000)reasons.push('controlled deadline differs');
    // Incorrect/unfinished replies and dropped arrivals remain in denominators.
    // They affect useful APM, not the technical eligibility of frame capture.
  }
  const renderSettings=Object.fromEntries(['map','seed','camera_initial_location','camera_initial_rotation',
    'camera_yaw_degrees_per_second','camera_fov_degrees','screen_percentage','viewport_width','viewport_height','time_of_day_hours_held']
    .map(k=>[k,game[k]??null]));
  return {schema_version:1,eligible:reasons.length===0,capture_complete:capture,focus,render_settings:renderSettings,
    exclusion_reasons:reasons,paper_ready:false,scope:'Technical unrestricted-capture eligibility; quality and scheduler claims require separate evidence'};
}

if(process.argv[1]&&path.resolve(process.argv[1])===fileURLToPath(import.meta.url)) {
  try {
    const [trial,output,...flags]=process.argv.slice(2);
    if(!trial||!output)throw new Error('Usage: Audit-LegoControlledGame.mjs TRIAL NEW_OUTPUT_JSON [--render-only]');
    fs.writeFileSync(output,JSON.stringify(auditControlledGame(trial,{renderOnly:flags.includes('--render-only')}),null,2)+'\n',{flag:'wx'});
  }catch(error){console.error(error.message);process.exitCode=1;}
}
