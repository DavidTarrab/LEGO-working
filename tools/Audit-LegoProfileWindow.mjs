// A profile's active QPC subset must satisfy the existing foreground/frame gates.
import fs from 'node:fs';
import path from 'node:path';
import {fileURLToPath} from 'node:url';
import {auditWindowFocus} from './Audit-LegoExternalBatch.mjs';
import {parseCsv,loadFrames} from './Analyze-ConcurrentRun.mjs';
import {selectMeasurement} from './Select-LegoMeasurement.mjs';

const read=file=>JSON.parse(fs.readFileSync(file,'utf8').replace(/^\uFEFF/,''));
const quote=value=>'"'+String(value??'').replaceAll('"','""')+'"';
export function auditProfileWindow(trial,windowFile,output) {
  const native=read(path.join(trial,'render/measurement.json')),window=read(windowFile),meta=read(path.join(trial,'experiment.json'));
  if(!native.complete||!window.complete||window.qpc_frequency!==native.qpc_frequency||
      BigInt(window.start_qpc_ticks)<BigInt(native.start_qpc_ticks)||BigInt(window.end_qpc_ticks)>BigInt(native.end_qpc_ticks))
    throw new Error('Profile subset must be inside the complete native window with the same QPC frequency');
  const framesFile=output.replace(/\.json$/i,'')+'-frames.csv',selectionFile=framesFile.replace(/\.csv$/i,'.window.json');
  if([output,framesFile,selectionFile].some(file=>fs.existsSync(file)))throw new Error('Preserve earlier profile-window audit');
  const issues=[],raw=parseCsv(fs.readFileSync(path.join(trial,'frames-raw.csv'),'utf8'),message=>issues.push(message));
  if(issues.length)throw new Error('Malformed presentation capture');
  const selected=selectMeasurement(raw,window,{processId:meta.game_process_id,maxBoundaryGapSeconds:.25});
  const headers=Object.keys(selected.rows[0]);
  fs.writeFileSync(framesFile,[headers.map(quote).join(','),...selected.rows.map(row=>headers.map(key=>quote(row[key])).join(','))].join('\n')+'\n',{flag:'wx'});
  fs.writeFileSync(selectionFile,JSON.stringify({...selected.metadata,time_origin:'Explicit active profile subset; native game record preserved'},null,2)+'\n',{flag:'wx'});
  const warnings=[],frames=loadFrames(framesFile,{pid:String(meta.game_process_id),fps:meta.target_fps??60},warnings);
  const coverage=frames&&selected.metadata.stream_coverage.find(row=>row.stream===`${frames.metrics.stream[1]}:${frames.metrics.stream[2]}`);
  const focus=auditWindowFocus(trial,window,native,{requireNativeGate:true});
  const result={eligible:!!frames&&!!coverage&&coverage.start_gap_seconds<=.25&&coverage.end_gap_seconds<=.25&&focus.eligible,
    focus,frames:frames?.metrics,selection:selected.metadata,warnings,
    scope:'Fixed active profile subset including drain; presentation intervals, not pure GPU execution or display proof'};
  fs.writeFileSync(output,JSON.stringify(result,null,2)+'\n',{flag:'wx'});return result;
}
if(process.argv[1]&&path.resolve(process.argv[1])===fileURLToPath(import.meta.url)) {
  try {
    const [trial,window,output]=process.argv.slice(2);
    if(!trial||!window||!output)throw new Error('Usage: Audit-LegoProfileWindow.mjs TRIAL ACTIVE_WINDOW NEW_OUTPUT_JSON');
    if(!auditProfileWindow(trial,window,output).eligible)process.exitCode=2;
  } catch(error){console.error(error.message);process.exitCode=1;}
}
