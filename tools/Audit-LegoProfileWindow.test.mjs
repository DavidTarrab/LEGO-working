import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import test from 'node:test';
import {auditProfileWindow} from './Audit-LegoProfileWindow.mjs';

function fixture(t,{badFocus=false,rawPid=42}={}) {
  const root=fs.mkdtempSync(path.join(os.tmpdir(),'lego-profile-window-'));t.after(()=>fs.rmSync(root,{recursive:true,force:true}));
  fs.mkdirSync(path.join(root,'render'));
  const native={schema_version:3,complete:true,focus_gate_satisfied:true,focus_visibility_checked:true,focus_lead_in_seconds:2,
    start_utc:'2026-12-01T00:00:00.000Z',start_qpc_ticks:'6000',end_qpc_ticks:'66000',qpc_frequency:6000,focus_loss_qpc_ticks:[]};
  const active={...native,start_utc:'2026-12-01T00:00:02.000Z',start_qpc_ticks:'18000',end_qpc_ticks:'54000'};
  const nativeFile=path.join(root,'render/measurement.json'),window=path.join(root,'active.json'),output=path.join(root,'audit.json');
  fs.writeFileSync(nativeFile,JSON.stringify(native));fs.writeFileSync(window,JSON.stringify(active));
  fs.writeFileSync(path.join(root,'experiment.json'),JSON.stringify({game_process_id:42,target_fps:60}));
  const rows=['Application,ProcessID,SwapChainAddress,Runtime,Dropped,TimeInSeconds,msBetweenPresents,QPCTime'];
  for(let i=-60;i<=660;i++)rows.push(`<unknown>,${rawPid},0x1,DXGI,0,${i/60},16.666666667,${6000+i*100}`);
  fs.writeFileSync(path.join(root,'frames-raw.csv'),rows.join('\n')+'\n');
  const focus=['time_utc,game_is_foreground,game_is_minimized'];
  for(let i=-4;i<=20;i++)focus.push(`${new Date(Date.parse(native.start_utc)+i*500).toISOString()},${!(badFocus&&i===6)},False`);
  fs.writeFileSync(path.join(root,'focus.csv'),focus.join('\n')+'\n');
  return {root,nativeFile,window,output,active};
}
test('profile subset reuses fixed frame/focus gates and preserves the native origin',t=>{
  const f=fixture(t),before=fs.readFileSync(f.nativeFile,'utf8');
  const result=auditProfileWindow(f.root,f.window,f.output);
  assert.equal(result.eligible,true);assert.equal(result.selection.window_seconds,6);
  assert.equal(result.frames.stream[1],'42');assert.equal(fs.readFileSync(f.nativeFile,'utf8'),before);
  assert.equal(JSON.parse(fs.readFileSync(f.output,'utf8')).focus.native_gate_satisfied,true);
});
test('profile window cannot change QPC frequency or exceed native coverage',t=>{
  const f=fixture(t);
  fs.writeFileSync(f.window,JSON.stringify({...f.active,qpc_frequency:1000}));
  assert.throws(()=>auditProfileWindow(f.root,f.window,f.output),/same QPC frequency/);
  fs.writeFileSync(f.window,JSON.stringify({...f.active,end_qpc_ticks:'70000'}));
  assert.throws(()=>auditProfileWindow(f.root,f.window,f.output),/inside/);
  assert.equal(fs.existsSync(f.output),false);
});
test('a bad fixed-window foreground sample is retained and fails eligibility',t=>{
  const f=fixture(t,{badFocus:true});const result=auditProfileWindow(f.root,f.window,f.output);
  assert.equal(result.eligible,false);assert.equal(result.focus.bad_measurement_samples,1);
  assert.equal(JSON.parse(fs.readFileSync(f.output,'utf8')).eligible,false);
});
test('another PID cannot provide the game presentation stream',t=>{
  const f=fixture(t,{rawPid:99});assert.throws(()=>auditProfileWindow(f.root,f.window,f.output),/No complete presentation intervals/);
});
