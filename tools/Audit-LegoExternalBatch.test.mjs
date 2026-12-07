import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import {evaluateFocus,auditWindowFocus} from './Audit-LegoExternalBatch.mjs';
const start=Date.parse('2026-12-01T10:00:00Z');
const rows=()=>Array.from({length:12},(_,i)=>({time_utc:new Date(start-1500+i*1000).toISOString(),game_is_foreground:'True',game_is_minimized:'False'}));
test('focus eligibility requires complete fixed lead-in and measured coverage',()=>{
 assert.equal(evaluateFocus(rows(),start,start+10000).eligible,true);
 const lead=rows();lead[0].game_is_foreground='False';
 const rejected=evaluateFocus(lead,start,start+10000);
 assert.equal(rejected.eligible,false);assert.equal(rejected.bad_lead_in_samples,1);assert.equal(rejected.bad_measurement_samples,0);
 const measured=rows();measured[3].game_is_minimized='True';
 assert.equal(evaluateFocus(measured,start,start+10000).bad_measurement_samples,1);
 assert.equal(evaluateFocus(rows().filter((_,i)=>i!==5&&i!==6),start,start+10000).eligible,false);
 assert.equal(evaluateFocus(rows().slice(2),start,start+10000).eligible,false);
});
test('native foreground loss is checked through inference drain, with later tail separate',()=>{
 const dir=fs.mkdtempSync(path.join(os.tmpdir(),'lego-focus-'));
 try{
  fs.writeFileSync(path.join(dir,'focus.csv'),'time_utc,game_is_foreground,game_is_minimized\n'+rows().map(r=>Object.values(r).join(',')).join('\n'));
  const window={start_utc:new Date(start).toISOString(),start_qpc_ticks:'1000',end_qpc_ticks:'11000',qpc_frequency:1000};
  const game={...window,schema_version:3,focus_visibility_checked:true,focus_gate_satisfied:true,focus_lead_in_seconds:2,focus_loss_qpc_ticks:['12000']};
  assert.equal(auditWindowFocus(dir,window,game,{requireNativeGate:true}).eligible,true);
  game.focus_loss_qpc_ticks.push('10900');
  assert.equal(auditWindowFocus(dir,window,game,{requireNativeGate:true}).eligible,false);
  game.focus_loss_qpc_ticks=[];delete game.schema_version;
  assert.equal(auditWindowFocus(dir,window,game,{requireNativeGate:true}).eligible,false);
 }finally{fs.rmSync(dir,{recursive:true});}
});
