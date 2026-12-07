import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import test from 'node:test';
import {auditControlledGame} from './Audit-LegoControlledGame.mjs';

test('controlled capture retains incorrect replies/overload but rejects wrong stream coverage',()=>{
  const dir=fs.mkdtempSync(path.join(os.tmpdir(),'lego-controlled-audit-'));
  const put=(name,value)=>{const p=path.join(dir,name);fs.mkdirSync(path.dirname(p),{recursive:true});fs.writeFileSync(p,JSON.stringify(value));};
  try {
    const w={schema_version:3,start_utc:'2026-12-02T06:00:02Z',start_qpc_ticks:'2000',end_qpc_ticks:'12000',qpc_frequency:1000,
      complete:true,focus_visibility_checked:true,focus_gate_satisfied:true,focus_lead_in_seconds:2,focus_loss_qpc_ticks:[]};
    put('render/measurement.json',w);put('llm/external/measurement.json',w);
    put('experiment.json',{game_process_id:42});
    put('analysis/metrics.json',{frames:{stream:['swap',42,'0x1']}});
    put('frames.window.json',{malformed_csv_records:0,stream_coverage:[{stream:'42:0x1',start_gap_seconds:0,end_gap_seconds:0}]});
    put('llm/external/summary.json',{success:true,actions:4,skipped_arrivals:6,offered_arrivals:10,invalid_responses:2});
    put('llm/external/config.json',{source:{dirty:false},deadline_mode:'fixed-application',deadline_ms:5000});
    fs.writeFileSync(path.join(dir,'focus.csv'),'time_utc,game_is_foreground,game_is_minimized\n'+
      Array.from({length:13},(_,i)=>`2026-12-02T06:00:${String(i).padStart(2,'0')}Z,true,false`).join('\n'));
    assert.equal(auditControlledGame(dir).eligible,true);
    put('frames.window.json',{malformed_csv_records:0,stream_coverage:[{stream:'42:0x1',start_gap_seconds:1,end_gap_seconds:1},
      {stream:'42:0x2',start_gap_seconds:0,end_gap_seconds:0}]});
    assert.equal(auditControlledGame(dir).eligible,false);
    put('frames.window.json',{malformed_csv_records:0,stream_coverage:[{stream:'42:0x1',start_gap_seconds:0,end_gap_seconds:0}]});
    w.focus_loss_qpc_ticks=['4000'];put('render/measurement.json',w);
    assert.equal(auditControlledGame(dir).eligible,false);
  }finally{fs.rmSync(dir,{recursive:true,force:true});}
});
