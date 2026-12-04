// Standalone presentation-interval summary using the maintained stream selector.
import fs from 'node:fs';
import crypto from 'node:crypto';
import {loadFrames} from './Analyze-ConcurrentRun.mjs';
const [file,output,pid,fps='60']=process.argv.slice(2);
if(!file||!output||!pid)throw new Error('Usage: Summarize-LegoFrames.mjs FRAMES NEW_OUTPUT PID [FPS]');
const warnings=[];
const frames=loadFrames(file,{pid:String(pid),fps:Number(fps)},warnings);
if(!frames)throw new Error('Frame capture missing');
fs.writeFileSync(output,JSON.stringify({frames:frames.metrics,warnings,
    frames_sha256:crypto.createHash('sha256').update(fs.readFileSync(file)).digest('hex'),
    scope:'Presentation intervals, not pure GPU execution or proof of display'},null,2)+'\n',{flag:'wx'});
