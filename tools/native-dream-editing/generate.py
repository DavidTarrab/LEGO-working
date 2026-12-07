"""Extend the unchanged compact worker with an opt-in constrained editor."""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path


def generate(primary, compact_root):
    spec=importlib.util.spec_from_file_location('pinned_compact_generator',compact_root/'generate.py')
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    text=module.generate(primary)
    def edit(before,after):
        nonlocal text
        if text.count(before)!=1:raise ValueError('Nonunique editing anchor: '+before[:100])
        text=text.replace(before,after)
    edit('#include "DreamStepBudgets.h"','#include "DreamStepBudgets.h"\n#include "DreamEditProtocol.h"')
    edit('#include "CompactHooks.h"','#include "CompactHooks.h"\n#include "EditingHooks.h"')
    edit('class Worker {','#include "GameAdmission.h"\nclass Worker {')
    edit('CompactHooks compact;','EditingHooks compact;')
    edit('cp.cb_eval=CompactHooks::evaluate;','cp.cb_eval=EditingHooks::evaluate;')
    edit('DreamWorkPolicy work;','DreamWorkPolicy work;DreamEditProtocol editor;GameAdmission game_admission;')
    edit('work.configure(config);','work.configure(config);editor.configure(config);game_admission.configure(config);')
    edit('info["independent_pass_budget"]=true;','info["independent_pass_budget"]=true;info["editing"]=editor.health();info["game_admission"]=game_admission.result();if(!game_admission.name.empty())info["scheduling"]="game-aware-idle-whole-forward-v1";')
    edit('"probe","logits_mode"','"probe","logits_mode","edit","top_p","sampling_alg","game_admission_mapping"')
    edit('int tokens=integer(request,"n_predict",default_tokens),steps=integer(request,"steps",default_steps);',
         'if(request.contains("game_admission_mapping") && (!request["game_admission_mapping"].is_string() || game_admission.name.empty() || request["game_admission_mapping"].get<std::string>()!=game_admission.name))throw std::invalid_argument("Game admission session does not match this worker");\n        int tokens=integer(request,"n_predict",default_tokens),steps=integer(request,"steps",default_steps);')
    edit('!request.value("temperature",json(0)).is_number() || request.value("temperature",json(0)).get<double>()!=0',
         '!compact.request_supported(request)')
    edit('Only full-depth deterministic, uncached, nonstreaming generation is validated','Unsupported full-depth sampling, cache or streaming configuration')
    edit('compact.begin_request(tokens);work.reset();','compact.begin_request(tokens);compact.begin_sampling(request);work.reset();game_admission.reset();')
    edit('wait+=gate.checkpoint();auto tick=Clock::now();',
         'wait+=gate.checkpoint();auto tick=Clock::now();compact.plan_step(step,x,prompt,tokens,mask_id,steps,schedule);')
    edit('compact.begin_step(vocabulary,total,prompt,logit_shift,masked,schedule[step],step==0 && request.value("probe",false));',
         'compact.set_step(step);compact.begin_step(vocabulary,total,prompt,logit_shift,masked,schedule[step],step==0 && request.value("probe",false));')
    edit('std::vector<int> masked;for(int i=0;i<tokens;++i)if(x[prompt+i]==mask_id)masked.push_back(i);',
         'wait+=game_admission.wait(step,gate);tick=Clock::now();\n            std::vector<int> masked;for(int i=0;i<tokens;++i)if(x[prompt+i]==mask_id)masked.push_back(i);')
    edit('auto schedule=dream?std::vector<int>{}:lego_diffusion::transfer_schedule(tokens,steps);',
         'auto edit_plan=editor.prepare(request,tokens,steps,llama_vocab_n_tokens(vocab),mask_id,eos_ids,special);\n        auto schedule=dream?std::vector<int>{}:lego_diffusion::transfer_schedule(tokens,steps);')
    edit('schedule=step_budgets.for_request(tokens,steps);','schedule=edit_plan.enabled?edit_plan.schedule:step_budgets.for_request(tokens,steps);')
    edit('std::accumulate(schedule.begin(),schedule.end(),0)!=tokens',
         'std::accumulate(schedule.begin(),schedule.end(),0)!=(edit_plan.enabled?int(edit_plan.editable.size()):tokens)')
    edit('x.resize(total,mask_id);','x.resize(total,mask_id);\n        if(edit_plan.enabled)std::copy(edit_plan.initial.begin(),edit_plan.initial.end(),x.begin()+prompt);')
    edit('bool eos=false;','edit_plan.verify(canvas,mask_id,eos_ids);\n        bool eos=false;')
    edit('diffusion["compact_prediction"]=compact.result();',
         'if(edit_plan.enabled)diffusion["editing"]=edit_plan.result(canvas);\n        diffusion["game_admission"]=game_admission.result();\n        diffusion["compact_prediction"]=compact.result();')
    edit('auto request_info=info;request_info["logits_rows"]=mode;',
         'auto request_info=info;request_info["logits_rows"]=mode;if(compact.temperature>0)request_info["sampler"]="dream-gpu-nucleus-"+compact.algorithm;')
    return text


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--primary',type=Path,required=True);p.add_argument('--compact',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    a.output.mkdir(parents=True,exist_ok=False)
    (a.output/'LegoDiffusionWorker.cpp').write_text(generate((a.primary/'LegoDiffusionWorker.cpp').read_bytes(),a.compact),encoding='utf-8',newline='\n')
    for root,names in [(a.primary,('ReferenceSampler.h','EncoderOutputApi.h')),
                       (a.compact,('CudaPrediction.h','CudaPrediction.cu','CompactHooks.h','DreamStepBudgets.h','DreamWorkPolicy.h','CudaPredictionTest.cpp','CompactGuardTest.cpp')),
                       (Path(__file__).parent,('DreamEditProtocol.h','DreamEditProtocolTest.cpp','CudaEditSampling.h','CudaEditSampling.cu','CudaEditSamplingTest.cpp','EditingHooks.h','GameAdmission.h'))]:
        for name in names:(a.output/name).write_bytes((root/name).read_bytes())
    protocol=Path(__file__).resolve().parents[2]/'scheduler/UnrealEngine/Engine/Source/Runtime/SchedulingSystem/TaskDetector/Public/LegoGameAdmissionState.h'
    (a.output/protocol.name).write_bytes(protocol.read_bytes())
    record={'files':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in a.output.iterdir()}}
    (a.output/'source-manifest.json').write_text(json.dumps(record,indent=2)+'\n',encoding='utf-8',newline='\n')


if __name__=='__main__':main()
