"""Generate an isolated compact-prediction worker from the unchanged reference."""
import argparse
import hashlib
import json
from pathlib import Path

PRIMARY_SHA='afb14d161ff48e8972ddb51649df08710b1a9bca5515680766e09e2ba01aa997'
def generate(source):
    if hashlib.sha256(source).hexdigest()!=PRIMARY_SHA:raise ValueError('Reference worker changed; review every patch anchor')
    text=source.decode().replace('\r\n','\n')
    def edit(before,after):
        nonlocal text
        if text.count(before)!=1:raise ValueError('Nonunique compact worker anchor: '+before[:100])
        text=text.replace(before,after)
    edit('class Worker {','#include "CompactHooks.h"\n#include "DreamStepBudgets.h"\nclass Worker {')
    edit('bool dream=false;','bool dream=false;\n    CompactHooks compact;DreamStepBudgets step_budgets;DreamWorkPolicy work;')
    edit('lego_diffusion::transfer_schedule(default_tokens,default_steps);',
         'if(config.value("architecture",std::string())=="dream"){step_budgets.configure(config,default_tokens,default_steps);work.configure(config);}\n        else lego_diffusion::transfer_schedule(default_tokens,default_steps);')
    edit('auto schedule=lego_diffusion::transfer_schedule(tokens,steps);',
         'auto schedule=dream?std::vector<int>{}:lego_diffusion::transfer_schedule(tokens,steps);')
    edit('if(tokens!=default_tokens || steps!=default_steps)throw std::invalid_argument("Dream requests must match the qualified server position/step budget");\n            schedule=config.at("transfer_counts").get<std::vector<int>>();',
         'schedule=step_budgets.for_request(tokens,steps);')
    edit('ctx=llama_init_from_model(model,cp);','compact.configure(config);\n        if(compact.enabled()){cp.cb_eval=CompactHooks::evaluate;cp.cb_eval_user_data=&compact;}\n        ctx=llama_init_from_model(model,cp);')
    edit('info["architecture"]=architecture;info["logit_shift"]=logit_shift;',
         'info["architecture"]=architecture;info["logit_shift"]=logit_shift;\n        info["confidence_reduction"]=compact.backend;info["compact_prediction_implementation"]="cuda-f64-targeted-zero-elision-v3";\n        if(dream){info["fixed_positions"]=default_tokens;info["allowed_steps"]=step_budgets.allowed();info["step_change_boundary"]="between-requests";info["forward_policy"]=work.policy;info["independent_pass_budget"]=true;}')
    edit('auto mode=request.value("logits_mode",config.value("logits_mode",std::string("full-sequence")));',
         'auto mode=request.value("logits_mode",config.value("logits_mode",std::string("full-sequence")));\n        if(compact.gpu() && mode!="masked")throw std::invalid_argument("Compact CUDA confidence requires masked output mode");')
    edit('auto start=Clock::now();std::vector<llama_token> x=input;',
         'compact.begin_request(tokens);work.reset();\n        auto start=Clock::now();std::vector<llama_token> x=input;')
    edit('wait+=gate.checkpoint();auto tick=Clock::now();',
         'wait+=gate.checkpoint();auto tick=Clock::now();\n            if(dream && work.skip(step,schedule[step],request.value("probe",false))){\n                times.push_back(ms(tick));forward_times.push_back(0);sampling_times.push_back(0);logits_rows.push_back(0);gate.done();continue;\n            }')
    edit('batch.clear();\n            int requested_rows=0;',
         'std::vector<int> masked;for(int i=0;i<tokens;++i)if(x[prompt+i]==mask_id)masked.push_back(i);\n            batch.clear();\n            int requested_rows=0;')
    edit('bool output=mode=="full-sequence" || (target>=prompt && target<total && (mode=="canvas" || x[target]==mask_id));',
         'bool output=!compact.gpu() && (mode=="full-sequence" || (target>=prompt && target<total && (mode=="canvas" || x[target]==mask_id)));')
    edit('logits_rows.push_back(requested_rows);',
         'logits_rows.push_back(requested_rows);\n            compact.begin_step(vocabulary,total,prompt,logit_shift,masked,schedule[step],step==0 && request.value("probe",false));')
    edit('llama_synchronize(ctx);double forward=ms(tick);auto sampling=Clock::now();',
         'compact.check_step();llama_synchronize(ctx);work.done_forward(step);double forward=ms(tick);auto sampling=Clock::now();')
    edit('std::vector<int> masked;std::vector<lego_diffusion::Prediction> predictions(tokens);\n            for(int i=0;i<tokens;++i)if(x[prompt+i]==mask_id)masked.push_back(i);',
         'std::vector<lego_diffusion::Prediction> predictions(tokens);')
    edit('for(int i:masked){logits[i]=llama_get_logits_ith(ctx,lego_diffusion::prediction_row(prompt,i,logit_shift));if(!logits[i])throw std::runtime_error("Missing aligned output-canvas logits");}',
         'if(!compact.gpu() || (step==0 && request.value("probe",false)))\n            for(int i:masked){logits[i]=compact.gpu()?compact.reference_row(i):llama_get_logits_ith(ctx,lego_diffusion::prediction_row(prompt,i,logit_shift));if(!logits[i])throw std::runtime_error("Missing aligned output-canvas logits");}')
    edit('std::exception_ptr failure;','if(compact.gpu()){compact.predict_into(predictions);}else{\n            std::exception_ptr failure;')
    edit('if(failure)std::rethrow_exception(failure);','if(failure)std::rethrow_exception(failure);\n            }')
    edit('for(int i:lego_diffusion::select(predictions,masked,schedule[step]))','for(int i:compact.choose(predictions))')
    edit('auto request_info=info;request_info["logits_rows"]=mode;',
         'diffusion["compact_prediction"]=compact.result();diffusion["work_policy"]=work.result();diffusion["executed_forwards"]=work.forwards;\n        if(compact.gpu())diffusion["logical_logit_readback_bytes"]=compact.raw_readback;\n        auto request_info=info;request_info["logits_rows"]=mode;')
    edit('"synchronized-denoising-step"','"scheduled-denoising-step"')
    return text

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--primary',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    a.output.mkdir(parents=True,exist_ok=False)
    (a.output/'LegoDiffusionWorker.cpp').write_text(generate((a.primary/'LegoDiffusionWorker.cpp').read_bytes()),encoding='utf-8')
    for name in ('ReferenceSampler.h','EncoderOutputApi.h'):(a.output/name).write_bytes((a.primary/name).read_bytes())
    for name in ('CudaPrediction.h','CudaPrediction.cu','CompactHooks.h','DreamStepBudgets.h','DreamWorkPolicy.h','CudaPredictionTest.cpp','CompactGuardTest.cpp'):(a.output/name).write_bytes(Path(__file__).with_name(name).read_bytes())
    record={'reference_worker_sha256':PRIMARY_SHA,'files':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in a.output.iterdir()}}
    (a.output/'source-manifest.json').write_text(json.dumps(record,indent=2)+'\n',encoding='utf-8')
if __name__=='__main__':main()
