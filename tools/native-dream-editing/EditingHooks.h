#pragma once
#include "CompactHooks.h"
#include "CudaEditSampling.h"

struct EditingHooks:CompactHooks {
    CudaEditSampling sampler;double temperature=0,top_p=1;std::string algorithm="maskgit_plus";uint64_t seed=1;int current_step=0;
    std::map<int,std::vector<double>> origin_probabilities;std::vector<int> origin_selected;int requested_steps=0;
    void configure(const json& config){
        CompactHooks::configure(config);
        if(config.contains("editor_origin_transfer_probabilities"))for(auto it=config.at("editor_origin_transfer_probabilities").begin();it!=config.at("editor_origin_transfer_probabilities").end();++it){
            int s=std::stoi(it.key());auto values=it.value().get<std::vector<double>>();
            if(s<1 || s>2048 || int(values.size())!=s || values.back()!=1 || std::any_of(values.begin(),values.end(),[](double p){return !std::isfinite(p) || p<0 || p>1;}))throw std::invalid_argument("Invalid origin transfer probabilities");
            origin_probabilities[s]=values;
        }
    }
    bool request_supported(const json& request)const{
        auto t=request.value("temperature",json(0)),p=request.value("top_p",json(1));
        if(!t.is_number() || !p.is_number())return false;
        double value=t.get<double>(),nucleus=p.get<double>();
        auto alg=request.value("sampling_alg",std::string("maskgit_plus"));
        return std::isfinite(value) && (value==0 || (value>=.05 && value<=2 && gpu() && !verify)) &&
            std::isfinite(nucleus) && nucleus>0 && nucleus<=1 && (value>0 || nucleus==1) && (alg=="maskgit_plus" || ((alg=="entropy" || (alg=="origin" && origin_probabilities.count(request.value("steps",16)))) && value>0)) &&
            !(value>0 && request.value("probe",false));
    }
    void begin_sampling(const json& request){
        temperature=request.value("temperature",0.0);top_p=request.value("top_p",1.0);
        algorithm=request.value("sampling_alg",std::string("maskgit_plus"));
        int raw_seed=request.value("seed",1);if(raw_seed<0)throw std::invalid_argument("Nonnegative sampling seed required");
        seed=uint64_t(raw_seed);sampler.reset();current_step=0;origin_selected.clear();requested_steps=0;
    }
    void plan_step(int step,const std::vector<int>& x,int prompt,int canvas,int mask,int steps,std::vector<int>& schedule){
        requested_steps=steps;origin_selected.clear();if(algorithm!="origin")return;
        double p=origin_probabilities.at(steps).at(step);
        for(int i=0;i<canvas;++i)if(x[prompt+i]==mask && (step==steps-1 || edit_uniform(seed^0xa0761d6478bd642fULL,step,i)<p))origin_selected.push_back(i);
        schedule[step]=int(origin_selected.size());
    }
    void set_step(int step){current_step=step;}
    static bool evaluate(ggml_tensor* tensor,bool ask,void* userdata){
        auto& hook=*static_cast<EditingHooks*>(userdata);
        if(hook.temperature==0)return CompactHooks::evaluate(tensor,ask,userdata);
        if(ask)return hook.in_step && std::string(tensor->name).rfind("result_output",0)==0 && tensor->type==GGML_TYPE_F32 &&
            tensor->ne[0]==hook.vocabulary && ggml_nrows(tensor)==hook.total;
        try{
            if(++hook.seen!=1 || !ggml_is_contiguous(tensor))throw std::runtime_error("Unexpected stochastic output layout");
            auto* base=tensor;while(!base->buffer && base->view_src)base=base->view_src;
            if(!base->buffer || ggml_backend_buffer_is_host(base->buffer))throw std::runtime_error("Stochastic output is not GPU resident");
            ++hook.callbacks;hook.output=tensor;
            if(hook.k>0){auto tick=Clock::now();hook.compact=hook.sampler.run(static_cast<const float*>(tensor->data),hook.vocabulary,hook.total,
                hook.rows,hook.masked,hook.temperature,hook.top_p,hook.algorithm=="entropy",hook.seed,hook.current_step);hook.reduction_ms+=ms(tick);}
            return true;
        }catch(...){hook.failure=std::current_exception();return false;}
    }
    std::vector<int> choose(std::vector<lego_diffusion::Prediction>& predictions){
        if(algorithm=="origin")return origin_selected;
        return temperature>0?lego_diffusion::select(predictions,masked,k):CompactHooks::choose(predictions);
    }
    json result()const{auto value=CompactHooks::result();value["sampling"]={{"temperature",temperature},{"top_p",top_p},
        {"algorithm",algorithm},{"seed",seed},{"gpu_nucleus_calls",sampler.calls},{"sampled_prediction_d2h_bytes",sampler.d2h_bytes},
        {"row_id_h2d_bytes",sampler.h2d_bytes},{"rng","counter-splitmix64-seed-step-position"},
        {"origin_transfer_probabilities",algorithm=="origin"?json(origin_probabilities.at(requested_steps)):json::array()},
        {"scope",temperature>0?"GPU FP64 nucleus probabilities; distribution-level synthetic checks, not Torch RNG/output-ID parity":"Original qualified greedy sampler"}};
        if(temperature>0)value["scope"]="GPU stochastic nucleus sampling; original greedy near-boundary guard is not used for sampled entropy/probability scores.";
        return value;}
};
