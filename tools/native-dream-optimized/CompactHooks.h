#pragma once
#include "CudaPrediction.h"
#include "ggml.h"
#include <exception>
#include <functional>

struct CompactHooks {
    std::string backend="cpu";bool verify=false,probe=false,in_step=false;
    static constexpr double guard=1e-8;
    CudaPrediction reducer;
    int vocabulary=0,total=0,prompt=0,tokens=0,shift=1,k=0,seen=0;
    int callbacks=0,fallback_steps=0,fallback_prediction_rows=0,verified_steps=0,zero_transfer_reductions_skipped=0;
    uint64_t raw_readback=0;double reduction_ms=0,fallback_ms=0,max_confidence_error=0;
    std::vector<int> masked,rows,row_counts;
    std::vector<CompactPrediction> compact;
    std::vector<std::vector<float>> reference_cache;
    ggml_tensor* output=nullptr;std::exception_ptr failure;
    bool gpu()const{return backend=="cuda-f64";}
    bool enabled()const{return backend!="cpu";}
    void configure(const json& config){
        backend=config.value("confidence_backend",std::string("cpu"));verify=config.value("verify_compact",false);
        if(backend!="cpu" && backend!="cpu-observer" && backend!="cuda-f64")throw std::invalid_argument("Unknown confidence backend");
        if(verify && !gpu())throw std::invalid_argument("Compact verification requires CUDA confidence");
    }
    void begin_request(int canvas){
        tokens=canvas;callbacks=fallback_steps=fallback_prediction_rows=verified_steps=zero_transfer_reductions_skipped=0;
        raw_readback=0;reduction_ms=fallback_ms=max_confidence_error=0;row_counts.clear();reducer.reset_counts();
        reference_cache.clear();reference_cache.resize(tokens);
    }
    void begin_step(int n_vocab,int n_total,int n_prompt,int row_shift,const std::vector<int>& current,int count,bool probed){
        vocabulary=n_vocab;total=n_total;prompt=n_prompt;shift=row_shift;masked=current;k=count;probe=probed;
        in_step=true;rows.clear();for(int i:masked)rows.push_back(lego_diffusion::prediction_row(prompt,i,shift));
        row_counts.push_back(int(rows.size()));seen=0;output=nullptr;failure=nullptr;compact.clear();
        for(auto& row:reference_cache)row.clear();
    }
    static bool evaluate(ggml_tensor* tensor,bool ask,void* userdata){
        auto& hook=*static_cast<CompactHooks*>(userdata);
        if(ask)return hook.in_step && std::string(tensor->name).rfind("result_output",0)==0 &&
            tensor->type==GGML_TYPE_F32 && tensor->ne[0]==hook.vocabulary && ggml_nrows(tensor)==hook.total;
        try{
            if(++hook.seen!=1)throw std::runtime_error("More than one output projection callback");
            ++hook.callbacks;
            if(tensor->type!=GGML_TYPE_F32 || tensor->ne[0]!=hook.vocabulary || ggml_nrows(tensor)!=hook.total || !ggml_is_contiguous(tensor))throw std::runtime_error("Unexpected output tensor type/layout");
            auto* base=tensor;while(!base->buffer && base->view_src)base=base->view_src;
            if(!base->buffer || ggml_backend_buffer_is_host(base->buffer))throw std::runtime_error("Output projection is not device-resident");
            hook.output=tensor;
            if(hook.gpu()){
                if(!hook.rows.empty() && (hook.k>0 || hook.probe || hook.verify)){
                    auto tick=Clock::now();
                    hook.compact=hook.reducer.run(static_cast<const float*>(tensor->data),hook.vocabulary,hook.total,hook.rows,
                        hook.k<int(hook.masked.size()) || hook.probe || hook.verify);
                    hook.reduction_ms+=ms(tick);
                }else ++hook.zero_transfer_reductions_skipped;
            }
            return true;
        }catch(...){hook.failure=std::current_exception();return false;}
    }
    void check_step(){in_step=false;if(failure)std::rethrow_exception(failure);if(enabled() && seen!=1)throw std::runtime_error("Missing synchronized output callback");}
    const float* reference_row(int position){
        if(!output || position<0 || position>=tokens || std::find(masked.begin(),masked.end(),position)==masked.end())throw std::runtime_error("Invalid reference prediction row");
        auto& row=reference_cache[position];
        if(row.empty()){
            row.resize(vocabulary);const size_t size=size_t(vocabulary)*sizeof(float);
            ggml_backend_tensor_get(output,row.data(),size_t(lego_diffusion::prediction_row(prompt,position,shift))*size,size);raw_readback+=size;
        }
        return row.data();
    }
    void predict_into(std::vector<lego_diffusion::Prediction>& predictions){
        if(compact.empty() && k==0 && !probe && !verify)return;
        if(compact.size()!=masked.size())throw std::runtime_error("Missing compact predictions");
        for(size_t j=0;j<masked.size();++j)predictions[masked[j]]={compact[j].token,compact[j].confidence};
    }
    std::vector<int> choose(std::vector<lego_diffusion::Prediction>& predictions){
        if(!gpu())return lego_diffusion::select(predictions,masked,k);
        auto chosen=lego_diffusion::select(predictions,masked,k);
        const auto original=predictions;
        bool close=false;std::vector<int> fixed,ambiguous;
        if(k>0 && k<int(masked.size())){
            auto all=lego_diffusion::select(predictions,masked,int(masked.size()));
            const double inside=predictions[all[k-1]].confidence,outside=predictions[all[k]].confidence;
            close=inside-outside<=2*guard;
            if(close){
                // Conditional on CPU/GPU probability error <= guard, a row above
                // inside+2*guard cannot lose to any original unselected row;
                // below outside-2*guard it cannot beat any original selected row.
                // Rank only the remaining rows with exact CPU reference sums.
                // The bound is a conservative tested guard, not a universal exp
                // guarantee; full verification still recomputes every row.
                for(int i:masked){
                    if(predictions[i].confidence>inside+2*guard)fixed.push_back(i);
                    else if(predictions[i].confidence>=outside-2*guard)ambiguous.push_back(i);
                }
            }
        }
        if(close || verify){
            auto tick=Clock::now();
            if(close){
                if(int(fixed.size())>k || int(ambiguous.size())<k-int(fixed.size()))throw std::runtime_error("Invalid confidence ambiguity partition");
                for(int i:ambiguous)predictions[i]=lego_diffusion::predict(reference_row(i),vocabulary);
                ++fallback_steps;fallback_prediction_rows+=int(ambiguous.size());
                chosen=fixed;auto selected=lego_diffusion::select(predictions,ambiguous,k-int(fixed.size()));
                chosen.insert(chosen.end(),selected.begin(),selected.end());
            }
            if(verify){
                auto reference=original;
                for(int i:masked)reference[i]=lego_diffusion::predict(reference_row(i),vocabulary);
                for(int i:masked){
                    const double error=std::abs(original[i].confidence-reference[i].confidence);max_confidence_error=std::max(max_confidence_error,error);
                    if(original[i].token!=reference[i].token || error>1e-10)throw std::runtime_error("CUDA prediction differs from actual-logit CPU FP64 reference");
                }
                auto expected=lego_diffusion::select(reference,masked,k),actual=chosen;
                std::sort(expected.begin(),expected.end());std::sort(actual.begin(),actual.end());
                if(actual!=expected)throw std::runtime_error("CUDA transfer selection differs from CPU reference");
                ++verified_steps;
            }
            fallback_ms+=ms(tick);
        }
        return chosen;
    }
    json result()const{return {{"confidence_backend",backend},{"verify_compact",verify},{"confidence_error_guard",guard},{"confidence_gap_guard",2*guard},
        {"observed_output_callbacks",callbacks},{"reduction_calls",reducer.calls},{"argmax_only_calls",reducer.argmax_only_calls},
        {"prediction_rows_per_forward",row_counts},{"compact_prediction_d2h_bytes",reducer.d2h_bytes},{"compact_row_id_h2d_bytes",reducer.h2d_bytes},
        {"raw_logit_d2h_bytes",raw_readback},{"near_boundary_fallback_steps",fallback_steps},{"fallback_prediction_rows",fallback_prediction_rows},{"verified_steps",verified_steps},
        {"zero_transfer_reductions_skipped",zero_transfer_reductions_skipped},{"maximum_confidence_abs_error",max_confidence_error},
        {"reduction_host_wall_ms",reduction_ms},{"reference_fallback_or_verification_wall_ms",fallback_ms},
        {"scope","GPU FP64 confidence uses different reduction order; close-boundary CPU fallback and scoped full-canvas qualification, not universal probability bit equivalence"}};}
};
