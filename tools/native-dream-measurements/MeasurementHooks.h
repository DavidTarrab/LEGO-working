// Diagnostic-only observer. Does not implement renderer admission or GPU preemption.
#pragma once
#include "ggml.h"
#include <nvtx3/nvToolsExt.h>
#include <functional>

struct MeasurementRange {
    bool active;
    MeasurementRange(bool enabled,const std::string& label):active(enabled){if(active)nvtxRangePushA(label.c_str());}
    ~MeasurementRange(){if(active)nvtxRangePop();}
};

struct MeasurementHooks {
    std::string observer="none";
    bool annotate=false,retain=false;
    int step=-1,asked=0,completed=0,step_asked=0;
    double wait_ms=0;
    Clock::time_point range_start;
    json ranges=json::array();
    std::function<double()> checkpoint;
    void configure(const json& c){
        observer=c.value("measurement_observer",std::string("none"));
        annotate=c.value("measurement_nvtx",false);retain=c.value("measurement_retain_ranges",false);
        if(observer!="none" && observer!="layer" && observer!="nodes8")throw std::invalid_argument("Unknown measurement observer");
        const char* disabled=std::getenv("GGML_CUDA_DISABLE_GRAPHS");
        if(observer!="none" && (!disabled || std::string(disabled)!="1"))throw std::invalid_argument("Observer requires CUDA graphs disabled");
    }
    void begin(){asked=completed=0;wait_ms=0;ranges=json::array();}
    void begin_step(int s){step=s;step_asked=0;range_start=Clock::now();if(annotate && observer!="none")nvtxRangePushA("chunk");}
    void end_step(){if(annotate && observer!="none")nvtxRangePop();}
    static bool evaluate(ggml_tensor* t,bool ask,void* userdata){
        auto& m=*static_cast<MeasurementHooks*>(userdata);
        if(ask){
            ++m.asked;++m.step_asked;
            std::string name=t->name;
            // Force the GPU projection tail to be observed; split tails can still
            // synchronize without an observation. The whole forward range retains them.
            return name.rfind("result_output",0)==0 || (m.observer=="layer" ? name.rfind("l_out-",0)==0 : m.step_asked%8==0);
        }
        auto end=Clock::now();++m.completed;
        if(m.annotate)nvtxRangePop();
        if(m.retain)m.ranges.push_back({{"step",m.step},{"end_tensor",t->name},{"end_op",ggml_op_name(t->op)},
            {"host_ms",std::chrono::duration<double,std::milli>(end-m.range_start).count()},{"asked",m.step_asked}});
        // ggml synchronizes this graph range BEFORE ask=false. A pause is
        // acknowledged here only after completion, never by cancelling evaluation.
        m.wait_ms+=m.checkpoint();
        m.range_start=Clock::now();if(m.annotate)nvtxRangePushA("chunk");
        return true;
    }
    json result()const{return {{"observer",observer},{"nvtx",annotate},{"retained_ranges",retain},
        {"asked_nodes",asked},{"completed_ranges",completed},{"inner_admission_wait_ms",wait_ms},{"ranges",ranges},
        {"scope","Synchronized graph-range diagnostic, not renderer admission or OS preemption"}};}
};
