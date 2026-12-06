#pragma once

namespace lego_dream {
// Independent safety bounds. No relation between pass count and canvas length.
constexpr int max_positions=2048,max_steps=2048;
inline void dimensions(int positions,int steps){
    if(positions<1 || positions>max_positions || steps<1 || steps>max_steps)
        throw std::invalid_argument("Dream positions and passes must independently be in 1..2048");
}
}

struct DreamWorkPolicy {
    std::string policy="preserve";
    int forwards=0;
    std::vector<int> executed,skipped,probe_forced;
    void configure(const json& config){
        policy=config.value("forward_policy",std::string("preserve"));
        if(policy!="preserve" && policy!="skip-no-transfer")throw std::invalid_argument("Unknown Dream forward policy");
    }
    void reset(){forwards=0;executed.clear();skipped.clear();probe_forced.clear();}
    bool skip(int step,int transfers,bool probe){
        if(policy!="skip-no-transfer" || transfers!=0)return false;
        // Probes explicitly observe first-pass logits even when no tokens move.
        // Ordinary requests do not pay this diagnostic forward.
        if(step==0 && probe){probe_forced.push_back(step);return false;}
        skipped.push_back(step);return true;
    }
    void done_forward(int step){++forwards;executed.push_back(step);}
    json result()const{return {{"forward_policy",policy},{"executed_forward_step_indices",executed},
        {"skipped_zero_transfer_step_indices",skipped},{"diagnostic_forced_forward_step_indices",probe_forced},
        {"scope","Scheduled passes remain intact; only forwards whose predictions are unused by a zero-transfer step may be omitted. Probe first-pass observations are retained."}};}
};
