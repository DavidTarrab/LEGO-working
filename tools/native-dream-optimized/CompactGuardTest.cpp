// CPU-only selection-guard fixtures. GPU reduction is tested separately.
#include "ReferenceSampler.h"
#include "ggml-backend.h"
#include "nlohmann/json.hpp"
#include <chrono>
#include <iostream>
using json=nlohmann::json;using Clock=std::chrono::steady_clock;
static double ms(Clock::time_point t){return std::chrono::duration<double,std::milli>(Clock::now()-t).count();}
#include "CompactHooks.h"
static void require(bool ok,const char* message){if(!ok)throw std::runtime_error(message);}
int main(){try{
    ggml_tensor unused{};int fixtures=0;
    {
        CompactHooks hook;hook.backend="cuda-f64";hook.verify=true;hook.begin_request(2);
        hook.begin_step(3,4,2,1,{0,1},1,false);hook.output=&unused;
        hook.reference_cache={{3,0,-2},{3,0,-2}};
        const auto reference=lego_diffusion::predict(hook.reference_cache[0].data(),3);
        std::vector<lego_diffusion::Prediction> predicted={{reference.token,reference.confidence-1e-12},{reference.token,reference.confidence+1e-12}};
        require(hook.choose(predicted)==std::vector<int>{0},"Near-tie fallback changed reference position tie rule");
        require(hook.fallback_steps==1 && hook.verified_steps==1,"Close-boundary verification was not counted");++fixtures;
    }
    {
        CompactHooks hook;hook.backend="cuda-f64";hook.begin_request(2);hook.begin_step(3,4,2,1,{0,1},1,false);
        std::vector<lego_diffusion::Prediction> predicted={{1,.9},{2,.2}};
        require(hook.choose(predicted)==std::vector<int>{0} && hook.fallback_steps==0 && hook.raw_readback==0,"Separated boundary unnecessarily reads logits");++fixtures;
        hook.k=0;require(hook.choose(predicted).empty() && hook.raw_readback==0,"Zero-transfer step read logits");++fixtures;
        hook.k=2;auto chosen=hook.choose(predicted);std::sort(chosen.begin(),chosen.end());require(chosen==std::vector<int>({0,1}) && hook.raw_readback==0,"Transfer-all step read confidence logits");++fixtures;
    }
    std::cout<<"{\"success\":true,\"cpu_selection_guard_fixtures\":"<<fixtures<<"}\n";return 0;
}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}}
