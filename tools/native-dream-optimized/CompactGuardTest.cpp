// CPU-only selection-guard fixtures. GPU reduction is tested separately.
#include "ReferenceSampler.h"
#include "ggml-backend.h"
#include "nlohmann/json.hpp"
#include <chrono>
#include <iostream>
#include <random>
#include <numeric>
using json=nlohmann::json;using Clock=std::chrono::steady_clock;
static double ms(Clock::time_point t){return std::chrono::duration<double,std::milli>(Clock::now()-t).count();}
#include "CompactHooks.h"
#include "DreamStepBudgets.h"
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
    {
        CompactHooks hook;hook.backend="cuda-f64";hook.begin_request(4);hook.begin_step(3,6,2,1,{0,1,2,3},2,false);hook.output=&unused;
        hook.reference_cache={{5,0,-2},{3,0,-2},{3,0,-2},{0,0,0}};
        std::vector<lego_diffusion::Prediction> predicted;
        for(auto& row:hook.reference_cache)predicted.push_back(lego_diffusion::predict(row.data(),3));
        predicted[1].confidence-=1e-12;predicted[2].confidence+=1e-12;
        auto chosen=hook.choose(predicted);std::sort(chosen.begin(),chosen.end());
        require(chosen==std::vector<int>({0,1}) && hook.fallback_prediction_rows==2,"Targeted fallback read irrelevant far rows or changed selection");++fixtures;
    }
    // Property fixtures for the stated conditional error bound. These are CPU
    // algorithm tests, not model/GPU observations. All true probabilities come
    // from the original scalar FP64 predictor, then bounded errors are added.
    std::mt19937 random(440231);std::uniform_real_distribution<double> noise(-.99e-8,.99e-8);
    for(int trial=0;trial<1000;++trial){
        const int n=2+random()%63,k=1+random()%(n-1);
        CompactHooks hook;hook.backend="cuda-f64";hook.begin_request(n);std::vector<int> indices(n);std::iota(indices.begin(),indices.end(),0);
        hook.begin_step(3,n+2,2,1,indices,k,false);hook.output=&unused;
        std::vector<lego_diffusion::Prediction> reference(n),predicted(n);
        for(int i=0;i<n;++i){
            hook.reference_cache[i]={float(int(random()%100)-50)*1e-8f,0,0};reference[i]=lego_diffusion::predict(hook.reference_cache[i].data(),3);
            predicted[i]={reference[i].token,reference[i].confidence+noise(random)};
        }
        auto expected=lego_diffusion::select(reference,indices,k),actual=hook.choose(predicted);std::sort(expected.begin(),expected.end());std::sort(actual.begin(),actual.end());
        require(actual==expected,"Bounded-error targeted fallback changed reference selected set");++fixtures;
    }
    int step_fixtures=0;
    const json configuration={{"transfer_counts",{1,2,2,3}},{"step_schedules",{{"2",{3,5}},{"4",{1,2,2,3}}}}};
    DreamStepBudgets budgets;budgets.configure(configuration,8,4);
    require(budgets.for_request(8,2)==std::vector<int>({3,5}) && budgets.for_request(8,4)==std::vector<int>({1,2,2,3}),"Per-request pass schedule was not selected");++step_fixtures;
    for(auto request:std::vector<std::pair<int,int>>{{7,4},{8,3}}){
        bool rejected=false;try{budgets.for_request(request.first,request.second);}catch(const std::invalid_argument&){rejected=true;}
        require(rejected,"Mutable positions or unsupported pass budget accepted");++step_fixtures;
    }
    std::vector<json> invalid;
    auto bad=configuration;bad["step_schedules"]["4"]={1,2,2,4};invalid.push_back(bad);
    bad=configuration;bad["step_schedules"]["4"]={1,2,-1,6};invalid.push_back(bad);
    bad=configuration;bad["step_schedules"]["02"]={3,5};invalid.push_back(bad);
    bad=configuration;bad["step_schedules"].erase("4");invalid.push_back(bad);
    bad=configuration;bad["step_schedules"]["2"]={3.5,4.5};invalid.push_back(bad);
    for(const auto& value:invalid){bool rejected=false;try{DreamStepBudgets test;test.configure(value,8,4);}catch(const std::exception&){rejected=true;}require(rejected,"Invalid pass schedule configuration accepted");++step_fixtures;}
    {
        DreamStepBudgets short_canvas;short_canvas.configure(json{{"transfer_counts",{0,0,0,2}}},2,4);
        require(short_canvas.for_request(2,4)==std::vector<int>({0,0,0,2}),"Independent pass budget rejected");++step_fixtures;
        for(auto dimensions:std::vector<std::pair<int,int>>{{0,4},{2,0},{2049,4},{2,2049}}){
            bool rejected=false;try{lego_dream::dimensions(dimensions.first,dimensions.second);}catch(const std::invalid_argument&){rejected=true;}
            require(rejected,"Independent Dream bounds not enforced");++step_fixtures;
        }
    }
    int work_fixtures=0;
    for(bool probe:{false,true}){
        DreamWorkPolicy work;work.configure(json{{"forward_policy","skip-no-transfer"}});work.reset();
        const std::vector<int> counts={0,0,0,2};
        for(int step=0;step<4;++step)if(!work.skip(step,counts[step],probe))work.done_forward(step);
        require(work.forwards==(probe?2:1),"Zero-transfer forward count differs");
        require(work.executed==(probe?std::vector<int>{0,3}:std::vector<int>{3}),"Forward indices differ");
        require(work.skipped==(probe?std::vector<int>{1,2}:std::vector<int>{0,1,2}),"Skipped indices differ");
        require(work.probe_forced==(probe?std::vector<int>{0}:std::vector<int>{}),"Diagnostic first forward was not retained");++work_fixtures;
        work.reset();require(work.forwards==0 && work.executed.empty() && work.skipped.empty() && work.probe_forced.empty(),"Work accounting leaked between requests");++work_fixtures;
    }
    {
        DreamWorkPolicy work;work.configure(json{{"forward_policy","preserve"}});
        for(int step=0;step<4;++step){require(!work.skip(step,step==3?2:0,false),"Reference policy elided a forward");work.done_forward(step);}
        require(work.forwards==4 && work.skipped.empty(),"Reference forward count differs");++work_fixtures;
        bool rejected=false;try{work.configure(json{{"forward_policy","unknown"}});}catch(const std::invalid_argument&){rejected=true;}
        require(rejected,"Unknown execution policy accepted");++work_fixtures;
    }
    std::cout<<"{\"success\":true,\"cpu_selection_guard_fixtures\":"<<fixtures<<",\"step_budget_fixtures\":"<<step_fixtures<<",\"work_policy_fixtures\":"<<work_fixtures<<"}\n";return 0;
}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}}
