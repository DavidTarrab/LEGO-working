#include "nlohmann/json.hpp"
#include <algorithm>
#include <iostream>
#include <map>
#include <set>
#include <string>
#include <vector>
using json=nlohmann::json;
#include "DreamStepBudgets.h"
#include "DreamEditProtocol.h"
int main(){try{
    json config={{"editor_buckets",{8,16}},{"editor_steps",{2,4}},{"editor_minimum_growth",2}};
    for(int count=0;count<=16;++count)for(int s:{2,4}){
        std::vector<int> values(s,0);values.back()=count;
        config["editor_transfer_schedules"][std::to_string(count)][std::to_string(s)]=values;
    }
    DreamEditProtocol editor;editor.configure(config);int fixtures=0;
    json request={{"edit",{{"source_ids",{1,2,3,4}},{"editable_mask",{false,true,true,false}}}}};
    int tokens=32;auto plan=editor.prepare(request,tokens,4,100,98,{99},{98,99});
    if(tokens!=8 || plan.source_length!=4 || plan.editable!=std::vector<int>({1,2,4,5,6}) ||
       plan.fixed!=std::vector<int>({0,3,7}) || plan.schedule!=std::vector<int>({0,0,0,5}))throw std::runtime_error("Editing plan differs");++fixtures;
    auto canvas=plan.initial;for(int i:plan.editable)canvas[i]=5;plan.verify(canvas,98,{99});++fixtures;
    auto invalid=[&](json value){int n=32;bool rejected=false;try{editor.prepare(value,n,4,100,98,{99},{98,99});}catch(const std::exception&){rejected=true;}if(!rejected)throw std::runtime_error("Invalid edit accepted");++fixtures;};
    auto bad=request;bad["edit"]["editable_mask"]={true};invalid(bad);
    bad=request;bad["edit"]["editable_mask"][0]=1;invalid(bad);
    bad=request;bad["edit"]["source_ids"][0]=98;invalid(bad);
    bad=request;bad["edit"]["source_ids"][0]=-1;invalid(bad);
    bad=request;bad["edit"]["source_ids"][0]=100;invalid(bad);
    bad=request;bad["n_predict"]=16;invalid(bad);
    bad=request;bad["edit"]["unknown"]=true;invalid(bad);
    for(int variant=0;variant<3;++variant){auto corrupt=canvas;
        if(variant==0)corrupt[0]=7;if(variant==1)corrupt[1]=99;if(variant==2)corrupt[1]=98;
        bool rejected=false;try{plan.verify(corrupt,98,{99});}catch(const std::exception&){rejected=true;}
        if(!rejected)throw std::runtime_error("Corrupt completion accepted");++fixtures;
    }
    bad=request;bad["edit"]["editable_mask"]={false,false,false,false};tokens=32;
    auto identity=editor.prepare(bad,tokens,4,100,98,{99},{98,99});identity.verify(identity.initial,98,{99});
    if(!identity.editable.empty() || identity.schedule!=std::vector<int>(4,0))throw std::runtime_error("Identity edit performs work");++fixtures;
    if(editor.bucket_for(8)!=16)throw std::runtime_error("Bucket growth reserve differs");++fixtures;
    bool overflow=false;try{editor.bucket_for(16);}catch(const std::exception&){overflow=true;}
    if(!overflow)throw std::runtime_error("Oversized dialogue accepted");++fixtures;
    config["editor_terminal_eos"]=false;DreamEditProtocol publisher;publisher.configure(config);tokens=32;
    auto masked_tail=publisher.prepare(request,tokens,4,100,98,{99},{98,99});
    if(masked_tail.terminal_eos_reserved || masked_tail.editable!=std::vector<int>({1,2,4,5,6,7}) || masked_tail.fixed!=std::vector<int>({0,3}))throw std::runtime_error("Publisher masked tail differs");++fixtures;
    std::cout<<"{\"success\":true,\"editing_protocol_fixtures\":"<<fixtures<<"}\n";return 0;
}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}}
