#pragma once
#include <map>
#include "DreamWorkPolicy.h"

// Positions are fixed for the process. A complete publisher schedule is selected
// before a request begins; this does not reschedule a generation already running.
struct DreamStepBudgets {
    int positions=0;
    std::map<int,std::vector<int>> schedules;
    static std::vector<int> counts(const json& value,int positions,int steps){
        if(!value.is_array() || int(value.size())!=steps)throw std::invalid_argument("Invalid Dream schedule length");
        std::vector<int> result;int sum=0;
        for(const auto& item:value){
            if(!item.is_number_integer())throw std::invalid_argument("Dream transfer counts must be integers");
            auto count=item.get<int64_t>();
            if(count<0 || count>positions)throw std::invalid_argument("Invalid Dream transfer count");
            result.push_back(int(count));sum+=int(count);
        }
        if(sum!=positions)throw std::invalid_argument("Dream schedule does not fill the fixed canvas");
        return result;
    }
    void configure(const json& config,int canvas,int default_steps){
        positions=canvas;schedules.clear();
        lego_dream::dimensions(canvas,default_steps);
        const auto reference=counts(config.at("transfer_counts"),canvas,default_steps);
        if(config.contains("step_schedules")){
            const auto& table=config.at("step_schedules");
            if(!table.is_object() || table.empty())throw std::invalid_argument("Empty Dream step budget table");
            for(auto it=table.begin();it!=table.end();++it){
                size_t consumed=0;const int steps=std::stoi(it.key(),&consumed);
                if(consumed!=it.key().size() || std::to_string(steps)!=it.key())throw std::invalid_argument("Noncanonical Dream step count");
                lego_dream::dimensions(canvas,steps);
                schedules.emplace(steps,counts(it.value(),canvas,steps));
            }
            if(!schedules.count(default_steps) || schedules.at(default_steps)!=reference)throw std::invalid_argument("Default Dream schedule differs from its pinned reference");
        }else schedules.emplace(default_steps,reference);
    }
    std::vector<int> for_request(int canvas,int steps)const{
        if(canvas!=positions)throw std::invalid_argument("Dream positions are static for this server");
        const auto found=schedules.find(steps);
        if(found==schedules.end())throw std::invalid_argument("Dream step budget is not enabled for this server");
        return found->second;
    }
    std::vector<int> allowed()const{std::vector<int> result;for(const auto& entry:schedules)result.push_back(entry.first);return result;}
};
