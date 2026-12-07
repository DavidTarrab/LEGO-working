#pragma once

struct DreamEditPlan {
    bool enabled=false;
    bool terminal_eos_reserved=true;
    int source_length=0,bucket=0;
    std::vector<int> source,initial,editable,fixed,schedule;
    void verify(const std::vector<int>& canvas,int mask,const std::set<int>& eos)const{
        if(!enabled)return;
        if(int(canvas.size())!=bucket || std::find(canvas.begin(),canvas.end(),mask)!=canvas.end())
            throw std::runtime_error("Editing canvas is incomplete");
        for(int i:fixed)if(canvas[i]!=initial[i])throw std::runtime_error("Fixed editing token changed");
        int end=bucket;
        for(int i=0;i<bucket;++i)if(eos.count(canvas[i])){end=i;break;}
        for(int i:fixed)if(i<source_length && i>=end)
            throw std::runtime_error("Generated EOS hides fixed dialogue tokens");
    }
    json result(const std::vector<int>& canvas)const{
        int changes=0;for(int i=0;i<source_length;++i)changes+=canvas[i]!=source[i];
        return {{"enabled",true},{"source_ids",source},{"initial_canvas_ids",initial},
            {"editable_positions",editable},{"fixed_positions",fixed},{"bucket_positions",bucket},
            {"source_token_count",source_length},{"changed_source_token_positions",changes},
            {"fixed_tokens_preserved",true},{"complete",true},{"completion_kind","normal"},{"terminal_eos_reserved",terminal_eos_reserved},
            {"scope","Constrained token infilling; fixed token IDs and visibility verified. Tone and factual quality are not scored."}};
    }
};

struct DreamEditProtocol {
    std::vector<int> buckets,steps;
    std::map<int,std::map<int,std::vector<int>>> schedules;
    int minimum_growth=8;
    bool terminal_eos=true;
    static int integer(const json& value){
        if(!value.is_number_integer() || value.get<int64_t>()<0 || value.get<int64_t>()>2048)
            throw std::invalid_argument("Bounded nonnegative editing integer required");
        return value.get<int>();
    }
    void configure(const json& config){
        if(!config.contains("editor_buckets"))return;
        if(!config.at("editor_buckets").is_array() || !config.at("editor_steps").is_array())
            throw std::invalid_argument("Editing bucket and step arrays required");
        for(const auto& value:config.at("editor_buckets")){int n=integer(value);if(!n)throw std::invalid_argument("Empty editing bucket");buckets.push_back(n);}
        for(const auto& value:config.at("editor_steps")){int n=integer(value);if(!n)throw std::invalid_argument("Empty editing step budget");steps.push_back(n);}
        if(buckets.empty() || steps.empty() || !std::is_sorted(buckets.begin(),buckets.end()) ||
           std::set<int>(buckets.begin(),buckets.end()).size()!=buckets.size() ||
           std::set<int>(steps.begin(),steps.end()).size()!=steps.size())
            throw std::invalid_argument("Unique sorted editing buckets and unique passes required");
        minimum_growth=integer(config.value("editor_minimum_growth",json(8)));
        terminal_eos=config.value("editor_terminal_eos",true);
        const auto& table=config.at("editor_transfer_schedules");
        for(int masked=0;masked<=buckets.back();++masked)for(int s:steps){
            const auto& counts=table.at(std::to_string(masked)).at(std::to_string(s));
            schedules[masked][s]=DreamStepBudgets::counts(counts,masked,s);
        }
    }
    int bucket_for(int length)const{
        const int required=length+std::max(minimum_growth,(length+3)/4)+1;
        for(int n:buckets)if(n>=required)return n;
        throw std::invalid_argument("Dialogue plus growth allowance exceeds editing buckets");
    }
    DreamEditPlan prepare(const json& request,int& tokens,int requested_steps,int vocabulary,int mask,
                          const std::set<int>& eos,const std::set<int>& special)const{
        DreamEditPlan plan;
        if(!request.contains("edit"))return plan;
        if(buckets.empty())throw std::invalid_argument("Editing is not configured");
        const auto& edit=request.at("edit");
        if(!edit.is_object() || edit.size()!=2 || !edit.contains("source_ids") || !edit.contains("editable_mask") ||
           !edit.at("source_ids").is_array() || !edit.at("editable_mask").is_array())
            throw std::invalid_argument("Editing requires only source_ids and editable_mask arrays");
        if(edit.at("source_ids").empty() || edit.at("source_ids").size()!=edit.at("editable_mask").size())
            throw std::invalid_argument("Source and editable mask lengths differ or are empty");
        if(edit.at("source_ids").size()>2048)throw std::invalid_argument("Editing source too long");
        plan.source_length=int(edit.at("source_ids").size());
        plan.bucket=bucket_for(plan.source_length);
        if(request.contains("n_predict") && tokens!=plan.bucket)throw std::invalid_argument("Explicit canvas differs from rounded editing bucket");
        tokens=plan.bucket;
        if(std::find(steps.begin(),steps.end(),requested_steps)==steps.end())throw std::invalid_argument("Editing pass count not enabled");
        if(eos.empty())throw std::invalid_argument("Editing requires a terminal EOS token");
        bool any=false;
        for(int i=0;i<plan.source_length;++i){
            const auto& token=edit.at("source_ids")[i];
            if(!token.is_number_integer() || token.get<int64_t>()<0 || token.get<int64_t>()>=vocabulary)
                throw std::invalid_argument("Invalid source token ID");
            int id=token.get<int>();
            if(id==mask || special.count(id) || eos.count(id))throw std::invalid_argument("Source contains special/control tokens");
            const auto& value=edit.at("editable_mask")[i];
            if(!value.is_boolean())throw std::invalid_argument("Editable mask must contain booleans");
            any|=value.get<bool>();plan.source.push_back(id);
        }
        plan.terminal_eos_reserved=terminal_eos || !any;
        plan.initial.assign(plan.bucket,*eos.begin());
        for(int i=0;i<plan.source_length;++i)plan.initial[i]=plan.source[i];
        for(int i=0;i<plan.bucket;++i){
            bool change=i<plan.source_length?edit.at("editable_mask")[i].get<bool>():any && (i<plan.bucket-1 || !terminal_eos);
            if(change){plan.initial[i]=mask;plan.editable.push_back(i);}else plan.fixed.push_back(i);
        }
        plan.schedule=schedules.at(int(plan.editable.size())).at(requested_steps);
        plan.enabled=true;return plan;
    }
    json health()const{return {{"enabled",!buckets.empty()},{"buckets",buckets},{"allowed_steps",steps},
        {"minimum_growth_tokens",minimum_growth},{"fractional_growth","ceil(source_tokens/4)"},
        {"position_change_boundary","between-requests"},{"requires_reload_per_bucket",false},
        {"terminal_eos_reserved",terminal_eos},{"deadline_finalization",false},{"gpu_stochastic_sampling",true}};}
};
