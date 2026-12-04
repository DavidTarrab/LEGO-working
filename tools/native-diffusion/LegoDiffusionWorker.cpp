// Native model execution uses the pinned upstream Dream or LLaDA-MoE graph.
// Prediction alignment, special IDs and transfer schedule are profile-specific.
#include "ReferenceSampler.h"
#ifdef LEGO_ENCODER_OUTPUT_API
#include "EncoderOutputApi.h"
#endif
#include "llama.h"
#include "ggml-backend.h"
#include "chat.h"
#include "common.h"
#include "cpp-httplib/httplib.h"
#include "nlohmann/json.hpp"
#include <chrono>
#include <condition_variable>
#include <fstream>
#include <filesystem>
#include <iostream>
#include <mutex>
#include <numeric>
#include <set>
#include <thread>

using json=nlohmann::json;
using Clock=std::chrono::steady_clock;
static double ms(Clock::time_point start) {return std::chrono::duration<double,std::milli>(Clock::now()-start).count();}
struct Cancelled:std::runtime_error {Cancelled():std::runtime_error("Generation cancelled") {}};
struct Gate {
    std::mutex mutex;std::condition_variable condition;
    bool running=false,requested=false,paused=false,stopped=false;int completed=0;
    void begin(){std::lock_guard<std::mutex> lock(mutex);running=true;paused=false;stopped=false;completed=0;}
    void finish(){std::lock_guard<std::mutex> lock(mutex);running=false;paused=false;condition.notify_all();}
    double checkpoint(){
        auto start=Clock::now();std::unique_lock<std::mutex> lock(mutex);
        if(requested && !stopped){paused=true;condition.notify_all();condition.wait(lock,[&]{return !requested || stopped;});paused=false;}
        if(stopped) throw Cancelled();return ms(start);
    }
    void done(){std::lock_guard<std::mutex> lock(mutex);++completed;}
    json status(){std::lock_guard<std::mutex> lock(mutex);return {{"running",running},{"pause_requested",requested},{"paused",paused},{"stop_requested",stopped},{"completed_chunks",completed},{"chunk_unit","synchronized-denoising-step"}};}
    void control(const std::string& action,int wait){
        std::unique_lock<std::mutex> lock(mutex);
        if(action=="pause")requested=true;
        else if(action=="resume")requested=false;
        else if(action=="stop"){stopped=true;requested=false;}
        else throw std::invalid_argument("Unknown control action");
        condition.notify_all();
        if(action=="pause" && wait)condition.wait_for(lock,std::chrono::milliseconds(wait),[&]{return paused || !running;});
    }
};
static int integer(const json& value,const char* key,int fallback) {
    if(!value.contains(key))return fallback;
    if(!value[key].is_number_integer())throw std::invalid_argument(std::string(key)+" must be integer");
    if(value[key].is_number_unsigned()){
        auto number=value[key].get<uint64_t>();if(number>2147483647)throw std::invalid_argument(std::string(key)+" exceeds integer range");
        return int(number);
    }
    auto number=value[key].get<int64_t>();
    if(number<(-2147483647LL-1) || number>2147483647)throw std::invalid_argument(std::string(key)+" exceeds integer range");
    return int(number);
}
static std::string metadata(llama_model* model,const char* key){char text[1024];int n=llama_model_meta_val_str(model,key,text,sizeof(text));return n<0?"":std::string(text);}

class Worker {
public:
    llama_model* model=nullptr;llama_context* ctx=nullptr;const llama_vocab* vocab=nullptr;
    common_chat_templates_ptr templates;Gate gate;std::mutex owner;json info,config;
    int default_tokens,default_steps,max_total,mask_id,logit_shift;std::set<int> special,eos_ids;
    bool dream=false;
    uint64_t request_sequence=0;
    explicit Worker(const json& settings):config(settings){
        default_tokens=integer(config,"tokens",64);default_steps=integer(config,"steps",64);
        lego_diffusion::transfer_schedule(default_tokens,default_steps);
        max_total=integer(config,"max_total_tokens",512);
        if(max_total<default_tokens || max_total>8192)throw std::invalid_argument("Invalid full-sequence batch capacity");
        llama_backend_init();
        auto device=ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU);
        bool cpu=config.value("validation_cpu_only",false);
        if(!cpu && !device)throw std::runtime_error("CUDA GPU required; CPU fallback is forbidden");
        std::vector<ggml_backend_dev_t> devices=cpu?std::vector<ggml_backend_dev_t>{nullptr}:std::vector<ggml_backend_dev_t>{device,nullptr};
        auto mp=llama_model_default_params();mp.n_gpu_layers=cpu?0:999;mp.devices=devices.data();
        model=llama_model_load_from_file(config.at("model_path").get<std::string>().c_str(),mp);
        if(!model)throw std::runtime_error("Cannot load GGUF model");
        auto architecture=metadata(model,"general.architecture");
        dream=architecture=="dream";
        if((architecture!="llada-moe" && !dream) || architecture!=config.value("architecture",std::string("llada-moe")) || !llama_model_is_diffusion(model))throw std::runtime_error("Model does not match the pinned diffusion profile");
        vocab=llama_model_get_vocab(model);
        mask_id=dream?151666:156895;logit_shift=dream?1:0;
        if(llama_vocab_mask(vocab)!=mask_id || integer(config,"mask_token_id",mask_id)!=mask_id || integer(config,"logit_shift",logit_shift)!=logit_shift)throw std::runtime_error("Unexpected diffusion mask or prediction alignment");
        eos_ids=dream?std::set<int>{151643}:std::set<int>{156892,156900};
        auto cp=llama_context_default_params();
        cp.n_ctx=max_total;cp.n_batch=max_total;cp.n_ubatch=max_total;cp.n_seq_max=1;
        cp.n_threads=cp.n_threads_batch=integer(config,"threads",8);
        if(cp.n_threads<1 || cp.n_threads>64)throw std::invalid_argument("Invalid CPU thread count");
        if(cpu){cp.offload_kqv=false;cp.op_offload=false;}
        auto fa=config.value("flash_attention",std::string("auto"));
        if(fa!="auto" && fa!="on" && fa!="off")throw std::invalid_argument("Unknown Flash Attention setting");
        cp.flash_attn_type=fa=="off"?LLAMA_FLASH_ATTN_TYPE_DISABLED:fa=="on"?LLAMA_FLASH_ATTN_TYPE_ENABLED:LLAMA_FLASH_ATTN_TYPE_AUTO;
        ctx=llama_init_from_model(model,cp);if(!ctx)throw std::runtime_error("Cannot initialize context");
        llama_set_causal_attn(ctx,false);llama_synchronize(ctx);
        templates=common_chat_templates_init(model,"");
        if(!config.contains("special_token_ids"))throw std::invalid_argument("Pinned tokenizer special IDs required");
        for(auto& token:config["special_token_ids"])special.insert(token.get<int>());
        const auto file_type=metadata(model,"general.file_type");
        std::string quant=file_type=="15"?"gguf-Q4_K_M":file_type=="7"?"gguf-Q8_0":file_type=="32"?"gguf-BF16":"gguf-type-"+file_type;
        info={{"model_id","inclusionAI/LLaDA-MoE-7B-A1B-Instruct"},{"model_revision","783d3467f108d28ac0a78d3e41af16ab05cabd8d"},
          {"quantization",quant},{"backend_variant","llama-cpp-cuda-v1"},{"upstream_commit",LEGO_LLAMA_COMMIT},
          {"device",cpu?"cpu-validation-only":ggml_backend_dev_name(device)},{"device_name",cpu?"CPU":ggml_backend_dev_description(device)},
          {"all_layers_gpu_requested",!cpu},{"parameter_count",llama_model_n_params(model)},{"model_bytes",llama_model_size(model)},
          {"weight_sha256",config.value("weight_sha256",std::string())},{"flash_attention_requested",fa},
          {"cuda_graphs_compiled",true},{"prompt_format","pinned-instruct-chat-template"},{"sampler","llada-reference-low-confidence-single-block-greedy-native-v1"},
          {"cache",false},{"supports_rendered_prompt",true},{"logits_rows",config.value("logits_mode",std::string("full-sequence"))},{"scheduling","manual-cooperative-step-boundaries"},
          {"max_total_tokens",max_total},{"threads",cp.n_threads},{"confidence_reduction","parallel-cpu-float64-softmax"},
          {"precision_note","GGUF precision differs from preserved NF4; exact IDs across quantizations not assumed"}};
        info["model_id"]=config.value("model_id",info["model_id"].get<std::string>());
        info["model_revision"]=config.value("model_revision",info["model_revision"].get<std::string>());
        info["architecture"]=architecture;info["logit_shift"]=logit_shift;
        info["mask_token_id"]=mask_id;
        info["sampler"]=config.value("sampler",info["sampler"].get<std::string>());
    }
    ~Worker(){templates.reset();if(ctx)llama_free(ctx);if(model)llama_model_free(model);llama_backend_free();}
    json tokenize(const std::string& prompt){
        common_chat_templates_inputs input;common_chat_msg system,user;
        system.role="system";system.content="You are a helpful AI assistant.";user.role="user";user.content=prompt;
        input.messages={system,user};input.add_generation_prompt=true;
        auto formatted=common_chat_templates_apply(templates.get(),input).prompt.str();
        // HF reference uses add_special_tokens=False on the rendered template.
        auto ids=common_tokenize(vocab,formatted,false,true);
        return {{"formatted_prompt",formatted},{"input_ids",ids}};
    }
    json generate(const json& request){
        const std::set<std::string> allowed={"prompt","prompt_format","n_predict","steps","skip_layers","temperature","seed","cache_prompt","stream","probe","logits_mode"};
        if(!request.is_object())throw std::invalid_argument("Request must be an object");
        for(auto it=request.begin();it!=request.end();++it)if(!allowed.count(it.key()))throw std::invalid_argument("Unsupported field: "+it.key());
        int tokens=integer(request,"n_predict",default_tokens),steps=integer(request,"steps",default_steps);
        auto schedule=lego_diffusion::transfer_schedule(tokens,steps);
        if(dream){
            if(tokens!=default_tokens || steps!=default_steps)throw std::invalid_argument("Dream requests must match the qualified server position/step budget");
            schedule=config.at("transfer_counts").get<std::vector<int>>();
            if(int(schedule.size())!=steps || std::accumulate(schedule.begin(),schedule.end(),0)!=tokens || std::any_of(schedule.begin(),schedule.end(),[](int n){return n<0;}))throw std::invalid_argument("Invalid pinned Dream transfer schedule");
        }
        integer(request,"seed",1);
        if(integer(request,"skip_layers",0)!=0 || !request.value("temperature",json(0)).is_number() || request.value("temperature",json(0)).get<double>()!=0 || request.value("stream",false) || request.value("cache_prompt",false))throw std::invalid_argument("Only full-depth deterministic, uncached, nonstreaming generation is validated");
        if(!request.contains("prompt") || !request["prompt"].is_string() || request["prompt"].get<std::string>().find_first_not_of(" \t\r\n")==std::string::npos)throw std::invalid_argument("Nonempty prompt required");
        std::unique_lock<std::mutex> lock(owner,std::try_to_lock);if(!lock.owns_lock())throw std::runtime_error("Only one model request is allowed");
        auto mode=request.value("logits_mode",config.value("logits_mode",std::string("full-sequence")));
        if(mode!="full-sequence" && mode!="canvas" && mode!="masked")throw std::invalid_argument("Unknown logits_mode");
#ifdef LEGO_ENCODER_OUTPUT_API
        if(!lego_llama_encoder_output_mask(ctx,mode!="full-sequence"))throw std::runtime_error("Encoder output selection API rejected context");
#else
        if(mode!="full-sequence")throw std::invalid_argument("Selective encoder outputs require the opt-in optimized build");
#endif
        gate.begin();struct Finish{Gate& gate;~Finish(){gate.finish();}} finish{gate};
        const uint64_t sequence=++request_sequence;
        auto token_start=Clock::now();json prepared;
        auto format=request.value("prompt_format",std::string("user-message"));
        if(format=="user-message")prepared=tokenize(request["prompt"].get<std::string>());
        else if(format=="rendered-instruct-template"){
            auto rendered=request["prompt"].get<std::string>();
            prepared={{"formatted_prompt",rendered},{"input_ids",common_tokenize(vocab,rendered,false,true)}};
        }else throw std::invalid_argument("Unknown prompt_format");
        auto input=prepared["input_ids"].get<std::vector<llama_token>>();int prompt=int(input.size()),total=prompt+tokens;
        if(total>max_total)throw std::invalid_argument("Sequence exceeds single full-attention batch capacity");
        if(input.empty() || std::find(input.begin(),input.end(),mask_id)!=input.end())throw std::invalid_argument("Empty prompt or prompt contains mask token");
        if(auto memory=llama_get_memory(ctx))llama_memory_clear(memory,true);
        double token_ms=ms(token_start);
        auto start=Clock::now();std::vector<llama_token> x=input;x.resize(total,mask_id);
        common_batch batch(ctx);
        std::vector<double> times,forward_times,sampling_times;std::vector<int> logits_rows;double wait=0;json probe=json::array(),first_canvas;
        int vocabulary=llama_vocab_n_tokens(vocab);
        for(int step=0;step<steps;++step){
            wait+=gate.checkpoint();auto tick=Clock::now();
            batch.clear();
            int requested_rows=0;
            for(int i=0;i<total;++i){int target=i+logit_shift;bool output=mode=="full-sequence" || (target>=prompt && target<total && (mode=="canvas" || x[target]==mask_id));batch.add(x[i],i,0,output);requested_rows+=output;}
            logits_rows.push_back(requested_rows);
            if(llama_process(ctx,LLAMA_PROCESS_TYPE_ENCODE,batch.get())!=0)throw std::runtime_error("Native diffusion forward failed");
            llama_synchronize(ctx);double forward=ms(tick);auto sampling=Clock::now();
            std::vector<int> masked;std::vector<lego_diffusion::Prediction> predictions(tokens);
            for(int i=0;i<tokens;++i)if(x[prompt+i]==mask_id)masked.push_back(i);
            std::vector<const float*> logits(tokens);
            for(int i:masked){logits[i]=llama_get_logits_ith(ctx,lego_diffusion::prediction_row(prompt,i,logit_shift));if(!logits[i])throw std::runtime_error("Missing aligned output-canvas logits");}
            std::exception_ptr failure;
            const int threads=integer(config,"threads",8);
            #pragma omp parallel for num_threads(threads) schedule(static)
            for(int j=0;j<int(masked.size());++j){
                try {int i=masked[j];predictions[i]=lego_diffusion::predict(logits[i],vocabulary);}
                catch(...){
                    #pragma omp critical
                    {if(!failure)failure=std::current_exception();}
                }
            }
            if(failure)std::rethrow_exception(failure);
            for(int i:masked){
                if(step==0 && request.value("probe",false)){
                    const std::string name="request-"+std::to_string(sequence)+"-position-"+std::to_string(i)+".f32";
                    const auto path=std::filesystem::path(config.at("probe_directory").get<std::string>())/name;
                    std::ofstream file(path,std::ios::binary);
                    file.write(reinterpret_cast<const char*>(logits[i]),size_t(vocabulary)*sizeof(float));
                    if(!file)throw std::runtime_error("Cannot retain diagnostic logits");
                    probe.push_back({{"position",i},{"logit_row",lego_diffusion::prediction_row(prompt,i,logit_shift)},{"token",predictions[i].token},{"confidence",predictions[i].confidence},{"logits_file",name}});
                }
            }
            for(int i:lego_diffusion::select(predictions,masked,schedule[step]))x[prompt+i]=predictions[i].token;
            if(step==0 && request.value("probe",false))first_canvas=std::vector<llama_token>(x.begin()+prompt,x.end());
            double sampled=ms(sampling);llama_synchronize(ctx);
            times.push_back(ms(tick));forward_times.push_back(forward);sampling_times.push_back(sampled);gate.done();
        }
        wait+=gate.checkpoint();
        std::vector<llama_token> canvas(x.begin()+prompt,x.end()),visible;
        int unresolved=int(std::count(canvas.begin(),canvas.end(),mask_id));
        if(unresolved)throw std::runtime_error("Generation ended with unresolved masks");
        bool eos=false;
        for(int token:canvas){if(eos_ids.count(token)){eos=true;break;}if(!special.count(token))visible.push_back(token);}
        auto content=common_detokenize(vocab,visible,false);
        const auto first=content.find_first_not_of(" \t\r\n"),last=content.find_last_not_of(" \t\r\n");
        content=first==std::string::npos?"":content.substr(first,last-first+1);
        double elapsed=ms(start);
        json diffusion={{"content",content},{"canvas_ids",canvas},{"output_ids",visible},{"prompt_tokens",prompt},{"requested_tokens",tokens},
          {"steps_requested",steps},{"executed_forwards",steps},{"step_wall_ms",times},{"transfer_counts",schedule},
          {"generation_wall_ms",elapsed},{"tokenization_ms",token_ms},{"admission_wait_ms",wait},{"unresolved_masks",unresolved},
          {"stop_reason",eos?"eos":"length"},{"generated_tokens",visible.size()},{"backend_variant","llama-cpp-cuda-v1"},
          {"forward_wall_ms",forward_times},{"sampling_wall_ms",sampling_times},{"logits_mode",mode},
          {"logits_rows_per_forward",logits_rows},{"logical_logit_readback_bytes",uint64_t(vocabulary)*4*std::accumulate(logits_rows.begin(),logits_rows.end(),uint64_t(0))},
          {"timing_source","diffusion-host-wall-v1"}};
        if(request.value("probe",false)){diffusion["first_pass_predictions"]=probe;diffusion["first_step_canvas_ids"]=first_canvas;}
        auto request_info=info;request_info["logits_rows"]=mode;
        return {{"content",content},{"model",info["model_id"]},{"model_metadata",request_info},{"diffusion",diffusion},{"skip_layers",0},
          {"timing_source","diffusion-host-wall-v1"},{"timings",{{"prompt_n",prompt},{"prompt_ms",token_ms},{"predicted_n",visible.size()},
          {"predicted_ms",elapsed},{"predicted_per_second",elapsed?1000*visible.size()/elapsed:0}}}};
    }
};
static void send(httplib::Response& response,const json& value,int code=200){response.status=code;response.set_content(value.dump(-1,' ',false,json::error_handler_t::replace),"application/json");}
int main(int argc,char** argv){
    try{
        if(argc!=3 || std::string(argv[1])!="--config")throw std::invalid_argument("Usage: lego-diffusion-worker --config FILE");
        std::ifstream file(argv[2]);json config;file>>config;Worker worker(config);
        httplib::Server server;server.set_payload_max_length(1024*1024);
        server.new_task_queue=[](){return new httplib::ThreadPool(4);};
        auto health=[&](const httplib::Request&,httplib::Response& response){send(response,{{"status","ok"},{"model",worker.info},
            {"timing_source","diffusion-host-wall-v1"},{"default_steps",worker.default_steps},{"default_tokens",worker.default_tokens},
            {"default_skip_layers",0},{"control",worker.gate.status()}});};
        server.Get("/health",health);server.Get("/status",health);
        server.Post("/completion",[&](const httplib::Request& request,httplib::Response& response){
            try{send(response,worker.generate(json::parse(request.body)));}
            catch(const Cancelled& error){send(response,{{"error",error.what()},{"cancelled",true}},409);}
            catch(const std::invalid_argument& error){send(response,{{"error",error.what()}},400);}
            catch(const json::exception& error){send(response,{{"error",error.what()}},400);}
            catch(const std::exception& error){send(response,{{"error",error.what()}},std::string(error.what()).find("one model")!=std::string::npos?409:500);}
        });
        server.Post("/tokenize",[&](const httplib::Request& request,httplib::Response& response){
            try{std::lock_guard<std::mutex> lock(worker.owner);send(response,worker.tokenize(json::parse(request.body).at("prompt").get<std::string>()));}
            catch(const std::exception& error){send(response,{{"error",error.what()}},400);}
        });
        server.Post("/control",[&](const httplib::Request& request,httplib::Response& response){
            try{auto input=json::parse(request.body);int wait=integer(input,"wait_ms",0);if(wait<0 || wait>5000)throw std::invalid_argument("Invalid wait_ms");worker.gate.control(input.at("action").get<std::string>(),wait);send(response,worker.gate.status());}
            catch(const std::exception& error){send(response,{{"error",error.what()}},400);}
        });
        int port=integer(config,"port",8087);if(port<1024 || port>65535)throw std::invalid_argument("Invalid port");
        std::cout<<json({{"ready",true},{"port",port},{"metadata",worker.info}}).dump()<<std::endl;
        if(!server.listen("127.0.0.1",port))throw std::runtime_error("Cannot bind localhost server");
    }catch(const std::exception& error){std::cerr<<error.what()<<std::endl;return 1;}
}
