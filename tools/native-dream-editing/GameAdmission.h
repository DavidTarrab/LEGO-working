#pragma once
#include "LegoGameAdmissionState.h"
#include <windows.h>
#include <cstring>

// Naive whole-forward admission from the actual game's published state.
// A snapshot can change after admission; there is no frame-time guarantee.
struct GameAdmission {
    std::string name;
    HANDLE mapping=nullptr,wake=nullptr;
    const FLegoGameAdmissionState* shared=nullptr;
    int timeout_ms=10000;
    json records=json::array();
    double waited_ms=0;
    uint32_t owner_pid=0;
    ~GameAdmission(){if(shared)UnmapViewOfFile(shared);if(wake)CloseHandle(wake);if(mapping)CloseHandle(mapping);}
    void configure(const json& config){
        name=config.value("game_admission_mapping",std::string());
        timeout_ms=integer(config,"game_admission_timeout_ms",10000);
        if(!name.empty() && (name.rfind("Local\\LEGO-Dream-",0)!=0 || name.size()>128 || timeout_ms<1 || timeout_ms>60000))
            throw std::invalid_argument("Invalid game admission configuration");
    }
    void reset(){records=json::array();waited_ms=0;owner_pid=0;}
    bool attach(){
        if(shared)return true;
        mapping=OpenFileMappingA(FILE_MAP_READ,FALSE,name.c_str());
        if(!mapping)return false;
        shared=static_cast<const FLegoGameAdmissionState*>(MapViewOfFile(mapping,FILE_MAP_READ,0,0,sizeof(FLegoGameAdmissionState)));
        wake=OpenEventA(SYNCHRONIZE,FALSE,(name+"-wake").c_str());
        if(!shared || !wake)throw std::runtime_error("Cannot attach game admission state/event");
        return true;
    }
    bool snapshot(FLegoGameAdmissionState& value){
        // Aligned 32-bit reads are atomic on this Win64 ABI. Do not use an
        // Interlocked RMW on a read-only mapping, even just to read its sequence.
        const volatile int32_t* sequence=&shared->Sequence;
        for(int retry=0;retry<16;++retry){
            int32_t before=*sequence;if(before&1)continue;
            MemoryBarrier();std::memcpy(&value,shared,sizeof(value));MemoryBarrier();
            if(before==*sequence && !(value.Sequence&1))return true;
        }
        return false;
    }
    double wait(int step,Gate& gate){
        if(name.empty())return 0;
        auto start=Clock::now();
        LARGE_INTEGER frequency;QueryPerformanceFrequency(&frequency);
        for(;;){
            gate.checkpoint(); // Manual cancellation remains responsive during admission waits.
            if(ms(start)>timeout_ms)throw std::runtime_error("Timed out waiting for game admission");
            FLegoGameAdmissionState state{};
            if(attach() && snapshot(state)){
                if(state.Magic!=LegoGameAdmissionMagic || state.Version!=LegoGameAdmissionVersion || state.QPCFrequency!=uint64_t(frequency.QuadPart))
                    throw std::runtime_error("Game admission ABI/clock mismatch");
                LARGE_INTEGER now;QueryPerformanceCounter(&now);
                if(!(state.Flags&LegoGameAlive) || now.QuadPart<int64_t(state.HeartbeatQPC) ||
                   double(now.QuadPart-state.HeartbeatQPC)*1000/state.QPCFrequency>2000)
                    throw std::runtime_error("Game controller closed or heartbeat is stale");
                bool busy=state.Flags&(LegoGameGPUActive|LegoGameRHIActive);
                bool allowed=state.Ready && (state.Policy==2 ||
                    (state.Frames>0 && state.GPUSubmissions>0 && !busy &&
                     (state.Policy==0 || (state.Policy==1 && !(state.Flags&LegoGameInFrame)))));
                if(allowed){
                    owner_pid=state.OwnerPID;double elapsed=ms(start);waited_ms+=elapsed;
                    records.push_back({{"step",step},{"policy",state.Policy},{"wait_ms",elapsed},
                        {"state_sequence",state.Sequence},{"owner_pid",state.OwnerPID},
                        {"frame",bool(state.Flags&LegoGameInFrame)},{"gpu_pending",state.GPUPending},
                        {"rhi_pending",state.RHIPending},{"flags",state.Flags},
                        {"frames",state.Frames},{"gpu_submissions",state.GPUSubmissions},
                        {"admit_qpc",std::to_string(now.QuadPart)}});
                    return elapsed;
                }
            }
            if(wake)WaitForSingleObject(wake,10);else std::this_thread::sleep_for(std::chrono::milliseconds(10));
        }
    }
    json result()const{return {{"enabled",!name.empty()},{"mode","idle-state-whole-forward-v1"},
        {"mapping",name},{"owner_pid",owner_pid},{"wait_ms",waited_ms},
        {"admitted_forwards",records.size()},{"records",records},{"fit_prediction",false}};}
};
