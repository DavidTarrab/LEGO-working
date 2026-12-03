// Actual LEGO CPU state signal. This is not a model, GPU handoff or scheduler test.
#include "LegoStateSignal.h"
#include <Windows.h>
#include <mmsystem.h>
#include <condition_variable>
#include <fstream>
#include <iostream>
#include <thread>
#include <vector>
#include <stdexcept>

using Clock=std::chrono::steady_clock;
struct Period {
    bool active=false;
    explicit Period(bool request){if(request){if(timeBeginPeriod(1)!=TIMERR_NOERROR)throw std::runtime_error("timeBeginPeriod failed");active=true;}}
    ~Period(){if(active)timeEndPeriod(1);}
};
int main(int argc,char** argv){
    try{
        if(argc!=2)throw std::runtime_error("Usage: lego-signal-measurements NEW_OUTPUT.csv");
        if(GetFileAttributesA(argv[1])!=INVALID_FILE_ATTRIBUTES)throw std::runtime_error("Preserve prior output");
        std::ofstream output(argv[1]);if(!output)throw std::runtime_error("Cannot create output");
        output<<"round,mode,requested_timer_ms,trial,wake_us,producer_delay_us,wait_calls\n";
        // An independent high-resolution timer randomizes the producer's phase.
        // Ordinary sleep_for would align both threads to the same coarse tick.
        HANDLE timer=CreateWaitableTimerExW(nullptr,nullptr,CREATE_WAITABLE_TIMER_HIGH_RESOLUTION,TIMER_ALL_ACCESS);
        if(!timer)throw std::runtime_error("High-resolution waitable timer required");
        const int order[4]={0,1,3,2};
        for(int round=0;round<4;++round)for(int index:order){
            int mode=(index+round)%4;bool event=mode%2==0,high=mode>=2;Period period(high);
            FLegoStateSignal signal;signal.Enable(event);
            std::mutex turn_mutex,poll_mutex;std::condition_variable turn,poll;
            bool requested=false,stopping=false;std::atomic<bool> released{false};
            std::vector<Clock::time_point> issued(250);std::vector<double> delays(250);
            std::thread producer([&]{
                for(int trial=0;trial<250;++trial){
                    std::unique_lock<std::mutex> lock(turn_mutex);turn.wait(lock,[&]{return requested||stopping;});
                    if(stopping)return;requested=false;lock.unlock();
                    auto begin=Clock::now();LARGE_INTEGER due;due.QuadPart=-(1000+(trial*127+round*337)%8000);
                    if(!SetWaitableTimerEx(timer,&due,0,nullptr,nullptr,nullptr,0) || WaitForSingleObject(timer,2000)!=WAIT_OBJECT_0){
                        std::lock_guard<std::mutex> guard(turn_mutex);stopping=true;released.store(true);signal.Notify();return;
                    }
                    issued[trial]=Clock::now();delays[trial]=std::chrono::duration<double,std::micro>(issued[trial]-begin).count();
                    released.store(true,std::memory_order_release);signal.Notify();
                }
            });
            bool failed=false;
            for(int trial=0;trial<250;++trial){
                released.store(false);{std::lock_guard<std::mutex> lock(turn_mutex);requested=true;}turn.notify_one();
                int waits=0;auto deadline=Clock::now()+std::chrono::seconds(3);
                while(true){
                    auto generation=signal.Snapshot();if(released.load(std::memory_order_acquire))break;
                    if(Clock::now()>deadline){failed=true;break;}
                    ++waits;
                    if(event)signal.Wait(generation,200);
                    else {std::unique_lock<std::mutex> lock(poll_mutex);poll.wait_for(lock,std::chrono::microseconds(200));}
                }
                auto seen=Clock::now();{std::lock_guard<std::mutex> lock(turn_mutex);if(stopping)failed=true;}
                if(failed)break;
                output<<round+1<<','<<(event?"event":"poll")<<','<<(high?1:0)<<','<<trial<<','
                    <<std::chrono::duration<double,std::micro>(seen-issued[trial]).count()<<','<<delays[trial]<<','<<waits<<'\n';
            }
            {std::lock_guard<std::mutex> lock(turn_mutex);stopping=true;}turn.notify_all();producer.join();
            output.flush();if(failed)throw std::runtime_error("Signal measurement timed out or timer failed");
        }
        CloseHandle(timer);
        std::cout<<"{\"success\":true,\"rows\":4000,\"signal_header_sha256\":\""<<LEGO_SIGNAL_HEADER_SHA<<"\",\"scope\":\"Isolated CPU primitive; not GPU/model/renderer admission\"}\n";
    }catch(const std::exception& error){std::cerr<<error.what()<<'\n';return 1;}
}
