#include "CudaEditSampling.h"
#include <cuda_runtime.h>
#include <cub/cub.cuh>
#include <algorithm>
#include <cmath>
#include <climits>
#include <stdexcept>
#include <string>

namespace {
void check(cudaError_t code,const char* what){if(code!=cudaSuccess)throw std::runtime_error(std::string(what)+": "+cudaGetErrorString(code));}
struct State {
    cudaStream_t stream=nullptr;int device=-1;
    float *keys=nullptr,*sorted=nullptr;int *ids=nullptr,*sorted_ids=nullptr,*rows=nullptr,*positions=nullptr,*offsets=nullptr,*valid=nullptr;
    CompactPrediction* results=nullptr;void* scratch=nullptr;size_t capacity=0,scratch_capacity=0;
    ~State(){int old=-1;cudaGetDevice(&old);if(device>=0)cudaSetDevice(device);if(stream)cudaStreamSynchronize(stream);
        cudaFree(keys);cudaFree(sorted);cudaFree(ids);cudaFree(sorted_ids);cudaFree(rows);cudaFree(positions);cudaFree(offsets);cudaFree(valid);cudaFree(results);cudaFree(scratch);
        if(stream)cudaStreamDestroy(stream);if(old>=0 && old!=device)cudaSetDevice(old);}
    void init(int selected){device=selected;check(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking),"create sampling stream");
        check(cudaMalloc((void**)&rows,2048*sizeof(int)),"sampling rows");check(cudaMalloc((void**)&positions,2048*sizeof(int)),"sampling positions");
        check(cudaMalloc((void**)&offsets,2049*sizeof(int)),"sampling offsets");check(cudaMalloc((void**)&valid,sizeof(int)),"sampling finite flag");
        check(cudaMalloc((void**)&results,2048*sizeof(CompactPrediction)),"sampling results");}
    void reserve(size_t count){if(count<=capacity)return;check(cudaStreamSynchronize(stream),"finish previous sampling");
        cudaFree(keys);keys=nullptr;cudaFree(sorted);sorted=nullptr;cudaFree(ids);ids=nullptr;cudaFree(sorted_ids);sorted_ids=nullptr;
        check(cudaMalloc((void**)&keys,count*sizeof(float)),"sampling keys");check(cudaMalloc((void**)&sorted,count*sizeof(float)),"sorted keys");
        check(cudaMalloc((void**)&ids,count*sizeof(int)),"sampling IDs");check(cudaMalloc((void**)&sorted_ids,count*sizeof(int)),"sorted IDs");capacity=count;}
};
__global__ void gather(const float* logits,int vocabulary,int n,const int* rows,float* keys,int* ids,int* offsets,int* valid,double temperature){
    int i=blockIdx.x*blockDim.x+threadIdx.x,total=n*vocabulary;
    if(i<total){int row=i/vocabulary,col=i%vocabulary;float x=logits[size_t(rows[row])*vocabulary+col];
        if(!isfinite(x))atomicExch(valid,0);keys[i]=float(double(x)/temperature);ids[i]=col;}
    if(i<=n)offsets[i]=i*vocabulary;
}
__global__ void draw(const float* sorted,const int* ids,int vocabulary,const int* positions,
                     double top_p,bool entropy,uint64_t seed,int step,CompactPrediction* result){
    int row=blockIdx.x,tid=threadIdx.x;const float* values=sorted+size_t(row)*vocabulary;
    __shared__ double sums[256];double maximum=values[0],sum=0;
    for(int i=tid;i<vocabulary;i+=256)sum+=exp(double(values[i])-maximum);
    sums[tid]=sum;__syncthreads();
    for(int width=128;width;width/=2){if(tid<width)sums[tid]+=sums[tid+width];__syncthreads();}
    if(tid==0){
        double retained=0;int count=0;
        do{retained+=exp(double(values[count])-maximum);++count;}while(count<vocabulary && retained<=top_p*sums[0]);
        double target=edit_uniform(seed,step,positions[row])*retained,cdf=0,score=0;int chosen=count-1;
        bool found=false;
        for(int i=0;i<count;++i){double probability=exp(double(values[i])-maximum)/retained;
            cdf+=probability;if(!found && cdf>=target/retained){chosen=i;found=true;}
            if(entropy)score+=probability*log(probability+1e-10);
        }
        if(!entropy)score=exp(double(values[chosen])-maximum)/retained;
        result[row]={ids[size_t(row)*vocabulary+chosen],1,score};
    }
}
}
CudaEditSampling::~CudaEditSampling(){delete static_cast<State*>(state);}
std::vector<CompactPrediction> CudaEditSampling::run(const float* logits,int vocabulary,int total_rows,
    const std::vector<int>& rows,const std::vector<int>& positions,double temperature,double top_p,bool entropy,uint64_t seed,int step){
    if(!logits || vocabulary<1 || rows.empty() || rows.size()>2048 || positions.size()!=rows.size() ||
       !std::isfinite(temperature) || temperature<.05 || temperature>2 || !std::isfinite(top_p) || top_p<=0 || top_p>1 ||
       size_t(vocabulary)*rows.size()>INT_MAX || step<0)throw std::invalid_argument("Invalid GPU sampling configuration");
    for(size_t i=0;i<rows.size();++i)if(rows[i]<0 || rows[i]>=total_rows || positions[i]<0)throw std::invalid_argument("Invalid sampling row");
    cudaPointerAttributes pointer{};check(cudaPointerGetAttributes(&pointer,logits),"sampling tensor pointer");
    if(pointer.type!=cudaMemoryTypeDevice)throw std::runtime_error("Sampling logits are not device resident");
    int previous=-1;check(cudaGetDevice(&previous),"sampling current device");if(previous!=pointer.device)check(cudaSetDevice(pointer.device),"sampling tensor device");
    struct Restore{int device;~Restore(){cudaSetDevice(device);}} restore{previous};
    auto* s=static_cast<State*>(state);if(!s){s=new State();try{s->init(pointer.device);}catch(...){delete s;throw;}state=s;}
    if(s->device!=pointer.device)throw std::runtime_error("Sampling device changed");
    int n=int(rows.size()),items=n*vocabulary;s->reserve(items);
    check(cudaMemcpyAsync(s->rows,rows.data(),n*sizeof(int),cudaMemcpyHostToDevice,s->stream),"copy sampling rows");
    check(cudaMemcpyAsync(s->positions,positions.data(),n*sizeof(int),cudaMemcpyHostToDevice,s->stream),"copy sampling positions");
    check(cudaMemsetAsync(s->valid,1,sizeof(int),s->stream),"initialize sampling validity");
    gather<<<(std::max(items,n+1)+255)/256,256,0,s->stream>>>(logits,vocabulary,n,s->rows,s->keys,s->ids,s->offsets,s->valid,temperature);
    check(cudaGetLastError(),"gather sampling logits");
    size_t bytes=0;
    check(cub::DeviceSegmentedRadixSort::SortPairsDescending(nullptr,bytes,s->keys,s->sorted,s->ids,s->sorted_ids,items,n,s->offsets,s->offsets+1,0,32,s->stream),"size segmented sort");
    if(bytes>s->scratch_capacity){cudaFree(s->scratch);s->scratch=nullptr;check(cudaMalloc(&s->scratch,bytes),"allocate segmented sort scratch");s->scratch_capacity=bytes;}
    check(cub::DeviceSegmentedRadixSort::SortPairsDescending(s->scratch,bytes,s->keys,s->sorted,s->ids,s->sorted_ids,items,n,s->offsets,s->offsets+1,0,32,s->stream),"sort nucleus logits");
    draw<<<n,256,0,s->stream>>>(s->sorted,s->sorted_ids,vocabulary,s->positions,top_p,entropy,seed,step,s->results);
    check(cudaGetLastError(),"sample nucleus rows");
    std::vector<CompactPrediction> result(n);int valid=0;
    check(cudaMemcpyAsync(result.data(),s->results,n*sizeof(CompactPrediction),cudaMemcpyDeviceToHost,s->stream),"copy sampled predictions");
    check(cudaMemcpyAsync(&valid,s->valid,sizeof(int),cudaMemcpyDeviceToHost,s->stream),"copy sampling finite flag");
    check(cudaStreamSynchronize(s->stream),"finish nucleus sampling");
    if(valid==0)throw std::runtime_error("Nonfinite sampling logits");
    for(auto r:result)if(r.token<0 || r.token>=vocabulary || !std::isfinite(r.confidence))throw std::runtime_error("Invalid sampled token or confidence");
    ++calls;h2d_bytes+=n*2*sizeof(int);d2h_bytes+=n*sizeof(CompactPrediction)+sizeof(int);return result;
}
