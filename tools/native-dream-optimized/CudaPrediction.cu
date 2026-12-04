#include "CudaPrediction.h"
#include <cuda_runtime.h>
#include <math_constants.h>
#include <algorithm>
#include <cmath>
#include <climits>
#include <iostream>
#include <stdexcept>
#include <string>

namespace {
void check(cudaError_t code,const char* operation){
    if(code!=cudaSuccess)throw std::runtime_error(std::string(operation)+": "+cudaGetErrorString(code));
}
constexpr int threads=256,capacity=2048;
struct State {
    int device=-1;cudaStream_t stream=nullptr;
    int *device_rows=nullptr,*host_rows=nullptr;
    CompactPrediction *device_results=nullptr,*host_results=nullptr;
    ~State(){
        int old=-1;cudaGetDevice(&old);if(device>=0)cudaSetDevice(device);
        if(stream)cudaStreamSynchronize(stream);
        if(device_rows)cudaFree(device_rows);if(device_results)cudaFree(device_results);
        if(host_rows)cudaFreeHost(host_rows);if(host_results)cudaFreeHost(host_results);
        if(stream)cudaStreamDestroy(stream);if(old>=0 && old!=device)cudaSetDevice(old);
    }
    void init(int selected){
        device=selected;
        check(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking),"create reduction stream");
        check(cudaMalloc(reinterpret_cast<void**>(&device_rows),capacity*sizeof(int)),"allocate row IDs");
        check(cudaMalloc(reinterpret_cast<void**>(&device_results),capacity*sizeof(CompactPrediction)),"allocate predictions");
        check(cudaMallocHost(reinterpret_cast<void**>(&host_rows),capacity*sizeof(int)),"pin row IDs");
        check(cudaMallocHost(reinterpret_cast<void**>(&host_results),capacity*sizeof(CompactPrediction)),"pin predictions");
    }
};
__global__ void reduce_rows(const float* logits,int vocabulary,const int* rows,CompactPrediction* result,bool confidence){
    const float* row=logits+size_t(rows[blockIdx.x])*vocabulary;
    __shared__ float maximum[threads];__shared__ int index[threads],finite[threads];
    __shared__ double sums[threads];
    const int tid=threadIdx.x;float value=-CUDART_INF_F;int best=INT_MAX,valid=1;
    for(int i=tid;i<vocabulary;i+=threads){
        const float x=row[i];if(!isfinite(x)){valid=0;continue;}
        if(x>value || (x==value && i<best)){value=x;best=i;}
    }
    maximum[tid]=value;index[tid]=best;finite[tid]=valid;__syncthreads();
    for(int width=threads/2;width; width/=2){
        if(tid<width){
            const int other=tid+width;finite[tid]&=finite[other];
            if(maximum[other]>maximum[tid] || (maximum[other]==maximum[tid] && index[other]<index[tid])){
                maximum[tid]=maximum[other];index[tid]=index[other];
            }
        }
        __syncthreads();
    }
    if(!finite[0]){if(tid==0)result[blockIdx.x]={-1,0,0};return;}
    if(!confidence){if(tid==0)result[blockIdx.x]={index[0],1,1.0};return;}
    double sum=0;
    for(int i=tid;i<vocabulary;i+=threads)sum=__dadd_rn(sum,exp(__dsub_rn(double(row[i]),double(maximum[0]))));
    sums[tid]=sum;__syncthreads();
    for(int width=threads/2;width;width/=2){if(tid<width)sums[tid]=__dadd_rn(sums[tid],sums[tid+width]);__syncthreads();}
    if(tid==0)result[blockIdx.x]={index[0],1,1.0/sums[0]};
}
struct RestoreDevice {
    int previous;explicit RestoreDevice(int selected){check(cudaGetDevice(&previous),"get CUDA device");if(previous!=selected)check(cudaSetDevice(selected),"select tensor device");}
    ~RestoreDevice(){cudaSetDevice(previous);}
};
}
CudaPrediction::~CudaPrediction(){delete static_cast<State*>(state);}
std::vector<CompactPrediction> CudaPrediction::run(const float* logits,int vocabulary,int total_rows,const std::vector<int>& rows,bool confidence){
    if(!logits || vocabulary<1 || total_rows<1 || rows.empty() || rows.size()>capacity)throw std::invalid_argument("Invalid compact reduction dimensions");
    for(int row:rows)if(row<0 || row>=total_rows)throw std::invalid_argument("Prediction row outside tensor");
    cudaPointerAttributes pointer{};check(cudaPointerGetAttributes(&pointer,logits),"inspect logits CUDA pointer");
    if(pointer.type!=cudaMemoryTypeDevice)throw std::runtime_error("Logits must reside in CUDA device memory");
    RestoreDevice restore(pointer.device);
    auto* selected=static_cast<State*>(state);
    if(!selected){
        selected=new State();try{selected->init(pointer.device);}catch(...){delete selected;throw;}state=selected;
    }
    if(selected->device!=pointer.device)throw std::runtime_error("Context CUDA device changed");
    std::copy(rows.begin(),rows.end(),selected->host_rows);
    check(cudaMemcpyAsync(selected->device_rows,selected->host_rows,rows.size()*sizeof(int),cudaMemcpyHostToDevice,selected->stream),"copy row IDs");
    reduce_rows<<<static_cast<unsigned>(rows.size()),threads,0,selected->stream>>>(logits,vocabulary,selected->device_rows,selected->device_results,confidence);
    check(cudaGetLastError(),"launch prediction reduction");
    check(cudaMemcpyAsync(selected->host_results,selected->device_results,rows.size()*sizeof(CompactPrediction),cudaMemcpyDeviceToHost,selected->stream),"copy compact predictions");
    check(cudaStreamSynchronize(selected->stream),"finish compact prediction work");
    std::vector<CompactPrediction> result(selected->host_results,selected->host_results+rows.size());
    for(auto r:result)if(!r.finite || r.token<0 || r.token>=vocabulary || !std::isfinite(r.confidence) || r.confidence<=0 || r.confidence>1)throw std::runtime_error("Nonfinite or invalid CUDA prediction");
    ++calls;if(!confidence)++argmax_only_calls;h2d_bytes+=rows.size()*sizeof(int);d2h_bytes+=rows.size()*sizeof(CompactPrediction);
    return result;
}
