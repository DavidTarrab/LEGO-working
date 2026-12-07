#include "CudaPrediction.h"
#include "ReferenceSampler.h"
#include <cuda_runtime.h>
#include <iostream>
#include <limits>
#include <random>
#include <stdexcept>

static void require(bool value,const char* message){if(!value)throw std::runtime_error(message);}
static void cuda_check(cudaError_t value){if(value!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(value));}
int main(){
    float* device=nullptr;
    try{
        CudaPrediction reducer;std::mt19937 random(991713);std::uniform_real_distribution<float> uniform(-40,40);
        double maximum_error=0;int checked=0,rejections=0;
        for(int vocabulary:{1,7,257,152064}){
            std::vector<float> values(size_t(5)*vocabulary);
            for(float& value:values)value=uniform(random);
            values[0]=100;values[vocabulary-1]=100; // tied maximum must select position 0
            cuda_check(cudaMalloc(reinterpret_cast<void**>(&device),values.size()*sizeof(float)));
            cuda_check(cudaMemcpy(device,values.data(),values.size()*sizeof(float),cudaMemcpyHostToDevice));
            const std::vector<int> rows={4,0,2};auto result=reducer.run(device,vocabulary,5,rows,true);
            auto repeated=reducer.run(device,vocabulary,5,rows,true);auto greedy=reducer.run(device,vocabulary,5,rows,false);
            for(size_t i=0;i<rows.size();++i){
                auto expected=lego_diffusion::predict(values.data()+size_t(rows[i])*vocabulary,vocabulary);
                maximum_error=std::max(maximum_error,std::abs(result[i].confidence-expected.confidence));
                require(result[i].token==expected.token && std::abs(result[i].confidence-expected.confidence)<=1e-10,"Actual CUDA/CPU FP64 prediction differs");
                require(repeated[i].token==result[i].token && repeated[i].confidence==result[i].confidence,"Nondeterministic CUDA reduction");
                require(greedy[i].token==expected.token,"Argmax-only path changed token");++checked;
            }
            require(result[1].token==0,"Argmax tie did not choose lowest index");
            for(float bad:{std::numeric_limits<float>::quiet_NaN(),std::numeric_limits<float>::infinity(),-std::numeric_limits<float>::infinity()}){
                const float saved=values[0];values[0]=bad;cuda_check(cudaMemcpy(device,values.data(),values.size()*sizeof(float),cudaMemcpyHostToDevice));
                bool rejected=false;try{reducer.run(device,vocabulary,5,{0},true);}catch(const std::runtime_error&){rejected=true;}
                require(rejected,"Nonfinite logits accepted");++rejections;values[0]=saved;
            }
            bool rejected=false;try{reducer.run(device,vocabulary,5,{5},true);}catch(const std::invalid_argument&){rejected=true;}
            require(rejected,"Out-of-range row accepted");++rejections;cuda_check(cudaFree(device));device=nullptr;
        }
        std::cout<<"{\"success\":true,\"actual_cuda_rows_checked\":"<<checked<<",\"invalid_inputs_rejected\":"<<rejections<<",\"maximum_confidence_abs_error\":"<<maximum_error<<"}\n";
        return 0;
    }catch(const std::exception& error){if(device)cudaFree(device);std::cerr<<error.what()<<'\n';return 1;}
}
