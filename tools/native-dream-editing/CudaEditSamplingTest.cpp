#include "CudaEditSampling.h"
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <iostream>
#include <numeric>
#include <stdexcept>

static void check(cudaError_t value){if(value!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(value));}
int main(){try{
    constexpr int vocab=9,rows=3;std::vector<float> logits={3,2,1,0,-1,-2,-3,-4,-5,0,0,0,0,0,0,0,0,0,-2,-1,0,1,2,3,4,5,6};
    float* device=nullptr;check(cudaMalloc((void**)&device,logits.size()*sizeof(float)));check(cudaMemcpy(device,logits.data(),logits.size()*sizeof(float),cudaMemcpyHostToDevice));
    CudaEditSampling sampler;int fixtures=0;double max_error=0;
    for(double temperature:{.2,.6,1.0})for(double p:{.5,.95,1.0,1.0/3})for(bool entropy:{false,true}){
        auto actual=sampler.run(device,vocab,rows,{0,1,2},{0,5,9},temperature,p,entropy,77,3);
        for(int r=0;r<rows;++r){
            std::vector<int> order(vocab);std::iota(order.begin(),order.end(),0);
            std::stable_sort(order.begin(),order.end(),[&](int a,int b){return logits[r*vocab+a]>logits[r*vocab+b];});
            std::vector<double> weight(vocab);double total=0;float maximum=float(double(logits[r*vocab+order[0]])/temperature);
            for(int i=0;i<vocab;++i){weight[i]=std::exp(double(float(double(logits[r*vocab+order[i]])/temperature))-maximum);total+=weight[i];}
            int n=0;double retained=0;do{retained+=weight[n++];}while(n<vocab && retained<=p*total);
            double target=edit_uniform(77,3,std::vector<int>{0,5,9}[r]),cdf=0,score=0;int chosen=n-1;bool found=false;
            for(int i=0;i<n;++i){double probability=weight[i]/retained;cdf+=probability;if(!found && cdf>=target){chosen=i;found=true;}if(entropy)score+=probability*std::log(probability+1e-10);}
            if(!entropy)score=weight[chosen]/retained;
            double error=std::abs(score-actual[r].confidence);max_error=std::max(max_error,error);
            if(actual[r].token!=order[chosen] || error>1e-10)throw std::runtime_error("GPU nucleus/entropy reference differs");++fixtures;
        }
    }
    auto first=sampler.run(device,vocab,rows,{1},{8},.6,.95,false,1,4);
    auto repeat=sampler.run(device,vocab,rows,{1},{8},.6,.95,false,1,4);
    if(first[0].token!=repeat[0].token)throw std::runtime_error("Seeded GPU sampling is not repeatable");++fixtures;
    for(double t:{0.0,-1.0,3.0}){bool rejected=false;try{sampler.run(device,vocab,rows,{0},{0},t,.95,false,1,0);}catch(const std::invalid_argument&){rejected=true;}if(!rejected)throw std::runtime_error("Invalid sampling temperature accepted");++fixtures;}
    cudaFree(device);std::cout<<"{\"success\":true,\"gpu_sampling_fixtures\":"<<fixtures<<",\"maximum_probability_or_entropy_error\":"<<max_error<<"}\n";return 0;
}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}}
