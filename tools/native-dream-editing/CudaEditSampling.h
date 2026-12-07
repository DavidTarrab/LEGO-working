#pragma once
#include "CudaPrediction.h"
#include <cstdint>

#ifdef __CUDACC__
#define EDIT_HD __host__ __device__
#else
#define EDIT_HD
#endif
EDIT_HD inline double edit_uniform(uint64_t seed,int step,int position){
    uint64_t x=seed ^ (uint64_t(step+1)*0x9e3779b97f4a7c15ULL) ^ (uint64_t(position+1)*0xd1b54a32d192ed03ULL);
    x=(x^(x>>30))*0xbf58476d1ce4e5b9ULL;x=(x^(x>>27))*0x94d049bb133111ebULL;x^=x>>31;
    return (double(x>>11)+0.5)/9007199254740992.0;
}
#undef EDIT_HD

struct CudaEditSampling {
    void* state=nullptr;
    uint64_t calls=0,d2h_bytes=0,h2d_bytes=0;
    ~CudaEditSampling();
    void reset(){calls=d2h_bytes=h2d_bytes=0;}
    std::vector<CompactPrediction> run(const float* logits,int vocabulary,int total_rows,
        const std::vector<int>& rows,const std::vector<int>& positions,
        double temperature,double top_p,bool entropy,uint64_t seed,int step);
};
