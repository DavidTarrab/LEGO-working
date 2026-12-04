#pragma once
#include <cstdint>
#include <vector>

// Input must belong to a completed CUDA producer, in contiguous row-major F32.
// No graph/model changes; this is a separate reduction after the producer fence.
struct CompactPrediction { int token; int finite; double confidence; };
static_assert(sizeof(CompactPrediction)==16,"Compact prediction ABI");
class CudaPrediction {
    void* state=nullptr;
public:
    uint64_t d2h_bytes=0,h2d_bytes=0,calls=0,argmax_only_calls=0;
    CudaPrediction()=default;
    CudaPrediction(const CudaPrediction&)=delete;
    CudaPrediction& operator=(const CudaPrediction&)=delete;
    ~CudaPrediction();
    void reset_counts(){d2h_bytes=h2d_bytes=calls=argmax_only_calls=0;}
    std::vector<CompactPrediction> run(const float* device_logits,int vocabulary,int total_rows,
                                     const std::vector<int>& rows,bool confidence);
};
