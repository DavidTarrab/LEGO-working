#pragma once
#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <vector>

namespace lego_diffusion {
inline int prediction_row(int prompt,int position,int shift) {
    if(prompt<1 || position<0 || (shift!=0 && shift!=1))throw std::invalid_argument("Invalid prediction alignment");
    return prompt+position-shift;
}
struct Prediction { int token; double confidence; };
inline Prediction predict(const float* logits, int vocab) {
    if (vocab<=0) throw std::invalid_argument("Empty vocabulary");
    int best=0;
    for(int i=0;i<vocab;++i) {
        if(!std::isfinite(logits[i])) throw std::runtime_error("Nonfinite model logit");
        if(logits[i]>logits[best]) best=i;
    }
    double sum=0;
    for(int i=0;i<vocab;++i) sum+=std::exp(double(logits[i])-logits[best]);
    return {best,1.0/sum};
}
inline std::vector<int> transfer_schedule(int tokens,int steps) {
    if(tokens<1 || tokens>2048 || steps<1 || steps>tokens) throw std::invalid_argument("Require 1 <= steps <= tokens <= 2048");
    std::vector<int> counts(steps,tokens/steps);
    for(int i=0;i<tokens%steps;++i) ++counts[i];
    return counts;
}
inline std::vector<int> select(const std::vector<Prediction>& predictions,const std::vector<int>& masked,int k) {
    if(k<0 || k>int(masked.size())) throw std::invalid_argument("Invalid transfer count");
    auto order=masked;
    std::partial_sort(order.begin(),order.begin()+k,order.end(),[&](int a,int b){
        return predictions[a].confidence==predictions[b].confidence ? a<b : predictions[a].confidence>predictions[b].confidence;
    });
    order.resize(k);
    return order;
}
}
