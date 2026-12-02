#include "ReferenceSampler.h"
#include <cassert>
#include <limits>
int main() {
    using namespace lego_diffusion;
    assert(prediction_row(5,0,1)==4);
    assert(prediction_row(5,3,1)==7);
    assert(prediction_row(5,0,0)==5);
    assert((transfer_schedule(10,4)==std::vector<int>{3,3,2,2}));
    const float uncertain[]={4,3.9f}, certain[]={3,-3}, tied[]={2,2};
    auto a=predict(uncertain,2), b=predict(certain,2);
    assert(a.token==0 && b.token==0 && b.confidence>a.confidence);
    assert(predict(tied,2).token==0);
    assert((select({a,b},{0,1},1)==std::vector<int>{1}));
    assert((select({b,b},{1,0},1)==std::vector<int>{0}));
    bool rejected=false;
    try {transfer_schedule(16,64);} catch(const std::invalid_argument&) {rejected=true;}
    assert(rejected);
    const float invalid[]={std::numeric_limits<float>::quiet_NaN()};
    rejected=false;try {predict(invalid,1);} catch(const std::runtime_error&) {rejected=true;}
    assert(rejected);
}
