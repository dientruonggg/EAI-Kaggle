#include <array>
#include <cassert>
#include <cmath>
#include "bbox_decoder.h"

int main() {
    std::array<int8_t, 12*16*36> fine;
    std::array<int8_t, 6*8*36> coarse;
    fine.fill(-120); coarse.fill(-120);
    bbox::Scratch scratch;
    int count=0;
    auto decode = [&](auto emit) {
        bbox::Decode({fine.data(),12,16,.1F,0}, {coarse.data(),6,8,.1F,0}, .3F, scratch, emit);
    };
    decode([&](const bbox::Detection&){ ++count; return true; });
    assert(count==0);
    const int offset=(2*16+3)*36;
    for(int i=0;i<4;++i) fine[offset+i]=0;
    fine[offset+4]=40; fine[offset+5]=40;
    decode([&](const bbox::Detection& d) {
        ++count;
        assert(d.class_id==0);
        assert(std::abs(d.x1-25)<.001F && std::abs(d.y1-16)<.001F);
        assert(std::abs(d.x2-31)<.001F && std::abs(d.y2-24)<.001F);
        assert(d.score>.96F && d.score<.97F);
        return true;
    });
    assert(count==1);
    // Separate quantization zero-points must preserve the same logits.
    for(auto& v:fine) v+=3;
    count=0;
    bbox::Decode({fine.data(),12,16,.1F,3}, {coarse.data(),6,8,.1F,0}, .3F, scratch,
        [&](const bbox::Detection& d){ ++count; assert(d.class_id==0); assert(std::abs(d.x1-25)<.001F);return true; });
    assert(count==1);
    bbox::Detection a{0,10,10,30,30,.9F}, b{0,11,11,29,29,.8F}, c{1,11,11,29,29,.7F};
    scratch.candidates[0]=a; scratch.candidates[1]=b; scratch.candidates[2]=c;
    count=0;
    bbox::Suppress(3, scratch, [&](const bbox::Detection& d){ ++count; assert(d.score==.9F || d.class_id==1);return true; });
    assert(count==2);
}
