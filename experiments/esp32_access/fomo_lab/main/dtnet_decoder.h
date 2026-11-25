#pragma once
#include "bbox_decoder.h"

namespace dtnet {
constexpr int kCandidates=30*40*7;
struct Scratch {
    std::array<bbox::Detection,kCandidates> candidates;
    std::array<bool,kCandidates> removed;
};
template<typename Emit>
void Decode(bbox::Tensor cls, bbox::Tensor box, float threshold, Scratch& scratch, Emit emit) {
    int count=0;
    for(int y=0;y<30;++y) for(int x=0;x<40;++x) {
        const int cell=y*40+x;
        const float cx=(x+.5F)*8,cy=(y+.5F)*8;
        float distance[4];
        for(int d=0;d<4;++d) distance[d]=bbox::Sigmoid((static_cast<int>(box.data[cell*4+d])-box.zero_point)*box.scale)*160;
        for(int c=0;c<7;++c) {
            const float score=bbox::Sigmoid((static_cast<int>(cls.data[cell*7+c])-cls.zero_point)*cls.scale);
            if(score<threshold) continue;
            scratch.candidates[count++]={c,std::clamp(cx-distance[0],0.0F,320.0F),std::clamp(cy-distance[1],0.0F,240.0F),
                 std::clamp(cx+distance[2],0.0F,320.0F),std::clamp(cy+distance[3],0.0F,240.0F),score};
        }
    }
    std::sort(scratch.candidates.begin(),scratch.candidates.begin()+count,
        [](const bbox::Detection& a,const bbox::Detection& b){return a.score>b.score;});
    scratch.removed.fill(false);
    int emitted=0;
    for(int i=0;i<count && emitted<bbox::kMaxDetections;++i) {
        if(scratch.removed[i]) continue;
        if(!emit(scratch.candidates[i])) return;
        ++emitted;
        for(int j=i+1;j<count;++j) {
            if(scratch.candidates[i].class_id==scratch.candidates[j].class_id &&
                bbox::IoU(scratch.candidates[i],scratch.candidates[j])>.65F) scratch.removed[j]=true;
        }
    }
}
} // namespace dtnet
