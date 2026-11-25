#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>

namespace bbox {
constexpr int kClasses = 7;
constexpr int kFields = 5 + kClasses;
constexpr int kChannels = 3 * kFields;
constexpr int kMaxCandidates = (12*16 + 6*8)*3;
constexpr int kMaxDetections = 100;

struct Tensor {
    const int8_t* data;
    int height;
    int width;
    float scale;
    int zero_point;
};
struct Detection {
    int class_id;
    float x1, y1, x2, y2, score;
};
struct Scratch {
    std::array<Detection, kMaxCandidates> candidates;
    std::array<bool, kMaxCandidates> removed;
};
inline float Sigmoid(float v) { return 1.0F / (1.0F + std::exp(-std::clamp(v, -30.0F, 30.0F))); }
inline float IoU(const Detection& a, const Detection& b) {
    const float intersection = std::max(0.0F, std::min(a.x2,b.x2)-std::max(a.x1,b.x1)) *
                               std::max(0.0F, std::min(a.y2,b.y2)-std::max(a.y1,b.y1));
    const float total = (a.x2-a.x1)*(a.y2-a.y1) + (b.x2-b.x1)*(b.y2-b.y1) - intersection;
    return total > 0 ? intersection/total : 0;
}

template<typename Emit>
void Suppress(int count, Scratch& scratch, Emit emit) {
    auto& boxes = scratch.candidates;
    // Stable sorting retains row/column/anchor order at equal confidence.
    // Insertion sort avoids dynamic allocation on the microcontroller.
    for (int i=1; i<count; ++i) {
        const auto value=boxes[i];
        int j=i;
        while(j>0 && boxes[j-1].score<value.score) { boxes[j]=boxes[j-1]; --j; }
        boxes[j]=value;
    }
    scratch.removed.fill(false);
    int emitted=0;
    for(int i=0; i<count && emitted<kMaxDetections; ++i) {
        if(scratch.removed[i]) continue;
        if(!emit(boxes[i])) return;
        ++emitted;
        for(int j=i+1; j<count; ++j) {
            if(boxes[i].class_id==boxes[j].class_id && IoU(boxes[i],boxes[j])>.5F) scratch.removed[j]=true;
        }
    }
}

template<typename Emit>
void Decode(Tensor fine, Tensor coarse, float threshold, Scratch& scratch, Emit emit) {
    constexpr float anchors[2][3][2]={{{6,8},{10,12},{15,18}},{{20,24},{30,36},{46,56}}};
    const Tensor tensors[]={fine,coarse};
    int count=0;
    for(int level=0;level<2;++level) {
        const auto& t=tensors[level];
        const float stride=128.0F/t.width;
        for(int y=0;y<t.height;++y) for(int x=0;x<t.width;++x) for(int a=0;a<3;++a) {
            const int8_t* row=t.data+(y*t.width+x)*kChannels+a*kFields;
            const auto logit=[&](int i){ return (static_cast<int>(row[i])-t.zero_point)*t.scale; };
            int cls=0;
            for(int c=1;c<kClasses;++c) if(row[5+c]>row[5+cls]) cls=c;
            const float score=Sigmoid(logit(4))*Sigmoid(logit(5+cls));
            if(score<threshold) continue;
            const float cx=(x+Sigmoid(logit(0)))*stride, cy=(y+Sigmoid(logit(1)))*stride;
            const float w=anchors[level][a][0]*std::exp(std::clamp(logit(2),-4.0F,4.0F));
            const float h=anchors[level][a][1]*std::exp(std::clamp(logit(3),-4.0F,4.0F));
            const Detection d{cls,std::clamp(cx-w/2,0.0F,128.0F),std::clamp(cy-h/2,0.0F,96.0F),
                              std::clamp(cx+w/2,0.0F,128.0F),std::clamp(cy+h/2,0.0F,96.0F),score};
            if(d.x2>d.x1 && d.y2>d.y1 && count<kMaxCandidates) scratch.candidates[count++]=d;
        }
    }
    Suppress(count,scratch,emit);
}
} // namespace bbox
