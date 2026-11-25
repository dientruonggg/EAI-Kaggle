#include <array>
#include <cassert>
#include <cmath>
#include <memory>
#include "dtnet_decoder.h"
int main() {
    std::array<int8_t,30*40*7> classes;
    std::array<int8_t,30*40*4> boxes;
    classes.fill(-120);boxes.fill(0);
    auto scratch=std::make_unique<dtnet::Scratch>();
    int n=0;
    dtnet::Decode({classes.data(),30,40,.1F,0},{boxes.data(),30,40,.1F,0},.3F,*scratch,
      [&](const bbox::Detection&){++n;return true;});
    assert(n==0);
    classes[(10*40+20)*7+2]=40;
    dtnet::Decode({classes.data(),30,40,.1F,0},{boxes.data(),30,40,.1F,0},.3F,*scratch,
      [&](const bbox::Detection& d){
        ++n; assert(d.class_id==2);
        assert(std::abs(d.x1-84)<.001F && std::abs(d.y1-4)<.001F);
        assert(std::abs(d.x2-244)<.001F && std::abs(d.y2-164)<.001F);
        assert(d.score>.98F);return true;
      });
    assert(n==1);
}
