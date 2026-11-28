#pragma once

#include <algorithm>
#include <array>

#include "bbox_decoder.h"

namespace fpn_bbox {

constexpr int kWidth = 192;
constexpr int kHeight = 144;
constexpr int kFineW = 24;
constexpr int kFineH = 18;
constexpr int kFineStride = 8;
constexpr int kCoarseW = 12;
constexpr int kCoarseH = 9;
constexpr int kCoarseStride = 16;
constexpr int kCandidates = kFineH * kFineW + kCoarseH * kCoarseW;
constexpr float kMaxDistStrides = 12.0F;

constexpr int kWidth256 = 256;
constexpr int kHeight256 = 192;
constexpr int kFineW256 = 32;
constexpr int kFineH256 = 24;
constexpr int kCoarseW256 = 16;
constexpr int kCoarseH256 = 12;
constexpr int kCandidates256 = kFineH256 * kFineW256 + kCoarseH256 * kCoarseW256;
constexpr float kMaxDistStrides256 = 16.0F;

constexpr float kSameClassNmsIoU = 0.30F;
constexpr float kCrossClassNmsIoU = 0.45F;
constexpr float kSameClassIoMin = 0.55F;
constexpr float kCrossClassIoMin = 0.70F;

template <int MaxCandidates>
struct ScratchBuffer {
    std::array<bbox::Detection, MaxCandidates> candidates;
    std::array<bool, MaxCandidates> removed;
};

using Scratch = ScratchBuffer<kCandidates>;
using Scratch256 = ScratchBuffer<kCandidates256>;

template <int Width, int Height, int MaxCandidates, typename Emit>
void DecodeSpec(bbox::Tensor p3_cls, bbox::Tensor p3_box,
                bbox::Tensor p4_cls, bbox::Tensor p4_box,
                float max_dist_strides, float threshold,
                ScratchBuffer<MaxCandidates>& scratch, Emit emit) {
    struct Level {
        bbox::Tensor cls;
        bbox::Tensor box;
        int stride;
    };
    const Level levels[] = {
        {p3_cls, p3_box, kFineStride},
        {p4_cls, p4_box, kCoarseStride},
    };
    int count = 0;
    for (const auto& lvl : levels) {
        const float stride = static_cast<float>(lvl.stride);
        const float max_dist = max_dist_strides * stride;
        for (int y = 0; y < lvl.cls.height; ++y) {
            for (int x = 0; x < lvl.cls.width; ++x) {
                const int cell = y * lvl.cls.width + x;
                int best_c = -1;
                float best_score = threshold;
                for (int c = 0; c < bbox::kClasses; ++c) {
                    const float logit =
                        (static_cast<int>(lvl.cls.data[cell * bbox::kClasses + c]) - lvl.cls.zero_point) *
                        lvl.cls.scale;
                    const float score = bbox::Sigmoid(logit);
                    if (best_c < 0 ? score >= best_score : score > best_score) {
                        best_score = score;
                        best_c = c;
                    }
                }
                if (best_c < 0) continue;
                const float cx = (x + 0.5F) * stride;
                const float cy = (y + 0.5F) * stride;
                float dist[4];
                for (int d = 0; d < 4; ++d) {
                    const float logit =
                        (static_cast<int>(lvl.box.data[cell * 4 + d]) - lvl.box.zero_point) *
                        lvl.box.scale;
                    dist[d] = bbox::Sigmoid(logit) * max_dist;
                }
                const float x1 = std::clamp(cx - dist[0], 0.0F, static_cast<float>(Width));
                const float y1 = std::clamp(cy - dist[1], 0.0F, static_cast<float>(Height));
                const float x2 = std::clamp(cx + dist[2], 0.0F, static_cast<float>(Width));
                const float y2 = std::clamp(cy + dist[3], 0.0F, static_cast<float>(Height));
                if (x2 > x1 && y2 > y1 && count < MaxCandidates) {
                    scratch.candidates[count++] = {best_c, x1, y1, x2, y2, best_score};
                }
            }
        }
    }

    // Stable zero-allocation insertion sort (descending score; retains level/row/col order on ties).
    auto& boxes = scratch.candidates;
    for (int i = 1; i < count; ++i) {
        const auto value = boxes[i];
        int j = i;
        while (j > 0 && boxes[j - 1].score < value.score) {
            boxes[j] = boxes[j - 1];
            --j;
        }
        boxes[j] = value;
    }

    scratch.removed.fill(false);
    int emitted = 0;
    for (int i = 0; i < count && emitted < bbox::kMaxDetections; ++i) {
        if (scratch.removed[i]) continue;
        if (!emit(boxes[i])) return;
        ++emitted;
        for (int j = i + 1; j < count; ++j) {
            if (scratch.removed[j]) continue;
            const bool same_cls = (boxes[i].class_id == boxes[j].class_id);
            const float limit = same_cls ? kSameClassNmsIoU : kCrossClassNmsIoU;
            const float iomin_limit = same_cls ? kSameClassIoMin : kCrossClassIoMin;
            const float ix1 = std::max(boxes[i].x1, boxes[j].x1);
            const float iy1 = std::max(boxes[i].y1, boxes[j].y1);
            const float ix2 = std::min(boxes[i].x2, boxes[j].x2);
            const float iy2 = std::min(boxes[i].y2, boxes[j].y2);
            const float inter = std::max(0.0F, ix2 - ix1) * std::max(0.0F, iy2 - iy1);
            const float area_i = (boxes[i].x2 - boxes[i].x1) * (boxes[i].y2 - boxes[i].y1);
            const float area_j = (boxes[j].x2 - boxes[j].x1) * (boxes[j].y2 - boxes[j].y1);
            const float min_area = std::min(area_i, area_j);
            const float iomin = (min_area > 0.0F) ? (inter / min_area) : 0.0F;
            if (bbox::IoU(boxes[i], boxes[j]) > limit || iomin > iomin_limit) {
                scratch.removed[j] = true;
            }
        }
    }
}

template <typename Emit>
void Decode(bbox::Tensor p3_cls, bbox::Tensor p3_box,
            bbox::Tensor p4_cls, bbox::Tensor p4_box,
            float threshold, Scratch& scratch, Emit emit) {
    DecodeSpec<kWidth, kHeight, kCandidates>(
        p3_cls, p3_box, p4_cls, p4_box, kMaxDistStrides, threshold, scratch, emit);
}

template <typename Emit>
void Decode256(bbox::Tensor p3_cls, bbox::Tensor p3_box,
               bbox::Tensor p4_cls, bbox::Tensor p4_box,
               float threshold, Scratch256& scratch, Emit emit) {
    DecodeSpec<kWidth256, kHeight256, kCandidates256>(
        p3_cls, p3_box, p4_cls, p4_box, kMaxDistStrides256, threshold, scratch, emit);
}

}  // namespace fpn_bbox
