#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <utility>

namespace fomo {

constexpr int kWidth = 128;
constexpr int kHeight = 96;
constexpr int kStride = 8;
constexpr int kGridWidth = kWidth / kStride;
constexpr int kGridHeight = kHeight / kStride;
constexpr int kCells = kGridWidth * kGridHeight;
constexpr char const* kLabels[] = {"bottle", "cup", "phone", "book", "mouse", "box", "toy_car"};
constexpr int kChannels = 1 + std::size(kLabels);
constexpr float kThreshold = 0.18F;

struct Detection {
    int class_id;
    int x1;
    int y1;
    int x2;
    int y2;
    float x;
    float y;
    float score;
    int cells;
};

template <typename Emit>
void Decode(const int8_t* logits, float scale, Emit emit, float threshold = kThreshold) {
    std::array<int, kCells> classes{};
    std::array<float, kCells> scores{};
    for (int cell = 0; cell < kCells; ++cell) {
        const int8_t* channels = logits + cell * kChannels;
        const int winner = std::max_element(channels, channels + kChannels) - channels;
        if (winner == 0) {
            continue;
        }

        // The common zero point cancels when the maximum logit is subtracted.
        float sum = 0;
        for (int channel = 0; channel < kChannels; ++channel) {
            sum += std::exp((channels[channel] - channels[winner]) * scale);
        }
        scores[cell] = 1.0F / sum;
        if (scores[cell] >= threshold) {
            classes[cell] = winner;
        }
    }

    std::array<int, kCells> queue{};
    for (int seed = 0; seed < kCells; ++seed) {
        const int channel = classes[seed];
        if (channel == 0) {
            continue;
        }

        const int seed_x = seed % kGridWidth;
        const int seed_y = seed / kGridWidth;
        int min_x = seed_x;
        int max_x = seed_x;
        int min_y = seed_y;
        int max_y = seed_y;
        int sum_x = 0;
        int sum_y = 0;
        float score = 0;

        int count = 1;
        queue[0] = seed;
        classes[seed] = 0;

        for (int current = 0; current < count; ++current) {
            const int cell = queue[current];
            const int x = cell % kGridWidth;
            const int y = cell / kGridWidth;
            min_x = std::min(min_x, x);
            max_x = std::max(max_x, x);
            min_y = std::min(min_y, y);
            max_y = std::max(max_y, y);
            sum_x += x;
            sum_y += y;
            score = std::max(score, scores[cell]);

            constexpr std::pair<int, int> offsets[] = {{-1, 0}, {1, 0}, {0, -1}, {0, 1}};
            for (const auto& [dx, dy] : offsets) {
                const int nx = x + dx;
                const int ny = y + dy;
                if (nx < 0 || nx >= kGridWidth || ny < 0 || ny >= kGridHeight) {
                    continue;
                }
                const int neighbor = ny * kGridWidth + nx;
                if (classes[neighbor] == channel) {
                    classes[neighbor] = 0;
                    queue[count++] = neighbor;
                }
            }
        }

        const Detection detection{
            channel - 1,
            min_x * kStride,
            min_y * kStride,
            (max_x + 1) * kStride,
            (max_y + 1) * kStride,
            (static_cast<float>(sum_x) / count + 0.5F) * kStride,
            (static_cast<float>(sum_y) / count + 0.5F) * kStride,
            score,
            count,
        };
        if (!emit(detection)) {
            return;
        }
    }
}

}  // namespace fomo
