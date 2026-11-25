#include <algorithm>
#include <array>
#include <cmath>
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <new>

#include "driver/usb_serial_jtag.h"
#include "driver/usb_serial_jtag_vfs.h"
#include "esp_heap_caps.h"
#include "esp_timer.h"
#include "freertos/FreeRTOS.h"
#include "miniz.h"
#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/micro/micro_mutable_op_resolver.h"
#include "tensorflow/lite/schema/schema_generated.h"

#include "fomo_decoder.h"
#include "bbox_decoder.h"
#include "dtnet_decoder.h"

extern const uint8_t kModelData[] asm("_binary_fomo_pilot_int8_tflite_start");
extern const uint8_t kFomo100kModelData[] asm("_binary_fomo100k_int8_tflite_start");
extern const uint8_t kFomo200kModelData[] asm("_binary_fomo200k_int8_tflite_start");
extern const uint8_t kBBoxModelData[] asm("_binary_mbv2_05_bbox_int8_tflite_start");
extern const uint8_t kDTNetCompressed[] asm("_binary_dtnet_model_zlib_start");
extern const uint8_t kDTNetCompressedEnd[] asm("_binary_dtnet_model_zlib_end");

namespace {

constexpr int kInputChannels = 3;
constexpr int kFrameBytes = fomo::kWidth * fomo::kHeight * kInputChannels;
constexpr size_t kArenaBytes = 4 * 1024 * 1024;
constexpr TickType_t kReadTimeout = pdMS_TO_TICKS(2000);
constexpr TickType_t kWriteTimeout = pdMS_TO_TICKS(500);

enum class Model : uint8_t { Fomo, BBox, DTNet, Fomo100k, Fomo200k, Unavailable };

struct ModelInfo {
    const char* id;
    const char* label;
    int params;
    int width;
    int height;
    const char* sha;
};

constexpr ModelInfo kModels[] = {
    {"fomo", "FOMO - 20,952 params", 20952, 128, 96, FOMO_MODEL_SHA},
    {"mbv2_05_bbox", "MobileNetV2 0.5 bbox - 168,504 params (epoch 16)", 168504, 128, 96, BBOX_MODEL_SHA},
    {"dtnet", "DTNet - 197,647 params", 197647, 320, 240, DTNET_MODEL_SHA},
    {"fomo_100k", "FOMO - 98,088 params (epoch 61)", 98088, 128, 96, FOMO100K_MODEL_SHA},
    {"fomo_200k", "FOMO - 196,296 params (background, score 0.70)", 196296, 128, 96, FOMO200K_MODEL_SHA},
};
static_assert(std::size(kModels) == static_cast<size_t>(Model::Unavailable));

constexpr bool IsFomo(Model model) {
    return model == Model::Fomo || model == Model::Fomo100k || model == Model::Fomo200k;
}

uint8_t* LoadDTNet() {
    constexpr uint32_t caps = MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT;
    auto* model = static_cast<uint8_t*>(heap_caps_aligned_alloc(16, DTNET_MODEL_BYTES, caps));
    auto* decoder = static_cast<tinfl_decompressor*>(heap_caps_malloc(sizeof(tinfl_decompressor), caps));
    if (!model || !decoder) {
        heap_caps_free(decoder);
        heap_caps_free(model);
        return nullptr;
    }
    size_t input_bytes = kDTNetCompressedEnd - kDTNetCompressed;
    size_t output_bytes = DTNET_MODEL_BYTES;
    tinfl_init(decoder);
    const auto status = tinfl_decompress(decoder, kDTNetCompressed, &input_bytes, model, model,
                                         &output_bytes, TINFL_FLAG_PARSE_ZLIB_HEADER |
                                         TINFL_FLAG_USING_NON_WRAPPING_OUTPUT_BUF);
    heap_caps_free(decoder);
    if (status != TINFL_STATUS_DONE || output_bytes != DTNET_MODEL_BYTES) {
        heap_caps_free(model);
        return nullptr;
    }
    return model;
}

bool Write(const char* format, ...) {
    std::array<char, 256> text;
    va_list args;
    va_start(args, format);
    const int size = std::vsnprintf(text.data(), text.size(), format, args);
    va_end(args);
    return size > 0 && static_cast<size_t>(size) < text.size() &&
           usb_serial_jtag_write_bytes(text.data(), size, kWriteTimeout) == size;
}

void WriteError(const char* code) {
    Write("FOMO_ERROR {\"code\":\"%s\"}\n", code);
}

bool HasShape(const TfLiteTensor* tensor, int h, int w, int c) {
    return tensor && tensor->type == kTfLiteInt8 && tensor->dims && tensor->dims->size == 4 &&
           tensor->dims->data[0] == 1 && tensor->dims->data[1] == h && tensor->dims->data[2] == w &&
           tensor->dims->data[3] == c && tensor->bytes == static_cast<size_t>(h * w * c) &&
           std::isfinite(tensor->params.scale) && tensor->params.scale > 0;
}

class Detector {
public:
    const char* Initialize() {
        if (resolver_.AddConv2D() != kTfLiteOk || resolver_.AddDepthwiseConv2D() != kTfLiteOk ||
            resolver_.AddAdd() != kTfLiteOk || resolver_.AddConcatenation() != kTfLiteOk ||
            resolver_.AddResizeNearestNeighbor() != kTfLiteOk || resolver_.AddMaxPool2D() != kTfLiteOk) {
            return "model_ops";
        }

        arena_ = static_cast<uint8_t*>(
            heap_caps_aligned_alloc(16, kArenaBytes, MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT));
        if (!arena_) {
            return "psram_arena";
        }

        dtnet_scratch_ = static_cast<dtnet::Scratch*>(heap_caps_malloc(sizeof(dtnet::Scratch),MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT));
        if(!dtnet_scratch_) return "psram_decoder";
        return Select(Model::Fomo200k);
    }

    const char* Select(Model selected) {
        if (interpreter_ && active_ == selected) return nullptr;
        const uint8_t* data = nullptr;
        switch (selected) {
            case Model::Fomo: data = kModelData; break;
            case Model::Fomo100k: data = kFomo100kModelData; break;
            case Model::Fomo200k: data = kFomo200kModelData; break;
            case Model::BBox: data = kBBoxModelData; break;
            case Model::DTNet:
                if (!dtnet_model_) dtnet_model_ = LoadDTNet();
                if (!dtnet_model_) return "dtnet_unpack";
                data = dtnet_model_;
                break;
            case Model::Unavailable: return "bad_model";
        }
        const auto* model = tflite::GetModel(data);
        if (model->version() != TFLITE_SCHEMA_VERSION) return "model_schema";
        if (interpreter_) {
            interpreter_->~MicroInterpreter();
            interpreter_ = nullptr;
        }
        input_ = output_ = fine_ = coarse_ = nullptr;
        active_ = Model::Unavailable;
        std::memset(arena_, 0, kArenaBytes);
        interpreter_ = new (interpreter_storage_) tflite::MicroInterpreter(model, resolver_, arena_, kArenaBytes);
        if (interpreter_->AllocateTensors() != kTfLiteOk) return "allocate_tensors";
        input_ = interpreter_->input(0);
        const auto& info = kModels[static_cast<size_t>(selected)];
        if (!HasShape(input_, info.height, info.width, kInputChannels)) return "tensor_contract";
        if (IsFomo(selected)) {
            if (model->subgraphs()->Get(0)->outputs()->size() != 1) return "tensor_contract";
            output_ = interpreter_->output(0);
            if (!HasShape(output_, fomo::kGridHeight, fomo::kGridWidth, fomo::kChannels)) return "tensor_contract";
        } else if (selected == Model::DTNet) {
            if (model->subgraphs()->Get(0)->outputs()->size() != 2) return "tensor_contract";
            for(int i=0;i<2;++i) {
                auto* tensor=interpreter_->output(i);
                if(HasShape(tensor,30,40,7)) fine_=tensor;
                else if(HasShape(tensor,30,40,4)) coarse_=tensor;
            }
            if(!fine_ || !coarse_) return "tensor_contract";
        } else {
            if (model->subgraphs()->Get(0)->outputs()->size() != 2) return "tensor_contract";
            for(int i=0;i<2;++i) {
                auto* tensor=interpreter_->output(i);
                if(HasShape(tensor,12,16,bbox::kChannels)) fine_=tensor;
                else if(HasShape(tensor,6,8,bbox::kChannels)) coarse_=tensor;
            }
            if(!fine_ || !coarse_) return "tensor_contract";
        }
        active_ = selected;
        for (int pixel = 0; pixel < static_cast<int>(quantize_.size()); ++pixel) {
            const float normalized = selected == Model::DTNet ? pixel / 255.0F : pixel / 127.5F - 1.0F;
            const int value = std::lrint(normalized / input_->params.scale) + input_->params.zero_point;
            quantize_[pixel] = static_cast<int8_t>(std::clamp(value, -128, 127));
        }
        return nullptr;
    }

    const ModelInfo& Info() const { return kModels[static_cast<size_t>(active_)]; }
    const char* ModelId() const { return Info().id; }
    int Width() const { return Info().width; }
    int Height() const { return Info().height; }
    int FrameBytes() const { return Width()*Height()*3; }

    void WriteReady() const {
        Write("FOMO_READY {\"width\":%d,\"height\":%d,\"bytes\":%d,\"arena_used\":%zu,"
              "\"arena_bytes\":%zu,\"model_id\":\"%s\",", Width(), Height(), FrameBytes(),
              interpreter_->arena_used_bytes(), kArenaBytes, ModelId());
        Write("\"sha256\":\"%s\",\"models\":[", Info().sha);
        const char* separator = "";
        for (const auto& model : kModels) {
            Write("%s{\"id\":\"%s\",\"label\":\"%s\",\"params\":%d,\"width\":%d,\"height\":%d}",
                  separator, model.id, model.label, model.params, model.width, model.height);
            separator = ",";
        }
        Write("]}\n");
    }

    bool ReadFrame() const {
        std::array<uint8_t, 1024> chunk;
        int offset = 0;
        while (offset < FrameBytes()) {
            const int size = usb_serial_jtag_read_bytes(
                chunk.data(), std::min(FrameBytes() - offset, static_cast<int>(chunk.size())), kReadTimeout);
            if (size <= 0) {
                return false;
            }
            for (int index = 0; index < size; ++index) {
                input_->data.int8[offset + index] = quantize_[chunk[index]];
            }
            offset += size;
        }
        return true;
    }

    void InvokeAndWrite() const {
        const int64_t start = esp_timer_get_time();
        const auto status = interpreter_->Invoke();
        const int64_t invoke_us = esp_timer_get_time() - start;
        if (status != kTfLiteOk) {
            WriteError("invoke");
            return;
        }

        if (!Write("FOMO_RESULT {\"width\":%d,\"height\":%d,\"invoke_us\":%lld,\"model_id\":\"%s\",\"detections\":[",
                   Width(), Height(), static_cast<long long>(invoke_us), ModelId())) {
            return;
        }

        const char* separator = "";
        bool output_ok = true;
        if (IsFomo(active_)) {
            fomo::Decode(output_->data.int8, output_->params.scale, [&](const fomo::Detection& d) {
                output_ok = Write("%s{\"class_id\":%d,\"label\":\"%s\",\"score\":%.5f,"
                                  "\"xyxy\":[%d,%d,%d,%d],\"centroid\":[%.2f,%.2f],\"cells\":%d}",
                                  separator, d.class_id, fomo::kLabels[d.class_id], d.score,
                                  d.x1, d.y1, d.x2, d.y2, d.x, d.y, d.cells);
                separator = ",";
                return output_ok;
            }, active_ == Model::Fomo200k ? FOMO200K_SCORE_THRESHOLD :
               active_ == Model::Fomo100k ? FOMO100K_SCORE_THRESHOLD : fomo::kThreshold);
        } else if(active_ == Model::DTNet) {
            const bbox::Tensor cls{fine_->data.int8,30,40,fine_->params.scale,fine_->params.zero_point};
            const bbox::Tensor box{coarse_->data.int8,30,40,coarse_->params.scale,coarse_->params.zero_point};
            dtnet::Decode(cls,box,0.30F,*dtnet_scratch_,[&](const bbox::Detection& d) {
                output_ok = Write("%s{\"class_id\":%d,\"label\":\"%s\",\"score\":%.5f,"
                                  "\"xyxy\":[%.3f,%.3f,%.3f,%.3f]}", separator,d.class_id,
                                  fomo::kLabels[d.class_id],d.score,d.x1,d.y1,d.x2,d.y2);
                separator=",";
                return output_ok;
            });
        } else {
            const bbox::Tensor fine{fine_->data.int8,12,16,fine_->params.scale,fine_->params.zero_point};
            const bbox::Tensor coarse{coarse_->data.int8,6,8,coarse_->params.scale,coarse_->params.zero_point};
            bbox::Decode(fine,coarse,BBOX_SCORE_THRESHOLD,bbox_scratch_,[&](const bbox::Detection& d) {
                output_ok = Write("%s{\"class_id\":%d,\"label\":\"%s\",\"score\":%.5f,"
                                  "\"xyxy\":[%.3f,%.3f,%.3f,%.3f]}", separator,d.class_id,
                                  fomo::kLabels[d.class_id],d.score,d.x1,d.y1,d.x2,d.y2);
                separator=",";
                return output_ok;
            });
        }
        Write(output_ok ? "]}\n" : "\n");
    }

private:
    tflite::MicroMutableOpResolver<6> resolver_;
    dtnet::Scratch* dtnet_scratch_ = nullptr;
    uint8_t* dtnet_model_ = nullptr;
    uint8_t* arena_ = nullptr;
    alignas(tflite::MicroInterpreter) uint8_t interpreter_storage_[sizeof(tflite::MicroInterpreter)];
    Model active_ = Model::Unavailable;
    mutable bbox::Scratch bbox_scratch_;
    TfLiteTensor* fine_ = nullptr;
    TfLiteTensor* coarse_ = nullptr;
    tflite::MicroInterpreter* interpreter_ = nullptr;
    TfLiteTensor* input_ = nullptr;
    TfLiteTensor* output_ = nullptr;
    std::array<int8_t, 256> quantize_{};
};

enum class Command { kPing, kFrame, kSelect, kFrameLarge, kInvalid };

Command ReadCommand(Model& selected) {
    std::array<char, 64> header;
    size_t size = 0;
    bool overflow = false;
    for (;;) {
        char byte;
        if (usb_serial_jtag_read_bytes(&byte, 1, kReadTimeout) != 1) {
            size = 0;
            overflow = false;
            continue;
        }
        if (byte == '\n') {
            break;
        }
        if (size < header.size()) {
            header[size++] = byte;
        } else {
            overflow = true;
        }
    }

    if (!overflow) {
        constexpr char select_prefix[] = "FOMO MODEL ";
        constexpr size_t prefix_size = sizeof(select_prefix) - 1;
        constexpr char large_frame[] = "FOMO 230400";
        if(size == sizeof(large_frame)-1 && std::memcmp(header.data(),large_frame,size)==0) return Command::kFrameLarge;
        if (size > prefix_size && std::memcmp(header.data(), select_prefix, prefix_size) == 0) {
            for (size_t index = 0; index < std::size(kModels); ++index) {
                const char* id = kModels[index].id;
                if (std::strlen(id) == size - prefix_size &&
                    std::memcmp(header.data() + prefix_size, id, size - prefix_size) == 0) {
                    selected = static_cast<Model>(index);
                    return Command::kSelect;
                }
            }
        }
        if (size == sizeof("FOMO PING") - 1 && std::memcmp(header.data(), "FOMO PING", size) == 0) {
            return Command::kPing;
        }
        static_assert(kFrameBytes == 36864);
        if (size == sizeof("FOMO 36864") - 1 && std::memcmp(header.data(), "FOMO 36864", size) == 0) {
            return Command::kFrame;
        }
    }
    return Command::kInvalid;
}

}  // namespace

extern "C" void app_main() {
    usb_serial_jtag_driver_config_t usb_config{
        .tx_buffer_size = 4096,
        .rx_buffer_size = 40960,
    };
    if (usb_serial_jtag_driver_install(&usb_config) != ESP_OK) {
        std::puts("FOMO_ERROR {\"code\":\"usb_driver\"}");
        return;
    }
    usb_serial_jtag_vfs_use_driver();

    static Detector detector;
    const char* setup_error = detector.Initialize();
    if (setup_error) {
        WriteError(setup_error);
    } else {
        detector.WriteReady();
    }

    for (;;) {
        Model selected = Model::Fomo;
        const auto command = ReadCommand(selected);
        if (command == Command::kInvalid) {
            WriteError("bad_header");
        } else if (setup_error) {
            WriteError(setup_error);
        } else if (command == Command::kSelect) {
            const char* error = detector.Select(selected);
            if(error) {
                setup_error = detector.Select(Model::Fomo);
                WriteError(error);
            } else detector.WriteReady();
        } else if (command == Command::kPing) {
            detector.WriteReady();
        } else if ((command == Command::kFrameLarge ? 230400 : 36864) != detector.FrameBytes()) {
            WriteError("frame_size");
        } else if (!detector.ReadFrame()) {
            WriteError("frame_timeout");
        } else {
            detector.InvokeAndWrite();
        }
    }
}
