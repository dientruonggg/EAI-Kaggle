#include "infer.h"
#include <cmath>
#include <cstring>
#include "esp_heap_caps.h"
#include "esp_log.h"
#include "esp_nn_multicore.h"
#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/micro/micro_mutable_op_resolver.h"
#include "tensorflow/lite/micro/schema/schema_generated.h"
#include "fpn_bbox_decoder.h"
#include "model_config.h"

static const char *TAG = "infer";

static tflite::MicroInterpreter *s_det, *s_txt;
static TfLiteTensor *s_p3_cls, *s_p3_box, *s_p4_cls, *s_p4_box;
static fpn_bbox::Scratch256 *s_fpn_scratch;
static int8_t s_lut[256];

static bool has_shape(const TfLiteTensor *t, int h, int w, int c)
{
    return t && t->type == kTfLiteInt8 && t->dims && t->dims->size == 4 &&
           t->dims->data[0] == 1 && t->dims->data[1] == h &&
           t->dims->data[2] == w && t->dims->data[3] == c &&
           std::isfinite(t->params.scale) && t->params.scale > 0;
}

static tflite::MicroInterpreter *load(const unsigned char *data, int arena_kb, const char *name)
{
    static tflite::MicroMutableOpResolver<RESOLVER_SIZE> ops;
    static bool ops_ready;
    if (!ops_ready) { REGISTER_OPS(ops); ops_ready = true; }
    const tflite::Model *model = tflite::GetModel(data);
    if (model->version() != TFLITE_SCHEMA_VERSION) {
        ESP_LOGE(TAG, "%s: wrong schema version", name);
        return nullptr;
    }
    uint8_t *arena = (uint8_t *)heap_caps_aligned_alloc(16, arena_kb * 1024, MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT);
    if (!arena) {
        ESP_LOGE(TAG, "%s: failed %d KB PSRAM alloc", name, arena_kb);
        return nullptr;
    }
    auto *it = new tflite::MicroInterpreter(model, ops, arena, arena_kb * 1024);
    if (it->AllocateTensors() != kTfLiteOk) {
        ESP_LOGE(TAG, "%s: AllocateTensors failed", name);
        return nullptr;
    }
    ESP_LOGI(TAG, "%s OK | arena %u / %d KB", name, (unsigned)it->arena_used_bytes() / 1024, arena_kb);
    return it;
}

int infer_init(void)
{
    esp_nn_dual_core_enable();
    ESP_LOGI(TAG, "esp_nn dual_core=%s", esp_nn_dual_core_active() ? "ON" : "OFF");

    s_fpn_scratch = (fpn_bbox::Scratch256 *)heap_caps_malloc(sizeof(fpn_bbox::Scratch256), MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT);
    s_det = load(DET_MODEL_DATA, DET_ARENA_KB, "detection");
    s_txt = load(TXT_MODEL_DATA, TXT_ARENA_KB, "textcnn");
    if (!s_fpn_scratch || !s_det || !s_txt) {
        s_det = s_txt = nullptr;
        return -1;
    }

    TfLiteTensor *in = s_det->input(0);
    if (in->type != kTfLiteInt8 || in->bytes != IMG_BYTES || s_det->outputs_size() != 4) {
        ESP_LOGE(TAG, "detection: expected int8 1x192x256x3 and 4 outputs");
        s_det = s_txt = nullptr;
        return -1;
    }
    s_p3_cls = s_p3_box = s_p4_cls = s_p4_box = nullptr;
    for (size_t i = 0; i < 4; ++i) {
        TfLiteTensor *t = s_det->output(i);
        if (has_shape(t, fpn_bbox::kFineH256, fpn_bbox::kFineW256, NUM_CLASSES)) s_p3_cls = t;
        else if (has_shape(t, fpn_bbox::kFineH256, fpn_bbox::kFineW256, 4)) s_p3_box = t;
        else if (has_shape(t, fpn_bbox::kCoarseH256, fpn_bbox::kCoarseW256, NUM_CLASSES)) s_p4_cls = t;
        else if (has_shape(t, fpn_bbox::kCoarseH256, fpn_bbox::kCoarseW256, 4)) s_p4_box = t;
    }
    if (!s_p3_cls || !s_p3_box || !s_p4_cls || !s_p4_box) {
        ESP_LOGE(TAG, "detection: output head shapes mismatch");
        s_det = s_txt = nullptr;
        return -1;
    }
    for (int v = 0; v < 256; v++) {
        float norm = v / 127.5F - 1.0F;
        int q = (int)std::lrint(norm / in->params.scale) + in->params.zero_point;
        s_lut[v] = (int8_t)(q < -128 ? -128 : (q > 127 ? 127 : q));
    }

    if (s_txt->output(0)->dims->data[s_txt->output(0)->dims->size - 1] != NUM_INTENTS) {
        ESP_LOGE(TAG, "textcnn: expected %d intents", NUM_INTENTS);
        s_det = s_txt = nullptr;
        return -1;
    }
    ESP_LOGI(TAG, "vocab %d words", VOCAB_LEN);
    return 0;
}

static float deq(const TfLiteTensor *t, int i)
{
    return t->type == kTfLiteInt8 ? (t->data.int8[i] - t->params.zero_point) * t->params.scale : t->data.f[i];
}

int infer_detect_th(const uint8_t *rgb, det_t *out, int max, float thresh)
{
    if (!s_det) return -1;
    if (thresh < 0.15F || thresh > 0.90F) thresh = CONF_THRESH;
    TfLiteTensor *in = s_det->input(0);
    /* Auto-contrast nhe cho anh OV7670 (khong anh huong anh flat_gray co hi-lo < 30) */
    uint32_t hist[256] = {0};
    const int npix = IMG_W * IMG_H;
    for (int i = 0; i < IMG_BYTES; i += 3) {
        const uint8_t y = (uint8_t)((rgb[i] * 77U + rgb[i + 1] * 150U + rgb[i + 2] * 29U) >> 8);
        hist[y]++;
    }
    int lo = 0, hi = 255;
    uint32_t acc = 0;
    for (int v = 0; v < 256; ++v) { acc += hist[v]; if (acc >= (uint32_t)(npix / 100)) { lo = v; break; } }
    acc = 0;
    for (int v = 255; v >= 0; --v) { acc += hist[v]; if (acc >= (uint32_t)(npix / 100)) { hi = v; break; } }
    if (hi - lo >= 30 && (lo > 15 || hi < 238)) {
        uint8_t stretch[256];
        const float scale = 242.0F / (float)(hi - lo);
        for (int v = 0; v < 256; ++v) {
            int sv = (int)std::lrint((v - lo) * scale) + 6;
            stretch[v] = (uint8_t)(sv < 0 ? 0 : (sv > 255 ? 255 : sv));
        }
        for (int i = 0; i < IMG_BYTES; i++) in->data.int8[i] = s_lut[stretch[rgb[i]]];
    } else {
        for (int i = 0; i < IMG_BYTES; i++) in->data.int8[i] = s_lut[rgb[i]];
    }
    if (s_det->Invoke() != kTfLiteOk) return -1;

    const bbox::Tensor p3c{s_p3_cls->data.int8, fpn_bbox::kFineH256, fpn_bbox::kFineW256, s_p3_cls->params.scale, s_p3_cls->params.zero_point};
    const bbox::Tensor p3b{s_p3_box->data.int8, fpn_bbox::kFineH256, fpn_bbox::kFineW256, s_p3_box->params.scale, s_p3_box->params.zero_point};
    const bbox::Tensor p4c{s_p4_cls->data.int8, fpn_bbox::kCoarseH256, fpn_bbox::kCoarseW256, s_p4_cls->params.scale, s_p4_cls->params.zero_point};
    const bbox::Tensor p4b{s_p4_box->data.int8, fpn_bbox::kCoarseH256, fpn_bbox::kCoarseW256, s_p4_box->params.scale, s_p4_box->params.zero_point};
    int count = 0;
    fpn_bbox::Decode256(p3c, p3b, p4c, p4b, thresh, *s_fpn_scratch, [&](const bbox::Detection &d) {
        if (count >= max) return false;
        out[count++] = det_t{
            d.class_id,
            d.score,
            d.x1 / (float)IMG_W,
            d.y1 / (float)IMG_H,
            d.x2 / (float)IMG_W,
            d.y2 / (float)IMG_H,
        };
        ESP_LOGI(TAG, "  det[%d] cls=%d score=%.3f box=[%.1f,%.1f,%.1f,%.1f]",
                 count - 1, d.class_id, d.score, d.x1, d.y1, d.x2, d.y2);
        return true;
    });
    return count;
}

int infer_detect(const uint8_t *rgb, det_t *out, int max)
{
    return infer_detect_th(rgb, out, max, CONF_THRESH);
}

int infer_intent(const char *norm_q)
{
    if (!s_txt) return -1;
    int32_t ids[SEQ_LEN];
    tokenize(norm_q, VOCAB_DATA, VOCAB_LEN, ids);
    TfLiteTensor *in = s_txt->input(0);
    for (int i = 0; i < SEQ_LEN; i++) {
        if (in->type == kTfLiteInt64) in->data.i64[i] = ids[i];
        else if (in->type == kTfLiteInt32) in->data.i32[i] = ids[i];
        else if (in->type == kTfLiteFloat32) in->data.f[i] = ids[i];
        else { ESP_LOGE(TAG, "textcnn: unsupported input type %d", in->type); return -1; }
    }
    if (s_txt->Invoke() != kTfLiteOk) {
        ESP_LOGE(TAG, "textcnn: Invoke() failed for q='%s' (in_type=%d)", norm_q, (int)in->type);
        return -1;
    }
    TfLiteTensor *o = s_txt->output(0);
    int best = 0;
    for (int k = 1; k < NUM_INTENTS; k++) if (deq(o, k) > deq(o, best)) best = k;
    return best;
}
