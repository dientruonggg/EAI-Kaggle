#pragma once
#include "logic.h"

#ifdef __cplusplus
extern "C" {
#endif

#define IMG_W 256
#define IMG_H 192
#define IMG_BYTES (IMG_W * IMG_H * 3)

int infer_init(void);
int infer_detect(const uint8_t *rgb, det_t *out, int max);
int infer_detect_th(const uint8_t *rgb, det_t *out, int max, float thresh);
int infer_intent(const char *norm_q);

#ifdef __cplusplus
}
#endif
