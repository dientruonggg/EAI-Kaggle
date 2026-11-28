#pragma once
#include "det_model.h"
#include "textcnn_model.h"
#include "vocab.h"

#define DET_MODEL_DATA   det_model
#define TXT_MODEL_DATA   textcnn_model
#define VOCAB_DATA       vocab
#define VOCAB_LEN        vocab_len

#define DET_ARENA_KB     1280   /* PSRAM; DTNet-MBV2-256 peak ~824 KB */
#define TXT_ARENA_KB     128
#define CONF_THRESH      0.45F

#define RESOLVER_SIZE    16
#define REGISTER_OPS(r) do { \
    (r).AddConv2D(); \
    (r).AddDepthwiseConv2D(); \
    (r).AddAdd(); \
    (r).AddConcatenation(); \
    (r).AddResizeNearestNeighbor(); \
    (r).AddMaxPool2D(); \
    (r).AddDequantize(); \
    (r).AddExpandDims(); \
    (r).AddFullyConnected(); \
    (r).AddGather(); \
    (r).AddLess(); \
    (r).AddReduceMax(); \
    (r).AddReshape(); \
    (r).AddSelectV2(); \
    (r).AddSoftmax(); \
} while (0)
