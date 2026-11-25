# FOMO 100k · Handoff cho GPU owner và phiên tích hợp

MobileNetV2 alpha 1.0 ImageNet, tap `block_6_expand_relu`, Conv2D 1×1 160 ReLU rồi 8 logits. Tổng gồm BN **98.088**. H5 Keras 128 no-top SHA-256 `31150c34687a0e3f78a2bd0a8009ac321b966d10f3b184be4ff34c752f9dbe7f`. Dùng cùng `experiments/mobilenet_bbox05/split.json`, SHA-256 `52df45d65c5b61ec59ebd1c38c34da586108d6a77a6e7cc69c6686a3d4279ef1`. Loader kiểm hash từng ảnh và nhãn. Train/dev/val = 4.800/600/600, calibration 192 ảnh train chọn seed 20261121. Test không được đọc. Smoke riêng chỉ đọc ảnh train.

## Contract

- RGB từ ảnh gốc đúng hướng, `INTER_AREA` resize trực tiếp về W=128, H=96. Input NHWC `[1,96,128,3]`. FP32 `rgb/127.5 - 1`. INT8 chuẩn hóa rồi chia scale, cộng zero point, round-to-nearest ties-to-even và clip [-128,127].
- Raw output NHWC `[1,12,16,8]`, stride 8, logits theo channel `background, bottle, cup, phone, book, mouse, box, toy_car`. Dequantize rồi softmax theo trục lớp. Giữ ô foreground có argmax đúng lớp và xác suất đạt threshold đã khóa. Gom ô kề 4 cạnh theo lớp. Tâm là `(mean_col+0.5,mean_row+0.5)*8`. Nhân theo tỷ lệ Wgốc/128 và Hgốc/96 nếu cần tọa độ nguồn. Mỗi component đếm 1. Không có bbox.
- `contract.json` của đúng artifact cung cấp tên/index/shape/scale/zero-point, threshold, SHA, kích thước và audit op/version. Dùng `BUILTIN_REF` cho output INT8 golden. Các số smoke chỉ áp dụng bản smoke và chưa chứng minh tương đương TFLM trên kit.

## Lệnh giao GPU owner

Từ gốc repo có các module `small_detectors`, `mobilenet_bbox05` và split khóa. `TF_PY` là Python chạy TensorFlow 2.19 với NumPy và OpenCV. `DATASET` chứa `official/train/{images,labels}`. `FOMO_H5` và `BBOX_H5` là hai H5 ImageNet riêng. Chạy train sau khi job .5 nhường GPU. Chọn `BATCH` và `GPU_CAP_MIB` theo tài nguyên đo được. Các thư mục output phải mới.

```bash
lab=experiments/fomo_100k
CUDA_VISIBLE_DEVICES=0 "${TF_PY:?}" -B "$lab/run.py" train \
  --dataset "${DATASET:?}" --weights "${FOMO_H5:?}" --device gpu \
  --gpu-memory-mib "${GPU_CAP_MIB:?}" --batch "${BATCH:?}" --epochs 18 --warm 2 \
  --out "$lab/trained"
CUDA_VISIBLE_DEVICES=-1 "$TF_PY" -B "$lab/run.py" evaluate \
  --dataset "$DATASET" --weights "$FOMO_H5" --checkpoint "$lab/trained/epoch-18.weights.h5" \
  --bbox-weights "${BBOX_H5:?}" --bbox-checkpoint "${BBOX_CKPT:?}" \
  --bbox-contract "${BBOX_CONTRACT:?}" --out "$lab/export"
CUDA_VISIBLE_DEVICES=-1 "$TF_PY" -B "$lab/run.py" replay --out "$lab/export"
```

Train warm-up 2 epoch rồi fine-tune, giữ BN inference, augment lật ngang và đổi sáng nhẹ. Bản .5 phải cùng checkpoint với INT8 theo SHA của contract. Mỗi model chọn một ngưỡng trên **dev FP32**, ưu tiên centroid F1, sau đó LIST, sai số đếm và ngưỡng cao hơn. Dùng lại ngưỡng đã khóa cho FP32 và INT8. Cả hai dùng cùng 600 ảnh val và matching 1:1 tham lam theo khoảng cách, cùng lớp, bán kính 8 px tại 128×96. LIST kiểm đúng toàn bộ số lượng từng lớp. Latency p50/p95 dùng một ảnh mỗi lần, CPU một luồng, 5 warm-up, đo gọi inference và đọc output. Hai bản INT8 cùng `BUILTIN_REF`. Thời gian này không bao gồm tiền/hậu xử lý và chưa có số đo ESP32 cho FOMO 100k.

## Smoke đã kiểm

Một optimizer step trên 4 ảnh train, 8 ảnh train calibration, hai cụm 4 ảnh train để thử quy trình chọn ngưỡng và chấm. `smoke-ref/results.json` ghi cả FOMO và .5 epoch 3 ở FP32/INT8. Các số này chỉ kiểm đường chạy. `smoke-ref/contract.json` khóa TFLite 163.216 byte, SHA-256 `3f5a19ad93c5276f97463b9039344e8f5ffbd6e2cc22f2e67fcd0906e251708c`. Graph có ADD v2, CONV_2D v3 và DEPTHWISE_CONV_2D v3. Lượt replay riêng bằng BUILTIN_REF khớp input/output từng byte và centroid của ảnh 03222. Chưa có checkpoint GPU, số liệu 600 ảnh validation hoặc tốc độ ESP32 cho ứng viên này.
