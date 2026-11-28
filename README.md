# Hồ Sơ Nộp Bài Vòng Chung Kết — Edge AI Challenge 2026 (Lần 2)

**Đội thi:** `DT^2` (Kaggle: `thithnhti`)  
**Hạn nộp:** 20:00 ngày 28/11/2026  
**Lịch thi Chung Kết:** 13:30 ngày 29/11/2026 — Phòng C2.211

---

## 1. Tuân Thủ Quy Định Kỹ Thuật Phần Cứng (ESP32-S3 + OV7670)
- **Single-model Detection, 1 forward pass/ảnh** (không ensemble, không TTA).
- **Detection (`DTNet-MBV2-256`):**
  - Kiến trúc: `MobileNetV2 (alpha=0.5)` ImageNet pretrained + `SPPF` (MaxPool 5×5) + nhánh chi tiết `P2` + FPN 2 tầng `P3/P4` + Decoupled Heads.
  - Tổng tham số (gồm cả `BatchNorm` running mean/var): **`193,942` params** (`< 200,000`, dư `6,058` params).
  - Input: **`256×192` RGB** (`int8`, `<= 320×240`).
  - Output: 4 tensor `int8` tách biệt (`p3_cls [1,24,32,7]`, `p3_box [1,24,32,4]`, `p4_cls [1,12,16,7]`, `p4_box [1,12,16,4]`).
  - Kích thước Full INT8 `.tflite`: **`350,912 B` (`343 KB`)** (`<= 1.5 MiB`).
  - Ops TFLite Micro: `CONV_2D`, `DEPTHWISE_CONV_2D`, `ADD`, `CONCATENATION`, `RESIZE_NEAREST_NEIGHBOR`, `MAX_POOL_2D`.
  - Tốc độ đo trực tiếp trên ESP32-S3 (240 MHz, Dual-Core `esp_nn`, `-O2`, Octal PSRAM 80 MHz): **`707.1 ms`**.
- **Intent (`Vietnamese Question TextCNN`):**
  - Input: `[1, 18]` `int32` token IDs (`vocab 251` từ tiếng Việt không dấu).
  - 5 lớp: `COUNT, EXIST, LIST, LOCATION, OUT_OF_SCOPE`.
  - Kích thước `.tflite`: **`38,592 B` (`38 KB`)**, tổng tham số `< 40,000` (`Detect + Intent < 240,000 <= 400,000`).
- **Tổng thời gian suy luận trên ESP32-S3:** ~`0.71 s` (Detect + Intent) + ~`0.2–0.3 s` (OV7670 capture) ≈ **`1.0 s`** (`<< 5.0 s` giới hạn BTC).

---

## 2. Thành Phần Nộp Bài Đầy Đủ (Checklist BTC)
1. **Dữ liệu huấn luyện (Dataset):**
   - Dữ liệu cuộc thi `egde-ai-challenge-2026-lan-2-qualifiers` (`4,799` ảnh EAI train + `intent_train.csv`).
   - Dữ liệu bổ sung ngoài:
     - COCO 2017 (`nikitamanaenkov/microsoft-coco-2017`, loại toàn bộ ID dev/val).
     - LVIS v1 (`box`, `carton`, `crate`) & `toy-car-parking-detection` (`219` ảnh `toy_car`), đóng gói tại `thithnhti/eai2026-finals-extras`.
   - Trọng số pretrained ImageNet: `mobilenet_v2_weights_tf_dim_ordering_tf_kernels_0.5_224_no_top.h5`.
2. **Notebook huấn luyện End-to-End (Detect + Intent → INT8 → `.cc`):**
   - `kaggle_finals/eai2026_dtnet_mbv2_256_kaggle_finals.ipynb`
   - Chạy end-to-end từ dữ liệu thô, train PyTorch/Keras, lượng tử hóa Full INT8 và xuất tự động `det_model.cc`, `det_model.h`, `textcnn_model.cc`, `textcnn_model.h`, `vocab.cc`, `vocab.h`.
3. **Mã nguồn Firmware ESP32-S3 Chung Kết:**
   - `firmware/finals/` (tương thích ESP-IDF `>= 5.1`, đã kiểm chứng build trên ESP-IDF `v6.1.1`).
   - Bao gồm sẵn `main/models/det_model.cc`, `main/models/textcnn_model.cc`, `main/models/vocab.cc`, driver OV7670 (`main/cam.c`), Wi-Fi SoftAP offline (`ESP32S3-INFER` / `12345678`, `http://192.168.4.1/`), và giao diện web thi 10 câu.

---

## 3. Lệnh Build & Flash Firmware ESP32-S3
```bash
cd firmware/finals
idf.py set-target esp32s3
idf.py build
idf.py -p /dev/ttyACM0 flash
```
