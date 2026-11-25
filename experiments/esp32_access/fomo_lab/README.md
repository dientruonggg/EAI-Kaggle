# Firmware lab đa mô hình

## Web test FOMO 196k · 25/11/2026

Firmware bổ sung `fomo_200k`, FOMO 196.296 tham số có train ảnh nền, và chọn model này khi khởi động. Artifact: `experiments/fomo_200k/results-hyperparameters-20261123/long-winner/fomo200k_int8.tflite`, 280.216 byte, SHA-256 `269383c336e4fc38230d5e0b3b57eba7ec4200ca11cce182663bfe233749653a`. Ngưỡng softmax 0,70 ưu tiên giảm báo nhầm. Các model cũ vẫn có thể chọn trên web qua danh sách từ `FOMO_READY`.

`partitions.csv` giữ nguyên NVS, PHY và offset app 0x10000, tăng factory app lên 2 MiB để chứa cả năm model. Khi nâng kit từ bản app 1 MiB, phải sao lưu flash và kiểm tra bảng phân vùng thực tế trước; chỉ dùng bảng mới nếu không có phân vùng khác trong vùng mở rộng 0x110000–0x210000. Cần nạp cả bảng phân vùng tại 0x8000 và app; không chỉ nạp app như các lượt cũ.

Đã build và nạp bản năm model trên kit USB hiện tại. App 1.313.632 byte; esptool xác minh hash sau ghi. Log khởi động xác nhận đúng SHA FOMO 196k và arena dùng 433.548 byte. Web test qua HTTP → USB → ESP đổi cả năm model và suy luận thành công, sau đó giữ `fomo_200k`. Trên ảnh validation `06456` chuyển JPEG quality 95, model trả 6/7 vật thể (thiếu `book`), Invoke 563,988 ms. Ảnh xám đồng nhất trả 0 vật thể. Đây là smoke test triển khai, không thay thế đánh giá camera thực tế. Bộ kiểm tra host gồm 14 test đã qua, hai decoder native bbox/DTNet cũng đã qua.

## Bản bốn model · 21/11/2026

Firmware chứa FOMO 20.952 và 98.088 tham số, MobileNetV2 0.5 bbox epoch 16 và DTNet Full-6K. Khi đổi model, firmware hủy `MicroInterpreter` cũ và tái dùng arena 4 MiB PSRAM. Arena đã đo lần lượt 233.596, 428.012, 277.848 và 1.564.280 byte. DTNet được nén zlib trong app và giải nén một lần vào PSRAM khi chọn lần đầu. CMake kiểm hash model gốc và ESP32-S3 kiểm checksum zlib khi giải nén.

`FOMO MODEL <id>` nhận `fomo`, `fomo_100k`, `mbv2_05_bbox` hoặc `dtnet`. `FOMO_READY` trả `model_id`, width/height/bytes, SHA và danh sách model. Frame sau đó dùng `FOMO 36864` cho input 128×96 hoặc `FOMO 230400` cho DTNet 320×240. Kết quả kèm `model_id`. Khi đổi thất bại, firmware thử khôi phục FOMO 20k và báo lỗi. Host đóng serial để tránh gắn nhầm phản hồi.

Model và hash được khóa trong `main/CMakeLists.txt`. Bản năm model cần cả FOMO 196k ở trên và ba bản xuất lab dưới đây. Đặt các tệp tại đúng đường dẫn trước khi build. DTNet có sẵn trong repo.

- FOMO: `experiments/small_detectors/coco_eai_artifacts/fomo_pilot_int8.tflite`.
- FOMO 100k epoch 61: `experiments/fomo_100k/export-20261123-e61/fomo100k_int8.tflite`, 163.216 B, SHA `dace59d1f1ed08080ca514287d8c635b0af85828058aee49b242454ced2e099a`, threshold 0,70. Trên 600 ảnh validation, F1 tâm vật thể đạt 81,11% INT8, tăng 4,97 điểm phần trăm so với epoch 5.
- MobileNetV2 0.5: `experiments/mobilenet_bbox05/export-20261121-ep16/mobilenet_bbox05_int8.tflite`, 302.688 B, SHA `afff2b4f766a2ec96ad5016175ea455f7fd42141f993b3a70ee5f143657b5f20`, threshold UI 0,60 chọn bằng F1 tâm vật trên dev.
- DTNet: `artifacts/release_frozen/weights/dtnet_nwd_tal_full6k_int8.tflite`, SHA `e09e29a9a508313bae4b902590084da1abf0dff5312deaa400ef6b8e2725fbde`. UI lab dùng score 0,30 và NMS IoU 0,65; release Kaggle vẫn giữ threshold 0,020 riêng.

MBV2 bbox dùng NMS theo lớp IoU 0,50, cap 100. Trên ảnh 06456 đã resize bằng `INTER_AREA`, bo khớp LiteRT `BUILTIN_REF` cả 7 centroid FOMO 98k epoch 5 và 6 bbox. Cùng ảnh 04466 trên hai phiên firmware, FOMO 20k và DTNet trả cùng kết quả trong sai số CLI. Các phép thử này kiểm đường triển khai và decoder.

ESP-IDF 6.1.1, esp-tflite-micro 1.4.1 và ESP-NN 1.5.0. Chỉ nạp app tại 0x10000 sau khi đọc và so lại bản sao phân vùng 1 MiB. Bản có FOMO 98k epoch 5 chiếm 1.033.216 byte, SHA `8ebcfcfb8f1a43fa7c19f97740e2fdfe1612b6269744d8b94dbd9f4189a8aa71`. Trung vị Invoke của ba lượt trên cùng ảnh 04466 lần lượt 176 / 450 / 283 / 3.115 ms. Build, sao lưu và log của bản này nằm trong `~/.local/state/eai-fomo-lab/four-model-20261121/`.

Kiểm decoder native (có thể đặt binary tạm ngoài repo):

```bash
g++ -std=c++17 -Wall -Wextra -Werror -I experiments/esp32_access/fomo_lab/main experiments/esp32_access/fomo_lab/tests/check_bbox_decoder.cpp -o /tmp/check-eai-bbox
/tmp/check-eai-bbox
g++ -std=c++17 -Wall -Wextra -Werror -I experiments/esp32_access/fomo_lab/main experiments/esp32_access/fomo_lab/tests/check_dtnet_decoder.cpp -o /tmp/check-eai-dtnet
/tmp/check-eai-dtnet
```

---

## Lịch sử firmware FOMO một model

# ESP32-S3 COCO → EAI FOMO lab

The ESP32-S3 runs the INT8 FOMO model with TensorFlow Lite Micro and ESP-NN. The laptop retrieves frames from the Android camera and sends resized RGB through USB Serial/JTAG. The firmware targets the ESP32-S3 N16R8 with 16 MB DIO flash and octal PSRAM. The tensor arena reserves 2 MiB in PSRAM.

The build embeds `experiments/small_detectors/coco_eai_artifacts/fomo_pilot_int8.tflite` from the COCO → EAI pilot. The local training artifact is gitignored and must be present. CMake verifies its SHA-256.

```text
2ceceda0d35c8321283683fa01bb8c2ecc450479d3ae089d16e94e29faaca28e
```

The artifact was initialized from ImageNet, trained on the COCO pilot subset, and fine-tuned on EAI. It scored centroid F1 31.07% on the EAI validation split. See the [training report](../../small_detectors/report.md).

## USB protocol

- Send `FOMO PING\n` to check readiness. The board also emits `FOMO_READY` at boot once the tensors are allocated.
- Send `FOMO 36864\n` followed immediately by 36,864 bytes of RGB8 in row-major interleaved order. Resize each camera image to 128 × 96 with OpenCV `INTER_AREA` to match training. Send the next request after receiving the current response.
- Each response is a UTF-8 line prefixed `FOMO_READY `, `FOMO_RESULT `, or `FOMO_ERROR ` and followed by JSON. ESP-IDF and ROM diagnostics may also appear on the port.
- On a frame timeout, let the serial stream go idle for two seconds before sending `FOMO PING\n` to synchronize again.

```text
FOMO_RESULT {"width":128,"height":96,"invoke_us":12345,"detections":[{"class_id":0,"label":"bottle","score":0.50000,"xyxy":[0,8,8,16],"centroid":[4.00,12.00],"cells":1}]}
```

Class IDs 0 through 6 are `bottle`, `cup`, `phone`, `book`, `mouse`, `box`, and `toy_car`. Input is a signed INT8 tensor of shape `[1,96,128,3]` with scale `0.007412533741444349` and zero point `4`, quantized after RGB8 / 127.5 − 1 normalization. Model output is INT8 logits of shape `[1,12,16,8]` with scale `0.04731881245970726` and zero point `-19`. Output channel 0 is background.

The decoder keeps the winning class in each cell when it is foreground and its softmax score is at least 0.18. It joins orthogonally adjacent cells of the same class. Each detection has the centroid of the cell centers, the highest cell score, and an approximate box enclosing the grid cells. `xyxy` is in input-image pixels with exclusive right and bottom edges. The model learns centroids and the cell envelope only approximates the visible extent of an object. `invoke_us` measures `MicroInterpreter::Invoke()` on the ESP32-S3 alone.

## Build

Activate ESP-IDF 6.1.1, then from this directory run:

```bash
IDF_TARGET=esp32s3 idf.py build
```

The component manager uses the versions in `dependencies.lock`. The generated `flasher_args.json` records the flash offsets and format. `eai_fomo_lab.bin` is the application image.
