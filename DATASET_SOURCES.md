# Nguồn Dữ Liệu & Pretrained Model — Vòng Chung Kết EAI 2026

## 1. Dữ liệu chính thức của cuộc thi (BTC)
- **Qualifiers Dataset (`egde-ai-challenge-2026-lan-2-qualifiers`):**
  - `4,799` ảnh train (`bottle, cup, phone, book, mouse, box, toy_car`) + nhãn YOLO.
  - `intent_train.csv` (`COUNT, EXIST, LIST, LOCATION, OUT_OF_SCOPE`).

## 2. Dữ liệu bổ sung từ bên ngoài (được phép theo thể lệ)
- **COCO 2017 (`nikitamanaenkov/microsoft-coco-2017`):**
  - `train2017` (`118,287` ảnh): cung cấp ảnh thực tế cho 5 lớp (`bottle, cup, phone, book, mouse`) và `71` lớp nền thực tế (`COCO_NEG_71`, loại trừ các lớp trùng `car, bus, truck, suitcase`).
  - Đã lọc loại toàn bộ `1,380` ID nằm trong `dev`/`val` của `manifest.jsonl` để không rò rỉ dữ liệu đánh giá.
- **LVIS v1 (`box`, `carton`, `crate`):**
  - `2,040` ảnh `train2017` có nhãn `box/carton/crate` (`9,732` bounding boxes).
- **Toy Car Parking Detection (`toy_parking`):**
  - `219` ảnh xe đồ chơi (`toy_car`) bổ sung góc nhìn thực tế.
- **Gói phụ trợ gọn trên Kaggle:** `thithnhti/eai2026-finals-extras` (`57.59 MB`, gồm `219` ảnh `toy_parking`, `lvis_box_train.json.gz`, `manifest.jsonl`, `excluded_coco_ids.json`, `mobilenet_v2_0.5_224_no_top.h5`).

## 3. Mô hình Pretrained sử dụng
- **MobileNetV2 (`alpha=0.5`, ImageNet-1K, `include_top=False`):**
  - File: `mobilenet_v2_weights_tf_dim_ordering_tf_kernels_0.5_224_no_top.h5`
  - SHA-256: `279052de2cfa801003aa6cc25cc4d007d35dd0b76f06935268c79788b7642d05`
