# MobileNetV2 0.5 bbox · EAI Lần 2

Detector với backbone ImageNet đến `block_12_add`, neck/head bbox hai mức và 7 lớp EAI. Graph có **168.504 tham số**, gồm thống kê BatchNorm. [Công thức tiền/hậu xử lý](contract-draft.md)

## Mốc bàn giao 21/11/2026

Job CPU đã dừng sau khi lưu **epoch 16/18** theo yêu cầu chủ máy. Checkpoint `epoch-16.weights.h5` có 1.010.176 byte, loss train 1,79012, SHA-256 `1e217ff580f26fd9d4fc008e3fb15789bad122c4f5b0d7342df691655dbb6822`. Split SHA-256 `52df45d65c5b61ec59ebd1c38c34da586108d6a77a6e7cc69c6686a3d4279ef1`. Giữ `training.json` cùng checkpoint để kiểm provenance. Dev FP32 đạt 50,11% mAP50 ở epoch 6 và 61,28% ở epoch 12. Bản epoch 16 trên 600 ảnh validation đạt mAP50 65.02% FP32 và 59.45% INT8. File model và fixture giữ ở máy chạy; repo lưu [contract](export-20261121-ep16/contract.json) và [kết quả](export-20261121-ep16/results.json).


## Bản tích hợp sớm (artifacts local)

`early/mobilenet_bbox05_int8.tflite` được xuất từ `epoch-03.weights.h5` đã train EAI. Calibration dùng 192 ảnh train. Đây là bản đo thời gian và kiểm quy trình tích hợp, với ngưỡng tạm 0,30. `early/contract.json` chứa tên, thứ tự, index, shape, axes, scale, zero-point và toán tử của đúng bản này. `early/fixture/` chứa ảnh 04466 từ train chính thức, tensor input, hai output thô và bbox. LiteRT 2.1.0 trên host đã replay hai output khớp từng byte và 12 bbox. TFLM trên kit thuộc phiên tích hợp.

## Dữ liệu và cách chạy lại

`split.json` khóa SHA-256 ảnh và nhãn của toàn bộ **6.000** cặp train chính thức. Script kiểm SHA-256 ZIP, đối chiếu từng tệp train với kích thước và CRC của member, đọc toàn bộ ảnh/nhãn và đối chiếu số vật thể theo lớp với manifest. Seed **20261121** chia **4.800 train, 600 dev, 600 validation**. Tập test 4.000 ID chỉ được đối chiếu từ danh mục ZIP để kiểm không chồng lấn, không dùng ảnh test cho train, calibration, chọn checkpoint hay ngưỡng.

Không có ảnh trùng byte. Heuristic dHash 64 bit (Hamming ≤4) và sai khác tuyệt đối trung bình thumbnail BGR ≤10 phát hiện 5 cặp, hợp thành 3 nhóm nhiều ảnh, nhóm lớn nhất có 4 ảnh. Split giữ nguyên các nhóm. Bộ dữ liệu thiếu ID cảnh để đo rò rỉ theo cảnh. Heuristic có thể bỏ sót ảnh thay góc chụp, crop hoặc cảnh tương tự.

Chạy từ gốc repo. Đặt `DATASET` tới thư mục chứa recovery manifest, ZIP Kaggle và `official/train/`. Đặt `H5` tới H5 ImageNet alpha 0.5, no-top, 128, SHA-256 `5c9415fd2486b2d10cd66a8406449fe72163597c085fba245d6e3107be0a564b`. Dùng Python 3.11.18 với TensorFlow 2.19.0 và OpenCV 4.11.0.86 cho `TF_PY` (xem `requirements-lock.txt`), LiteRT 2.1.0 và OpenCV 4.11.0.86 cho `LITE_PY`. Cả hai dùng NumPy 1.26.4.

```bash
lab=experiments/mobilenet_bbox05
export CUDA_VISIBLE_DEVICES=-1 TF_CPP_MIN_LOG_LEVEL=3
"${TF_PY:?}" -B "$lab/lock_split.py" "${DATASET:?}"
"$TF_PY" -B "$lab/train.py" "$DATASET" --weights "${H5:?}" --smoke
"$TF_PY" -B "$lab/train.py" "$DATASET" --weights "$H5" --epochs 18 --warm 2 --batch 24 --threads 4
"$TF_PY" -B "$lab/evaluate.py" "$DATASET" --weights "$H5" --epoch 6 12 18
"${LITE_PY:?}" -B "$lab/verify_host.py" "$lab/export"
```

Giữ BatchNorm ở chế độ inference. Warm-up 2 epoch chỉ học neck/head, rồi fine-tune các lớp backbone còn lại với Adam, giảm LR theo cosine. Augmentation chỉ trên train, gồm lật ngang và đổi sáng nhẹ. Gán anchor theo IoU kích thước, giữ gán IoU cao hơn khi trùng slot. Loss gồm objectness, class BCE và GIoU + Smooth L1. Chặng này không dùng COCO.

Checkpoint được chọn theo mAP50 FP32 trên dev. Ngưỡng vận hành được khóa từ dev FP32 bằng MAE đếm theo lớp, quét các ngưỡng cách 0,05. Khi chấm validation, FP32 và INT8 dùng cùng một decoder, NMS và ngưỡng. AP dùng sàn 0,02 và PR envelope theo evaluator repo, còn count và tọa độ dùng ngưỡng vận hành. Calibration INT8 chỉ lấy 192 ảnh có seed từ train.

## Chạy trên GPU đã có runtime

TensorFlow phải nhận được GPU trước khi chạy. Dùng thư mục riêng với cùng các tệp mã, H5, manifest và dữ liệu đã khóa. Giới hạn VRAM theo dung lượng trống đo được trong phiên, giữ nguyên các tiến trình hiện có. Chạy từng batch benchmark nối tiếp để so examples/s sau 5 lượt warm-up. Benchmark không ghi đè checkpoint.

```bash
lab=experiments/mobilenet_bbox05
nvidia-smi --query-gpu=name,memory.free,utilization.gpu --format=csv
for batch in 24 64 128; do
  CUDA_VISIBLE_DEVICES=0 "${TF_PY:?}" -B "$lab/train.py" "${DATASET:?}" --weights "${H5:?}" \
    --device gpu --gpu-memory-mib "${GPU_CAP_MIB:?}" --batch "$batch" --smoke --benchmark-steps 12
done
```

`evaluate.py` cũng nhận `--device gpu --gpu-memory-mib` và xác nhận placement FP32. LiteRT INT8 vẫn được kiểm trên CPU. Chỉ sử dụng `train.py --resume` trong bản làm việc riêng có `training.json` và checkpoint tương ứng, đúng split, H5 và batch lịch sử. Resume khôi phục weights và chuỗi shuffle nhưng khởi tạo lại Adam, nên đây là nhánh warm-start riêng. Sau khi được xác nhận runtime, chỉ đổi batch cho một thí nghiệm được tách riêng.
