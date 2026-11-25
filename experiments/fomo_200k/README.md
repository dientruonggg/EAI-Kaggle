# FOMO 196.296 tham số với ảnh nền

Mô hình nhận ảnh RGB 128×96 và xuất lưới 12×16 với 8 kênh. Backbone MobileNetV2 ImageNet và trọng số FOMO 98k epoch 61 được tái sử dụng. Head mở rộng từ 160 lên 640 kênh và thêm depthwise 3×3 khởi tạo như phép đồng nhất. Trước khi cập nhật, logits của mô hình mở rộng được đối chiếu với checkpoint gốc.

## Dữ liệu

| Nguồn | Train | Nhãn dùng trong loss |
| --- | ---: | --- |
| EAI theo split đã khóa | 4.800 | Đủ 7 lớp |
| COCO train2017 có vật mục tiêu | 3.200 | Chai, cốc, điện thoại, sách, chuột máy tính |
| COCO train2017 không có nhãn của 5 lớp trên | 2.400 | Nền cho 5 lớp, gồm 76 ảnh xem thủ công để dùng cả 7 lớp |
| Ảnh COCO train2017 có nhãn LVIS `box` hoặc `carton` | 320 | Hộp |
| Toy Car Parking Detection, phần train | 219 ảnh dương duy nhất | Ô tô đồ chơi |

Các ảnh COCO val2017 giữ riêng gồm 240 ảnh dev và 240 ảnh validation. Trong tập validation có 75 ảnh xem thủ công để đo báo nhầm trên cả 7 lớp. Nhãn COCO thiếu hộp và ô tô đồ chơi, nên chỉ số chính trên toàn bộ 240 ảnh nền tính 5 lớp có nhãn. Ánh sáng và bối cảnh trong bộ toy-car đến từ một camera nhìn từ trên xuống.

- [COCO](https://cocodataset.org/#download) và [bản nhãn định dạng YOLO](https://github.com/ultralytics/assets/releases/download/v0.0.0/coco2017labels.zip), SHA-256 `51a5175c894a7a1010f90eb4cba613473445f02633b684ed46c0292a997d0234`.
- [LVIS v1](https://www.lvisdataset.org/dataset) dùng ảnh COCO, SHA-256 gói train `334a4caa374030a7817cf050364525e910f7960f9b6968cef47cffbf3893f8ba`.
- [Toy Car Parking Detection của Ibrahim Ahmed](https://www.kaggle.com/datasets/lockedcloud/toy-car-parking-detection), CC BY 4.0, SHA-256 ZIP `783a45f923cd67c6520f495120c03a44906279a8ca9e0c30f890f8cb7ea305eb`.
- [SKKU Auto, split Track](https://huggingface.co/datasets/eidolon08/labeled_data_skku_auto/tree/7b6e156cea5f09c35958a706194a52094a7b46f7), CC BY 4.0, SHA-256 TAR.GZ `16656b2b26398b5868ae8dd424dbf1c5f8a3d14f4ea2e1171a52ac43faad8dc3`. Lượt mở rộng lấy 200 khung gốc khác nhau theo ID ảnh trước bước augmentation và chỉ dùng bbox lớp `car` của xe mô hình. Nguồn này có ít mẫu xe và được dùng với trọng số 0,50.

Lượt 11.999 ảnh giữ nguyên 10.939 ảnh của lượt đầu, bổ sung 660 ảnh COCO dương (132 ảnh lấy theo quota mỗi lớp), 200 ảnh hộp COCO/LVIS và 200 ảnh xe mô hình SKKU. Hai lượt giữ nguyên 600 ảnh EAI dev, 600 ảnh EAI validation và hai tập COCO nền.

## Huấn luyện và đánh giá

`prepare_coco.py` tạo `subset.npz` bằng ảnh và nhãn được trích từ COCO. `prepare_external.py` tạo `lvis.npz` và `toy.npz`. Danh sách ảnh nền đã xem được lưu trong hai tệp ID riêng. `queue-v100.sh` kiểm tra hash đầu vào, khởi chạy train trên V100 với batch 128, LR đầu 0,00025, tối đa 40 epoch và patience 10, rồi xuất INT8.

Checkpoint và ngưỡng được chọn trên dev bằng F1 tâm vật thể EAI trừ 0,10 lần tỷ lệ ảnh nền có dự đoán và 0,025 lần số dự đoán nền mỗi ảnh. Validation dùng 600 ảnh EAI cùng split với FOMO 98k epoch 61 và 240 ảnh COCO giữ riêng. Báo cáo INT8 lưu kết quả ở ngưỡng 0,70 và các ngưỡng chọn trên dev cho cả hai mô hình. Tệp chạy từ xa nằm trong `~/eai-gpu-owner-20261121/fomo-200k-20261123/` và `~/eai-gpu-owner-20261121/fomo-200k-12k-20261123/` trên V100.

## Kết quả INT8 lượt 10.939 ảnh

Checkpoint epoch 26, dừng ở epoch 36. TFLite INT8 280.216 byte, dùng ADD, CONV_2D và DEPTHWISE_CONV_2D.

| Mô hình | Ngưỡng | F1 EAI | Phát hiện/ảnh nền trên 240 ảnh (5 lớp) | Phát hiện/ảnh nền trên 75 ảnh đã xem (7 lớp) |
| --- | ---: | ---: | ---: | ---: |
| FOMO 98k epoch 61 | 0,70 | 81,11% | 7,81 | 8,49 |
| FOMO 98k epoch 61 | 0,90 | 79,63% | 3,49 | 3,96 |
| FOMO 196k | 0,70 | 80,93% | 0,03 | 0,19 |
| FOMO 196k | 0,60 | 81,93% | 0,08 | 0,47 |

[Kết quả và log lượt 10.939 ảnh](results-10939/result/evaluation.json)

## So sánh với lượt 11.999 ảnh

Lượt mở rộng chọn checkpoint epoch 15 và dừng ở epoch 25. Bản TFLite INT8 cũng có 280.216 byte. Các số trong bảng dùng cùng ngưỡng 0,70 và cùng tập validation.

| Mô hình | F1 EAI | F1 `box` | F1 `toy_car` | Phát hiện/ảnh nền trên 75 ảnh (7 lớp) |
| --- | ---: | ---: | ---: | ---: |
| FOMO 98k epoch 61 | 81,11% | 82,79% | 77,63% | 8,49 |
| FOMO 196k, 10.939 ảnh | 80,93% | 85,28% | 77,91% | 0,19 |
| FOMO 196k, 11.999 ảnh | 80,83% | 84,77% | 76,66% | 0,60 |

Lượt 10.939 ảnh phù hợp hơn cho ưu tiên giảm báo nhầm. Ở ngưỡng 0,70, lượt 11.999 ảnh dự đoán `box` trung bình 0,36 lần trên mỗi ảnh nền đã xem, so với 0,05 của lượt đầu. Mỗi cấu hình train một seed và thay đổi đồng thời dữ liệu của nhiều lớp. Số liệu dùng LiteRT trên CPU và chỉ đo F1 tâm vật thể.

[Kết quả lượt 11.999 ảnh](results-11999/result/evaluation.json) · [Kết quả theo lớp](results-11999/candidate-rare-classes.json)

## Sweep learning rate và trọng số ảnh nền

Giữ cố định FOMO 196.296 tham số, checkpoint khởi tạo epoch 61, batch 128 và bộ train 10.939 ảnh. Quét 6 tổ hợp của LR `0.000125`, `0.00025`, `0.00050` và hệ số ảnh nền `1×`, `2×`. Mỗi tổ hợp chạy 8 epoch với cùng seed. Hai tổ hợp có điểm dev cao nhất chạy lại 8 epoch với seed thứ hai. Điểm trung bình hai seed chọn cấu hình cho lượt dài tối đa 400 epoch, `patience=25`, với seed thứ ba.

Điểm chọn giữ F1 EAI và hai khoản phạt ảnh nền trên 240 ảnh dev COCO. 69 ảnh dev đã xem thủ công thêm khoản phạt cho dự đoán `box` và `toy_car`. 600 ảnh EAI validation và 240 ảnh nền validation chỉ được chấm sau khi chọn cấu hình và checkpoint. `tune-v100.sh` điều phối lượt chạy nối tiếp và `rank.py` xác minh hash checkpoint trước khi xếp hạng. Trên V100, log và kết quả lưu trong `~/eai-gpu-owner-20261121/fomo-200k-sweep-20261123/`.

| LR | Trọng số nền | Điểm dev seed 1 | Điểm dev seed 2 |
| ---: | ---: | ---: | ---: |
| 0,00050 | 2× | 0,83047 | 0,82770 |
| 0,00050 | 1× | 0,82918 | 0,82731 |
| 0,00025 | 2× | 0,82451 | |
| 0,00025 | 1× | 0,82267 | |
| 0,000125 | 2× | 0,81021 | |
| 0,000125 | 1× | 0,80690 | |

Chọn LR 0,00050 và hệ số nền 2×, với điểm dev trung bình 0,82909 qua hai seed. Trung bình trên 69 ảnh nền đã rà là 0,13 phát hiện/ảnh cho 2× và 0,22 cho 1×. F1 EAI dev trung bình lần lượt là 84,02% và 84,67%. Mỗi checkpoint được chọn với ngưỡng tối ưu trên dev. [Vòng quét](results-hyperparameters-20261123/screen.json) · [Vòng lặp seed](results-hyperparameters-20261123/confirmation.json)

Lượt dài với seed thứ ba dừng ở epoch 39 theo patience 25 và giữ checkpoint epoch 14. Bản INT8 là 280.216 byte, SHA-256 `269383c336e4fc38230d5e0b3b57eba7ec4200ca11cce182663bfe233749653a`. Các kết quả dưới đây dùng cùng tập validation đã mô tả.

| Mô hình | Ngưỡng | F1 EAI | F1 `box` | F1 `toy_car` | Phát hiện/ảnh nền, đủ 7 lớp |
| --- | ---: | ---: | ---: | ---: | ---: |
| FOMO 196k lượt 10.939 ảnh ban đầu | 0,70 | 80,93% | 85,28% | 77,91% | 0,19 |
| FOMO 196k sau sweep | 0,70 | 81,16% | 87,88% | 76,65% | 0,08 |
| FOMO 196k sau sweep | 0,60 | 82,49% | 87,40% | 77,44% | 0,17 |

Ngưỡng 0,60 được chọn trên dev sau lượng tử hóa. Ngưỡng 0,70 phù hợp khi ưu tiên giảm báo nhầm trên webcam. Vòng sweep chọn giữa sáu cấu hình và lặp hai cấu hình dẫn đầu. Lượt dài chỉ có một seed. Các số trên đo bằng LiteRT trên CPU. [Validation INT8](results-hyperparameters-20261123/long-winner/evaluation.json)

### Lặp lại lượt dài với seed 20261126

Dùng lại đúng dữ liệu và checkpoint khởi tạo. Lượt mới train 5 phút 02 giây trên V100, giữ epoch 13 và dừng ở epoch 38 theo patience 25. CPU xuất INT8 và chấm validation trong 1 phút 23 giây.

| Seed | Epoch tốt nhất / dừng | Ngưỡng chung | F1 EAI | F1 `box` | F1 `toy_car` | Phát hiện/ảnh nền, đủ 7 lớp |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 20261125 | 14 / 39 | 0,70 | 81,16% | 87,88% | 76,65% | 0,08 |
| 20261126 | 13 / 38 | 0,70 | 80,24% | 82,59% | 79,16% | 0,33 |

Ngưỡng 0,80 được chọn trên dev cho seed mới và đạt 78,78% F1 EAI cùng 0,11 phát hiện/ảnh nền trên validation. Hai lượt đạt đỉnh dev vào gần cùng một epoch. Hiệu năng INT8 thay đổi theo seed. Seed 20261125 ở ngưỡng 0,70 vẫn phù hợp hơn cho ưu tiên giảm báo nhầm trên webcam. [Validation lượt lặp](results-repeat-400-seed20261126/result/evaluation.json)
