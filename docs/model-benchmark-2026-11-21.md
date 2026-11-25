# Kết quả detector EAI ngày 21/11/2026

MobileNetV2 0.5 bbox là ứng viên nhẹ đã có kết quả mAP50 trên tập giữ riêng. FOMO 98k dẫn về phát hiện tâm và đếm vật trên cùng 600 ảnh. FOMO chỉ học tâm, còn vòng loại chấm bbox bằng IoU trong mAP50.

## Validation giữ riêng

| Checkpoint | Tham số gồm BN | Kích thước INT8 | mAP50 FP32 / INT8 | F1 tâm FP32 / INT8 | Sai số đếm INT8 mỗi ảnh | LIST INT8 đúng hết các lớp |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| FOMO 98k, epoch 5 | 98.088 | 163.216 B | — | 77,41% / 76,14% | 1,125 | 76/600 |
| FOMO 20k đối chứng, epoch 5 | 20.952 | 55.976 B | — | 59,60% / 58,78% | 1,403 | 21/600 |
| MobileNetV2 0.5 bbox, epoch 16 | 168.504 | 302.688 B | 65,02% / 59,45% | 69,36% / 64,35% | 1,675 | 23/600 |

Các model khởi tạo backbone từ ImageNet. Split khóa có 4.800 train, 600 dev và 600 validation. Dùng 192 ảnh từ train để hiệu chuẩn INT8. Bảng F1 dùng matching một-một đúng lớp trong bán kính 8 px ở input 128×96 và `BUILTIN_REF` cho INT8. Ngưỡng lấy theo F1 trên dev là 0,50 cho FOMO 98k, 0,40 cho FOMO 20k đối chứng và 0,60 cho bbox. Báo cáo mAP bbox dùng sàn score 0,02 và runtime không delegate mặc định. Tập test 4.000 ảnh nằm ngoài train, hiệu chuẩn, chọn ngưỡng và validation. [Kết quả FOMO và đối chiếu bbox](../experiments/fomo_100k/export-20261121-lr0008-e05/results.json) · [Kết quả mAP50 bbox](../experiments/mobilenet_bbox05/export-20261121-ep16/results.json)

Hai FOMO cùng seed, batch 128, thứ tự mẫu và augmentation từng epoch, hai epoch warm-up và ba epoch fine-tune LR 0,0008. FOMO 20k train trên CPU, FOMO 98k train trên V100. Cấu hình này cho FOMO 98k thêm **17,36 điểm phần trăm F1 INT8**. Đây là một seed với một lịch train; bản 20k đối chứng nằm riêng, web đang dùng pilot COCO→EAI cho lựa chọn 20k.

DTNet 197.647 tham số đã có bản Full-6K của submission. Điểm 98,50673 là điểm tổng của gói gồm cả intent. Dữ liệu train DTNet có thể chồng với validation hiện tại. [Gói Baseline](../artifacts/release_frozen/README.md)

## Tốc độ trên ESP32-S3 và web

| Model đang phục vụ | Input | MAC tích chập ước tính | ESP Invoke | Một lượt qua web public |
| --- | ---: | ---: | ---: | ---: |
| FOMO pilot 20k | 128×96 | 7,86 M | 176 ms | 391 ms |
| FOMO 98k e5 | 128×96 | 35,06 M | 450 ms | 633 ms |
| MobileNetV2 0.5 bbox e16 | 128×96 | 17,94 M | 283 ms | 471 ms |
| DTNet Full-6K | 320×240 | 245,06 M | 3.115 ms | 3.680 ms |

Invoke là trung vị ba lần trên ảnh 04466. Cột web là một yêu cầu JPEG qua Chromium cho từng model và gồm truyền ảnh, bridge và ESP32. Số MAC tính từ kích thước tensor các toán tử tích chập trong TFLite. Head FOMO hoạt động trên lưới stride 8, nên bản 98k tốn gần gấp đôi MAC của bbox dù có ít tham số hơn. DTNet xử lý ảnh 320×240. UI chỉ giữ một frame đang chờ và cập nhật từng ô số đo, với một camera client giữ quyền tại một thời điểm. Hai context Chromium kiểm tra client thứ hai nhận 409 khi client đầu giữ quyền, chuyển model và gửi frame qua cả bốn model. [Firmware và fixture](../experiments/esp32_access/fomo_lab/README.md)

## Huấn luyện V100

Sweep hoàn tất 6 trial × 5 epoch và đã đối chiếu SHA-256 của 30 checkpoint. Ở epoch 5, FOMO fine-tune LR `0.0008` đạt **78,14% F1 tâm dev**, bbox LR `0.0014` đạt **14,34% mAP50 dev**. Nhánh bbox CPU epoch 16 có nhiều bước cập nhật hơn và đạt **63,35% mAP50 dev**, nên lấy checkpoint đó xuất INT8 và nạp bo. Kết quả sweep là một seed và chỉ dùng dev. [Sáu trial và checkpoint](../experiments/gpu_lr_sweep/20261121/REPORT.md)

| Batch | Bbox ảnh/s | FOMO 98k ảnh/s |
| ---: | ---: | ---: |
| 128 | 4.013 | 4.296 |
| 256 | 4.326 | 4.335 |
| 512 | 4.804 | **4.478** |
| 768 | — | 4.451 |
| 1.024 | **4.929** | OOM ở cap 6.144 MiB |

Mỗi lượt gồm 5 update warm-up và 20 update đo trên batch nạp từ dữ liệu train. Bbox nhanh nhất ở 1.024, peak allocator 5,38 GiB. FOMO nhanh nhất ở 512, peak 3,90 GiB, còn 768 dùng 5,83 GiB và hơi chậm hơn. Sweep đã hoàn thành ở batch 128. Thay batch sẽ thay số update mỗi epoch, nên kết quả đo tốc độ chưa dự báo chất lượng khi train batch lớn hơn.
