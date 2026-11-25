# Sweep learning rate · EAI-2026

Đã hoàn tất 6 trial, mỗi trial đủ 5 epoch. Train thật từ **19:26:17** đến **19:32:27 (+07)** ngày 21/11/2026, tổng **6 phút 10 giây** gồm chấm dev và kiểm chứng trên host. Cả sáu chạy tuần tự trên Tesla V100-SXM2 16 GiB, TensorFlow 2.19.0 FP32, CUDA 12.5, cuDNN 9.3.

## Đề xuất theo dev tại epoch 5

- **MobileNetV2 0.5 bbox** dùng LR fine-tune **0.0014**, mAP50 **14.34%**, chênh **+0.83 điểm phần trăm** so với LR gốc `0.0007` (13.51%).
- **FOMO** dùng LR fine-tune **0.0008**, centroid F1 **78.14%**, chênh **+2.36 điểm phần trăm** so với LR gốc `0.0004` (75.78%).

Ở bbox, LR 0.0014 dẫn theo mAP50, đồng thời có centroid F1 thấp hơn 2.82 điểm phần trăm và count MAE cao hơn 0.377 vật thể/ảnh so với LR gốc. Với FOMO, LR 0.0008 giảm count MAE 0.060 vật thể/ảnh và tăng LIST exact 2.00 điểm phần trăm.

Các đề xuất dựa trên một seed và ngân sách năm epoch. Validation 600 ảnh và test nằm ngoài sweep. Kết quả centroid F1, count MAE và LIST cũng dùng cùng dev, tại ngưỡng được chọn theo quy tắc cố định.

## Sáu trial

| Model | LR fine-tune | mAP50 | Centroid F1 | Count MAE | LIST exact | Ngưỡng | Thời gian trial | Train ảnh/s | VRAM đỉnh MiB | Bằng chứng |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| MobileNetV2 0.5 bbox | 0.00035 | 9.74% | 14.76% | 5.413 | 0.00% | 0.55 | 82.3 s | 1,301 | 730 | [Trial JSON](results/bbox/0.00035/trial.json) |
| MobileNetV2 0.5 bbox | 0.0007 | 13.51% | 20.09% | 5.190 | 0.00% | 0.55 | 78.1 s | 1,279 | 728 | [Trial JSON](results/bbox/0.0007/trial.json) |
| MobileNetV2 0.5 bbox | 0.0014 | 14.34% | 17.27% | 5.567 | 0.00% | 0.65 | 77.0 s | 1,290 | 722 | [Trial JSON](results/bbox/0.0014/trial.json) |
| FOMO | 0.0002 | — | 72.20% | 1.097 | 11.17% | 0.45 | 33.6 s | 1,774 | 1,072 | [Trial JSON](results/fomo/0.0002/trial.json) |
| FOMO | 0.0004 | — | 75.78% | 1.057 | 14.67% | 0.50 | 32.8 s | 1,937 | 1,072 | [Trial JSON](results/fomo/0.0004/trial.json) |
| FOMO | 0.0008 | — | 78.14% | 0.997 | 16.67% | 0.50 | 33.9 s | 1,810 | 1,072 | [Trial JSON](results/fomo/0.0008/trial.json) |

Thời gian trial gồm nạp dữ liệu, train, chấm dev và ghi checkpoint. Tốc độ train tính từ tổng ảnh chia tổng thời gian các vòng train, gồm cả bước đầu biên dịch graph. VRAM đỉnh là số đo của TensorFlow allocator theo từng trial. Mỗi JSON có chỉ số và thời gian từng epoch, batch, seed, LR thực tế, SHA của nguồn khởi tạo, checkpoint và GPU placement. Sáu trial kết thúc với trạng thái `complete`.

## Benchmark và protocol

| Model | Batch 24 ảnh/s | Batch 64 ảnh/s | Batch 128 ảnh/s |
|---|---:|---:|---:|
| MobileNetV2 0.5 bbox | 1,843 | 3,215 | 4,013 |
| FOMO | 2,745 | 3,910 | 4,296 |

Batch 128 nhanh nhất trong ba mức đã đo sau 5 bước warm-up và 20 bước cập nhật có tính thời gian. Batch này được khóa cho cả sáu trial. Benchmark dùng dữ liệu thật và tái sử dụng batch đã chuẩn bị. Card có 8.645 MiB trống trước lượt chạy, giới hạn allocator 6.144 MiB để chừa tài nguyên cho tác vụ đang dùng chung GPU. Không đo các mức batch trên 128 trước khi sweep bắt đầu.

- Split khóa 4.800 train / 600 dev / 600 val. Mỗi trial dùng seed `20261121` và khởi tạo từ H5 ImageNet của backbone tương ứng. Bản kiểm chứng đối chiếu SHA của split, H5, trọng số ban đầu, thứ tự mẫu và augmentation giữa ba trial cùng model. [SHA nguồn](source-sha256.txt)
- Bbox warm-up hai epoch LR 0.002, rồi cosine trong ba epoch fine-tune theo hệ số 1 / 0.59 / 0.18. FOMO warm-up hai epoch LR 0.001, rồi ba epoch fine-tune với LR cố định. Adam được khởi tạo ở đầu mỗi pha như runner gốc. [Runner sweep](sweep/run_trial.py)
- Cả hai dùng ghép tâm một-một theo lớp, chọn khoảng cách gần nhất trong bán kính 8 px trên ảnh đầu vào. Count MAE là sai số tuyệt đối tổng số vật thể trung bình mỗi ảnh. LIST báo tỷ lệ trả lời khớp chính xác.
- Bbox mAP50 dùng sàn điểm 0.02. Với các chỉ số tại ngưỡng vận hành, bbox duyệt 0.05–0.95 theo bước 0.05 và ưu tiên tổng MAE theo lớp thấp nhất, rồi MAE tổng thấp hơn, rồi ngưỡng thấp hơn. FOMO duyệt 0.10–0.95 theo bước 0.05 và ưu tiên F1 cao nhất, rồi LIST cao hơn, MAE tổng thấp hơn và ngưỡng cao hơn.
- Checkpoint ep16 của nhánh warm-start được giữ riêng. Các trial dùng H5 ImageNet theo SHA trong hồ sơ.

Đã kiểm đủ 30 checkpoint theo SHA-256 trên V100 và sau khi tải về. [Báo cáo JSON đầy đủ](results/report.json) · [Verifier](sweep/verify_report.py)
