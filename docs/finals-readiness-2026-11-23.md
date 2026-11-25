# Đối chiếu chung kết EAI 2026 — 23/11/2026

Trạng thái: đã khảo sát; chưa triển khai firmware chung kết. Nguồn quy định mới là thông báo BTC do người dùng cung cấp trong phiên 23/11. Mốc **5 giây/câu** thay cho mốc 10 giây trong tài liệu cũ của workspace. Các ràng buộc cũ không được nhắc lại cần tiếp tục giữ, trừ khi BTC xác nhận thay đổi.

## Yêu cầu và khoảng trống

| Yêu cầu thông báo mới | Bằng chứng hiện có | Việc phải làm / điều kiện đạt |
| --- | --- | --- |
| Detect và Intent giữ nhãn vòng loại | Release PC có cả hai; lab ESP chỉ có Detect | Port Intent cùng vocab và tiền xử lý tương ứng; đối chiếu đủ 5 nhãn và 7 lớp |
| OV7670 cố định, dùng camera BTC | Lab nhận RGB từ host qua USB | ESP tự capture OV7670, tiền xử lý và Invoke; câu hỏi không chứa ảnh từ laptop |
| ESP phát AP, xử lý offline | Lab dùng USB và web trên host | Web/assets phục vụ từ ESP; AP bắt buộc, không STA, không phụ thuộc CDN hay dịch vụ ngoài |
| 10 câu theo thứ tự, bấm Run theo trọng tài | Chưa có luồng thi | Nhập từng câu, Run thủ công; không tự chạy câu tiếp theo; giữ lịch sử 10 lượt |
| Mỗi câu tối đa 5 giây, đúng được 1 điểm | Tài liệu cũ có mốc 10 giây; lab chỉ đo Invoke | Đo cả capture, tiền xử lý, Detect, Intent, hậu xử lý, trả kết quả; lưu từng lượt, báo quá hạn; mục tiêu nội bộ dưới 4 giây để có biên dự phòng |
| Bằng điểm xét precision rồi thời gian trung bình | Có score và decoder lab | Chọn threshold bằng dữ liệu có nhãn; báo precision = đúng / tổng dự đoán, lưu thời gian cả 10 lượt; trường hợp không dự đoán vật nào cần BTC làm rõ cách xét precision |
| Đúng pinout BTC | Đã đọc `main/cam.c` ở commit ghi dưới | Dùng nguyên mapping BTC, xác minh bo và dây thực trước khi chạy camera |
| Mỗi model ≤200.000, tổng ≤400.000 tham số | Có báo cáo detector: FOMO98k 98.088; MBV2 bbox 168.504; DTNet 197.647 | Đếm lại model nguồn và trọng số xuất thực dùng; đếm riêng Intent rồi tổng; kích thước file INT8 không phải số tham số |
| Web hiện đối tượng, score từng vật, tổng latency Detect + Intent | UI lab có Detect và Invoke | Bảng từng vật, score, `ms_detect`, `ms_intent`, tổng hai tác vụ; thêm tổng thời gian toàn lượt để kiểm giới hạn 5 giây |
| Nộp firmware trước khi thi | Chưa có gói chung kết xác minh | Binary, địa chỉ flash, cấu hình/phân vùng, SHA-256, model/vocab hash, số tham số, hướng dẫn và biên bản 10 lượt |

Chưa có bằng chứng đủ để đánh dấu bất kỳ bản firmware hiện tại là sẵn sàng dự thi. Không tự gán điểm đúng/sai khi chưa có đáp án chuẩn hoặc xác nhận trọng tài. Không suy luận chất lượng từ số tham số hoặc latency.

## Nguồn mã đã kiểm

- [Baseline BTC](https://github.com/clbpioneer/edge-ai-challenge-2026-baseline), HEAD kiểm ngày 23/11: `b06f12e460aa0a6ade980edb93b5722810a9f711`.
- [README tại commit](https://github.com/clbpioneer/edge-ai-challenge-2026-baseline/blob/b06f12e460aa0a6ade980edb93b5722810a9f711/README.md): `/run` nhận ảnh RGB từ browser; camera live chưa nối model. Baseline còn cho phép STA. Vì vậy clone/build nguyên bản chưa đáp ứng luồng thi mới.
- [Pinout BTC](https://github.com/clbpioneer/edge-ai-challenge-2026-baseline/blob/b06f12e460aa0a6ade980edb93b5722810a9f711/main/cam.c): XCLK=12, SIOD/SDA=16, SIOC/SCL=17, D0…D7=4…11, VSYNC=14, HREF=15, PCLK=13; PWDN nối GND, RST nối 3,3 V. Driver đặt PWDN/RESET=-1, RGB565 QVGA 320×240.
- [Firmware lab](../experiments/esp32_access/fomo_lab/main/main.cpp): USB Serial/JTAG nhận RGB, `invoke_us` chỉ đo Detect Invoke. [README lab](../experiments/esp32_access/fomo_lab/README.md) lưu số đo trên bo và các model ứng viên.
- [Release vòng loại](../artifacts/release_frozen/README.md): Detect và Intent chạy trên PC, chưa xác nhận cặp model chung kết.
- [Số đếm kiến trúc](model-selection-counts-2026-11-21.json): số đếm MobileNet/FOMO có cả thống kê BN; đây là báo cáo kiến trúc, chưa thay được kiểm tra gói nộp cuối.

## Các hướng triển khai để chọn

1. **Đề xuất: firmware chung kết riêng từ baseline BTC**, giữ driver/pinout và cấu trúc web BTC; bổ sung capture → Detect → Intent → trả lời, AP bắt buộc, đo thời gian và UI 10 lượt. Chỉ nhúng một detector được chọn và một Intent. Tách khỏi lab đa model để tránh mang cấu hình host vào bản thi. Dự kiến sở hữu `firmware/finals/`, tài liệu và phép kiểm tương ứng.
2. Chuyển lab hiện có sang firmware thi: tái dùng decoder đã đo trên ESP nhưng phải thêm camera, Wi-Fi, HTTP, Intent và web nhúng. Phạm vi sửa lab lớn hơn, dễ ảnh hưởng công việc đang có.

Detector cần chọn bằng chất lượng câu trả lời trên cảnh có nhãn và thời gian toàn lượt với OV7670. MBV2 bbox và DTNet là ứng viên bbox đã có decoder; FOMO cần kiểm riêng việc tách các vật sát nhau vì output học tâm vật. Không nhúng cả bốn detector lab vào bản thi khi chưa rõ cách BTC kiểm tổng mô hình.

## Tiêu chí kiểm chứng cho triển khai

1. Build bằng ESP-IDF/dependency đã khóa; model/vocab khớp hash; từng model và tổng tham số đạt giới hạn.
2. Fixture RGB565 kiểm thứ tự màu/resize/quantize; token và output Intent khớp đường tham chiếu. Decoder giữ nhãn, score và tọa độ đúng hệ ảnh.
3. Endpoint trên ESP chỉ nhận câu hỏi cho lượt thi, capture mới mỗi Run; không thể dùng kết quả ảnh cũ thay lượt mới. Chặn hai Run đồng thời, hiển thị lỗi camera/Invoke rõ ràng.
4. Web hoạt động khi laptop chỉ nối AP ESP và không có Internet; hiện đầy đủ đối tượng, score và latency bắt buộc. Tất cả suy luận trên ESP.
5. Chạy 10 câu có đáp án chuẩn trên kit thật; ghi kết quả và thời gian từng câu, trung bình 10 câu, mọi lượt ≤5 giây. Kiểm thêm lượt đầu sau khởi động, cảnh trống, nhiều vật cùng lớp và câu ngoài phạm vi.
6. Đóng gói đúng binary đã chạy thử cùng hash/config; chưa gọi đạt khi mới có native tests hoặc số đo USB lab.

## Cần xác nhận khi chốt triển khai

Chọn hướng 1 hay 2; đề xuất hướng 1. Sự sẵn có của OV7670 và kit thực sẽ quyết định lúc nào có thể hoàn tất kiểm camera và đo toàn lượt. Có thể làm phần mã/build trước khi có camera nhưng phải ghi rõ phần chưa được đo.
