# MobileNetV2 0.5 bbox · contract nháp

- Một forward; ảnh RGB đúng hướng, resize trực tiếp bằng area về W=128, H=96, không letterbox. FLOAT32 tham chiếu `rgb / 127.5 - 1`; tensor NHWC `[1,96,128,3]`. INT8 dùng `clip(round_even(x/scale+zero_point),-128,127)`. Với ảnh gốc 320×240, resize nhân 0,4 trên hai trục.
- Lớp ID 0–6 theo thứ tự `bottle, cup, phone, book, mouse, box, toy_car`.
- S8 `[1,12,16,36]`, anchors (W,H) pixel model `(6,8),(10,12),(15,18)`. S16 `[1,6,8,36]`, anchors `(20,24),(30,36),(46,56)`. Trục `[batch,row,col,anchor*12+field]`; field `tx,ty,tw,th,obj,class0..class6`. Dequant logits riêng theo từng tensor.
- Tâm `((col+sigmoid(tx))*stride,(row+sigmoid(ty))*stride)`, kích thước `anchor_wh*exp(clip(tw/th,-4,4))`. Score là `sigmoid(obj)*max(sigmoid(class_logits))`; argmax chọn ID nhỏ nhất khi hòa. Clipping xyxy về [0,128]×[0,96]. NMS theo lớp IoU 0,50, xếp score giảm dần, cap 100. Tọa độ ảnh gốc: nhân x với Wgốc/128, y với Hgốc/96. NMS và lọc score trên float CPU/firmware ngoài graph.
- Thứ tự vật lý tensor, index, tên, scale/zero_point, op/version và ngưỡng score vận hành chờ export/đánh giá. Ghép hai output theo shape thay vì giả định thứ tự.
- Đây là contract tích hợp PC. Firmware, protocol, camera lease và kiểm chứng TFLM trên kit do phiên EAI phụ trách.
