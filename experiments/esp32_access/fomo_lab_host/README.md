# ESP32 camera lab · chọn model và một client độc quyền

Mở URL web lab, bấm **Bắt đầu**, chọn model rồi **Đổi mô hình**. Client giữ phiên mới được gửi frame và đổi model. Khi bấm đổi, client dừng gửi frame, đợi frame hiện tại xong, yêu cầu ESP32 nạp model khác rồi tiếp tục. Bấm **Dừng** hoặc đóng trang để nhả phiên. Phiên mất heartbeat hết hạn sau 30 giây; frame đang xử lý vẫn giữ khóa serial đến khi hoàn tất.

| Model trên firmware 21/11 | Tham số gồm BN | Input RGB | Invoke trên cùng fixture |
| --- | ---: | --- | ---: |
| FOMO COCO→EAI pilot | 20.952 | 128×96 | 176 ms |
| FOMO ImageNet + EAI, epoch 5 | 98.088 | 128×96 | 450 ms |
| MobileNetV2 0.5 ImageNet + bbox, epoch 16 | 168.504 | 128×96 | 283 ms |
| DTNet Full-6K frozen | 197.647 | 320×240 | 3.115 ms |

Mỗi số là trung vị ba lần Invoke trên cùng ảnh train 04466. Bảng web ghi ms Invoke gần nhất theo model và tổng thời gian mỗi lượt. Kết quả validation riêng cho [FOMO 98k](../../fomo_100k/export-20261121-lr0008-e05/results.json) và [MobileNetV2 bbox](../../mobilenet_bbox05/export-20261121-ep16/results.json).

API cùng origin:

- `GET /status`: ready, model đang chạy, danh sách model (params/input), camera_busy; không trả token.
- `POST /session` với JSON `{}`: nhận token ngẫu nhiên cho một client. Client thứ hai nhận HTTP 409 `camera_busy`.
- `POST /session/renew`, `/session/release`: JSON `{}`, header `X-Camera-Session`. Trình duyệt renew mỗi 5 giây.
- `POST /model`: JSON `{"model_id":"fomo_100k"}` và token. Dùng ID từ `/status`. Chờ frame đang chạy rồi kiểm quyền lại. Model không có trên bo bị từ chối.
- `POST /frame`: JPEG + token + X-Frame-Id. Response có model_id, input_width/input_height, invoke_us, host_ms và bbox quy về ảnh gửi. Model ID không khớp làm board session fail closed.

Host gửi lệnh serial `FOMO MODEL <id>` rồi chờ READY xác nhận model và kích thước. FOMO/MBV2 nhận 36.864 byte RGB; DTNet nhận 230.400 byte ở 320×240, normalize 0..1 ngay trên firmware. Resize và hậu xử lý ánh xạ dùng kích thước model thực tế. Toàn bộ inference vẫn ở ESP32; host chỉ decode JPEG, resize và vận chuyển RGB.

Bảng và selector giữ nguyên DOM khi heartbeat/frame cập nhật; chỉ ô thay đổi được ghi lại. Server không đặt giới hạn khoảng cách frame; browser chỉ giữ một frame đang chờ nên tốc độ do runtime bo và truyền ảnh quyết định.

Kiểm tra:

```bash
python -B -m unittest discover -s experiments/esp32_access/fomo_lab_host -p 'test*.py' -v
node --check experiments/esp32_access/fomo_lab_host/camera.js
```

14 test gồm lease, hết hạn, nhả quyền, 2 client, đổi model chờ frame, token cũ bị từ chối, origin và DTNet serial payload đúng 320×240. Kiểm headless Chromium xác nhận hai client, camera giả, đổi model và takeover sau Dừng.

---

# FOMO host bridge

Python bridge for JPEG camera → ESP32 FOMO sketch → annotated source image and JSON metadata.

## Run

```sh
python experiments/esp32_access/fomo_lab_host/fomo_bridge.py \
  --source http://CAMERA_IP/shot.jpg --serial /dev/ttyUSB0 \
  --baud 115200 --timeout 3 --interval 0.5 \
  --output /tmp/fomo/annotated.jpg
```

Use `--source path/to/frame.jpg --once` for a fixture. The image and adjacent `.json` are replaced atomically after each completed inference. Input fetch/device responses have bounded timeouts. Only start the bridge after the ESP32 sketch is running. It writes `FOMO PING\n`, expects `FOMO_READY {json}`, then sends `FOMO 36864\n` and exactly 36,864 RGB8 bytes per frame; it waits for a `FOMO_RESULT` line before fetching the next frame. An `FOMO_ERROR` or malformed response stops the bridge.

Bounding boxes use exclusive right/bottom coordinates on the 128×96 FOMO grid. They are scaled onto the original oriented JPEG; the JSON records both grid `xyxy` and source pixel `source_xyxy`. Grid boxes are approximate regions at FOMO output-cell granularity.

Dependencies available in the host environment: Python 3, Pillow (`PIL`), plus standard library. OpenCV and pyserial are not needed. No package installation is required.

## Android camera in the browser

The lab page opens Android's camera via `getUserMedia` and sends JPEGs to the same HTTPS origin. The host keeps frames in RAM, converts them to RGB8 via the existing bridge, and permits one in-flight frame per board. The result panel draws boxes on the submitted frame. A separate preview shows the current camera feed. The web path never invokes CLI image/JSON saving. Android and ESP32 communicate through the laptop, with USB Serial/JTAG between the laptop and the board. The competition build and OV7670 path stay separate.

### Run behind an HTTPS connector

Keep the origin certificate, CA and private key outside the repository. Issue a
server certificate with a DNS SAN for `localhost` and IP SAN for `127.0.0.1`.
Use the board's stable path under `/dev/serial/by-id/` and run the bridge with
an account that can open the serial port.

```bash
python3 -B experiments/esp32_access/fomo_lab_host/fomo_web.py \
  --bind 127.0.0.1 --client-net 127.0.0.0/8 --port 8443 \
  --serial "$ESP_SERIAL" --cert "$ORIGIN_CERT" --key "$ORIGIN_KEY" \
  --public-host "$LAB_HOST"
```

Set the route service URL to `https://localhost:8443`, the CA Pool to the
absolute path to the lab CA certificate and keep TLS verification enabled.
Leave HTTP Host Header and Origin Server Name empty, with Match SNI to Host
off. Protect the route with a Cloudflare Access application limited to the lab
users. Verify that a request without an Access session is denied or redirected
to sign in, then verify `/` and `/status` from an authorized session.
[Cloudflare origin settings](https://developers.cloudflare.com/tunnel/reference/origin-parameters/)

```bash
curl --fail --cacert "$LAB_CA" -H "Host: $LAB_HOST" https://localhost:8443/status
```
