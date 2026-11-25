# Truy cập từ xa cho ESP32-S3 trong lab

## Kết quả ngày 20/11/2026

Linux đã nhận thiết bị USB Espressif `303a:4001` tại cổng `3-5`. Chưa xác định được firmware đang chạy, IP hoặc origin HTTP/SSH thuộc bo. Chưa có kết quả thử LAN hay tunnel live.

| Hạng mục | Bằng chứng tại phiên kiểm tra |
| --- | --- |
| USB | Sysfs ghi `idVendor=303a`, `idProduct=4001`, `manufacturer=Espressif Systems`, `product=Espressif Device`, bus `3`, device `15`. Descriptor này chưa xác minh được SKU N16R8 hay phiên bản firmware. |
| Serial | `/sys/class/tty/ttyACM0/device` trỏ tới `3-5:1.0`, driver `cdc_acm`, số thiết bị `166:0`. Phiên sandbox không thấy node `/dev/ttyACM0` hay `/dev/serial/by-id/`. Quyền truy cập node từ Linux gateway thực tế chưa được xác nhận. |
| Mạng | Hai interface USB `3-5:1.0` và `3-5:1.1` lần lượt thuộc lớp CDC control (`02`) và CDC data (`0a`), không có `net/` gắn với chúng. Sysfs cho thấy `enp0s31f6`, `wlan0`, `lo`, `tailscale0`, `virbr0` thuộc host. `ip` bị sandbox chặn netlink. Trạng thái Wi-Fi riêng của ESP vẫn chưa biết. |
| Firmware và IP | Các tài liệu kỹ thuật và tệp cấu hình/mã firmware có thể đọc trong repo chưa cung cấp bản build, lease hoặc mapping IP/cổng cho thiết bị USB đang cắm. `POST /ask` là hợp đồng chung kết. |
| Gateway | Phiên Linux x86-64 chạy được `cloudflared --version` (`2026.10.7`). Có binary `tailscale` và `ssh`. Chưa xác minh quyền truy cập tailnet, cấu hình dịch vụ đang chạy hay đường egress đến Cloudflare. |

Lượt này chỉ đọc metadata và tài liệu. Không mở serial, quét LAN, reset, flash, ghi NVS, đọc credential hoặc thay đổi cấu hình mạng. Sysfs cho phép kiểm tra USB dù `lsusb` không có trong phiên. [Tài liệu USB Serial/JTAG của Espressif](https://docs.espressif.com/projects/esp-idf/en/stable/esp32s3/api-guides/usb-serial-jtag-console.html)

## Origin và cấu hình firmware lab

**HTTP/TCP trên bo.** ESP-IDF hỗ trợ Wi-Fi STA, TCP qua lwIP và server HTTP `esp_http_server`. Với firmware lab đã xác định, lưu cấu hình Wi-Fi, cổng thực và endpoint trạng thái chỉ đọc trong project ESP-IDF lab. Khởi động listener sau khi nhận IP, xử lý tái kết nối và giữ Wi-Fi credentials ngoài Git. Nếu bổ sung endpoint lab, mẫu bên dưới dùng `GET /healthz` trả trạng thái không chứa dữ liệu thi. [Wi-Fi STA](https://docs.espressif.com/projects/esp-idf/en/stable/esp32s3/api-guides/wifi-driver/station-scenarios.html) · [lwIP](https://docs.espressif.com/projects/esp-idf/en/stable/esp32s3/api-guides/lwip.html) · [HTTP Server](https://docs.espressif.com/projects/esp-idf/en/v5.0/esp32s3/api-reference/protocols/esp_http_server.html)

**SSH trực tiếp vào bo.** Firmware ESP-IDF lab cần tích hợp wolfSSH hoặc thư viện tương đương với phiên bản phụ thuộc được kiểm tra cùng ESP-IDF và build `esp32s3`. Tích hợp xác thực SSH public key theo tài khoản, chỉ bật phương thức public key, giới hạn shell bằng danh sách lệnh rõ ràng, chẳng hạn `status` và `version`, và tắt forwarding, SFTP và các lệnh thay đổi trạng thái. Public key của người dùng được provision vào kho allowlist của firmware. Host private key riêng của bo được provision vào vùng bảo vệ của target, ngoài repo. Người dùng giữ user private key trên client. Host public key của bo được chuyển qua kênh tin cậy để ghim vào `known_hosts` trên client. Kiểm tra thuật toán khóa được hỗ trợ trên chính build trước khi chọn key. Ví dụ upstream dùng SSH để chuyển tiếp UART, nên vẫn cần tự tích hợp shell giới hạn của firmware lab. [wolfSSH Component Registry](https://components.espressif.com/components/wolfssl/wolfssh) · [Ví dụ ESP32 của wolfSSL](https://github.com/wolfSSL/wolfssh-examples/blob/main/Espressif/ESP32/ESP32-SSH-Server/README.md) · [wolfSSH Manual](https://www.wolfssl.com/documentation/manuals/wolfssh/wolfSSH-Manual.pdf)

**Chỉ có USB serial.** Origin SSH là `sshd` của Linux gateway. SSH kết thúc tại Linux, sau đó một dịch vụ riêng trên gateway mới cung cấp console của ESP. Với firmware chưa rõ, chỉ chuẩn bị cấu hình. Trước khi bật console, xác minh node trên gateway, đường `/dev/serial/by-id/` hoặc `/dev/serial/by-path/`, console firmware, tốc độ nếu áp dụng, hành vi DTR/RTS và tác động khi mở/đóng cổng. Ưu tiên broker đọc log đã được xác nhận an toàn, có một tiến trình giữ cổng và không chuyển input client xuống bo. Sau khi có broker, có thể dùng tài khoản SSH riêng với key bị giới hạn bằng dòng `authorized_keys` sau. Wrapper ở gateway phải được triển khai và kiểm tra trước, với nhiệm vụ cố định là đọc log từ broker, bỏ qua `SSH_ORIGINAL_COMMAND` và không trực tiếp mở serial.

Lưu user public key trong `~/.ssh/authorized_keys` của tài khoản lab trên gateway. Cấu hình tài khoản chỉ cho phép phương thức public key và dùng khóa thật riêng cho lab. Giữ host private key của `sshd` ở gateway, user private key ở client và host public key của gateway trong `known_hosts` của client. [OpenSSH authorized_keys](https://man.openbsd.org/sshd.8#AUTHORIZED_KEYS_FILE_FORMAT)

```text
restrict,command="/usr/local/libexec/esp32-lab-console-read" <USER_PUBLIC_KEY_TYPE> <USER_PUBLIC_KEY_BASE64>
```

## Cấu hình để dùng sau

Chọn **Tailscale riêng cho lab** nếu cần truy cập riêng và đã có gateway riêng được phép quản trị. Chọn **Cloudflare Tunnel + Access** nếu lab có zone được duyệt và cần truy cập qua Access. Cả hai phương án cần origin thật có thể tới được từ gateway. Với lượt này, các địa chỉ `192.0.2.10` và `*.example.invalid` chỉ là placeholder dành cho tài liệu.

### Cloudflare Access

- **Gateway Linux:** dùng [mẫu `cloudflared.yml.example`](cloudflared.yml.example) cho một named tunnel riêng quản lý bằng file. Mẫu đặt HTTP và SSH trên hai hostname. Giữ các rule ứng với dịch vụ đã xác minh và giữ rule 404 cuối. Nếu chỉ dùng console qua gateway, đổi rule SSH thành `ssh://127.0.0.1:<LAB_SSH_PORT>` trỏ tới `sshd` lab đã xác nhận trên cùng gateway và dùng hostname riêng cho gateway. Chạy `cloudflared` trên gateway Linux có đường tới origin và egress `7844` đến Cloudflare. Nếu dùng HTTP tới bo, đoạn gateway–bo là HTTP thường và phải nằm trên mạng lab tin cậy. File JSON xác thực tunnel thật nằm riêng trên gateway, chỉ tài khoản dịch vụ đọc được. [Cấu hình ingress](https://developers.cloudflare.com/cloudflare-one/networks/connectors/cloudflare-tunnel/do-more-with-tunnels/local-management/configuration-file/) · [Egress firewall](https://developers.cloudflare.com/cloudflare-one/networks/connectors/cloudflare-tunnel/configure-tunnels/tunnel-with-firewall/)
- **Cloudflare Zero Trust:** chuẩn bị ứng dụng Access self-hosted cho từng hostname đã chọn, chỉ cho phép danh tính lab được duyệt và yêu cầu MFA qua IdP. Bảo vệ hostname bằng Access trước khi publish DNS/route qua tunnel lab. Không cần mở inbound trên router. Access xác thực người đi qua tunnel, còn SSH target xác thực SSH key. Dùng zone và tunnel dành cho lab để tránh sửa DNS, policy hoặc connector đang phục vụ hệ thống chung. [SSH qua client-side cloudflared](https://developers.cloudflare.com/cloudflare-one/networks/connectors/cloudflare-tunnel/use-cases/ssh/ssh-cloudflared-authentication/)
- **Client:** lưu khối dưới đây vào `~/.ssh/config` của client. Đổi `User`, hostname và đường dẫn `cloudflared` theo máy client. Với console qua SSH, dùng alias/hostname khác và ghim host key của Linux gateway cho hostname đó. Client giữ private key riêng của mình. Với HTTP, client dùng URL HTTPS của lab và đăng nhập Access.

```sshconfig
Host esp32-lab
    HostName esp32-ssh.example.invalid
    User lab-user
    ProxyCommand /usr/local/bin/cloudflared access ssh --hostname %h
    IdentityFile ~/.ssh/esp32_lab
    IdentitiesOnly yes
    PreferredAuthentications publickey
    StrictHostKeyChecking yes
    UserKnownHostsFile ~/.ssh/known_hosts_esp32_lab
```

### Tailscale riêng cho lab

- **Gateway Linux riêng dành cho lab:** nếu bo có IP LAN đã xác minh, bật IP forwarding trên gateway đó theo tài liệu Tailscale, quảng bá đúng route `<ESP_LAN_IPV4>/32` và duyệt route trong tailnet lab. Cú pháp quảng bá là `tailscale set --advertise-routes=<ESP_LAN_IPV4>/32` trên gateway lab mới, vì tùy chọn này đặt danh sách route quảng bá. Với USB-only, client kết nối tới IP tailnet của Linux gateway và cổng OpenSSH riêng cho lab, không cần subnet route tới bo. [Tailscale subnet routers](https://tailscale.com/docs/features/subnet-routers)
- **Tailnet lab:** ví dụ một grant dưới đây cho SSH trực tiếp. Thay nhóm, đích và TCP port bằng giá trị thật. Dùng IP tailnet của gateway làm đích cho console qua Linux. Chỉ thêm TCP port HTTP nếu đã xác minh dịch vụ này. Kiểm tra policy tổng thể để tránh một grant khác cấp quyền rộng hơn. [Tailscale Grants](https://tailscale.com/docs/features/access-control/grants)
- **Client:** tham gia tailnet lab, bật nhận route nếu hệ điều hành yêu cầu và dùng SSH thường tới target. Có thể dùng mẫu SSH ở trên với `HostName` là IP thật, thêm `Port` nếu khác 22, bỏ `ProxyCommand` và ghim host key tương ứng với địa chỉ và cổng của target.

```json
{
  "grants": [
    {"src": ["group:esp-lab"], "dst": ["192.0.2.10/32"], "ip": ["tcp:22"]}
  ]
}
```

## Điều kiện để chạy thử thật

1. Đối chiếu mã bo với chủ máy và nhận định danh firmware đã nạp, cùng IP/cổng đã biết của đúng thiết bị. Có thể dùng inventory hoặc lease DHCP đã đối chiếu với MAC Wi-Fi do chủ máy cung cấp. Nếu chỉ có USB, xác nhận console và cách đọc an toàn trên gateway thực. Báo lại nếu cần phiên riêng để thay firmware hoặc thay đổi cấu hình thiết bị.
2. Khi origin và hành vi chỉ đọc đã được xác minh, thử từ gateway qua LAN đúng một endpoint đã biết. Ví dụ cho HTTP lab, `curl -q --noproxy '*' --fail --connect-timeout 2 --max-time 5 --output /dev/null --write-out '%{http_code}\n' 'http://<ESP_LAN_IPV4>:<HTTP_PORT>/healthz'`. Dùng đường dẫn đã xác nhận, không theo redirect. Với SSH, dùng host key đã ghim, public-key auth và đúng một lệnh trạng thái đã xác nhận an toàn. Chỉ kiểm tra console khi đã xác minh tác động mở cổng. Lượt này chưa đủ dữ kiện để thực hiện các phép thử đó.
3. Sau khi phép thử local thành công và hạ tầng lab riêng được phê duyệt, kiểm tra từ một client được cấp quyền, rồi xác nhận danh tính ngoài policy bị từ chối. Với SSH, kiểm tra thêm user key không được cấp bị target từ chối. Lưu kết quả theo hostname/port và firmware build, không lưu credential hay dữ liệu thi.

## Ranh giới với firmware thi EAI

Thể lệ Edge AI Challenge 2026 Lần 2, bản Pioneer ngày 02/11/2026, mục V–VII, trang 5–7, yêu cầu ESP32-S3 N16R8 và OV7670 ở chung kết, suy luận Detect và Intent trên chính ESP32-S3, `POST /ask` nhận JSON UTF-8 và trả JSON, thời gian xử lý tối đa 10 giây. Không chuyển ảnh hoặc câu hỏi sang máy khác để suy luận. Dùng build/config riêng cho lab remote với dữ liệu lab. Giữ tunnel, SSH, proxy serial và bộ khóa lab ngoài firmware, quy trình chấm và hồ sơ thi. [Bản tóm tắt trong repo](../../qualifiers/RULES_SUMMARY.md)
