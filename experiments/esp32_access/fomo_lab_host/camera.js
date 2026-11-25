"use strict";

const elements = Object.fromEntries(
  ["start", "stop", "video", "result", "empty", "preview-empty", "camera-state", "board-state", "result-state", "model", "apply-model", "model-state", "model-stats"]
    .map(id => [id, document.getElementById(id)])
);
const capture = document.createElement("canvas");
let session;
let frameId = 0;
const modelMeasurements = new Map();
let knownModels = [];
let registrySignature = "";
const modelRows = new Map();
function renderStats() {
  const signature = JSON.stringify(knownModels);
  if (signature !== registrySignature) {
    registrySignature = signature;
    modelRows.clear();
    elements["model-stats"].replaceChildren(...knownModels.map(model => {
      const row = document.createElement("tr");
      const cells = Array.from({length: 4}, () => document.createElement("td"));
      row.append(...cells);
      modelRows.set(model.id, cells);
      return row;
    }));
  }
  for (const model of knownModels) {
    const measured = modelMeasurements.get(model.id);
    const values = [model.label, model.params?.toLocaleString("vi-VN") || "—",
      model.width && model.height ? `${model.width} × ${model.height}` : "—",
      measured === undefined ? "Chưa đo" : `${measured.toFixed(1)} ms`];
    values.forEach((value, index) => {
      const cell = modelRows.get(model.id)[index];
      if (cell.textContent !== value) cell.textContent = value;
    });
  }
}

function showBoard(data) {
  knownModels = data.models;
  renderStats();
  elements["board-state"].textContent = data.ready ? "Bo đã kết nối" : "Bo chưa sẵn sàng";
  const registry = JSON.stringify(data.models);
  if (elements.model.dataset.registry !== registry) {
    const previous = elements.model.value;
    elements.model.replaceChildren(...data.models.map(model => new Option(model.label, model.id)));
    elements.model.value = data.models.some(model => model.id === previous) ? previous : data.model_id;
    elements.model.dataset.registry = registry;
  }
  const active = data.models.find(model => model.id === data.model_id);
  elements["model-state"].textContent = `Đang chạy: ${active?.label || data.model_id}`;
  if (!session) elements["camera-state"].textContent = data.camera_busy
    ? "ESP32 đang phục vụ camera ở client khác" : "Camera chưa bật · ESP32 đang trống";
}

async function control(path, current, data = {}) {
  const response = await fetch(path, {
    method: "POST", headers: {"Content-Type": "application/json", ...(current?.token
      ? {"X-Camera-Session": current.token} : {})},
    body: JSON.stringify(data), signal: AbortSignal.timeout(12000)
  });
  const result = await response.json();
  if (!response.ok) {
    const error = new Error(boardErrors[result.error] || "Không thực hiện được yêu cầu.");
    error.code = result.error;
    throw error;
  }
  return result;
}

async function updateBoard() {
  if (session) return;
  try {
    const response = await fetch("/status", {cache: "no-store"});
    if (!response.ok) throw new Error();
    showBoard(await response.json());
  } catch {
    elements["board-state"].textContent = "Mất kết nối với máy chủ";
  }
}

function stopCamera(message = "Camera đã dừng · đã nhả quyền ESP32") {
  const current = session;
  session = null;
  clearInterval(current?.heartbeat);
  current?.request?.abort();
  current?.stream?.getTracks().forEach(track => track.stop());
  if (current?.token) {
    fetch("/session/release", {method: "POST", keepalive: true,
      headers: {"Content-Type": "application/json", "X-Camera-Session": current.token}, body: "{}"}).catch(() => {});
  }
  elements.video.srcObject = null;
  elements.video.hidden = true;
  elements.result.hidden = true;
  elements.empty.hidden = false;
  elements["preview-empty"].hidden = false;
  elements["result-state"].textContent = "Kết quả sẽ xuất hiện ở đây.";
  elements["camera-state"].textContent = message;
  elements.start.disabled = false;
  elements.stop.disabled = true;
  elements.model.disabled = true;
  elements["apply-model"].disabled = true;
}

async function renewSession(current) {
  try {
    const data = await control("/session/renew", current);
    if (session === current) showBoard(data);
  } catch (error) {
    if (session === current) stopCamera(error.message);
  }
}

async function changeModel() {
  const current = session;
  if (!current || current.switching) return;
  const requested = elements.model.value;
  current.switching = true;
  elements.model.disabled = true;
  elements["apply-model"].disabled = true;
  elements["model-state"].textContent = "Đang chờ ảnh hiện tại xong để đổi mô hình…";
  try {
    await current.pending?.catch(() => {});
    if (session !== current) return;
    const data = await control("/model", current, {model_id: requested});
    if (session !== current) return;
    current.model = data.model_id;
    showBoard(data);
    elements.result.hidden = true;
    elements.empty.hidden = false;
    elements["result-state"].textContent = "Đã đổi mô hình. Đang chờ ảnh mới…";
  } catch (error) {
    if (session === current) stopCamera(error.message);
  } finally {
    current.switching = false;
    if (session === current) {
      elements.model.disabled = false;
      elements["apply-model"].disabled = false;
    }
  }
}

function drawResult(data) {
  const canvas = elements.result;
  const displayScale = canvas.parentElement.clientWidth / data.width;
  const pixels = Math.max(1, displayScale * window.devicePixelRatio);
  canvas.width = Math.round(data.width * pixels);
  canvas.height = Math.round(data.height * pixels);
  const ctx = canvas.getContext("2d");
  ctx.scale(canvas.width / data.width, canvas.height / data.height);
  ctx.drawImage(capture, 0, 0);
  const unit = 1 / displayScale;
  ctx.lineWidth = 2 * unit;
  ctx.strokeStyle = "#8cf0d9";
  ctx.font = `bold ${12 * unit}px system-ui`;
  ctx.textBaseline = "top";
  const labels = [];
  for (const box of data.detections) {
    const [x1, y1, x2, y2] = box.source_xyxy;
    ctx.strokeRect(x1, y1, x2 - x1, y2 - y1);
  }
  for (const box of [...data.detections].sort((a, b) => b.score - a.score)) {
    const [x1, y1, , y2] = box.source_xyxy;
    const label = `${box.label} ${Number(box.score).toFixed(2)}`;
    const w = ctx.measureText(label).width + 8 * unit;
    const h = 16 * unit;
    const x = Math.max(0, Math.min(x1, data.width - w));
    const y = y1 >= h ? y1 - h : Math.min(y2, data.height - h);
    if (labels.some(other => x < other.x + other.w && x + w > other.x &&
                              y < other.y + h && y + h > other.y)) continue;
    labels.push({x, y, w});
    ctx.fillStyle = "#101c28";
    ctx.fillRect(x, y, w, h);
    ctx.fillStyle = "#edf4fa";
    ctx.fillText(label, x + 4 * unit, y + 2 * unit);
  }
  canvas.hidden = false;
  elements.empty.hidden = true;
}

const boardErrors = {
  board_timeout: "Bo quá thời gian phản hồi. Khởi động lại bridge.",
  board_disconnected: "Mất kết nối USB với bo.",
  board_protocol: "Bo trả lỗi giao thức. Khởi động lại bridge.",
  board_unavailable: "Bo chưa sẵn sàng. Kiểm tra bridge.",
  invalid_jpeg: "Máy chủ không đọc được JPEG.",
  camera_busy: "ESP32 đang phục vụ camera ở client khác. Chờ client đó dừng.",
  session_required: "Phiên camera đã hết hạn. Bấm Bắt đầu để kết nối lại.",
  unknown_model: "Mô hình này chưa sẵn sàng trên ESP32.",
  busy: "ESP32 đang xử lý. Thử lại sau."
};

async function sendFrame(current, start) {
  const {videoWidth, videoHeight} = elements.video;
  const scale = Math.min(1, 640 / Math.max(videoWidth, videoHeight));
  capture.width = Math.round(videoWidth * scale);
  capture.height = Math.round(videoHeight * scale);
  capture.getContext("2d").drawImage(elements.video, 0, 0, capture.width, capture.height);
  const jpeg = await new Promise(resolve => capture.toBlob(resolve, "image/jpeg", .82));
  if (session !== current) return;
  if (!jpeg) throw new Error("Không tạo được ảnh JPEG.");
  const id = String(++frameId);
  const controller = new AbortController();
  current.request = controller;
  const timeout = setTimeout(() => controller.abort(), 16000);
  try {
    const response = await fetch("/frame", {
      method: "POST", headers: {"Content-Type": "image/jpeg", "X-Frame-Id": id,
        "X-Camera-Session": current.token}, body: jpeg, signal: controller.signal
    });
    const data = await response.json();
    if (session !== current) return;
    if (response.status === 429) {
      elements["result-state"].textContent = "Bo đang xử lý ảnh khác.";
    } else if (!response.ok) {
      if (data.error?.startsWith("board_")) elements["board-state"].textContent = "Bo chưa sẵn sàng";
      if (data.error === "session_required") { stopCamera(boardErrors.session_required); return; }
      throw new Error(boardErrors[data.error] || "Máy chủ từ chối ảnh.");
    } else {
      if (data.frame_id !== id || data.width !== capture.width || data.height !== capture.height || data.model_id !== current.model) {
        throw new Error("Kết quả không khớp ảnh hoặc mô hình đã gửi.");
      }
      modelMeasurements.set(data.model_id, data.invoke_us / 1000);
      renderStats();
      drawResult(data);
      elements["board-state"].textContent = "Bo đã kết nối";
      elements["result-state"].textContent = `${data.detections.length} phát hiện · ESP ${(data.invoke_us / 1000).toFixed(1)} ms · lượt ${Math.round(performance.now() - start)} ms`;
    }
  } finally { clearTimeout(timeout); }
}

async function streamFrames(current) {
  while (session === current) {
    const start = performance.now();
    if (!current.switching && elements.video.videoWidth) {
      try {
        current.pending = sendFrame(current, start);
        await current.pending;
      } catch (error) {
        if (session !== current) break;
        elements.result.hidden = true;
        elements.empty.hidden = false;
        elements["result-state"].textContent = error.name === "AbortError"
          ? "Quá thời gian chờ máy chủ."
          : error instanceof TypeError ? "Mất kết nối với máy chủ." : error.message;
        if (error.name === "AbortError" || error instanceof TypeError) {
          elements["board-state"].textContent = "Chưa xác định kết nối bo";
        }
      }
    }
    await new Promise(resolve => setTimeout(resolve, current.switching ? 50 : 0));
  }
}

async function startCamera() {
  if (!navigator.mediaDevices?.getUserMedia) {
    elements["camera-state"].textContent = "Cần HTTPS được trình duyệt tin cậy.";
    return;
  }
  const current = {};
  session = current;
  elements.start.disabled = true;
  elements.stop.disabled = false;
  elements["camera-state"].textContent = "Đang chờ quyền camera";
  try {
    const lease = await control("/session");
    current.token = lease.session_token;
    if (session !== current) {
      fetch("/session/release", {method: "POST", keepalive: true,
        headers: {"Content-Type": "application/json", "X-Camera-Session": current.token}, body: "{}"}).catch(() => {});
      return;
    }
    current.model = lease.model_id;
    showBoard(lease);
    elements.model.value = lease.model_id;
    current.heartbeat = setInterval(() => renewSession(current), 5000);
    const stream = await navigator.mediaDevices.getUserMedia({
      audio: false, video: {facingMode: {ideal: "environment"}}
    });
    if (session !== current) {
      stream.getTracks().forEach(track => track.stop());
      return;
    }
    current.stream = stream;
    for (const track of stream.getVideoTracks()) {
      track.addEventListener("ended", () => {
        if (session === current) stopCamera("Camera đã ngắt");
      });
    }
    elements.video.srcObject = stream;
    await elements.video.play();
    if (session !== current) return;
    elements.video.hidden = false;
    elements["preview-empty"].hidden = true;
    elements["camera-state"].textContent = "Camera đang bật · bạn đang giữ quyền ESP32";
    elements.model.disabled = false;
    elements["apply-model"].disabled = false;
    streamFrames(current);
  } catch (error) {
    if (session !== current) return;
    stopCamera(error.name === "NotAllowedError"
      ? "Chưa cấp quyền camera. Kiểm tra quyền của trang."
      : error.code ? error.message : "Không mở được camera.");
  }
}

elements.start.addEventListener("click", startCamera);
elements.stop.addEventListener("click", () => stopCamera());
elements["apply-model"].addEventListener("click", changeModel);
window.addEventListener("pagehide", () => stopCamera());
updateBoard();
setInterval(updateBoard, 5000);
