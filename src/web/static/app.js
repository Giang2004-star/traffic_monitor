// Giao diện web: 2 tab, điều khiển phiên giám sát, upload video, cập nhật trạng thái.
"use strict";

const $ = (sel) => document.querySelector(sel);

// Gọi API JSON, báo lỗi rõ ràng nếu server trả lỗi
async function api(path, options) {
  const res = await fetch(path, options);
  let data = {};
  try { data = await res.json(); } catch (e) { /* không phải JSON */ }
  if (!res.ok || data.ok === false) throw new Error(data.error || res.statusText);
  return data;
}

function showMessage(text, kind) {
  const box = $("#message");
  box.textContent = text || "";
  box.className = "message " + (kind || "");
}

// ---------- Chuyển tab ----------
document.querySelectorAll(".tab-btn").forEach((btn) => {
  btn.addEventListener("click", () => {
    document.querySelectorAll(".tab-btn").forEach((b) => b.classList.remove("active"));
    document.querySelectorAll(".tab").forEach((t) => t.classList.remove("active"));
    btn.classList.add("active");
    $("#tab-" + btn.dataset.tab).classList.add("active");
  });
});

// ---------- Nạp lựa chọn detector / tracker ----------
function fillSelect(select, values, selected) {
  select.innerHTML = "";
  values.forEach((v) => {
    const opt = document.createElement("option");
    opt.value = v; opt.textContent = v;
    if (v === selected) opt.selected = true;
    select.appendChild(opt);
  });
}

let cameraPresent = false;
let cameraDevice = "/dev/video0";

async function loadOptions() {
  const opt = await api("/api/options");
  $("#version").textContent = "v" + opt.version;
  fillSelect($("#detector-select"), opt.detectors, opt.default_detector);
  fillSelect($("#tracker-select"), opt.trackers, opt.default_tracker);
  cameraPresent = opt.camera_present;
  cameraDevice = opt.camera_device;
}

// ---------- Danh sách video ----------
async function loadVideos(selectName) {
  const data = await api("/api/videos");
  $("#videos-dir").textContent = data.videos_dir;
  const select = $("#source-select");
  const current = selectName || select.value;
  select.innerHTML = "";
  data.videos.forEach((v) => {
    const opt = document.createElement("option");
    opt.value = v.name;
    opt.textContent = `${v.name} (${v.width}x${v.height}, ${v.codec})`;
    select.appendChild(opt);
  });
  const cam = document.createElement("option");
  cam.value = "camera";
  cam.textContent = `Camera USB ${cameraDevice}` + (cameraPresent ? "" : " (không thấy thiết bị)");
  select.appendChild(cam);
  if (current) select.value = current;

  const tbody = $("#video-table tbody");
  tbody.innerHTML = "";
  if (!data.videos.length) {
    tbody.innerHTML = '<tr><td colspan="7" class="muted">Chưa có video. Upload ở trên hoặc chép vào thư mục này.</td></tr>';
  }
  data.videos.forEach((v) => {
    const tr = document.createElement("tr");
    const readable = v.opened && v.read_first;
    const codec = v.is_hevc ? `${v.codec} (HEVC)` : v.codec;
    tr.innerHTML = `<td>${v.name}</td><td>${v.width}x${v.height}</td><td>${v.fps}</td>` +
      `<td>${v.duration_s} s</td><td>${codec}</td><td>${v.size_mb}</td>` +
      `<td class="${readable ? "good" : "bad"}">${readable ? "Có" : "Không"}</td>`;
    tbody.appendChild(tr);
  });
}

// ---------- Bắt đầu / dừng ----------
function reloadStream() {
  // Thêm tham số thời gian để trình duyệt mở kết nối MJPEG mới
  $("#stream").src = "/stream.mjpg?t=" + Date.now();
}

$("#start-btn").addEventListener("click", async () => {
  try {
    showMessage("Đang khởi động...");
    await api("/api/monitor/start", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        source: $("#source-select").value,
        detector: $("#detector-select").value,
        tracker: $("#tracker-select").value,
      }),
    });
    setTimeout(reloadStream, 300);
    showMessage("Đã bắt đầu", "ok");
  } catch (e) { showMessage("Lỗi: " + e.message, "err"); }
});

$("#stop-btn").addEventListener("click", async () => {
  try { await api("/api/monitor/stop", { method: "POST" }); showMessage("Đã dừng"); }
  catch (e) { showMessage("Lỗi: " + e.message, "err"); }
});

// Đổi detector khi đang chạy
let currentState = "idle";
$("#detector-select").addEventListener("change", async () => {
  if (!["running", "loading_model", "starting"].includes(currentState)) return;
  try {
    await api("/api/monitor/detector", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ detector: $("#detector-select").value }),
    });
    showMessage("Đang đổi sang " + $("#detector-select").value + "...", "ok");
  } catch (e) { showMessage("Lỗi: " + e.message, "err"); }
});

$("#refresh-btn").addEventListener("click", () => loadVideos().catch((e) => showMessage(e.message, "err")));

// ---------- Upload video (có thanh tiến trình) ----------
$("#upload-btn").addEventListener("click", () => {
  const file = $("#upload-input").files[0];
  if (!file) { showMessage("Chưa chọn file", "err"); return; }
  const form = new FormData();
  form.append("file", file);
  const xhr = new XMLHttpRequest();
  const bar = $("#upload-progress");
  bar.hidden = false; bar.value = 0;
  xhr.upload.onprogress = (ev) => { if (ev.lengthComputable) bar.value = (ev.loaded / ev.total) * 100; };
  xhr.onload = async () => {
    bar.hidden = true;
    let data = {};
    try { data = JSON.parse(xhr.responseText); } catch (e) { /* bỏ qua */ }
    if (xhr.status !== 200 || !data.ok) {
      showMessage("Upload lỗi: " + (data.error || xhr.status), "err");
      return;
    }
    const warn = (data.warnings || []).join(" | ");
    showMessage(`Đã upload ${data.video.name}` + (warn ? ` — ${warn}` : ""), warn ? "err" : "ok");
    await loadVideos(data.video.name);
  };
  xhr.onerror = () => { bar.hidden = true; showMessage("Upload lỗi mạng", "err"); };
  xhr.open("POST", "/api/upload");
  xhr.send(form);
  showMessage("Đang upload " + file.name + "...");
});

// ---------- Cập nhật trạng thái mỗi giây ----------
const STATE_TEXT = { idle: "Chưa chạy", starting: "Đang mở", loading_model: "Đang nạp model", running: "Đang chạy",
  finished: "Hết video", stopped: "Đã dừng", error: "Lỗi" };

async function pollStatus() {
  try {
    const st = await api("/api/monitor/status");
    currentState = st.state;
    // Tracker chỉ đổi khi bấm Bắt đầu: khóa ô chọn trong lúc đang chạy
    $("#tracker-select").disabled = ["running", "loading_model", "starting"].includes(st.state);
    $("#st-state").textContent = (STATE_TEXT[st.state] || st.state) + (st.error ? ": " + st.error : "");
    $("#st-state").className = st.state === "error" ? "bad" : "";
    const info = st.source_info || {};
    $("#st-source").textContent = st.source ? `${st.source} [${info.backend || "-"}]` : "-";
    $("#st-res").textContent = info.width ? `${info.width}x${info.height} (${info.codec})` : "-";
    $("#st-frame").textContent = st.frame_index !== undefined
      ? (info.frame_count ? `${st.frame_index} / ${info.frame_count}` : `${st.frame_index}`) : "-";
    $("#st-fps").textContent = st.process_fps !== undefined ? st.process_fps : "-";
    $("#st-srcfps").textContent = info.fps || "-";
    const ds = st.detector_status || {};
    const di = ds.info || {};
    let detText = ds.active ? `${ds.active} [${di.backend || "-"}]` : (st.detector || "-");
    if (ds.loading) detText += ` (đang nạp ${ds.loading}...)`;
    if (ds.last_switch_ms !== null && ds.last_switch_ms !== undefined) detText += ` | lần đổi gần nhất ${ds.last_switch_ms} ms`;
    if (ds.error) detText += ` — ${ds.error}`;
    $("#st-detector").textContent = detText;
    $("#st-detector").className = ds.error ? "bad" : "";
    const c = ds.counts || {};
    $("#st-counts").textContent = ds.active
      ? `máy ${c.xe_may || 0} | ô tô ${c.o_to_con || 0} | tải ${c.xe_tai || 0} | buýt ${c.xe_buyt || 0}` : "-";
    const sc = st.scene || {};
    const LIGHT_VI = { red: "ĐỎ", yellow: "VÀNG", green: "XANH", off: "tắt", unknown: "chưa đọc được" };
    $("#st-light").textContent = sc.loaded
      ? (sc.main_light === null || sc.main_light === undefined ? "chưa chốt đèn chính"
        : `${LIGHT_VI[sc.main_state] || sc.main_state} (đèn #${sc.main_light})`)
      : (st.state === "idle" ? "-" : "chưa hiệu chỉnh cảnh cho video này");
    $("#st-light").className = sc.main_state === "red" ? "bad" : (sc.main_state === "green" ? "good" : "");
    const ts = st.tracker_status || {};
    $("#st-tracker").textContent = ts.name
      ? `${ts.name} | ID tổng ${ts.unique_ids} | đang theo ${ts.active} | track ngắn ${(ts.short_ratio * 100).toFixed(0)}% (${ts.short_tracks}/${ts.finished})`
        + (ts.detail ? ` | ReID: cắt ${ts.detail.reid_prep_ms} + GPU ${ts.detail.reid_gpu_ms} ms (${ts.detail.reid_batch} xe), ghép ${ts.detail.match_ms} ms` : "")
      : "-";
    const t = st.timing_ms || {};
    $("#st-timing").textContent = Object.keys(t).length
      ? `đọc ${t.read} | detect ${t.detect} | track ${t.track} | vẽ ${t.draw} | jpeg ${t.encode}` : "-";
  } catch (e) { /* server tạm không phản hồi */ }
}


(async function init() {
  try {
    await loadOptions();
    await loadVideos();
  } catch (e) { showMessage("Không tải được dữ liệu: " + e.message, "err"); }
  pollStatus();
  setInterval(pollStatus, 1000);
})();
