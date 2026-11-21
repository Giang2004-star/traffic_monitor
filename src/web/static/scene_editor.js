// Trình sửa cảnh: hiện ảnh nền + vạch dừng, vùng chờ, vùng đè vạch, làn, vỉa hè, ô đèn.
// Kéo các chấm tròn để sửa, bấm "Lưu cảnh" để ghi outputs/scene/<video>.json.
// Phiên giám sát đang chạy tự nạp lại cảnh sau khi lưu (khoảng 1 giây).
"use strict";

(function () {
  const $ = (sel) => document.querySelector(sel);
  const canvas = $("#sc-canvas");
  const ctx = canvas.getContext("2d");
  const bg = new Image();
  let scene = null;          // dữ liệu cảnh đang sửa
  let video = null;          // tên video đang sửa
  let handles = [];          // các chấm kéo được
  let dragging = null;
  let selected = null;       // {type, index}
  let pollTimer = null;
  let lastData = null;       // dữ liệu lần tải gần nhất (danh sách file kiểm tra)

  const COLORS = { sidewalk: "rgba(230,60,60,0.30)", waiting: "rgba(255,215,0,0.28)",
    overlap: "rgba(255,120,0,0.35)", lane: "#00c8ff", stop: "#ffffff", light: "#ff4d4d", main: "#00ff66" };

  function layers() {
    const on = {};
    document.querySelectorAll(".sc-layer").forEach((c) => { on[c.value] = c.checked; });
    return on;
  }

  function msg(text, kind) {
    const box = $("#sc-progress");
    box.textContent = text || "";
    box.className = "message " + (kind || "");
  }

  async function api(path, options) {
    const res = await fetch(path, options);
    let data = {};
    try { data = await res.json(); } catch (e) { /* bỏ qua */ }
    if (!res.ok || data.ok === false) throw new Error(data.error || res.statusText);
    return data;
  }

  function currentVideo() {
    const v = $("#source-select").value;
    return v && v !== "camera" ? v : null;
  }

  // ---------- Vẽ ----------
  function polygon(points, fill, stroke, width) {
    if (!points || points.length < 2) return;
    ctx.beginPath();
    ctx.moveTo(points[0][0], points[0][1]);
    points.slice(1).forEach((p) => ctx.lineTo(p[0], p[1]));
    ctx.closePath();
    if (fill) { ctx.fillStyle = fill; ctx.fill(); }
    if (stroke) { ctx.strokeStyle = stroke; ctx.lineWidth = width || 1; ctx.stroke(); }
  }

  function line(p1, p2, color, width) {
    ctx.beginPath();
    ctx.moveTo(p1[0], p1[1]);
    ctx.lineTo(p2[0], p2[1]);
    ctx.strokeStyle = color;
    ctx.lineWidth = width;
    ctx.stroke();
  }

  function isSel(type, index) { return selected && selected.type === type && selected.index === index; }

  function redraw() {
    if (!scene) return;
    const on = layers();
    const unit = scene.width / Math.max(canvas.getBoundingClientRect().width, 1);  // px ảnh cho 1 px màn hình
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    if (bg.complete && bg.naturalWidth) ctx.drawImage(bg, 0, 0, canvas.width, canvas.height);
    handles = [];
    const addHandle = (point, type, index) => handles.push({ point, type, index });

    if (on.sidewalk) (scene.sidewalks || []).forEach((sw, i) => {
      polygon(sw.polygon, COLORS.sidewalk, isSel("sidewalk", i) ? "#ffff00" : "#e63c3c", 2 * unit);
      sw.polygon.forEach((p) => addHandle(p, "sidewalk", i));
    });
    if (on.waiting && scene.waiting_zone) {
      polygon(scene.waiting_zone, COLORS.waiting, isSel("waiting", 0) ? "#ffff00" : "#ffd700", unit);
      scene.waiting_zone.forEach((p) => addHandle(p, "waiting", 0));
    }
    if (on.overlap && scene.overlap_zone) {
      polygon(scene.overlap_zone, COLORS.overlap, "#ff7800", unit);
      scene.overlap_zone.forEach((p) => addHandle(p, "overlap", 0));
    }
    if (on.lane) (scene.lanes || []).forEach((ln, i) => {
      line(ln.p1, ln.p2, isSel("lane", i) ? "#ffff00" : COLORS.lane, 2 * unit);
      addHandle(ln.p1, "lane", i); addHandle(ln.p2, "lane", i);
    });
    if (on.stop && scene.stop_line) {
      line(scene.stop_line.p1, scene.stop_line.p2, "#000", 5 * unit);
      line(scene.stop_line.p1, scene.stop_line.p2, isSel("stop", 0) ? "#ffff00" : COLORS.stop, 3 * unit);
      addHandle(scene.stop_line.p1, "stop", 0); addHandle(scene.stop_line.p2, "stop", 0);
      drawApproachArrow(unit);
    }
    if (on.light) (scene.lights || []).forEach((lt, i) => {
      const [x1, y1, x2, y2] = lt.box;
      ctx.strokeStyle = isSel("light", i) ? "#ffff00" : (lt.id === scene.main_light ? COLORS.main : COLORS.light);
      ctx.lineWidth = 2 * unit;
      ctx.strokeRect(x1, y1, x2 - x1, y2 - y1);
      ctx.fillStyle = ctx.strokeStyle;
      ctx.font = `${Math.round(12 * unit)}px sans-serif`;
      ctx.fillText(`#${lt.id}${lt.id === scene.main_light ? " chính" : ""}`, x1, y1 - 3 * unit);
      lt._p1 = [x1, y1]; lt._p2 = [x2, y2];
      addHandle(lt._p1, "light", i); addHandle(lt._p2, "light", i);
    });
    handles.forEach((h) => {
      ctx.beginPath();
      ctx.arc(h.point[0], h.point[1], 4.5 * unit, 0, Math.PI * 2);
      ctx.fillStyle = isSel(h.type, h.index) ? "#ffff00" : "#ffffff";
      ctx.fill();
      ctx.strokeStyle = "#000"; ctx.lineWidth = unit; ctx.stroke();
    });
    $("#sc-selected").textContent = selected ? `Đang chọn: ${selected.type} #${selected.index}` : "";
  }

  function drawApproachArrow(unit) {
    // Mũi tên chỉ phía xe đi TỚI vạch dừng (vùng chờ nằm phía này)
    const sl = scene.stop_line;
    const side = scene.approach_side || 1;
    const dx = sl.p2[0] - sl.p1[0], dy = sl.p2[1] - sl.p1[1];
    const len = Math.hypot(dx, dy) || 1;
    const nx = -dy / len * side, ny = dx / len * side;
    const mx = (sl.p1[0] + sl.p2[0]) / 2, my = (sl.p1[1] + sl.p2[1]) / 2;
    const L = 40 * unit;
    line([mx + nx * L, my + ny * L], [mx, my], "#00ff66", 3 * unit);
    ctx.fillStyle = "#00ff66";
    ctx.font = `${Math.round(12 * unit)}px sans-serif`;
    ctx.fillText("xe tới", mx + nx * L + 4 * unit, my + ny * L);
  }

  // ---------- Kéo thả ----------
  function toImage(ev) {
    const r = canvas.getBoundingClientRect();
    return [(ev.clientX - r.left) * canvas.width / r.width, (ev.clientY - r.top) * canvas.height / r.height];
  }

  canvas.addEventListener("mousedown", (ev) => {
    if (!scene) return;
    const [x, y] = toImage(ev);
    const unit = scene.width / canvas.getBoundingClientRect().width;
    let best = null;
    handles.forEach((h) => {
      const d = Math.hypot(h.point[0] - x, h.point[1] - y);
      if (d <= 9 * unit && (!best || d < best.d)) best = { h, d };
    });
    if (best) {
      dragging = best.h;
      selected = { type: best.h.type, index: best.h.index };
    } else {
      selected = null;
    }
    redraw();
  });

  canvas.addEventListener("mousemove", (ev) => {
    if (!dragging) return;
    const [x, y] = toImage(ev);
    dragging.point[0] = Math.max(0, Math.min(scene.width - 1, Math.round(x * 10) / 10));
    dragging.point[1] = Math.max(0, Math.min(scene.height - 1, Math.round(y * 10) / 10));
    if (dragging.type === "light") {  // ô đèn: cập nhật box từ hai góc
      const lt = scene.lights[dragging.index];
      lt.box = [Math.min(lt._p1[0], lt._p2[0]), Math.min(lt._p1[1], lt._p2[1]),
        Math.max(lt._p1[0], lt._p2[0]), Math.max(lt._p1[1], lt._p2[1])].map(Math.round);
    }
    redraw();
  });

  window.addEventListener("mouseup", () => { dragging = null; });
  document.querySelectorAll(".sc-layer").forEach((c) => c.addEventListener("change", redraw));
  window.addEventListener("resize", redraw);

  // ---------- Thông tin + file kiểm tra ----------
  function showInfo(data) {
    if (data) lastData = data; else data = lastData;
    const sl = scene && scene.stop_line;
    const items = [];
    if (scene) {
      items.push(`Nguồn: <b>${scene.source === "edited" ? "đã sửa tay" : "tự động"}</b>` +
        (scene.updated_at ? ` (${scene.updated_at})` : ""));
      items.push(sl ? `Vạch dừng: dày ${(sl.thickness || 0).toFixed(1)} px` +
        (sl.fill !== undefined ? `, liền ${(sl.fill * 100).toFixed(0)}%` : "") +
        (sl.crossings !== undefined ? `, ${sl.crossings} xe đi qua lúc hiệu chỉnh` : "") : "<b>Chưa có vạch dừng</b>");
      items.push(`Làn: ${(scene.lanes || []).length} | Vỉa hè: ${(scene.sidewalks || []).length} | Đèn: ${(scene.lights || []).length}`);
      (scene.notes || []).forEach((n) => items.push(`<span class="bad">Lưu ý:</span> ${n}`));
    }
    $("#sc-info").innerHTML = items.length ? "<ul><li>" + items.join("</li><li>") + "</li></ul>" : "";
    const files = (data && data.files) || [];
    $("#sc-files").innerHTML = files.length ? "Ảnh kiểm tra: " + files.map((f) =>
      `<a href="/api/scene/${encodeURIComponent(video)}/file/${f}?t=${Date.now()}" target="_blank">${f}</a>`).join("") +
      ` <a href="/api/scene/${encodeURIComponent(video)}/file/calibrate.log" target="_blank">calibrate.log</a>` : "";
    const sel = $("#sc-main-light");
    sel.innerHTML = '<option value="">(không có)</option>';
    ((scene && scene.lights) || []).forEach((lt) => {
      const opt = document.createElement("option");
      opt.value = lt.id;
      opt.textContent = `#${lt.id}` + (lt.green_ratio !== undefined ? ` (xanh ${Math.round(lt.green_ratio * 100)}% lúc xe qua)` : "");
      if (lt.id === scene.main_light) opt.selected = true;
      sel.appendChild(opt);
    });
  }

  // ---------- Tải / lưu ----------
  async function loadScene() {
    video = currentVideo();
    $("#sc-video").textContent = video || "(chọn một video, không phải camera)";
    if (!video) { scene = null; ctx.clearRect(0, 0, canvas.width, canvas.height); return; }
    try {
      const data = await api(`/api/scene/${encodeURIComponent(video)}`);
      showProgress(data);
      if (!data.exists) {
        scene = null;
        canvas.width = 0;
        msg(data.running ? "" : "Video này chưa được hiệu chỉnh. Bấm \"Chạy hiệu chỉnh tự động\".");
        showInfo(null);
        return data;
      }
      scene = data.scene;
      canvas.width = scene.width;
      canvas.height = scene.height;
      selected = null;
      bg.onload = redraw;
      bg.src = `/api/scene/${encodeURIComponent(video)}/file/background.jpg?t=${Date.now()}`;
      showInfo(data);
      redraw();
      return data;
    } catch (e) { msg("Lỗi tải cảnh: " + e.message, "err"); }
  }

  function showProgress(data) {
    const p = data && data.progress;
    if (data && data.running) {
      msg(`Đang hiệu chỉnh: ${p ? p.percent + "% - " + p.message : "đang khởi động..."}`);
    } else if (p && p.error) {
      msg(`Hiệu chỉnh lỗi: ${p.error} (xem calibrate.log)`, "err");
    } else if (p && p.done) {
      msg(`Hiệu chỉnh xong lúc ${p.time}.`, "ok");
    }
  }

  async function poll() {
    const data = await api(`/api/scene/${encodeURIComponent(video)}`).catch(() => null);
    showProgress(data);
    if (data && !data.running) {
      clearInterval(pollTimer);
      pollTimer = null;
      await loadScene();
    }
  }

  $("#sc-run").addEventListener("click", async () => {
    video = currentVideo();
    if (!video) { msg("Chọn một video trong ô Nguồn video", "err"); return; }
    try {
      await api(`/api/scene/${encodeURIComponent(video)}/calibrate`, {
        method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ no_track: $("#sc-notrack").checked, keep_stop_line: $("#sc-keepstop").checked }),
      });
      msg("Đã bắt đầu hiệu chỉnh (khoảng 1–3 phút)...");
      if (pollTimer) clearInterval(pollTimer);
      pollTimer = setInterval(poll, 1500);
    } catch (e) { msg("Lỗi: " + e.message, "err"); }
  });

  $("#sc-load").addEventListener("click", loadScene);
  $("#source-select").addEventListener("change", loadScene);

  $("#sc-save").addEventListener("click", async () => {
    if (!scene) return;
    const v = $("#sc-main-light").value;
    scene.main_light = v === "" ? null : parseInt(v, 10);
    const clean = JSON.parse(JSON.stringify(scene, (k, val) => (k === "_p1" || k === "_p2" ? undefined : val)));
    try {
      await api(`/api/scene/${encodeURIComponent(video)}`, {
        method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(clean),
      });
      await loadScene();
      msg("Đã lưu. Phiên giám sát đang chạy sẽ tự dùng cảnh mới.", "ok");
    } catch (e) { msg("Lỗi lưu: " + e.message, "err"); }
  });

  $("#sc-derive").addEventListener("click", async () => {
    if (!scene || !scene.stop_line) { msg("Chưa có vạch dừng", "err"); return; }
    try {
      const data = await api(`/api/scene/${encodeURIComponent(video)}/derive`, {
        method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ stop_line: scene.stop_line, approach_side: scene.approach_side || 1,
          width: scene.width, height: scene.height, waiting_depth_px: scene.waiting_depth_px }),
      });
      scene.waiting_zone = data.waiting_zone;
      scene.overlap_zone = data.overlap_zone;
      scene.waiting_depth_px = data.waiting_depth_px;
      msg("Đã tính lại vùng chờ và vùng đè vạch (chưa lưu).", "ok");
      redraw();
    } catch (e) { msg("Lỗi: " + e.message, "err"); }
  });

  $("#sc-flip").addEventListener("click", () => {
    if (!scene) return;
    scene.approach_side = -(scene.approach_side || 1);
    msg("Đã đảo phía xe tới. Bấm \"Tính lại vùng chờ + đè vạch\" rồi Lưu.");
    redraw();
  });

  $("#sc-add-stop").addEventListener("click", () => {
    if (!scene) return;
    if (scene.stop_line) { msg("Đã có vạch dừng, kéo hai đầu để sửa"); return; }
    const y = scene.height * 0.55;
    scene.stop_line = { p1: [scene.width * 0.25, y], p2: [scene.width * 0.75, y], thickness: 6 };
    scene.approach_side = scene.approach_side || 1;
    redraw();
  });

  $("#sc-add-lane").addEventListener("click", () => {
    if (!scene) return;
    scene.lanes = scene.lanes || [];
    scene.lanes.push({ p1: [scene.width * 0.5, scene.height * 0.6], p2: [scene.width * 0.5, scene.height - 1], type: "manual" });
    selected = { type: "lane", index: scene.lanes.length - 1 };
    redraw();
  });

  $("#sc-add-sidewalk").addEventListener("click", () => {
    if (!scene) return;
    const w = scene.width, h = scene.height;
    scene.sidewalks = scene.sidewalks || [];
    scene.sidewalks.push({ side: "manual", method: "manual",
      polygon: [[w * 0.05, h * 0.6], [w * 0.2, h * 0.6], [w * 0.15, h - 1], [w * 0.02, h - 1]] });
    selected = { type: "sidewalk", index: scene.sidewalks.length - 1 };
    redraw();
  });

  $("#sc-add-light").addEventListener("click", () => {
    if (!scene) return;
    scene.lights = scene.lights || [];
    const id = scene.lights.reduce((m, l) => Math.max(m, l.id), -1) + 1;
    scene.lights.push({ id, box: [Math.round(scene.width * 0.5), 20, Math.round(scene.width * 0.5) + 16, 60], method: "manual", score: 0 });
    selected = { type: "light", index: scene.lights.length - 1 };
    showInfo(null);
    redraw();
  });

  $("#sc-delete").addEventListener("click", () => {
    if (!scene || !selected) { msg("Chưa chọn đối tượng (bấm vào một chấm tròn)", "err"); return; }
    const { type, index } = selected;
    if (type === "sidewalk") scene.sidewalks.splice(index, 1);
    else if (type === "lane") scene.lanes.splice(index, 1);
    else if (type === "light") {
      const removed = scene.lights.splice(index, 1)[0];
      if (removed && removed.id === scene.main_light) scene.main_light = null;
    } else if (type === "stop") { scene.stop_line = null; scene.waiting_zone = null; scene.overlap_zone = null; }
    else if (type === "waiting") scene.waiting_zone = null;
    else if (type === "overlap") scene.overlap_zone = null;
    selected = null;
    msg("Đã xóa (chưa lưu).");
    redraw();
  });

  // Nạp cảnh của video đang chọn khi trang mở xong
  setTimeout(loadScene, 800);
})();
