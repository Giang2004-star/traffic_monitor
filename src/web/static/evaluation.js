// Tab "Đánh giá và so sánh": bộ lọc, bảng, biểu đồ tương tác, ảnh lỗi phóng to, tải zip.
// Màu cố định theo đối tượng (lọc bớt không đổi màu phần còn lại):
//   detector: yolo11n xanh, yolov8n cam; lớp: xe máy xanh ngọc, ô tô vàng, xe tải hồng, xe buýt xanh lá.
"use strict";

(function () {
  const $ = (sel) => document.querySelector(sel);
  const DET_COLORS = { yolo11n: "#2a78d6", yolov8n: "#eb6834" };
  const EXTRA = ["#6250d6", "#e34948"];
  const CLASS_COLORS = { xe_may: "#1baf7a", o_to_con: "#eda100", xe_tai: "#e87ba4", xe_buyt: "#008300" };
  const CLASS_VI = { xe_may: "Xe máy", o_to_con: "Ô tô con", xe_tai: "Xe tải", xe_buyt: "Xe buýt", nen: "Nền" };
  const METRIC_VI = { ap50: "AP50", ap50_95: "AP50-95", precision: "Precision", recall: "Recall", f1: "F1" };
  let state = { ev: null, evDir: null, cmp: null, cmpDir: null, dets: new Set(), classes: new Set(), lightbox: [], lbIndex: 0 };

  const fmt = (v, d = 3) => (v === null || v === undefined ? "–" : Number(v).toFixed(d));
  const detColor = (name, i) => DET_COLORS[name] || EXTRA[i % EXTRA.length];
  const fileUrl = (dir, name) => `/api/evaluation/file/${encodeURIComponent(dir)}/${name.split("/").map(encodeURIComponent).join("/")}`;

  // Bảng dựng bằng DOM + textContent (tên lấy từ dữ liệu không chèn HTML)
  function table(container, headers, rows) {
    container.textContent = "";
    const t = document.createElement("table");
    t.className = "grid";
    const tr = document.createElement("tr");
    headers.forEach((h) => { const th = document.createElement("th"); th.textContent = h.label; if (h.num) th.className = "num"; tr.appendChild(th); });
    const thead = document.createElement("thead");
    thead.appendChild(tr);
    t.appendChild(thead);
    const tb = document.createElement("tbody");
    rows.forEach((r) => {
      const row = document.createElement("tr");
      headers.forEach((h) => {
        const td = document.createElement("td");
        td.textContent = h.render ? h.render(r) : fmt(r[h.key], h.digits === undefined ? 3 : h.digits);
        if (h.num) td.className = "num";
        row.appendChild(td);
      });
      tb.appendChild(row);
    });
    t.appendChild(tb);
    container.appendChild(t);
  }

  function checkboxGroup(container, label, items, selected, colors, onChange) {
    container.textContent = "";
    const title = document.createElement("span");
    title.className = "muted";
    title.textContent = label;
    container.appendChild(title);
    items.forEach((it) => {
      const lab = document.createElement("label");
      const cb = document.createElement("input");
      cb.type = "checkbox";
      cb.checked = selected.has(it);
      cb.addEventListener("change", () => { if (cb.checked) selected.add(it); else selected.delete(it); onChange(); });
      const key = document.createElement("i");
      key.style.cssText = `display:inline-block;width:10px;height:10px;border-radius:2px;background:${colors[it] || "#999"}`;
      lab.append(cb, key, document.createTextNode(CLASS_VI[it] || it));
      container.appendChild(lab);
    });
  }

  // Tạo đủ n ô trong lưới TRƯỚC khi vẽ: bề rộng mỗi ô chỉ đúng khi lưới đã đủ ô
  function makeBoxes(container, n) {
    container.textContent = "";
    const boxes = [];
    for (let i = 0; i < n; i++) { const d = document.createElement("div"); container.appendChild(d); boxes.push(d); }
    return boxes;
  }

  // ---------- Đánh giá detector ----------
  function renderEval() {
    const ev = state.ev, dir = state.evDir;
    if (!ev) return;
    const allDets = Object.keys(ev.detectors || {});
    const dets = allDets.filter((d) => state.dets.has(d));
    const classes = ev.classes.filter((c) => state.classes.has(c));
    const dc = {};
    allDets.forEach((d, i) => { dc[d] = detColor(d, i); });
    $("#ev-meta").textContent = `Đánh giá ${ev.created}: ${ev.n_images} ảnh, ${ev.n_gt} box GT` +
      (ev.n_ignored ? ` (${ev.n_ignored} box nhỏ hơn ${ev.min_box_size}px bỏ qua)` : "") +
      ` · conf ${ev.op_conf} · video: ${(ev.videos || []).join(", ")}`;
    $("#ev-zip").href = `/api/evaluation/zip/${encodeURIComponent(dir)}`;

    // 1. Tổng quan
    const keys = ["map50", "map50_95", "precision", "recall", "f1"];
    Charts.bars($("#ev-overall-chart"), {
      title: "mAP50, mAP50-95, Precision, Recall, F1", groups: ["mAP50", "mAP50-95", "Precision", "Recall", "F1"],
      series: dets.map((d) => ({ name: d, color: dc[d], values: keys.map((k) => ev.detectors[d].overall[k]) })), yMax: 1,
    });
    table($("#ev-overall"), [
      { label: "Detector", render: (r) => `${r.name} [${r.timing.backend}]` },
      { label: "mAP50", num: true, render: (r) => fmt(r.overall.map50) }, { label: "mAP50-95", num: true, render: (r) => fmt(r.overall.map50_95) },
      { label: "P", num: true, render: (r) => fmt(r.overall.precision) }, { label: "R", num: true, render: (r) => fmt(r.overall.recall) },
      { label: "F1", num: true, render: (r) => fmt(r.overall.f1) },
      { label: "TP / FP / FN", num: true, render: (r) => `${r.overall.tp} / ${r.overall.fp} / ${r.overall.fn}` },
      { label: "ms/ảnh", num: true, render: (r) => fmt(r.timing.detect_ms_mean, 1) },
      { label: "FPS detect", num: true, render: (r) => fmt(r.timing.fps_detect, 1) },
    ], dets.map((d) => Object.assign({ name: d }, ev.detectors[d])));

    // 2. Theo lớp
    const metric = $("#ev-metric").value;
    Charts.bars($("#ev-class-chart"), {
      title: `${METRIC_VI[metric]} theo lớp`, groups: classes.map((c) => CLASS_VI[c]), yMax: 1,
      series: dets.map((d) => ({ name: d, color: dc[d],
        values: classes.map((c) => (ev.detectors[d].per_class.find((r) => r.class === c) || {})[metric]) })),
    });
    const rows = [];
    dets.forEach((d) => ev.detectors[d].per_class.filter((r) => state.classes.has(r.class)).forEach((r) => rows.push(Object.assign({ det: d }, r))));
    table($("#ev-perclass"), [
      { label: "Detector", render: (r) => r.det }, { label: "Lớp", render: (r) => CLASS_VI[r.class] || r.class },
      { label: "GT", num: true, key: "n_gt", digits: 0 }, { label: "P", num: true, key: "precision" },
      { label: "R", num: true, key: "recall" }, { label: "F1", num: true, key: "f1" },
      { label: "AP50", num: true, key: "ap50" }, { label: "AP50-95", num: true, key: "ap50_95" },
    ], rows);
    const few = ev.detectors[allDets[0]].per_class.filter((r) => r.n_gt > 0 && r.n_gt < 30);
    $("#ev-class-note").textContent = few.length
      ? `Lưu ý: ${few.map((r) => `${CLASS_VI[r.class]} chỉ có ${r.n_gt} box GT`).join(", ")}, AP của lớp này dao động mạnh (mỗi xe thay đổi nhiều điểm %).`
      : "";

    // 3. Đường PR: mỗi detector một biểu đồ, mỗi lớp một đường
    const prBoxes = makeBoxes($("#ev-pr"), dets.length);
    dets.forEach((d, i) => {
      const box = prBoxes[i];
      const curves = ev.detectors[d].pr_curves || {};
      Charts.lines(box, {
        title: d, xLabel: "Recall", yLabel: "Precision",
        series: classes.filter((c) => curves[c]).map((c) => {
          const cv = curves[c];
          const row = ev.detectors[d].per_class.find((r) => r.class === c) || {};
          return { name: CLASS_VI[c], legend: `${CLASS_VI[c]} (AP50 ${fmt(row.ap50)})`, color: CLASS_COLORS[c],
            points: cv.recall.map((x, i) => ({ x, y: cv.precision[i], c: cv.conf[i] })) };
        }),
      });
    });

    // 4. Ma trận nhầm lẫn
    const cfBoxes = makeBoxes($("#ev-confusion"), dets.length);
    dets.forEach((d, i) => {
      const box = cfBoxes[i];
      const c = ev.detectors[d].confusion;
      Charts.heatmap(box, { title: d, rows: c.labels.map((l) => CLASS_VI[l] || l), cols: c.labels.map((l) => CLASS_VI[l] || l),
        matrix: c.matrix, rowLabel: "GT", colLabel: "Dự đoán" });
    });

    // 5. Recall theo kích thước
    const bins = ["nho", "vua", "lon"], binVi = ["Nhỏ", "Vừa", "Lớn"];
    Charts.bars($("#ev-size-chart"), {
      title: "Recall theo kích thước xe (mọi lớp)", groups: binVi, yMax: 1,
      series: dets.map((d) => ({ name: d, color: dc[d], values: bins.map((b) => ev.detectors[d].overall.recall_by_size[b].recall) })),
    });
    const sizeRows = [];
    dets.forEach((d) => classes.forEach((c) => {
      const r = ev.detectors[d].per_class.find((x) => x.class === c) || {};
      sizeRows.push({ det: d, cls: c, r });
    }));
    table($("#ev-size"), [
      { label: "Detector", render: (x) => x.det }, { label: "Lớp", render: (x) => CLASS_VI[x.cls] },
    ].concat(...bins.map((b, i) => [
      { label: `${binVi[i]} (n)`, num: true, render: (x) => String(x.r["n_" + b] || 0) },
      { label: `Recall ${binVi[i].toLowerCase()}`, num: true, render: (x) => fmt(x.r["recall_" + b]) },
    ])), sizeRows);

    // 6. Ảnh lỗi
    const errBox = $("#ev-errors");
    errBox.textContent = "";
    state.lightbox = [];
    dets.forEach((d) => {
      const h = document.createElement("p");
      const b = document.createElement("b");
      b.textContent = d;
      h.appendChild(b);
      errBox.appendChild(h);
      const thumbs = document.createElement("div");
      thumbs.className = "thumbs";
      (ev.detectors[d].error_images || []).forEach((e) => {
        const idx = state.lightbox.length;
        const url = fileUrl(dir, `errors/${d}/${e.file}`);
        state.lightbox.push({ url, caption: `${d} · ${e.image} · TP ${e.tp} · FP ${e.fp} · FN ${e.fn}` });
        const a = document.createElement("a");
        a.href = url;
        a.addEventListener("click", (ev2) => { ev2.preventDefault(); openLightbox(idx); });
        const img = document.createElement("img");
        img.src = url;
        img.alt = e.image;
        img.loading = "lazy";
        const tag = document.createElement("span");
        tag.textContent = `FP ${e.fp} · FN ${e.fn}`;
        a.append(img, tag);
        thumbs.appendChild(a);
      });
      if (!thumbs.childNodes.length) thumbs.textContent = "Không có ảnh lỗi";
      errBox.appendChild(thumbs);
    });
  }

  // ---------- So sánh detector × tracker ----------
  function renderCompare() {
    const cmp = state.cmp;
    const box = $("#cmp-charts");
    box.textContent = "";
    if (!cmp) { $("#cmp-table").textContent = "Chưa chạy ./run.sh compare <video>."; return; }
    $("#cmp-zip").href = `/api/evaluation/zip/${encodeURIComponent(state.cmpDir)}`;
    $("#cmp-video").textContent = `${cmp.video} (${cmp.rows[0] ? cmp.rows[0].frames : 0} frame, ${cmp.created})`;
    const dets = [...new Set(cmp.rows.map((r) => r.detector))].filter((d) => !state.ev || state.dets.has(d) || !state.ev.detectors[d]);
    const trackers = [...new Set(cmp.rows.map((r) => r.tracker))];
    const get = (d, t, k) => (cmp.rows.find((r) => r.detector === d && r.tracker === t) || {})[k];
    const charts = [
      { key: "fps_pipeline", title: "FPS pipeline (detect + track)", fmt: (v) => v.toFixed(1) },
      { key: "track_ms_mean", title: "Thời gian track (ms/frame)", fmt: (v) => v.toFixed(1) },
      { key: "unique_ids", title: "Số ID", fmt: (v) => String(Math.round(v)) },
      { key: "short_ratio", title: "Tỉ lệ track ngắn", fmt: (v) => (v * 100).toFixed(0) + "%", tickFmt: (v) => Math.round(v * 100) + "%", yMax: 1 },
    ];
    const cmpBoxes = makeBoxes(box, charts.length);
    charts.forEach((c, i) => {
      const div = cmpBoxes[i];
      Charts.bars(div, { title: c.title, groups: trackers, fmt: c.fmt, tickFmt: c.tickFmt, yMax: c.yMax, forceLegend: true,
        series: dets.map((d, i) => ({ name: d, color: detColor(d, i), values: trackers.map((t) => get(d, t, c.key)) })) });
    });
    table($("#cmp-table"), [
      { label: "Detector", render: (r) => `${r.detector} [${r.backend}]` }, { label: "Tracker", render: (r) => r.tracker },
      { label: "FPS", num: true, key: "fps_pipeline", digits: 1 }, { label: "ms detect", num: true, key: "detect_ms_mean", digits: 1 },
      { label: "ms track", num: true, key: "track_ms_mean", digits: 1 }, { label: "trong đó ReID", num: true, key: "reid_ms_mean", digits: 1 },
      { label: "Số ID", num: true, key: "unique_ids", digits: 0 }, { label: "Track ngắn", num: true, key: "short_tracks", digits: 0 },
      { label: "Tỉ lệ ngắn", num: true, render: (r) => (r.short_ratio * 100).toFixed(0) + "%" },
      { label: "Độ dài TB", num: true, key: "mean_length", digits: 1 },
    ], cmp.rows.filter((r) => dets.includes(r.detector)));
  }

  // ---------- Xem ảnh lớn ----------
  function openLightbox(i) {
    if (!state.lightbox.length) return;
    state.lbIndex = (i + state.lightbox.length) % state.lightbox.length;
    const it = state.lightbox[state.lbIndex];
    $("#lb-img").src = it.url;
    $("#lb-cap").textContent = `${it.caption} (${state.lbIndex + 1}/${state.lightbox.length}) · phím ← → để chuyển, Esc để đóng`;
    $("#lightbox").hidden = false;
  }
  const closeLightbox = () => { $("#lightbox").hidden = true; };
  $("#lb-close").addEventListener("click", closeLightbox);
  $("#lb-prev").addEventListener("click", () => openLightbox(state.lbIndex - 1));
  $("#lb-next").addEventListener("click", () => openLightbox(state.lbIndex + 1));
  $("#lightbox").addEventListener("click", (e) => { if (e.target.id === "lightbox") closeLightbox(); });
  document.addEventListener("keydown", (e) => {
    if ($("#lightbox").hidden) return;
    if (e.key === "Escape") closeLightbox();
    if (e.key === "ArrowLeft") openLightbox(state.lbIndex - 1);
    if (e.key === "ArrowRight") openLightbox(state.lbIndex + 1);
  });

  // ---------- Tải dữ liệu ----------
  function fillRuns(select, runs, current) {
    select.textContent = "";
    runs.forEach((r) => { const o = document.createElement("option"); o.value = r; o.textContent = r; if (r === current) o.selected = true; select.appendChild(o); });
    if (!runs.length) { const o = document.createElement("option"); o.textContent = "(chưa có)"; select.appendChild(o); }
  }

  function renderAll() {
    renderEval();
    renderCompare();
  }

  async function load(evRun, cmpRun) {
    try {
      const runs = await (await fetch("/api/evaluation/runs")).json();
      const q = new URLSearchParams({ full: "1" });
      if (evRun) q.set("eval", evRun);
      if (cmpRun) q.set("compare", cmpRun);
      const data = await (await fetch("/api/evaluation/summary?" + q)).json();
      state.ev = data.eval; state.evDir = data.eval_dir; state.cmp = data.compare; state.cmpDir = data.compare_dir;
      fillRuns($("#ev-run"), runs.eval || [], data.eval_dir);
      fillRuns($("#cmp-run"), runs.compare || [], data.compare_dir);
      $("#ev-message").textContent = data.message || (data.eval ? "" : "Chưa có lần đánh giá: chạy ./run.sh gt-import rồi ./run.sh eval.");
      $("#ev-zip").hidden = !data.eval;
      $("#cmp-zip").hidden = !data.compare;
      if (data.eval) {
        const dets = Object.keys(data.eval.detectors);
        if (!state.dets.size || ![...state.dets].some((d) => dets.includes(d))) state.dets = new Set(dets);
        if (!state.classes.size) state.classes = new Set(data.eval.classes);
        const dc = {};
        dets.forEach((d, i) => { dc[d] = detColor(d, i); });
        checkboxGroup($("#ev-det-filter"), "Detector:", dets, state.dets, dc, renderAll);
        checkboxGroup($("#ev-cls-filter"), "Lớp:", data.eval.classes, state.classes, CLASS_COLORS, renderAll);
      }
      renderAll();
    } catch (e) { $("#ev-message").textContent = "Lỗi tải kết quả: " + e.message; }
  }

  $("#ev-refresh").addEventListener("click", () => load($("#ev-run").value, $("#cmp-run").value));
  $("#ev-run").addEventListener("change", () => load($("#ev-run").value, $("#cmp-run").value));
  $("#cmp-run").addEventListener("change", () => load($("#ev-run").value, $("#cmp-run").value));
  $("#ev-metric").addEventListener("change", renderEval);
  let resizeTimer = null;
  window.addEventListener("resize", () => { clearTimeout(resizeTimer); resizeTimer = setTimeout(renderAll, 250); });
  document.querySelector('.tab-btn[data-tab="evaluation"]').addEventListener("click", () => setTimeout(() => load($("#ev-run").value, $("#cmp-run").value), 50));
  load();
})();
