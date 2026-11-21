// Biểu đồ SVG nhỏ, không cần thư viện ngoài (chạy được khi không có mạng).
// - Cột nhóm (grouped bar), đường PR có đường dóng theo chuột, bản đồ nhiệt (ma trận nhầm lẫn).
// - Một tooltip dùng chung; rê chuột hoặc Tab (bàn phím) vào cột / ô đều hiện số.
// - Tên lấy từ dữ liệu luôn chèn bằng textContent (không dùng innerHTML).
// - Mỗi biểu đồ có chú thích; số liệu đầy đủ nằm ở bảng cạnh biểu đồ.
"use strict";

window.Charts = (function () {
  const NS = "http://www.w3.org/2000/svg";
  const INK = "#1f1f1e", MUTED = "#6b6b68", GRID = "#e6e6e3", SURFACE = "#fcfcfb";

  function el(tag, attrs, parent) {
    const node = document.createElementNS(NS, tag);
    Object.entries(attrs || {}).forEach(([k, v]) => node.setAttribute(k, v));
    if (parent) parent.appendChild(node);
    return node;
  }

  function text(parent, x, y, str, attrs) {
    // pointer-events none: chữ (số trong ô, nhãn cột) không được chặn chuột khỏi cột / ô bên dưới
    const t = el("text", Object.assign({ x, y, fill: MUTED, "font-size": 11, "pointer-events": "none" }, attrs || {}), parent);
    t.textContent = str;
    return t;
  }

  // ---------- Tooltip dùng chung ----------
  let tip = null;
  function tooltip() {
    if (!tip) {
      tip = document.createElement("div");
      tip.className = "chart-tip";
      tip.hidden = true;
      document.body.appendChild(tip);
    }
    return tip;
  }
  // rows: [{color, value, label, line}] -> giá trị đậm đứng trước, tên đứng sau; khóa màu là nét ngắn
  function showTip(evOrRect, title, rows) {
    const t = tooltip();
    t.textContent = "";
    if (title) {
      const h = document.createElement("div");
      h.className = "chart-tip-title";
      h.textContent = title;
      t.appendChild(h);
    }
    rows.forEach((r) => {
      const row = document.createElement("div");
      row.className = "chart-tip-row";
      const key = document.createElement("span");
      key.className = "chart-tip-key";
      key.style.background = r.color || "transparent";
      const val = document.createElement("strong");
      val.textContent = r.value;
      const lab = document.createElement("span");
      lab.className = "chart-tip-label";
      lab.textContent = r.label || "";
      row.append(key, val, lab);
      t.appendChild(row);
    });
    t.hidden = false;
    let x, y;
    if (evOrRect.clientX !== undefined) { x = evOrRect.clientX; y = evOrRect.clientY; }
    else { x = evOrRect.left + evOrRect.width / 2; y = evOrRect.top; }
    const w = t.offsetWidth, h = t.offsetHeight;
    t.style.left = Math.min(window.innerWidth - w - 8, x + 14) + window.scrollX + "px";
    t.style.top = Math.max(8, y - h - 10) + window.scrollY + "px";
  }
  function hideTip() { if (tip) tip.hidden = true; }

  function legend(container, items, kind) {
    const box = document.createElement("div");
    box.className = "chart-legend";
    items.forEach((it) => {
      const span = document.createElement("span");
      const key = document.createElement("i");
      key.className = kind === "line" ? "key-line" : "key-rect";
      key.style.background = it.color;
      span.append(key, document.createTextNode(it.name));
      box.appendChild(span);
    });
    container.appendChild(box);
  }

  function frame(container, title, height) {
    container.textContent = "";
    const fig = document.createElement("figure");
    fig.className = "chart";
    const cap = document.createElement("figcaption");
    cap.textContent = title;
    fig.appendChild(cap);
    container.appendChild(fig);
    const width = Math.max(320, container.clientWidth || 560);
    const svg = el("svg", { viewBox: `0 0 ${width} ${height}`, width: "100%", role: "img", "aria-label": title }, fig);
    return { fig, svg, width, height };
  }

  function niceMax(v) {
    if (!(v > 0)) return 1;
    const p = Math.pow(10, Math.floor(Math.log10(v)));
    const m = v / p;
    return (m <= 1 ? 1 : m <= 2 ? 2 : m <= 5 ? 5 : 10) * p;
  }

  // Thanh có đầu bo 4px ở phía trên, đáy vuông nằm trên trục
  function barPath(x, y, w, h, r) {
    r = Math.min(r, w / 2, h);
    if (h <= 0) return "";
    return `M${x},${y + h} V${y + r} Q${x},${y} ${x + r},${y} H${x + w - r} Q${x + w},${y} ${x + w},${y + r} V${y + h} Z`;
  }

  // ---------- Cột nhóm ----------
  // opts: {title, groups:[tên nhóm], series:[{name,color,values:[số|null]}], yMax, yLabel, fmt, height, valueLabels}
  function bars(container, opts) {
    const height = opts.height || 260;
    const { fig, svg, width } = frame(container, opts.title, height);
    const m = { l: 44, r: 10, t: 14, b: 34 };
    const iw = width - m.l - m.r, ih = height - m.t - m.b;
    const all = [].concat(...opts.series.map((s) => s.values)).filter((v) => v !== null && v !== undefined);
    const yMax = opts.yMax || niceMax(Math.max(...all, 0) * 1.1);
    const fmt = opts.fmt || ((v) => v.toFixed(3));
    // Nhãn trục: số gọn (10, 7.5, 0.25), không dùng chung cách làm tròn của nhãn giá trị
    const tickFmt = opts.tickFmt || ((v) => String(+v.toFixed(3)));
    const g = el("g", { transform: `translate(${m.l},${m.t})` }, svg);
    for (let i = 0; i <= 4; i++) {  // lưới mờ + nhãn trục y
      const y = ih - (ih * i) / 4;
      el("line", { x1: 0, x2: iw, y1: y, y2: y, stroke: GRID }, g);
      text(g, -6, y + 4, tickFmt(yMax * i / 4), { "text-anchor": "end", "font-size": 10 });
    }
    if (opts.yLabel) text(svg, 4, 10, opts.yLabel, { "font-size": 10 });
    const gw = iw / Math.max(1, opts.groups.length);
    const n = opts.series.length;
    const bw = Math.min(46, (gw * 0.78) / n);
    opts.groups.forEach((grp, gi) => {
      const x0 = gi * gw + (gw - bw * n) / 2;
      text(g, gi * gw + gw / 2, ih + 18, grp, { "text-anchor": "middle", fill: MUTED });
      opts.series.forEach((s, si) => {
        const v = s.values[gi];
        const x = x0 + si * bw;
        const h = v === null || v === undefined ? 0 : (ih * Math.min(v, yMax)) / yMax;
        const bar = el("path", { d: barPath(x + 1, ih - h, bw - 2, h, 4), fill: s.color }, g);  // 2px khe giữa các cột
        const hit = el("rect", { x, y: 0, width: bw, height: ih, fill: "transparent", tabindex: 0, class: "hit" }, g);
        const label = v === null || v === undefined ? "–" : fmt(v);
        if (opts.valueLabels !== false && v !== null && v !== undefined && n * opts.groups.length <= 24) {
          text(g, x + bw / 2, ih - h - 4, label, { "text-anchor": "middle", fill: INK, "font-size": 9 });
        }
        const show = (ev) => { bar.setAttribute("opacity", 0.75); showTip(ev, grp, [{ color: s.color, value: label, label: s.name }]); };
        const hide = () => { bar.removeAttribute("opacity"); hideTip(); };
        hit.addEventListener("pointermove", show);
        hit.addEventListener("pointerleave", hide);
        hit.addEventListener("focus", () => show(hit.getBoundingClientRect()));
        hit.addEventListener("blur", hide);
      });
    });
    el("line", { x1: 0, x2: iw, y1: ih, y2: ih, stroke: MUTED }, g);
    if (n > 1 || opts.forceLegend) legend(fig, opts.series.map((s) => ({ name: s.name, color: s.color })), "rect");
  }

  // ---------- Đường (PR) có đường dóng ----------
  // opts: {title, series:[{name,color,points:[{x,y,c}]}], xLabel, yLabel, height}
  function lines(container, opts) {
    const height = opts.height || 280;
    const { fig, svg, width } = frame(container, opts.title, height);
    const m = { l: 40, r: 12, t: 24, b: 34 };  // lề trên chừa chỗ cho tên trục dọc
    const iw = width - m.l - m.r, ih = height - m.t - m.b;
    const g = el("g", { transform: `translate(${m.l},${m.t})` }, svg);
    const sx = (v) => v * iw, sy = (v) => ih - v * ih;
    for (let i = 0; i <= 5; i++) {
      el("line", { x1: 0, x2: iw, y1: sy(i / 5), y2: sy(i / 5), stroke: GRID }, g);
      text(g, -6, sy(i / 5) + 4, (i / 5).toFixed(1), { "text-anchor": "end", "font-size": 10 });
      text(g, sx(i / 5), ih + 16, (i / 5).toFixed(1), { "text-anchor": "middle", "font-size": 10 });
    }
    text(g, iw / 2, ih + 30, opts.xLabel || "", { "text-anchor": "middle", "font-size": 10 });
    text(svg, 4, 10, opts.yLabel || "", { "font-size": 10 });
    const drawn = opts.series.filter((s) => s.points && s.points.length);
    drawn.forEach((s) => {
      const d = s.points.map((p, i) => `${i ? "L" : "M"}${sx(p.x).toFixed(1)},${sy(p.y).toFixed(1)}`).join(" ");
      el("path", { d, fill: "none", stroke: s.color, "stroke-width": 2, "stroke-linejoin": "round" }, g);
      const last = s.points[s.points.length - 1];
      text(g, Math.min(sx(last.x) + 4, iw - 40), sy(last.y) - 4, s.name, { fill: INK, "font-size": 10 });  // nhãn trực tiếp
    });
    if (!drawn.length) text(g, iw / 2, ih / 2, "Không có dữ liệu", { "text-anchor": "middle" });
    const hair = el("line", { y1: 0, y2: ih, stroke: MUTED, "stroke-dasharray": "3 3", visibility: "hidden" }, g);
    const dots = drawn.map((s) => el("circle", { r: 4.5, fill: s.color, stroke: SURFACE, "stroke-width": 2, visibility: "hidden" }, g));
    const hit = el("rect", { x: 0, y: 0, width: iw, height: ih, fill: "transparent", tabindex: 0, class: "hit" }, g);
    function at(recall, ev) {
      hair.setAttribute("x1", sx(recall)); hair.setAttribute("x2", sx(recall)); hair.setAttribute("visibility", "visible");
      const rows = [];
      drawn.forEach((s, i) => {
        // điểm có recall gần nhất (không vượt quá recall lớn nhất của đường)
        let best = s.points[0];
        s.points.forEach((p) => { if (Math.abs(p.x - recall) < Math.abs(best.x - recall)) best = p; });
        dots[i].setAttribute("cx", sx(best.x)); dots[i].setAttribute("cy", sy(best.y)); dots[i].setAttribute("visibility", "visible");
        rows.push({ color: s.color, value: `P ${best.y.toFixed(3)} · R ${best.x.toFixed(3)}`, label: `${s.name} (conf ${best.c.toFixed(2)})` });
      });
      showTip(ev, `Recall ≈ ${recall.toFixed(2)}`, rows);
    }
    hit.addEventListener("pointermove", (ev) => {
      const r = hit.getBoundingClientRect();
      at(Math.max(0, Math.min(1, (ev.clientX - r.left) / r.width)), ev);
    });
    hit.addEventListener("focus", () => at(0.5, hit.getBoundingClientRect()));
    const off = () => { hair.setAttribute("visibility", "hidden"); dots.forEach((d) => d.setAttribute("visibility", "hidden")); hideTip(); };
    hit.addEventListener("pointerleave", off);
    hit.addEventListener("blur", off);
    legend(fig, drawn.map((s) => ({ name: s.legend || s.name, color: s.color })), "line");
  }

  // ---------- Bản đồ nhiệt (ma trận nhầm lẫn) ----------
  // opts: {title, rows:[tên], cols:[tên], matrix:[[số]], rowLabel, colLabel}
  function heatmap(container, opts) {
    const n = opts.rows.length, k = opts.cols.length;
    const cell = 46;
    const m = { l: 86, t: 12, b: 52, r: 10 };
    const height = m.t + n * cell + m.b;
    const { svg } = frame(container, opts.title, height);
    const g = el("g", { transform: `translate(${m.l},${m.t})` }, svg);
    const vmax = Math.max(1, ...[].concat(...opts.matrix));
    const ramp = ["#f3f7fd", "#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95"];  // một màu xanh, nhạt -> đậm
    opts.matrix.forEach((row, i) => row.forEach((v, j) => {
      const idx = v === 0 ? 0 : Math.min(ramp.length - 1, 1 + Math.floor((v / vmax) * (ramp.length - 2)));
      const rect = el("rect", { x: j * cell + 1, y: i * cell + 1, width: cell - 2, height: cell - 2, rx: 3, fill: ramp[idx], tabindex: 0, class: "hit" }, g);
      text(g, j * cell + cell / 2, i * cell + cell / 2 + 4, String(v), { "text-anchor": "middle", fill: idx >= 4 ? "#ffffff" : INK, "font-size": 11 });
      const show = (ev) => { rect.setAttribute("stroke", INK); showTip(ev, `GT ${opts.rows[i]} → dự đoán ${opts.cols[j]}`, [{ color: ramp[idx], value: String(v), label: "box" }]); };
      const hide = () => { rect.removeAttribute("stroke"); hideTip(); };
      rect.addEventListener("pointermove", show);
      rect.addEventListener("pointerleave", hide);
      rect.addEventListener("focus", () => show(rect.getBoundingClientRect()));
      rect.addEventListener("blur", hide);
    }));
    opts.rows.forEach((r, i) => text(g, -6, i * cell + cell / 2 + 4, r, { "text-anchor": "end", "font-size": 10 }));
    opts.cols.forEach((c, j) => text(g, j * cell + cell / 2, n * cell + 14, c, { "text-anchor": "middle", "font-size": 10 }));
    text(g, (k * cell) / 2, n * cell + 34, opts.colLabel || "", { "text-anchor": "middle", "font-size": 10 });
    text(svg, 4, m.t + (n * cell) / 2, opts.rowLabel || "", { "font-size": 10 });
  }

  return { bars, lines, heatmap };
})();
