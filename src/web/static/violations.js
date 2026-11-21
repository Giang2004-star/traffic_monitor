// Danh sách vi phạm của phiên giám sát: ảnh xe (bấm để mở ảnh toàn cảnh), thời điểm, loại xe, độ tin cậy.
"use strict";

(function () {
  const $ = (sel) => document.querySelector(sel);
  const LABELS = { vuot_den_do: "Vượt đèn đỏ", de_vach: "Dừng đè vạch", len_via_he: "Lên vỉa hè" };
  const LIGHT = { red: "đỏ", yellow: "vàng", green: "xanh", off: "tắt", unknown: "?" };
  let lastKey = "";

  function fileUrl(rel) { return "/api/violations/file/" + rel.split("/").map(encodeURIComponent).join("/"); }

  async function refresh() {
    let data;
    try {
      const res = await fetch("/api/violations");
      data = await res.json();
    } catch (e) { return; }
    const box = $("#violations");
    if (!data.available) {
      $("#vp-total").textContent = "";
      $("#vp-counts").textContent = "";
      box.textContent = "Chưa có phiên giám sát";
      $("#vp-csv").hidden = true;
      return;
    }
    const filter = $("#vp-filter").value;
    const key = data.total + "|" + filter;
    $("#vp-total").textContent = `(${data.total})`;
    $("#vp-counts").textContent = data.enabled === false ? `Đang tắt: ${data.reason}`
      : Object.keys(LABELS).map((k) => `${LABELS[k]}: ${(data.counts || {})[k] || 0}`).join(" | ");
    if (data.csv) { $("#vp-csv").hidden = false; $("#vp-csv").href = fileUrl(data.csv); }
    if (key === lastKey) return;  // không có gì mới: không vẽ lại (tránh nhấp nháy ảnh)
    lastKey = key;
    const items = data.violations.filter((v) => !filter || v.loai_vi_pham === filter);
    if (!items.length) {
      box.textContent = data.total ? "Không có vi phạm loại này" : "Chưa phát hiện vi phạm";
      return;
    }
    box.innerHTML = "";
    box.classList.remove("muted");
    items.forEach((v) => {
      const div = document.createElement("div");
      div.className = "vp-item";
      div.innerHTML = `<img src="${fileUrl(v.crop_url)}" alt="xe" title="Bấm để xem ảnh toàn cảnh">` +
        `<div><div class="vp-type">#${v.id} ${v.ten_vi_pham}</div>` +
        `<div>${v.ten_loai_xe} | track #${v.track_id}</div>` +
        `<div>Video ${v.thoi_diem_video} (frame ${v.frame})</div>` +
        `<div>Tin cậy ${v.do_tin_cay} | đèn ${LIGHT[v.trang_thai_den] || v.trang_thai_den || "-"}</div>` +
        `<div class="muted">${v.thoi_gian_thuc}</div></div>`;
      div.querySelector("img").addEventListener("click", () => window.open(fileUrl(v.scene_url), "_blank"));
      box.appendChild(div);
    });
  }

  $("#vp-filter").addEventListener("change", () => { lastKey = ""; refresh(); });
  setInterval(refresh, 2000);
  refresh();
})();
