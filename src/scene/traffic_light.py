"""Đèn giao thông: tìm vị trí đèn theo thời gian, đọc màu bằng HSV, lọc ổn định.

Tìm đèn (đèn trong video rất nhỏ, YOLO COCO không bắt được):
  1. Với nhiều frame rải đều, tạo mask điểm ảnh SÁNG + ĐẬM MÀU đỏ / vàng / xanh (HSV).
  2. Tần suất sáng mỗi pixel: đèn thật sáng một phần thời gian (min_on_ratio..max_on_ratio).
     Đèn hậu xe chạy qua chỉ sáng thoáng qua (tần suất thấp), biển đỏ cố định gần như luôn "sáng".
  3. Ghép đốm ĐỎ với đốm XANH ở gần nhau và NGƯỢC PHA (lúc đỏ thì không xanh): đó là một đèn.
  4. Không có cặp nào (vd. video chỉ có một pha) thì lấy đốm đổi trạng thái bật/tắt.
Đọc trạng thái (LightReader): đếm pixel từng màu trong ô đèn, màu nhiều nhất là trạng thái;
chỉ đổi trạng thái khi màu mới giữ đủ stable_frames frame liên tiếp.
"""
import cv2
import numpy as np

DEFAULT_HSV = {
    # Hue OpenCV 0..179. Đỏ nằm ở hai đầu dải Hue.
    "red": [[0, 10], [160, 179]],
    "yellow": [[15, 35]],
    "green": [[40, 95]],
    "min_saturation": 90,
    "min_value": 150,
}
COLORS = ("red", "yellow", "green")


def color_masks(bgr, hsv_cfg=None):
    """Mask (bool) cho 3 màu đèn: điểm ảnh sáng + bão hòa trong dải Hue tương ứng."""
    cfg = dict(DEFAULT_HSV, **(hsv_cfg or {}))
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    bright = (s >= cfg["min_saturation"]) & (v >= cfg["min_value"])
    masks = {}
    for color in COLORS:
        m = np.zeros(h.shape, dtype=bool)
        for lo, hi in cfg[color]:
            m |= (h >= lo) & (h <= hi)
        masks[color] = m & bright
    return masks


def _blobs(mask, min_area, max_area):
    n, labels, stats, cents = cv2.connectedComponentsWithStats(mask.astype(np.uint8), 8)
    out = []
    for i in range(1, n):
        x, y, w, h, area = stats[i]
        if min_area <= area <= max_area and max(w, h) <= 6 * max(1, min(w, h)):
            out.append({"box": [int(x), int(y), int(x + w), int(y + h)], "area": int(area),
                        "center": [float(cents[i][0]), float(cents[i][1])], "label": i, "labels": labels})
    return out


def _series(packed, shape, blob_mask):
    """Tỉ lệ pixel của đốm được bật ở mỗi frame (từ mask đã nén bit)."""
    idx = np.flatnonzero(blob_mask.ravel())
    out = np.zeros(len(packed), dtype=np.float32)
    for t, bits in enumerate(packed):
        flat = np.unpackbits(bits)[:shape[0] * shape[1]]
        out[t] = flat[idx].mean() if len(idx) else 0.0
    return out


def search_lights(frames, region, cfg=None):
    """Tìm đèn trong vùng region=(x1,y1,x2,y2) từ danh sách frame. Trả về (danh sách đèn, bản đồ tần suất)."""
    p = cfg or {}
    hsv_cfg = p.get("hsv")
    min_on, max_on = float(p.get("min_on_ratio", 0.05)), float(p.get("max_on_ratio", 0.95))
    min_area, max_area = int(p.get("min_blob_area", 3)), int(p.get("max_blob_area", 800))
    x1, y1, x2, y2 = [int(v) for v in region]
    shape = (y2 - y1, x2 - x1)
    counts = {c: np.zeros(shape, dtype=np.float32) for c in COLORS}
    packed = {c: [] for c in COLORS}
    for frame in frames:
        masks = color_masks(frame[y1:y2, x1:x2], hsv_cfg)
        for c in COLORS:
            counts[c] += masks[c]
            packed[c].append(np.packbits(masks[c].ravel()))
    n = float(max(len(frames), 1))
    freq = {c: counts[c] / n for c in COLORS}

    blobs = {}
    for c in COLORS:
        m = (freq[c] >= min_on) & (freq[c] <= max_on)
        m = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8)).astype(bool)
        blobs[c] = _blobs(m, min_area, max_area)
        for b in blobs[c]:
            b["series"] = _series(packed[c], shape, b["labels"] == b["label"])
            b["on"] = b["series"] > 0.3
            del b["labels"]

    lights = []
    used_green = set()
    for r in blobs["red"]:
        best = None
        size = np.sqrt(r["area"]) + 2
        for gi, g in enumerate(blobs["green"]):
            dist = np.hypot(r["center"][0] - g["center"][0], r["center"][1] - g["center"][1])
            if dist > 8 * size + 15:
                continue
            both = float(np.mean(r["on"] & g["on"]))
            either = float(np.mean(r["on"] | g["on"]))
            if either < 0.3 or r["on"].mean() < min_on or g["on"].mean() < min_on:
                continue
            anti = 1.0 - both / max(either, 1e-6)  # 1 = hoàn toàn ngược pha
            score = anti * min(r["on"].mean(), g["on"].mean()) * either
            if anti >= 0.8 and (best is None or score > best[0]):
                best = (score, gi, g)
        if best is None:
            continue
        score, gi, g = best
        used_green.add(gi)
        bx = [min(r["box"][0], g["box"][0]), min(r["box"][1], g["box"][1]),
              max(r["box"][2], g["box"][2]), max(r["box"][3], g["box"][3])]
        for yb in blobs["yellow"]:  # đèn vàng nằm giữa đỏ và xanh thì gộp vào ô đèn
            cx, cy = yb["center"]
            if bx[0] - size <= cx <= bx[2] + size and bx[1] - size <= cy <= bx[3] + size:
                bx = [min(bx[0], yb["box"][0]), min(bx[1], yb["box"][1]),
                      max(bx[2], yb["box"][2]), max(bx[3], yb["box"][3])]
        lights.append({"box": _expand_offset(bx, x1, y1, 3), "score": round(float(score), 4), "method": "red_green_pair",
                       "red_on": round(float(r["on"].mean()), 3), "green_on": round(float(g["on"].mean()), 3)})

    if not lights:  # dự phòng: đốm có đổi trạng thái bật/tắt
        for c in ("red", "green"):
            for b in blobs[c]:
                switches = int(np.sum(b["on"][1:] != b["on"][:-1]))
                if switches >= 2:
                    lights.append({"box": _expand_offset(b["box"], x1, y1, 4),
                                   "score": round(float(switches * b["on"].mean() * 0.01), 4),
                                   "method": "single_%s_switching" % c})
    lights.sort(key=lambda l: -l["score"])
    for i, l in enumerate(lights):
        l["id"] = i
    heat = {c: (np.clip(freq[c] * 255 * 3, 0, 255)).astype(np.uint8) for c in COLORS}
    return lights, heat


def _expand_offset(box, ox, oy, pad):
    return [int(box[0] + ox - pad), int(box[1] + oy - pad), int(box[2] + ox + pad), int(box[3] + oy + pad)]


class LightReader(object):
    """Đọc trạng thái một đèn từng frame, có lọc ổn định."""

    def __init__(self, box, cfg=None):
        p = cfg or {}
        self.box = [int(v) for v in box]
        self.hsv_cfg = p.get("hsv")
        self.stable_frames = int(p.get("stable_frames", 5))
        self.min_pixels = int(p.get("min_lit_pixels", 3))
        self.state = "unknown"     # trạng thái đã ổn định
        self.raw = "unknown"       # trạng thái thô của frame hiện tại
        self._candidate = None
        self._count = 0

    def read(self, frame):
        h, w = frame.shape[:2]
        x1, y1, x2, y2 = self.box
        x1, y1, x2, y2 = max(0, x1), max(0, y1), min(w, x2), min(h, y2)
        if x2 - x1 < 2 or y2 - y1 < 2:
            return self.state
        masks = color_masks(frame[y1:y2, x1:x2], self.hsv_cfg)
        counts = {c: int(masks[c].sum()) for c in COLORS}
        best = max(counts, key=counts.get)
        self.raw = best if counts[best] >= self.min_pixels else "off"
        if self.raw == self._candidate:
            self._count += 1
        else:
            self._candidate, self._count = self.raw, 1
        # "off" (đèn tắt / chớp giữa hai pha) không ghi đè trạng thái đã ổn định
        if self._count >= self.stable_frames and self.raw != "off":
            self.state = self.raw
        return self.state
