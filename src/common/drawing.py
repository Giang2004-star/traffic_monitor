"""Hàm vẽ dùng chung. Chữ vẽ lên ảnh dùng ASCII (cv2.putText không hiển thị được dấu tiếng Việt)."""
import cv2
import numpy as np


def draw_info_bar(image, lines, origin=(6, 6), scale=None, thickness=1):
    """Vẽ khối chữ nhỏ, nền tối trong suốt ở góc trên trái (cỡ chữ tự theo bề rộng ảnh)."""
    if not lines:
        return image
    if scale is None:
        scale = max(0.38, image.shape[1] / 2000.0)
    font = cv2.FONT_HERSHEY_SIMPLEX
    sizes = [cv2.getTextSize(t, font, scale, thickness)[0] for t in lines]
    line_h = max(s[1] for s in sizes) + 6
    box_w = max(s[0] for s in sizes) + 10
    box_h = line_h * len(lines) + 6
    x0, y0 = origin
    x1, y1 = min(x0 + box_w, image.shape[1]), min(y0 + box_h, image.shape[0])
    roi = image[y0:y1, x0:x1]
    if roi.size:
        image[y0:y1, x0:x1] = (roi * 0.55).astype(roi.dtype)
    for i, text in enumerate(lines):
        y = y0 + 2 + line_h * (i + 1) - 3
        cv2.putText(image, text, (x0 + 5, y), font, scale, (255, 255, 255), thickness, cv2.LINE_AA)
    return image


def placeholder_image(text, width=960, height=540):
    """Ảnh xám có dòng chữ, dùng khi web chưa chạy video."""
    image = np.full((height, width, 3), 40, dtype=np.uint8)
    font = cv2.FONT_HERSHEY_SIMPLEX
    size = cv2.getTextSize(text, font, 1.0, 2)[0]
    cv2.putText(image, text, ((width - size[0]) // 2, (height + size[1]) // 2), font, 1.0,
                (200, 200, 200), 2, cv2.LINE_AA)
    return image


def resize_max_width(image, max_width):
    """Thu nhỏ ảnh nếu rộng hơn max_width (giữ tỉ lệ)."""
    if not max_width or image.shape[1] <= max_width:
        return image
    scale = float(max_width) / image.shape[1]
    return cv2.resize(image, (max_width, int(round(image.shape[0] * scale))), interpolation=cv2.INTER_AREA)


# Màu BGR cố định cho 4 lớp (giống ảnh xem trước ground truth và chú thích trên web)
CLASS_COLORS = {"xe_may": (0, 200, 255), "o_to_con": (0, 255, 0), "xe_tai": (255, 120, 0), "xe_buyt": (255, 0, 255)}
CLASS_SHORT = {"xe_may": "may", "o_to_con": "oto", "xe_tai": "tai", "xe_buyt": "buyt"}


def draw_detections(image, detections, show_conf=True):
    """Vẽ box và nhãn ngắn của từng detection. Độ dày nét tự chỉnh theo kích thước ảnh."""
    thickness = max(1, int(round(image.shape[1] / 900.0)))
    scale = max(0.4, image.shape[1] / 2200.0)
    font = cv2.FONT_HERSHEY_SIMPLEX
    for det in detections:
        color = CLASS_COLORS.get(det.class_name, (255, 255, 255))
        x1, y1, x2, y2 = int(det.x1), int(det.y1), int(det.x2), int(det.y2)
        cv2.rectangle(image, (x1, y1), (x2, y2), color, thickness)
        text = CLASS_SHORT.get(det.class_name, det.class_name)
        if show_conf:
            text += " %.2f" % det.confidence
        (tw, th), _ = cv2.getTextSize(text, font, scale, 1)
        ty = y1 - 3 if y1 - th - 4 > 0 else y1 + th + 3
        cv2.rectangle(image, (x1, ty - th - 2), (x1 + tw + 2, ty + 2), color, -1)
        cv2.putText(image, text, (x1 + 1, ty), font, scale, (0, 0, 0), 1, cv2.LINE_AA)
    return image


def _id_color(track_id):
    """Màu riêng cho từng ID (để phân biệt xe cùng lớp)."""
    rng = (track_id * 2654435761) & 0xFFFFFF
    return (64 + (rng & 0x7F), 64 + ((rng >> 8) & 0x7F), 64 + ((rng >> 16) & 0x7F))


ALERT_SHORT = {"vuot_den_do": "VUOT DO", "de_vach": "DE VACH", "len_via_he": "VIA HE"}


def draw_tracks(image, tracks, trails=None, show_conf=False, alerts=None):
    """Vẽ track: box màu theo lớp, nhãn '#ID lop', quỹ đạo điểm tiếp đất màu theo ID.
    alerts: {track_id: [loại vi phạm]} -> box đỏ, dày hơn, thêm tên vi phạm."""
    alerts = alerts or {}
    thickness = max(1, int(round(image.shape[1] / 900.0)))
    scale = max(0.4, image.shape[1] / 2200.0)
    font = cv2.FONT_HERSHEY_SIMPLEX
    for t in tracks:
        if trails and t.track_id in trails and len(trails[t.track_id]) > 1:
            pts = np.array([[int(x), int(y)] for x, y in trails[t.track_id]], dtype=np.int32)
            cv2.polylines(image, [pts], False, _id_color(t.track_id), thickness, cv2.LINE_AA)
    for t in tracks:
        alert = alerts.get(t.track_id)
        color = (0, 0, 255) if alert else CLASS_COLORS.get(t.class_name, (255, 255, 255))
        x1, y1, x2, y2 = int(t.x1), int(t.y1), int(t.x2), int(t.y2)
        cv2.rectangle(image, (x1, y1), (x2, y2), color, thickness + (1 if alert else 0))
        text = "#%d %s" % (t.track_id, CLASS_SHORT.get(t.class_name, t.class_name))
        if show_conf and not alert:
            text += " %.2f" % t.confidence
        if alert:
            text += " " + "+".join(ALERT_SHORT.get(a, a) for a in alert)
        (tw, th), _ = cv2.getTextSize(text, font, scale, 1)
        ty = y1 - 3 if y1 - th - 4 > 0 else y1 + th + 3
        cv2.rectangle(image, (x1, ty - th - 2), (x1 + tw + 2, ty + 2), color, -1)
        cv2.putText(image, text, (x1 + 1, ty), font, scale, (0, 0, 0), 1, cv2.LINE_AA)
    return image
