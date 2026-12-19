"""Video ngã tư giả để kiểm thử hiệu chỉnh cảnh (không cần video thật, không cần GPU).

Cảnh 886x390 (giống video_moi.mp4): mặt đường, vỉa hè hai bên có mép xiên (phối cảnh), vạch dừng
liền y~200, vạch qua đường phía trên, vạch làn đứt, một đèn đỏ/xanh đổi pha mỗi 6 s, một biển đỏ
cố định (phải bị bỏ qua). Xe là khối chữ nhật đi từ dưới lên; dừng trước vạch khi đỏ, đi khi xanh.
FakeDetector trả đúng box của xe (thay YOLO).
"""
import cv2
import numpy as np

from src.detectors.base import Detection

W, H, FPS = 886, 390, 30
STOP_Y = 200            # mép trên vạch dừng
STOP_THICK = 7
LIGHT_RED = (700, 40)
LIGHT_GREEN = (700, 62)
PHASE_S = 6.0


def curb_left_x(y):
    return 250 + (60 - 250) * (y - 150) / (389 - 150)


def curb_right_x(y):
    return 650 + (840 - 650) * (y - 150) / (389 - 150)


def light_is_red(frame_idx):
    return int(frame_idx / FPS / PHASE_S) % 2 == 0


def base_scene(rng, stop_thick=STOP_THICK):
    img = np.full((H, W, 3), 85, np.uint8)
    img = np.clip(img.astype(np.int16) + rng.normal(0, 6, img.shape), 0, 255).astype(np.uint8)
    # Vỉa hè: lát gạch sáng hơn, chỉ phía dưới y=150
    for y in range(150, H):
        xl, xr = int(curb_left_x(y)), int(curb_right_x(y))
        img[y, :xl] = (150, 150, 155)
        img[y, xr:] = (150, 150, 155)
    for y in range(150, H, 18):  # đường ron gạch
        img[y, :int(curb_left_x(y))] = (120, 120, 125)
        img[y, int(curb_right_x(y)):] = (120, 120, 125)
    # Vạch dừng liền
    for y in range(STOP_Y, STOP_Y + stop_thick):
        img[y, int(curb_left_x(y)) + 5:int(curb_right_x(y)) - 5] = (225, 225, 225)
    # Vạch qua đường (các vạch song song, đứt đều)
    for x in range(250, 650, 50):
        img[150:185, x:x + 25] = (220, 220, 220)
    # Vạch làn đứt ở giữa (x=450) và vạch liền lệch trái
    for y in range(215, H, 40):
        img[y:y + 20, 447:453] = (220, 220, 220)
    pts = np.array([[340, 212], [345, 212], [270, H - 1], [264, H - 1]], np.int32)
    cv2.fillPoly(img, [pts], (215, 215, 215))
    # Cột đèn + biển đỏ cố định
    img[30:75, 690:712] = (30, 30, 30)
    cv2.rectangle(img, (95, 20), (120, 45), (0, 0, 210), -1)
    return img


# Xe đặc biệt để kiểm thử vi phạm (id dùng trong kết quả mong đợi của selftest)
RED_RUNNER_START = 380      # xe ô tô vượt đèn đỏ (pha đỏ: frame 1-179, 361-539, 721-899)
LINE_STOPPER_START = 365    # xe máy dừng đè lên vạch trong pha đỏ, đi tiếp khi xanh
SIDEWALK_START = 250        # xe máy từ mặt đường leo lên vỉa hè trái
PARKED_BOX = (818, 268, 852, 320)  # xe máy đỗ sẵn trên vỉa hè phải (không được tính vi phạm)
_CACHE = {}


def _simulate(n_frames=1800):
    """Tính trước vị trí mọi xe theo từng frame: {frame: [(x1, y1, x2, y2, lop, ten)]}."""
    stop_hold = STOP_Y + STOP_THICK + 12       # đáy xe dừng chờ (trước vạch, ngoài dải đè vạch)
    on_line_hold = STOP_Y + STOP_THICK // 2    # đáy xe dừng đè vạch
    frames = {i: [] for i in range(1, n_frames + 1)}
    specs = []
    for k in range(12):  # xe thường: dừng khi đỏ trước vạch, đi khi xanh
        w, h = (34, 52) if k % 3 else (70, 60)
        specs.append(dict(name="xe%d" % k, start=k * 45, x=300 + (k % 4) * 70, w=w, h=h,
                          cls="xe_may" if k % 3 else "o_to_con", hold=stop_hold, obey=True))
    specs.append(dict(name="vuot_do", start=RED_RUNNER_START, x=520, w=70, h=60, cls="o_to_con", hold=None, obey=False))
    specs.append(dict(name="de_vach", start=LINE_STOPPER_START, x=600, w=34, h=52, cls="xe_may",
                      hold=on_line_hold, obey=True))
    for sp in specs:
        y = float(H - 1)
        for fi in range(sp["start"] + 1, n_frames + 1):
            nxt = y - 4
            if sp["obey"] and light_is_red(fi) and y > sp["hold"] >= nxt:
                nxt = sp["hold"]                  # dừng đúng vị trí chờ
            if sp["obey"] and light_is_red(fi) and abs(y - sp["hold"]) < 1e-6:
                nxt = y                           # đang chờ đèn
            y = nxt
            if y - sp["h"] < -10:
                break
            frames[fi].append((sp["x"], y - sp["h"], sp["x"] + sp["w"], y, sp["cls"], sp["name"]))
    # Xe máy leo vỉa hè: chạy chéo sang trái trên mặt đường rồi đi dọc vỉa hè trái
    for fi in range(SIDEWALK_START, SIDEWALK_START + 100):
        t = fi - SIDEWALK_START
        if t <= 40:
            cx, yb = 330 - 7.5 * t, 389 - 0.5 * t
        else:
            cx, yb = 30, 369 - 2 * (t - 40)
        frames[fi].append((cx - 17, yb - 52, cx + 17, yb, "xe_may", "via_he"))
    for fi in frames:
        frames[fi].append(PARKED_BOX + ("xe_may", "do_via_he"))
    return frames


def vehicle_boxes(frame_idx, with_names=False):
    """Các xe tại frame: (x1, y1, x2, y2, lop) (thêm tên nếu with_names)."""
    if "sim" not in _CACHE:
        _CACHE["sim"] = _simulate()
    boxes = _CACHE["sim"].get(frame_idx, [])
    return boxes if with_names else [b[:5] for b in boxes]


def render(frame_idx, base):
    img = base.copy()
    red = light_is_red(frame_idx)
    cv2.circle(img, LIGHT_RED, 5, (0, 0, 255) if red else (0, 0, 60), -1)
    cv2.circle(img, LIGHT_GREEN, 5, (0, 230, 0) if not red else (0, 60, 0), -1)
    for x1, y1, x2, y2, cls in vehicle_boxes(frame_idx):
        color = (180, 60, 40) if cls == "o_to_con" else (40, 40, 40)
        cv2.rectangle(img, (int(x1), int(y1)), (int(x2), int(y2)), color, -1)
        if cls == "o_to_con":  # đèn hậu đỏ chạy theo xe (phải bị bỏ qua khi tìm đèn)
            cv2.rectangle(img, (int(x1) + 4, int(y2) - 8), (int(x1) + 14, int(y2) - 3), (0, 0, 255), -1)
    return img


def make_video(path, seconds=30, seed=0, stop_thick=STOP_THICK):
    """stop_thick: độ dày vạch dừng (px). Ngã tư thật của đề tài có vạch mảnh khoảng 2-3 px ở 886x390."""
    rng = np.random.RandomState(seed)
    base = base_scene(rng, stop_thick)
    writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), FPS, (W, H))
    for i in range(int(seconds * FPS)):
        writer.write(render(i + 1, base))
    writer.release()
    return path


class FakeDetector(object):  # noqa: E302
    """Trả box đúng của xe giả theo thứ tự frame (gọi detect lần lượt từng frame)."""
    backend = "fake"

    def __init__(self):
        self.frame_idx = 0
        self.last_time_ms = 0.0

    def info(self):
        return {"name": "fake", "backend": "fake"}

    def detect_at(self, frame, frame_index, conf=None):
        """Box của frame thứ frame_index (đếm từ 0 như OpenCV) - dùng khi lấy mẫu frame không liên tiếp."""
        return [Detection(x1, y1, x2, y2, 0.9, cls, 3 if cls == "xe_may" else 2)
                for x1, y1, x2, y2, cls in vehicle_boxes(frame_index + 1)]

    def detect(self, frame, conf=None):
        self.frame_idx += 1
        return [Detection(x1, y1, x2, y2, 0.9, cls, 3 if cls == "xe_may" else 2)
                for x1, y1, x2, y2, cls in vehicle_boxes(self.frame_idx)]


# ----------------------------------------------------------------------------------------------------------------
# (v1.1) Video "kẹt xe" để kiểm thử ảnh nền: xe dừng ĐÈ LÊN vạch dừng phần lớn thời gian
# ----------------------------------------------------------------------------------------------------------------
QUEUE_CYCLE_S = 10.0      # chu kỳ đèn
QUEUE_RED_RATIO = 0.7     # 70% thời gian là pha đỏ, xe đứng chờ đè vạch
QUEUE_SLOTS = (300, 420, 540)
QUEUE_COLORS = ((40, 40, 200), (235, 235, 235), (25, 25, 25), (200, 120, 40), (60, 160, 60), (0, 200, 230))


def _queue_sim(n_frames, fps=FPS, jam_seconds=0.0):
    """{frame (1-based): [(x1, y1, x2, y2, lop, màu)]} xe trong video kẹt xe + [(x, y)] người đi bộ (không có box).

    jam_seconds: bao nhiêu giây đầu bị TẮC hẳn (xe luôn đè vạch, cứ 5 s đổi xe khác màu), sau đó đèn chạy bình thường.
    """
    cycle = int(QUEUE_CYCLE_S * fps)
    red_len = int(QUEUE_RED_RATIO * cycle)
    jam = int(jam_seconds * fps)
    cars, walkers = {}, {}
    for fi in range(1, n_frames + 1):
        if fi <= jam:
            k, t = (fi - 1) // int(5 * fps), 0
        else:
            k, t = divmod(fi - 1 - jam, cycle)
            k += jam // int(5 * fps) + 1
        boxes = []
        for s, x in enumerate(QUEUE_SLOTS):
            color = QUEUE_COLORS[(k + s) % len(QUEUE_COLORS)]
            if t < red_len:                                   # pha đỏ: xe đứng yên đè lên vạch
                y2 = STOP_Y + 35
            else:                                             # pha xanh: xe chạy lên rồi xe sau chạy tới
                y2 = STOP_Y + 35 - 9 * (t - red_len)
            if y2 - 60 > -10:
                boxes.append((x, y2 - 60, x + 80, y2, "o_to_con", color))
        # xe máy chạy liên tục ở làn phải
        yb = H - 1 - (6 * fi) % (H + 80)
        boxes.append((600, yb - 50, 632, yb, "xe_may", (50, 50, 50)))
        cars[fi] = boxes
        walkers[fi] = [(260 + (5 * fi) % 400, STOP_Y + 55)]
    return cars, walkers


def make_queue_video(path, seconds=40, seed=3, drift=0.12, jam_seconds=0.0):
    """Ghi video kẹt xe; trả ảnh nền thật (không xe, độ sáng gốc). Độ sáng cả khung dao động +/- drift."""
    rng = np.random.RandomState(seed)
    base = base_scene(rng)
    n = int(seconds * FPS)
    cars, walkers = _queue_sim(n, jam_seconds=jam_seconds)
    _CACHE["queue"] = cars
    writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), FPS, (W, H))
    for fi in range(1, n + 1):
        img = base.copy()
        for x1, y1, x2, y2, _, color in cars[fi]:
            cv2.rectangle(img, (int(x1), int(y1)), (int(x2), int(y2)), color, -1)
        for x, y in walkers[fi]:                             # người đi bộ: detector không trả box
            cv2.rectangle(img, (x - 4, y - 18), (x + 4, y), (20, 20, 110), -1)
        gain = 1.0 + drift * np.sin(2 * np.pi * fi / float(n))
        writer.write(cv2.convertScaleAbs(img, alpha=gain))
    writer.release()
    return base


def queue_boxes(frame_index):
    """Box xe (không có người đi bộ) của frame thứ frame_index (đếm từ 0) trong video kẹt xe."""
    if "queue" not in _CACHE:  # chưa ghi video trong tiến trình này: tính theo mặc định (không tắc)
        _CACHE["queue"] = _queue_sim(int(120 * FPS))[0]
    return [b[:4] for b in _CACHE["queue"].get(frame_index + 1, [])]
