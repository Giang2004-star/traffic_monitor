"""Ước lượng ảnh nền (xóa xe) cho bước hiệu chỉnh cảnh.

Cách cũ (v1.0) - trung vị theo thời gian:
    mỗi pixel lấy trung vị của 60 frame rải đều trong 60 s đầu.
    Chỉ đúng khi mặt đường lộ ra ở > 50% số frame tại MỌI pixel. Ở vạch dừng điều này thường sai:
    xe xếp hàng chờ đèn đỏ đè lên vạch gần cả pha đỏ, giờ cao điểm còn lâu hơn -> trung vị ra chính chiếc xe
    (video_moi.mp4 trên Jetson: ảnh nền còn ô tô đỏ, ô tô trắng, xe máy trên vạch -> 0 ứng viên vạch dừng).
    Lấy mẫu cách đều trong 60 s còn có thể trùng nhịp với chu kỳ đèn (mẫu nào cũng rơi vào pha đỏ).

Cách mới (v1.1) - "trung vị trên các frame sạch" + bản đồ tin cậy:
  1. Lấy mẫu PHÂN TẦNG trên cả video: chia video thành N khoảng bằng nhau, mỗi khoảng lấy 1 frame ở vị trí
     ngẫu nhiên (seed cố định -> chạy lại ra y hệt). Phủ nhiều chu kỳ đèn, không trùng nhịp.
  2. Đánh dấu tiền cảnh từng frame mẫu (True = có vật che mặt đường):
       - chuyển động: |frame(t) - frame(t + gap)| lớn (bắt xe đang chạy, người đi bộ, xe detector bỏ sót);
       - box xe của detector (bắt cả xe ĐỨNG YÊN chờ đèn - thứ mà chuyển động không thấy).
  3. Bù phơi sáng: camera tự chỉnh độ sáng / mây che nắng làm cả frame sáng tối khác nhau; mỗi frame được nhân
     một hệ số gain (trung vị tỉ số độ sáng so với ảnh tham chiếu, chỉ tính trên pixel không phải tiền cảnh).
  4. Chấm điểm "bẩn" theo ô patch x patch = tỉ lệ pixel tiền cảnh trong ô, nội suy mượt về từng pixel.
     Tại mỗi pixel chỉ giữ các frame có điểm bẩn <= clean_threshold; nếu ít hơn K frame thì giữ K frame sạch
     nhất (K = min_keep), bỏ pixel nằm trong tiền cảnh. Chọn theo ô (không theo từng pixel lẻ) để các pixel
     cạnh nhau lấy từ cùng những thời điểm sạch, tránh ảnh "ghép" nửa xe nửa đường.
  5. Trong các frame được giữ, lấy CỤM ĐÔNG NHẤT theo độ sáng (histogram, không phải trung vị của tất cả):
     xe đứng yên mà detector bỏ sót mỗi lúc một màu (đỏ, trắng, đen...), còn mặt đường lúc nào cũng cùng màu,
     nên mặt đường vẫn là cụm đông nhất kể cả khi chiếm < 50% số mẫu. Ảnh nền = trung vị màu trong cụm đó.
     => Chỉ cần mặt đường là cụm đông nhất trong các frame sạch, thay vì lộ ra ở > 50% MỌI frame như trước.
  6. Bản đồ tin cậy = min(1, số frame sạch / K) x tỉ lệ đồng thuận (phần mẫu thuộc cụm thắng). Vùng tin cậy
     thấp được tô đỏ trong confidence.jpg và cảnh báo nếu vạch dừng nằm trong vùng đó.

Hạn chế còn lại: vật đứng yên suốt cả video mà detector không nhận ra (xe đỗ hẳn, rào chắn) vẫn thành nền -
đúng bản chất "nền" của cảnh; camera rung/lia thì mọi phương pháp ảnh nền đều sai.
"""
import time
import warnings

import cv2
import numpy as np


# ----------------------------------------------------------------------------------------------------------------
# Lấy mẫu frame
# ----------------------------------------------------------------------------------------------------------------
def sample_frames(video_path, n_frames, max_seconds=None, start_sec=1.0):
    """Đọc tuần tự (grab) và lấy n_frames frame cách đều trong [start_sec, max_seconds] (dùng cho tìm đèn)."""
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    first = int(start_sec * fps)
    last = total - 1 if not max_seconds else min(total - 1, int(max_seconds * fps))
    if total <= 0 or last <= first:
        first, last = 0, max(total - 1, 0)
    targets = set(np.linspace(first, last, num=max(1, n_frames)).round().astype(int).tolist())
    frames, indices = [], []
    index = -1
    while index < last:
        if not cap.grab():
            break
        index += 1
        if index in targets:
            ok, frame = cap.retrieve()
            if ok:
                frames.append(frame)
                indices.append(index)
    cap.release()
    return frames, indices, fps


def stratified_indices(first, last, n, jitter=0.8, seed=0):
    """n chỉ số frame trong [first, last]: chia thành n khoảng bằng nhau, mỗi khoảng lấy một điểm lệch ngẫu nhiên
    khỏi tâm tối đa jitter/2 bề rộng khoảng (jitter=0 -> cách đều như cũ)."""
    n = max(1, int(n))
    first, last = int(first), int(last)
    if last <= first:
        return [max(0, first)]
    bounds = np.linspace(first, last + 1, n + 1)
    width = bounds[1:] - bounds[:-1]
    rng = np.random.RandomState(seed)
    pos = bounds[:-1] + width * (0.5 + float(jitter) * rng.uniform(-0.5, 0.5, n))
    return sorted(set(np.clip(np.floor(pos), first, last).astype(int).tolist()))


def read_with_neighbors(video_path, indices, gap):
    """Đọc tuần tự một lượt, trả [(chỉ số, frame, frame tại chỉ số + gap hoặc None)]."""
    want = set(int(i) for i in indices)
    partner = {}
    for i in want:
        partner.setdefault(i + gap, []).append(i)
    last = max(want) + (gap if gap > 0 else 0)
    cap = cv2.VideoCapture(video_path)
    pending, out = {}, []
    index = -1
    while index < last:
        if not cap.grab():
            break
        index += 1
        if index not in want and index not in partner:
            continue
        ok, frame = cap.retrieve()
        if not ok:
            continue
        if gap > 0:
            for base in partner.get(index, []):
                if base in pending:
                    out.append((base, pending.pop(base), frame))
        if index in want:
            if gap > 0:
                pending[index] = frame
            else:
                out.append((index, frame, None))
    cap.release()
    out.extend((i, f, None) for i, f in pending.items())  # hết video trước khi tới frame + gap
    out.sort(key=lambda item: item[0])
    return out


# ----------------------------------------------------------------------------------------------------------------
# Tiền cảnh
# ----------------------------------------------------------------------------------------------------------------
def _ellipse(size):
    size = max(1, int(size))
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))


def motion_mask(frame, other, threshold=20, dilate=15):
    """True ở chỗ đổi độ xám > threshold giữa hai frame gần nhau (vật đang chuyển động)."""
    if other is None:
        return np.zeros(frame.shape[:2], dtype=bool)
    g1 = cv2.GaussianBlur(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (5, 5), 0)
    g2 = cv2.GaussianBlur(cv2.cvtColor(other, cv2.COLOR_BGR2GRAY), (5, 5), 0)
    mask = (cv2.absdiff(g1, g2) > threshold).astype(np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))   # bỏ nhiễu nén video
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, _ellipse(dilate))            # lấp thân xe một màu
    if dilate > 1:
        mask = cv2.dilate(mask, _ellipse(dilate))
    return mask.astype(bool)


def boxes_mask(shape, boxes, pad=0.15):
    """True trong các box (nới pad mỗi phía). boxes: Detection (x1..y2) hoặc tuple (x1, y1, x2, y2, ...)."""
    mask = np.zeros(shape[:2], dtype=bool)
    h, w = shape[:2]
    for b in boxes:
        if hasattr(b, "x1"):
            x1, y1, x2, y2 = b.x1, b.y1, b.x2, b.y2
        else:
            x1, y1, x2, y2 = b[:4]
        px, py = (x2 - x1) * pad, (y2 - y1) * pad
        mask[int(max(0, y1 - py)):int(min(h, y2 + py)), int(max(0, x1 - px)):int(min(w, x2 + px))] = True
    return mask


# ----------------------------------------------------------------------------------------------------------------
# Ghép ảnh nền
# ----------------------------------------------------------------------------------------------------------------
def exposure_gains(frames, fg_masks, max_dim=320, low=0.75, high=1.33):
    """Hệ số nhân độ sáng cho từng frame để đưa về cùng mức với ảnh tham chiếu (trung vị các frame)."""
    h, w = frames[0].shape[:2]
    scale = min(1.0, float(max_dim) / max(h, w))
    size = (max(1, int(w * scale)), max(1, int(h * scale)))
    grays = np.stack([cv2.resize(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY), size, interpolation=cv2.INTER_AREA)
                      for f in frames]).astype(np.float32)
    fgs = np.stack([cv2.resize(m.astype(np.uint8), size, interpolation=cv2.INTER_NEAREST) for m in fg_masks]) > 0
    ref = np.median(grays, axis=0)
    gains = np.ones(len(frames), dtype=np.float32)
    for n in range(len(frames)):
        valid = (~fgs[n]) & (ref > 20) & (grays[n] > 20)
        if valid.sum() >= 100:
            gains[n] = float(np.clip(np.median(ref[valid] / grays[n][valid]), low, high))
    return gains


def dirt_maps(fg_masks, patch=16):
    """Điểm bẩn theo ô (0..255, uint8): tỉ lệ pixel tiền cảnh trong ô patch x patch, nội suy về từng pixel."""
    h, w = fg_masks[0].shape[:2]
    gw, gh = max(1, int(np.ceil(w / float(patch)))), max(1, int(np.ceil(h / float(patch))))
    out = np.empty((len(fg_masks), h, w), dtype=np.uint8)
    for n, m in enumerate(fg_masks):
        small = cv2.resize(m.astype(np.float32), (gw, gh), interpolation=cv2.INTER_AREA)
        up = cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)
        out[n] = np.clip(up * 255.0 + 0.5, 0, 255).astype(np.uint8)
    return out


def _mode_window(channel, use, bin_width, n_bins):
    """True ở mẫu (trong use) rơi vào cửa sổ 3 bin quanh bin đông nhất của kênh này, tại từng pixel."""
    n, r, w = channel.shape
    q = np.clip(channel // bin_width, 0, n_bins - 1).astype(np.int64)
    pix = np.arange(r * w, dtype=np.int64).reshape(1, r, w)
    flat = (q * (r * w) + pix)[use]
    counts = np.bincount(flat, minlength=n_bins * r * w).reshape(n_bins, r, w).astype(np.float32)
    smooth = counts.copy()
    smooth[1:] += counts[:-1]
    smooth[:-1] += counts[1:]
    for b in range(n_bins):                               # láng giềng 5x5: pixel cạnh nhau chọn cùng cụm
        smooth[b] = cv2.blur(smooth[b], (5, 5))
    best = smooth.argmax(axis=0)
    # Pixel ở mép vùng (vd. mép vỉa hè) có thể bị láng giềng kéo sang bin mà chính nó không có mẫu nào
    own = counts.copy()
    own[1:] += counts[:-1]
    own[:-1] += counts[1:]
    empty = np.take_along_axis(own, best[None], axis=0)[0] <= 0
    if empty.any():
        best[empty] = own.argmax(axis=0)[empty]
    return np.abs(q - best[None]) <= 1


def clean_frame_background(frames, fg_masks, gains=None, patch=16, clean_threshold=0.05, min_keep=5,
                           bin_width=16, chunk_elems=2000000):
    """Trung vị trên các frame sạch, lấy theo cụm đông nhất (xem đầu file).

    Trả (ảnh nền uint8, độ tin cậy float32 0..1). Độ tin cậy = min(1, số frame sạch / K) x tỉ lệ đồng thuận
    (phần mẫu nằm trong cụm thắng). Xe đứng yên mà không bị đánh dấu (chỉ dùng chuyển động) làm tỉ lệ đồng
    thuận giảm -> độ tin cậy giảm, dù ảnh nền vẫn chọn đúng mặt đường khi mặt đường là cụm đông nhất.
    """
    if not frames:
        raise ValueError("Không có frame để tính ảnh nền")
    stack = np.stack(frames, axis=0)                      # (N, H, W, 3) uint8
    fg = np.stack(fg_masks, axis=0)                       # (N, H, W) bool
    n, h, w = fg.shape
    keep = int(min(max(1, min_keep), n))
    dirt = dirt_maps(fg_masks, patch)
    n_bins = int(np.ceil(256.0 / bin_width))
    background = np.zeros((h, w, 3), dtype=np.uint8)
    confidence = np.zeros((h, w), dtype=np.float32)
    g = np.asarray(gains if gains is not None else np.ones(n), dtype=np.float32)
    rows = max(1, int(chunk_elems // max(1, n * w)))
    for r0 in range(0, h, rows):
        r1 = min(h, r0 + rows)
        d = dirt[:, r0:r1].astype(np.float32) / 255.0
        f = fg[:, r0:r1]
        # (a) Chọn frame sạch: điểm bẩn theo ô <= ngưỡng, ít nhất K frame sạch nhất
        d_eff = d + f.astype(np.float32)                  # pixel nằm trong tiền cảnh luôn "bẩn" hơn pixel ngoài
        kth = np.partition(d_eff, keep - 1, axis=0)[keep - 1]
        chosen = d_eff <= np.maximum(kth, clean_threshold)[None]
        use = chosen & ~f
        none_left = ~use.any(axis=0)
        if none_left.any():                               # mọi frame giữ lại đều có xe ở pixel này: đành dùng
            use[:, none_left] = chosen[:, none_left]
        vals = stack[:, r0:r1].astype(np.float32) * g[:, None, None, None]
        # (b) Cụm đông nhất: tách màu thành độ sáng Y và hai kênh sắc (B-G, R-G); mỗi kênh lấy histogram,
        #     cộng 3 bin kề nhau và láng giềng 5x5, chọn bin cao nhất; mẫu thuộc cụm = nằm trong cửa sổ thắng
        #     ở CẢ 3 kênh. Xe đen/trắng khác mặt đường ở độ sáng, xe đỏ/xanh có thể cùng độ sáng nhưng khác sắc.
        luma = vals[..., 0] * 0.114 + vals[..., 1] * 0.587 + vals[..., 2] * 0.299
        member = use & _mode_window(luma, use, bin_width, n_bins)
        for chroma in (vals[..., 0] - vals[..., 1], vals[..., 2] - vals[..., 1]):
            member &= _mode_window((chroma + 256.0) * 0.5, use, max(4, bin_width // 2), int(np.ceil(256.0 / max(4, bin_width // 2))))
        del luma
        agree = member.sum(axis=0) / np.maximum(1, use.sum(axis=0)).astype(np.float32)
        lonely = ~member.any(axis=0)
        if lonely.any():                                  # không mẫu nào khớp cả 3 kênh: dùng mọi mẫu sạch
            member[:, lonely] = use[:, lonely]
        # (c) Trung vị màu trong cụm thắng
        vals[np.broadcast_to(~member[..., None], vals.shape)] = np.nan
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            med = np.nanmedian(vals, axis=0)
        background[r0:r1] = np.clip(np.nan_to_num(med), 0, 255).astype(np.uint8)
        clean = ((d <= clean_threshold) & ~f).sum(axis=0)
        confidence[r0:r1] = np.minimum(1.0, clean / float(keep)) * agree
    return background, confidence


def median_background(frames, max_frames=60):
    """Cách cũ (v1.0): trung vị theo từng pixel của tối đa max_frames frame. Giữ để so sánh."""
    if not frames:
        raise ValueError("Không có frame để tính ảnh nền")
    if len(frames) > max_frames:
        pick = np.linspace(0, len(frames) - 1, max_frames).round().astype(int)
        frames = [frames[i] for i in pick]
    stack = np.stack(frames, axis=0)
    return np.median(stack, axis=0).astype(np.uint8)


def masked_median_background(frames, masks, fallback=None, chunk_rows=64):
    """Cách v1.0 sau tracking: trung vị bỏ pixel trong box xe. Giữ để so sánh (calibrate không dùng nữa)."""
    stack = np.stack(frames, axis=0)
    mask = np.stack(masks, axis=0)[..., None]
    n, h, w, _ = stack.shape
    out = np.zeros((h, w, 3), dtype=np.uint8)
    for r0 in range(0, h, chunk_rows):
        block = stack[:, r0:r0 + chunk_rows].astype(np.float32)
        block[np.broadcast_to(mask[:, r0:r0 + chunk_rows], block.shape)] = np.nan
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            med = np.nanmedian(block, axis=0)
        holes = np.isnan(med)
        med[holes] = fallback[r0:r0 + chunk_rows][holes] if fallback is not None else 0
        out[r0:r0 + chunk_rows] = np.clip(med, 0, 255).astype(np.uint8)
    return out


# ----------------------------------------------------------------------------------------------------------------
# Hàm chính
# ----------------------------------------------------------------------------------------------------------------
DEFAULTS = {
    "method": "clean", "frames": 80, "search_seconds": 0, "start_seconds": 1.0, "jitter": 0.8, "seed": 0,
    "motion_gap": 3, "motion_threshold": 20, "motion_dilate": 15, "use_detector": True, "detector_conf": 0.2,
    "box_pad": 0.15, "patch": 16, "clean_threshold": 0.05, "min_keep": 0.1, "bin_width": 16,
    "exposure_compensation": True,
    "low_confidence": 0.5,
}


def background_config(scfg):
    """Gộp cấu hình scene.background với mặc định (scene.background_frames cũ vẫn được hiểu)."""
    bcfg = dict(DEFAULTS)
    if scfg.get("background_frames"):
        bcfg["frames"] = int(scfg["background_frames"])
    bcfg.update(scfg.get("background") or {})
    return bcfg


def estimate_background(video_path, bcfg=None, detect_fn=None, indices=None, log=print):
    """Ảnh nền + bản đồ tin cậy của một video.

    detect_fn(frame, chỉ_số_frame) -> danh sách box xe (None = chỉ dùng chuyển động).
    indices: chỉ định sẵn các frame mẫu (mặc định: lấy mẫu phân tầng theo cấu hình).
    Trả (background uint8 HxWx3, confidence float32 HxW, stats dict).
    """
    cfg = dict(DEFAULTS)
    cfg.update(bcfg or {})
    t0 = time.time()
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    cap.release()
    gap = int(cfg["motion_gap"])
    if indices is None:
        first = int(float(cfg["start_seconds"]) * fps)
        last = (total - 1 - gap) if total > 0 else int(600 * fps)
        if float(cfg["search_seconds"] or 0) > 0:
            last = min(last, int(float(cfg["search_seconds"]) * fps))
        if last <= first:
            first = 0
        indices = stratified_indices(first, last, int(cfg["frames"]), float(cfg["jitter"]), int(cfg["seed"]))
    samples = read_with_neighbors(video_path, indices, gap)
    if not samples:
        raise IOError("Không đọc được frame nào từ %s" % video_path)

    if cfg["method"] == "median":
        frames = [f for _, f, _ in samples]
        background = median_background(frames, len(frames))
        confidence = np.full(background.shape[:2], np.nan, dtype=np.float32)
        return background, confidence, {"method": "median", "frames": len(frames),
                                        "seconds": round(time.time() - t0, 2)}

    frames, fg_masks, n_boxes, motion_ratio = [], [], 0, []
    for idx, frame, nxt in samples:
        m = motion_mask(frame, nxt, float(cfg["motion_threshold"]), int(cfg["motion_dilate"]))
        motion_ratio.append(float(m.mean()))
        if detect_fn is not None:
            boxes = detect_fn(frame, idx) or []
            n_boxes += len(boxes)
            m |= boxes_mask(frame.shape, boxes, float(cfg["box_pad"]))
        frames.append(frame)
        fg_masks.append(m)
    n = len(frames)
    mk = float(cfg["min_keep"])
    keep = int(round(mk * n)) if mk < 1 else int(mk)
    keep = max(min(5, n), keep)
    gains = exposure_gains(frames, fg_masks) if cfg["exposure_compensation"] else None
    background, confidence = clean_frame_background(frames, fg_masks, gains, int(cfg["patch"]),
                                                    float(cfg["clean_threshold"]), keep, int(cfg["bin_width"]))
    low = float(cfg["low_confidence"])
    stats = {
        "method": "clean", "frames": n, "min_keep": keep, "detector": detect_fn is not None,
        "boxes": n_boxes, "span_s": [round(samples[0][0] / fps, 1), round(samples[-1][0] / fps, 1)],
        "foreground_ratio": round(float(np.mean([m.mean() for m in fg_masks])), 3),
        "motion_ratio": round(float(np.mean(motion_ratio)), 3),
        "gain_range": [round(float(gains.min()), 3), round(float(gains.max()), 3)] if gains is not None else None,
        "mean_confidence": round(float(confidence.mean()), 3),
        "low_confidence_ratio": round(float((confidence < low).mean()), 4),
        "seconds": round(time.time() - t0, 2),
    }
    log("      ảnh nền: %d frame (%.0f-%.0f s), giữ >= %d frame sạch/pixel, %s, tin cậy TB %.2f, %.1f%% pixel tin cậy thấp"
        % (n, stats["span_s"][0], stats["span_s"][1], keep,
           "chuyển động + %d box xe" % n_boxes if detect_fn is not None else "chỉ chuyển động",
           stats["mean_confidence"], 100 * stats["low_confidence_ratio"]))
    return background, confidence, stats


def confidence_image(background, confidence, low=0.5):
    """Ảnh kiểm tra: tô đỏ vùng tin cậy thấp (ít frame sạch), viền vàng quanh vùng < low."""
    out = background.astype(np.float32)
    if np.all(np.isnan(confidence)):
        return background.copy()
    bad = np.clip(1.0 - np.nan_to_num(confidence, nan=1.0), 0, 1)[..., None]
    red = np.zeros_like(out)
    red[..., 2] = 255
    out = out * (1 - 0.6 * bad) + red * 0.6 * bad
    out = np.clip(out, 0, 255).astype(np.uint8)
    contours, _ = cv2.findContours((np.nan_to_num(confidence, nan=1.0) < low).astype(np.uint8),
                                   cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[-2:]
    contours = [c for c in contours if cv2.contourArea(c) >= 30]   # bỏ đốm lẻ, chỉ viền vùng đáng kể
    cv2.drawContours(out, contours, -1, (0, 255, 255), 1)
    return out


def line_confidence(confidence, p1, p2, samples=50):
    """Độ tin cậy trung bình của ảnh nền dọc một đoạn thẳng (vd. vạch dừng)."""
    if confidence is None or np.all(np.isnan(confidence)):
        return None
    h, w = confidence.shape
    xs = np.clip(np.linspace(p1[0], p2[0], samples).round().astype(int), 0, w - 1)
    ys = np.clip(np.linspace(p1[1], p2[1], samples).round().astype(int), 0, h - 1)
    return round(float(np.mean(confidence[ys, xs])), 3)
