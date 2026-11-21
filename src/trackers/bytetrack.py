"""ByteTrack viết gọn (theo bài báo ByteTrack, Zhang et al. 2022), không cần gói 'lap'.

Ý tưởng chính:
  1. Dự đoán vị trí mọi track bằng Kalman filter (trạng thái cx, cy, tỉ lệ a=w/h, h và vận tốc).
  2. Ghép box ĐỘ TIN CẬY CAO với các track (chi phí = 1 - IoU, có nhân điểm detect).
  3. Track còn lại được ghép tiếp với box ĐỘ TIN CẬY THẤP (thường là xe bị che một phần),
     đây là điểm khác biệt của ByteTrack so với SORT: không bỏ phí box điểm thấp.
  4. Box cao điểm chưa ghép được và đủ new_track_thresh thì tạo track mới
     (track mới phải ghép thành công ở frame kế tiếp mới được hiển thị).
  5. Track mất dấu được giữ track_buffer frame để nối lại khi xe xuất hiện lại.
Ghép cặp dùng thuật toán Hungarian của scipy (linear_sum_assignment).
"""
import numpy as np
from scipy.optimize import linear_sum_assignment

from src.trackers.base import BaseTracker, Track


# ----------------------------------------------------------------------------
# Kalman filter cho box dạng (cx, cy, a, h)
# ----------------------------------------------------------------------------
class KalmanFilterXYAH(object):
    def __init__(self):
        ndim, dt = 4, 1.0
        self.motion_mat = np.eye(2 * ndim)
        for i in range(ndim):
            self.motion_mat[i, ndim + i] = dt
        self.update_mat = np.eye(ndim, 2 * ndim)
        # Độ lệch chuẩn nhiễu tỉ lệ với chiều cao box (giống DeepSORT/ByteTrack gốc)
        self.std_pos = 1.0 / 20
        self.std_vel = 1.0 / 160

    def initiate(self, xyah):
        mean = np.r_[xyah, np.zeros(4)]
        h = xyah[3]
        std = [2 * self.std_pos * h, 2 * self.std_pos * h, 1e-2, 2 * self.std_pos * h,
               10 * self.std_vel * h, 10 * self.std_vel * h, 1e-5, 10 * self.std_vel * h]
        return mean, np.diag(np.square(std))

    def predict(self, mean, cov):
        h = mean[3]
        std = [self.std_pos * h, self.std_pos * h, 1e-2, self.std_pos * h,
               self.std_vel * h, self.std_vel * h, 1e-5, self.std_vel * h]
        motion_cov = np.diag(np.square(std))
        mean = self.motion_mat.dot(mean)
        cov = self.motion_mat.dot(cov).dot(self.motion_mat.T) + motion_cov
        return mean, cov

    def update(self, mean, cov, xyah):
        h = mean[3]
        std = [self.std_pos * h, self.std_pos * h, 1e-1, self.std_pos * h]
        innov_cov = np.diag(np.square(std))
        proj_mean = self.update_mat.dot(mean)
        proj_cov = self.update_mat.dot(cov).dot(self.update_mat.T) + innov_cov
        gain = np.linalg.solve(proj_cov, (cov.dot(self.update_mat.T)).T).T
        mean = mean + (np.asarray(xyah) - proj_mean).dot(gain.T)
        cov = cov - gain.dot(proj_cov).dot(gain.T)
        return mean, cov


def xyxy_to_xyah(box):
    x1, y1, x2, y2 = box
    w, h = x2 - x1, max(y2 - y1, 1e-6)
    return np.array([x1 + w / 2.0, y1 + h / 2.0, w / h, h])


def xyah_to_xyxy(xyah):
    cx, cy, a, h = xyah[:4]
    w = a * h
    return np.array([cx - w / 2.0, cy - h / 2.0, cx + w / 2.0, cy + h / 2.0])


def iou_matrix(boxes_a, boxes_b):
    """IoU giữa hai tập box xyxy, trả về ma trận (len(a), len(b))."""
    a = np.asarray(boxes_a, dtype=float).reshape(-1, 4)
    b = np.asarray(boxes_b, dtype=float).reshape(-1, 4)
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / np.maximum(area_a[:, None] + area_b[None, :] - inter, 1e-9)


def linear_assignment(cost, thresh):
    """Hungarian trên ma trận chi phí, chỉ giữ cặp có chi phí <= thresh.
    Trả về (các cặp (i, j), hàng chưa ghép, cột chưa ghép)."""
    if cost.size == 0:
        return [], list(range(cost.shape[0])), list(range(cost.shape[1]))
    rows, cols = linear_sum_assignment(cost)
    matches = [(r, c) for r, c in zip(rows, cols) if cost[r, c] <= thresh]
    matched_r = {r for r, _ in matches}
    matched_c = {c for _, c in matches}
    unmatched_r = [r for r in range(cost.shape[0]) if r not in matched_r]
    unmatched_c = [c for c in range(cost.shape[1]) if c not in matched_c]
    return matches, unmatched_r, unmatched_c


# ----------------------------------------------------------------------------
# Một track
# ----------------------------------------------------------------------------
TRACKED, LOST, REMOVED = 0, 1, 2


class STrack(object):
    def __init__(self, box, score, class_name):
        self.box = np.asarray(box, dtype=float)  # xyxy của detection gần nhất
        self.score = score
        self.class_votes = {class_name: score}
        self.mean = None
        self.cov = None
        self.track_id = 0
        self.state = TRACKED
        self.is_activated = False
        self.start_frame = 0
        self.frame_id = 0
        self.length = 0

    @property
    def class_name(self):
        # Lớp của track = lớp được "bầu" nhiều nhất (cộng điểm detect qua các frame)
        return max(self.class_votes.items(), key=lambda kv: kv[1])[0]

    def predicted_box(self):
        return xyah_to_xyxy(self.mean) if self.mean is not None else self.box

    def activate(self, kf, track_id, frame_id):
        self.track_id = track_id
        self.mean, self.cov = kf.initiate(xyxy_to_xyah(self.box))
        self.state = TRACKED
        self.is_activated = frame_id == 1  # frame đầu tiên thì hiện luôn
        self.start_frame = self.frame_id = frame_id
        self.length = 0

    def update(self, kf, det, frame_id):
        box, score, class_name = det
        self.mean, self.cov = kf.update(self.mean, self.cov, xyxy_to_xyah(box))
        self.box = np.asarray(box, dtype=float)
        self.score = score
        self.class_votes[class_name] = self.class_votes.get(class_name, 0.0) + score
        self.state = TRACKED
        self.is_activated = True
        self.frame_id = frame_id
        self.length += 1


class ByteTracker(BaseTracker):
    name = "bytetrack"

    def __init__(self, cfg, fps=30.0):
        super(ByteTracker, self).__init__(cfg)
        p = ((cfg.get("tracker") or {}).get("bytetrack") or {})
        self.high_thresh = float(p.get("track_high_thresh", 0.5))
        self.low_thresh = float(p.get("track_low_thresh", 0.1))
        self.new_track_thresh = float(p.get("new_track_thresh", 0.6))
        self.match_thresh = float(p.get("match_thresh", 0.8))
        self.max_time_lost = int(float(p.get("track_buffer", 30)) * float(fps) / 30.0)
        self.kf = KalmanFilterXYAH()
        self.reset()

    @property
    def detector_conf(self):
        """ByteTrack cần cả box điểm thấp, nên detector phải chạy với ngưỡng = track_low_thresh."""
        return self.low_thresh

    def reset(self):
        self.tracked, self.lost = [], []
        self.frame_id = 0
        self._next_id = 0

    def _new_id(self):
        self._next_id += 1
        return self._next_id

    # ------------------------------------------------------------------
    def update(self, detections, frame=None):
        self.frame_id += 1
        dets = [(d.xyxy(), d.confidence, d.class_name) for d in detections if d.confidence >= self.low_thresh]
        high = [d for d in dets if d[1] >= self.high_thresh]
        low = [d for d in dets if d[1] < self.high_thresh]

        unconfirmed = [t for t in self.tracked if not t.is_activated]
        confirmed = [t for t in self.tracked if t.is_activated]
        pool = confirmed + self.lost
        for t in pool:
            t.mean, t.cov = self.kf.predict(t.mean, t.cov)

        activated, refound, lost_now, removed = [], [], [], []

        # Bước 1: track (đang theo + mất dấu) <-> box điểm cao, chi phí có nhân điểm detect
        cost = self._cost(pool, high, fuse_score=True)
        matches, u_track, u_high = linear_assignment(cost, self.match_thresh)
        for ti, di in matches:
            track = pool[ti]
            was_lost = track.state == LOST
            track.update(self.kf, high[di], self.frame_id)
            (refound if was_lost else activated).append(track)

        # Bước 2: track đang theo còn lại <-> box điểm thấp (IoU thuần, ngưỡng 0.5)
        remain = [pool[i] for i in u_track if pool[i].state == TRACKED]
        cost = self._cost(remain, low, fuse_score=False)
        matches, u_remain, _ = linear_assignment(cost, 0.5)
        for ti, di in matches:
            remain[ti].update(self.kf, low[di], self.frame_id)
            activated.append(remain[ti])
        for i in u_remain:
            remain[i].state = LOST
            lost_now.append(remain[i])

        # Bước 3: track mới chưa xác nhận <-> box điểm cao còn lại
        high_left = [high[i] for i in u_high]
        cost = self._cost(unconfirmed, high_left, fuse_score=True)
        matches, u_unconf, u_high2 = linear_assignment(cost, 0.7)
        for ti, di in matches:
            unconfirmed[ti].update(self.kf, high_left[di], self.frame_id)
            activated.append(unconfirmed[ti])
        for i in u_unconf:
            unconfirmed[i].state = REMOVED
            removed.append(unconfirmed[i])

        # Bước 4: tạo track mới từ box điểm cao chưa ghép
        for i in u_high2:
            box, score, cls = high_left[i]
            if score < self.new_track_thresh:
                continue
            track = STrack(box, score, cls)
            track.activate(self.kf, self._new_id(), self.frame_id)
            activated.append(track)

        # Bước 5: bỏ track mất dấu quá lâu
        for t in self.lost:
            if t.state == LOST and self.frame_id - t.frame_id > self.max_time_lost:
                t.state = REMOVED
                removed.append(t)

        # Gộp danh sách
        self.tracked = [t for t in self.tracked if t.state == TRACKED]
        self.tracked = _join(self.tracked, activated + refound)
        self.lost = [t for t in self.lost if t.state == LOST and t not in self.tracked]
        self.lost = _join(self.lost, lost_now)
        self.lost = [t for t in self.lost if t.state == LOST and all(t is not x for x in self.tracked)]
        self.tracked, self.lost = _remove_duplicates(self.tracked, self.lost)
        self.removed_ids = [t.track_id for t in removed if t.track_id]

        out = []
        for t in self.tracked:
            if not t.is_activated:
                continue
            x1, y1, x2, y2 = t.box  # box của detection vừa ghép (bám sát xe hơn box dự đoán)
            out.append(Track(track_id=t.track_id, x1=float(x1), y1=float(y1), x2=float(x2), y2=float(y2),
                             class_name=t.class_name, confidence=float(t.score),
                             age=self.frame_id - t.start_frame + 1))
        return out

    def _cost(self, tracks, dets, fuse_score):
        if not tracks or not dets:
            return np.zeros((len(tracks), len(dets)))
        ious = iou_matrix([t.predicted_box() for t in tracks], [d[0] for d in dets])
        if fuse_score:
            scores = np.array([d[1] for d in dets])
            ious = ious * scores[None, :]
        return 1.0 - ious


def _join(list_a, list_b):
    seen = {id(t) for t in list_a}
    out = list(list_a)
    for t in list_b:
        if id(t) not in seen:
            out.append(t)
            seen.add(id(t))
    return out


def _remove_duplicates(tracked, lost):
    """Track đang theo và track mất dấu trùng nhau (IoU > 0.85): bỏ track ngắn hơn."""
    if not tracked or not lost:
        return tracked, lost
    ious = iou_matrix([t.predicted_box() for t in tracked], [t.predicted_box() for t in lost])
    drop_t, drop_l = set(), set()
    for i, j in zip(*np.where(ious > 0.85)):
        if tracked[i].frame_id - tracked[i].start_frame > lost[j].frame_id - lost[j].start_frame:
            drop_l.add(j)
        else:
            drop_t.add(i)
    return ([t for i, t in enumerate(tracked) if i not in drop_t],
            [t for j, t in enumerate(lost) if j not in drop_l])
