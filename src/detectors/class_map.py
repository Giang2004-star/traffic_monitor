"""Ánh xạ lớp COCO của YOLO sang 4 lớp của đề tài, lấy từ config detector.coco_to_class."""

DEFAULT_COCO_TO_CLASS = {3: "xe_may", 2: "o_to_con", 7: "xe_tai", 5: "xe_buyt"}


def load_class_map(cfg):
    """Trả về dict {id_coco (int): ten_lop}. Lớp COCO không có trong map sẽ bị bỏ."""
    raw = (cfg.get("detector") or {}).get("coco_to_class") or DEFAULT_COCO_TO_CLASS
    return {int(k): str(v) for k, v in raw.items()}


def map_class(coco_id, class_map):
    """Trả về tên lớp đề tài hoặc None nếu lớp này không dùng (xe đạp, người...)."""
    return class_map.get(int(coco_id))
