"""Đọc / ghi file cảnh outputs/scene/<ten_video>.json và ảnh nền đi kèm.

Cấu trúc JSON (toạ độ pixel theo độ phân giải gốc của video):
{
  "video": "video_moi.mp4", "width": 886, "height": 390, "source": "auto" | "edited",
  "approach_side": 1,                          # phía xe đi tới theo pháp tuyến vạch dừng
  "stop_line": {"p1": [x, y], "p2": [x, y], "thickness": 6.0, ...},
  "waiting_zone": [[x, y], ...], "overlap_zone": [[x, y], ...],
  "lanes": [{"p1": [x, y], "p2": [x, y], "type": "solid" | "dashed"}, ...],
  "sidewalks": [{"side": "left", "polygon": [[x, y], ...]}, ...],
  "lights": [{"id": 0, "box": [x1, y1, x2, y2], "score": ...}, ...], "main_light": 0,
  "notes": ["cảnh báo..."]
}
"""
import json
import os
import time

from src.common import config as config_mod


def scene_dir(cfg):
    return config_mod.get(cfg, "scene.scene_dir") or os.path.join(config_mod.get(cfg, "paths.output_dir"), "scene")


def scene_stem(video_name):
    return os.path.splitext(os.path.basename(video_name))[0]


def scene_path(cfg, video_name):
    return os.path.join(scene_dir(cfg), scene_stem(video_name) + ".json")


def debug_dir(cfg, video_name):
    return os.path.join(scene_dir(cfg), scene_stem(video_name))


def background_path(cfg, video_name):
    return os.path.join(debug_dir(cfg, video_name), "background.jpg")


def load_scene(cfg, video_name):
    path = scene_path(cfg, video_name)
    if not os.path.isfile(path):
        return None
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def validate_scene(scene):
    """Kiểm tra tối thiểu trước khi lưu (dữ liệu từ web). Trả về list lỗi."""
    errors = []
    if not isinstance(scene, dict):
        return ["Dữ liệu cảnh phải là object JSON"]
    for key in ("width", "height"):
        if not isinstance(scene.get(key), (int, float)) or scene.get(key) <= 0:
            errors.append("Thiếu %s" % key)
    sl = scene.get("stop_line")
    if sl is not None and not (isinstance(sl, dict) and len(sl.get("p1", [])) == 2 and len(sl.get("p2", [])) == 2):
        errors.append("stop_line phải có p1, p2")
    for key in ("waiting_zone", "overlap_zone"):
        poly = scene.get(key)
        if poly is not None and (not isinstance(poly, list) or (poly and len(poly) < 3)):
            errors.append("%s phải là đa giác >= 3 điểm" % key)
    for sw in scene.get("sidewalks", []) or []:
        if len(sw.get("polygon", [])) < 3:
            errors.append("vỉa hè phải là đa giác >= 3 điểm")
    for light in scene.get("lights", []) or []:
        if len(light.get("box", [])) != 4:
            errors.append("ô đèn phải có 4 số [x1, y1, x2, y2]")
    return errors


def save_scene(cfg, video_name, scene, source=None):
    os.makedirs(scene_dir(cfg), exist_ok=True)
    scene = dict(scene)
    if source:
        scene["source"] = source
    scene["updated_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
    path = scene_path(cfg, video_name)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(scene, f, ensure_ascii=False, indent=2)
    os.replace(tmp, path)
    return path
