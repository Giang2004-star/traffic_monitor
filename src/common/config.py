"""Đọc file config YAML và chuẩn hóa đường dẫn.

Mọi module khác chỉ lấy đường dẫn qua config, không hard-code.
"""
import os

import yaml

# Thư mục gốc project = traffic_monitor/ (src/common/config.py -> lên 3 cấp)
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DEFAULT_CONFIG = os.path.join(PROJECT_ROOT, "config", "default.yaml")


def resolve_path(path):
    """Mở rộng "~" và đổi đường dẫn tương đối thành tuyệt đối (tính từ PROJECT_ROOT)."""
    if path is None or str(path).strip() == "":
        return path
    path = os.path.expanduser(str(path))
    if not os.path.isabs(path):
        path = os.path.join(PROJECT_ROOT, path)
    return os.path.normpath(path)


def _resolve_dirs(node):
    """Đi qua toàn bộ config, key nào kết thúc bằng "_dir" thì chuẩn hóa đường dẫn."""
    if isinstance(node, dict):
        for key, value in node.items():
            if isinstance(value, (dict, list)):
                _resolve_dirs(value)
            elif isinstance(key, str) and key.endswith("_dir") and isinstance(value, str):
                node[key] = resolve_path(value)
    elif isinstance(node, list):
        for item in node:
            _resolve_dirs(item)


def load_config(path=None):
    """Đọc config, trả về dict đã chuẩn hóa đường dẫn."""
    path = path or DEFAULT_CONFIG
    if not os.path.isfile(path):
        raise FileNotFoundError("Không tìm thấy file config: %s" % path)
    with open(path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}

    # Đường dẫn trong mục paths và mọi key *_dir
    _resolve_dirs(cfg)

    # Đường dẫn model (engine / weights)
    for model_cfg in (cfg.get("models") or {}).values():
        if isinstance(model_cfg, dict):
            for key in ("engine", "weights"):
                if model_cfg.get(key):
                    model_cfg[key] = resolve_path(model_cfg[key])

    cfg["_config_path"] = os.path.abspath(path)
    cfg["_project_root"] = PROJECT_ROOT
    return cfg


def get(cfg, dotted_key, default=None):
    """Lấy giá trị lồng nhau, ví dụ get(cfg, "web.port", 8080)."""
    node = cfg
    for part in dotted_key.split("."):
        if not isinstance(node, dict) or part not in node:
            return default
        node = node[part]
    return node


def ensure_dirs(cfg):
    """Tạo các thư mục dữ liệu/kết quả nếu chưa có. Trả về danh sách thư mục đã tạo."""
    created = []
    for key in ("videos_dir", "ground_truth_dir", "output_dir", "logs_dir", "snapshots_dir"):
        folder = get(cfg, "paths." + key)
        if folder and not os.path.isdir(folder):
            os.makedirs(folder, exist_ok=True)
            created.append(folder)
    return created
