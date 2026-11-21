"""Dùng cảnh đã hiệu chỉnh khi chạy giám sát: đọc đèn mỗi frame và vẽ vùng lên video."""
import os

from src.scene.overlay import draw_scene
from src.scene.scene_io import load_scene, scene_path
from src.scene.traffic_light import LightReader


class SceneRuntime(object):
    """Nạp outputs/scene/<video>.json; nếu file được sửa trên web khi đang chạy thì tự nạp lại."""

    def __init__(self, cfg, source_name):
        self.cfg = cfg
        self.source_name = source_name
        self.path = scene_path(cfg, source_name)
        self._mtime = None
        self._frames = 0
        self.scene = None
        self.readers = {}
        self.states = {}
        self.reload()

    def reload(self):
        self._mtime = os.path.getmtime(self.path) if os.path.isfile(self.path) else None
        self.scene = load_scene(self.cfg, self.source_name)
        light_cfg = ((self.cfg.get("scene") or {}).get("traffic_light") or {})
        self.readers = {}
        if self.scene:
            for light in self.scene.get("lights", []) or []:
                self.readers[light["id"]] = LightReader(light["box"], light_cfg)

    def maybe_reload(self, every=30):
        """Kiểm tra file cảnh mỗi `every` frame, đổi thì nạp lại (trạng thái đèn đọc lại từ đầu)."""
        self._frames += 1
        if self._frames % every:
            return False
        mtime = os.path.getmtime(self.path) if os.path.isfile(self.path) else None
        if mtime != self._mtime:
            self.reload()
            return True
        return False

    @property
    def loaded(self):
        return self.scene is not None

    @property
    def main_light_state(self):
        if not self.scene or self.scene.get("main_light") is None:
            return None
        return self.states.get(self.scene["main_light"], "unknown")

    @property
    def main_light_raw(self):
        """Màu đọc được ở frame hiện tại (chưa lọc ổn định) của đèn chính."""
        if not self.scene or self.scene.get("main_light") is None:
            return None
        reader = self.readers.get(self.scene["main_light"])
        return reader.raw if reader is not None else None

    def update(self, frame):
        """Đọc trạng thái mọi đèn (toạ độ ô đèn theo độ phân giải lúc hiệu chỉnh)."""
        if not self.scene:
            return {}
        sx = frame.shape[1] / float(self.scene.get("width") or frame.shape[1])
        sy = frame.shape[0] / float(self.scene.get("height") or frame.shape[0])
        for light_id, reader in self.readers.items():
            if abs(sx - 1) > 1e-3 or abs(sy - 1) > 1e-3:
                box = [b * (sx if i % 2 == 0 else sy) for i, b in enumerate(
                    next(l["box"] for l in self.scene["lights"] if l["id"] == light_id))]
                reader.box = [int(v) for v in box]
            self.states[light_id] = reader.read(frame)
        return self.states

    def draw(self, image):
        return draw_scene(image, self.scene, self.states)

    def status(self):
        if not self.scene:
            return {"loaded": False}
        return {"loaded": True, "source": self.scene.get("source"), "main_light": self.scene.get("main_light"),
                "main_state": self.main_light_state, "states": {str(k): v for k, v in self.states.items()},
                "n_lanes": len(self.scene.get("lanes", []) or []),
                "n_sidewalks": len(self.scene.get("sidewalks", []) or []),
                "has_stop_line": bool(self.scene.get("stop_line"))}
