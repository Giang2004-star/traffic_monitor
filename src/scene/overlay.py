"""Vẽ cảnh lên ảnh: vạch dừng, vùng chờ, vùng đè vạch, làn, vỉa hè, đèn (màu theo trạng thái)."""
import cv2
import numpy as np

# Màu BGR
ZONE_COLORS = {"waiting": (0, 215, 255), "overlap": (0, 120, 255), "sidewalk": (60, 60, 230),
               "lane": (255, 200, 0), "stop": (255, 255, 255)}
LIGHT_COLORS = {"red": (0, 0, 255), "yellow": (0, 220, 255), "green": (0, 220, 0),
                "off": (128, 128, 128), "unknown": (200, 200, 200)}


def _poly(points):
    return np.asarray(points, dtype=np.float32).round().astype(np.int32).reshape(-1, 1, 2)


def draw_scene(image, scene, light_states=None, alpha=0.25, show_lanes=True):
    if not scene:
        return image
    sx = image.shape[1] / float(scene.get("width") or image.shape[1])
    sy = image.shape[0] / float(scene.get("height") or image.shape[0])

    def scale(points):
        return [[p[0] * sx, p[1] * sy] for p in points]

    thickness = max(1, int(round(image.shape[1] / 900.0)))
    fill = image.copy()
    for sw in scene.get("sidewalks", []) or []:
        cv2.fillPoly(fill, [_poly(scale(sw["polygon"]))], ZONE_COLORS["sidewalk"])
    if scene.get("waiting_zone"):
        cv2.fillPoly(fill, [_poly(scale(scene["waiting_zone"]))], ZONE_COLORS["waiting"])
    if scene.get("overlap_zone"):
        cv2.fillPoly(fill, [_poly(scale(scene["overlap_zone"]))], ZONE_COLORS["overlap"])
    cv2.addWeighted(fill, alpha, image, 1 - alpha, 0, dst=image)

    if show_lanes:
        for lane in scene.get("lanes", []) or []:
            pts = _poly(scale([lane["p1"], lane["p2"]]))
            cv2.polylines(image, [pts], False, ZONE_COLORS["lane"], thickness, cv2.LINE_AA)
    sl = scene.get("stop_line")
    if sl:
        pts = _poly(scale([sl["p1"], sl["p2"]]))
        cv2.polylines(image, [pts], False, (0, 0, 0), thickness + 2, cv2.LINE_AA)
        cv2.polylines(image, [pts], False, ZONE_COLORS["stop"], thickness, cv2.LINE_AA)
    main_id = scene.get("main_light")
    for light in scene.get("lights", []) or []:
        state = (light_states or {}).get(light["id"], "unknown")
        x1, y1, x2, y2 = light["box"]
        p1 = (int(x1 * sx), int(y1 * sy))
        p2 = (int(x2 * sx), int(y2 * sy))
        width = thickness + (1 if light["id"] == main_id else 0)
        cv2.rectangle(image, p1, p2, LIGHT_COLORS.get(state, (255, 255, 255)), width)
        if light["id"] == main_id:
            cv2.putText(image, "DEN CHINH", (p1[0], max(p1[1] - 4, 10)), cv2.FONT_HERSHEY_SIMPLEX,
                        max(0.35, image.shape[1] / 2600.0), LIGHT_COLORS.get(state, (255, 255, 255)), 1, cv2.LINE_AA)
    return image
