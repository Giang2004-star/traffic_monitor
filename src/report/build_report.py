"""Tổng hợp số liệu cho báo cáo: ./run.sh report [--videos video_moi.mp4] [--skip-compare]

Chạy lần lượt cho mọi video trong paths.videos_dir (hoặc --videos):
  1. probe: độ phân giải, fps, thời lượng, codec
  2. trạng thái cảnh đã hiệu chỉnh: vạch dừng (cách tìm, độ dày), làn, vỉa hè, đèn
  3. process với cặp detector + tracker đang dùng (detector.active / tracker.active):
     FPS pipeline, thời gian từng phần, số vi phạm từng loại, thống kê track
  4. compare 2 detector x 2 tracker trên report.compare_frames frame đầu
Sau đó đọc kết quả eval mới nhất (latest_eval.json, KHÔNG chạy lại eval) và thông tin môi trường.
Ghi ra report.report_dir/report_<thời điểm>.md (+ .json số liệu thô).

Số liệu trong file .md đều lấy từ lần chạy này hoặc từ file kết quả có sẵn; chỗ nào không có
dữ liệu thì ghi "chưa có" chứ không điền số.
"""
import argparse
import importlib
import json
import os
import platform
import sys
import time

from src.common import config as config_mod
from src.common.video_source import list_videos, probe_video
from src.scene import scene_io

NA = "chưa có"


# ---------------------------------------------------------------- thu thập
def env_info():
    """Thông tin môi trường; thư viện nào không import được thì ghi lỗi chứ không dừng."""
    info = {"python": platform.python_version(), "machine": platform.machine(),
            "openblas_threads": os.environ.get("OPENBLAS_NUM_THREADS", "(mặc định)")}
    try:
        with open("/etc/nv_tegra_release") as f:
            info["l4t"] = f.readline().strip().lstrip("# ")
    except OSError:
        info["l4t"] = "không phải Jetson (không có /etc/nv_tegra_release)"
    try:
        with open("/proc/device-tree/model") as f:
            info["board"] = f.read().strip("\x00\n ")
    except OSError:
        info["board"] = ""
    libs = {}
    for mod, attr in (("numpy", "__version__"), ("cv2", "__version__"), ("torch", "__version__"),
                      ("torchvision", "__version__"), ("ultralytics", "__version__"),
                      ("tensorrt", "__version__"), ("scipy", "__version__"), ("flask", "__version__"),
                      ("deep_sort_realtime", None)):
        try:
            m = importlib.import_module(mod)
            libs[mod] = getattr(m, attr, "có") if attr else "có"
        except Exception as exc:  # thiếu thư viện cũng không làm hỏng báo cáo
            libs[mod] = "lỗi: %s" % type(exc).__name__
    info["libs"] = libs
    try:
        import torch
        info["cuda"] = bool(torch.cuda.is_available())
        if info["cuda"]:
            info["gpu"] = torch.cuda.get_device_name(0)
            info["cuda_version"] = torch.version.cuda
    except Exception:
        info["cuda"] = False
    return info


def scene_info(cfg, video_name):
    scene = scene_io.load_scene(cfg, video_name)
    if not scene:
        return None
    sl = scene.get("stop_line") or {}
    lights = scene.get("lights") or []
    return {
        "stop_line": bool(sl),
        "stop_mode": sl.get("mode", ""),
        "stop_thickness": sl.get("thickness"),
        "approach_side": scene.get("approach_side"),
        "lanes": len(scene.get("lanes") or []),
        "sidewalks": len(scene.get("sidewalks") or []),
        "lights": len(lights),
        "main_light": scene.get("main_light"),
        "source": scene.get("source", ""),          # auto = tự động, edited = đã sửa trên web
        "updated_at": scene.get("updated_at", ""),
        "crossings": (scene.get("stats") or {}).get("stop_line_crossings"),
    }


def short_path(cfg, path):
    """Đường dẫn tương đối theo thư mục project nếu nằm trong đó, ngược lại giữ nguyên."""
    root = os.path.abspath(cfg.get("_project_root", "."))
    path = os.path.abspath(path)
    return os.path.relpath(path, root) if path.startswith(root + os.sep) else path


def latest_result(cfg, kind, filename):
    """Đọc latest_<kind>.json -> nội dung <run_dir>/<filename>, hoặc (None, None)."""
    results_dir = config_mod.get(cfg, "evaluation.results_dir")
    pointer = os.path.join(results_dir, "latest_%s.json" % kind)
    try:
        with open(pointer) as f:
            run_dir = os.path.join(results_dir, json.load(f)["run_dir"])
        with open(os.path.join(run_dir, filename), encoding="utf-8") as f:
            return json.load(f), run_dir
    except (OSError, ValueError, KeyError):
        return None, None


# ---------------------------------------------------------------- markdown
def fmt(v, pattern="%.3f"):
    if v is None or v == "":
        return "-"
    if isinstance(v, (int, float)):
        return pattern % v
    return str(v)


def table(headers, rows):
    out = ["| " + " | ".join(headers) + " |", "|" + "|".join("---" for _ in headers) + "|"]
    for r in rows:
        out.append("| " + " | ".join(str(c) for c in r) + " |")
    return out


def render_markdown(data, cfg):
    L = []
    min_gt = int(config_mod.get(cfg, "report.min_gt_per_class", 30))
    L += ["# Báo cáo traffic_monitor v%s" % data["version"], "",
          "Tạo lúc %s bằng `./run.sh report`. Mọi số dưới đây lấy từ lần chạy này hoặc từ file kết quả có sẵn "
          "(ghi rõ nguồn); ô \"-\" là không có dữ liệu." % data["created"], ""]

    e = data["env"]
    L += ["## 1. Môi trường", ""]
    L += table(["Mục", "Giá trị"], [
        ["Thiết bị", e.get("board") or "-"], ["L4T", e.get("l4t", "-")],
        ["GPU", "%s (CUDA %s)" % (e.get("gpu"), e.get("cuda_version")) if e.get("cuda") else "không dùng được CUDA"],
        ["Python", e["python"]], ["OPENBLAS_NUM_THREADS", e["openblas_threads"]],
    ] + [[k, v] for k, v in e["libs"].items()])
    L.append("")

    L += ["## 2. Video và cảnh", ""]
    rows = []
    for v in data["videos"]:
        p = v["probe"]
        rows.append([v["name"], "%sx%s" % (p.get("width"), p.get("height")), fmt(p.get("fps"), "%.1f"),
                     fmt(p.get("duration_s"), "%.0f s"), p.get("codec", "-"),
                     "có" if p.get("read_first") else "KHÔNG"])
    L += table(["Video", "Độ phân giải", "FPS", "Thời lượng", "Codec", "Đọc được"], rows) + [""]
    rows = []
    for v in data["videos"]:
        s = v["scene"]
        if not s:
            rows.append([v["name"], "chưa hiệu chỉnh", "-", "-", "-", "-", "-", "-"])
            continue
        rows.append([v["name"], ("có (%s)" % (s["stop_mode"] or "?")) if s["stop_line"] else "không",
                     fmt(s["stop_thickness"], "%.1f px"), fmt(s["crossings"], "%d"), s["lanes"], s["sidewalks"],
                     "%d (chính: %s)" % (s["lights"], "-" if s["main_light"] is None else s["main_light"]),
                     "%s %s" % ("sửa tay" if s["source"] == "edited" else "tự động", s["updated_at"])])
    L += table(["Video", "Vạch dừng (cách tìm)", "Độ dày vạch", "Xe qua vạch lúc hiệu chỉnh", "Vạch làn", "Vỉa hè",
                "Ô đèn", "Nguồn cảnh"], rows)
    L += ["", "Cách tìm vạch dừng: `pair` = hai mép sơn, `single_edge` = vạch mảnh chỉ thấy một mép, "
          "`manual` = giữ vạch kẻ tay (`--keep-stop-line`).", ""]

    L += ["## 3. Đánh giá detector với ground truth", ""]
    ev = data.get("eval")
    if not ev:
        L += ["Chưa có kết quả eval (chạy `./run.sh gt-import <zip>` rồi `./run.sh eval`).", ""]
    else:
        L += ["Nguồn: `%s` (tạo %s). %d ảnh, %d box GT, bỏ qua %d box nhỏ hơn %s px. "
              "Precision/Recall/F1 tính ở conf %.2f; mAP tính ở conf %s." % (
                  ev["run_dir"], ev["created"], ev["n_images"], ev["n_gt"], ev["n_ignored"],
                  ev["min_box_size"], ev["op_conf"], ev["eval_conf"]), ""]
        rows = []
        for name, res in ev["detectors"].items():
            o = res["overall"]
            t = res.get("timing") or {}
            rows.append([name, fmt(o["map50"]), fmt(o["map50_95"]), fmt(o["precision"]), fmt(o["recall"]),
                         fmt(o["f1"]), o["tp"], o["fp"], o["fn"], fmt(t.get("detect_ms_mean"), "%.1f")])
        L += table(["Detector", "mAP50", "mAP50-95", "P", "R", "F1", "TP", "FP", "FN", "ms/ảnh"], rows) + [""]
        rows, few = [], set()
        for name, res in ev["detectors"].items():
            for c in res["per_class"]:
                flag = ""
                if c["n_gt"] < min_gt:
                    flag = " *"
                    few.add(c["class"])
                rows.append([name, c["class"] + flag, c["n_gt"], fmt(c["precision"]), fmt(c["recall"]),
                             fmt(c["ap50"]), fmt(c["ap50_95"])])
        L += table(["Detector", "Lớp", "GT", "P", "R", "AP50", "AP50-95"], rows)
        if few:
            L += ["", "\\* Lớp có dưới %d box GT (%s): AP dao động mạnh chỉ vì vài box, không nên dùng để kết luận." % (
                min_gt, ", ".join(sorted(few)))]
        L += ["", "Biểu đồ PR, ma trận nhầm lẫn, ảnh lỗi: xem thư mục trên hoặc tab Đánh giá và so sánh trên web.", ""]

    L += ["## 4. So sánh detector x tracker (cùng frame, cùng detection)", ""]
    any_cmp = False
    for v in data["videos"]:
        c = v.get("compare")
        if not c:
            continue
        any_cmp = True
        L += ["**%s** - %d frame đầu, thư mục `%s`" % (v["name"], c["rows"][0]["frames"], c.get("run_dir", "")), ""]
        rows = [[r["detector"], r["tracker"], r["backend"], fmt(r["detect_ms_mean"], "%.1f"), fmt(r["track_ms_mean"], "%.1f"),
                 fmt(r["fps_pipeline"], "%.1f"), r["unique_ids"], r["short_tracks"],
                 fmt(r["short_ratio"] * 100, "%.0f%%"), fmt(r["mean_length"], "%.1f")] for r in c["rows"]]
        L += table(["Detector", "Tracker", "Backend", "Detect ms", "Track ms", "FPS", "Số ID", "Track ngắn",
                    "% ngắn", "Độ dài TB"], rows) + [""]
    if not any_cmp:
        L += ["Không chạy so sánh (`--skip-compare`) hoặc so sánh lỗi.", ""]
    L += ["FPS ở đây = 1000 / (ms detect + ms track), chưa gồm đọc video, vẽ, mã hóa JPEG. "
          "Không có GT tracking nên số ID / track ngắn chỉ là chỉ số gián tiếp: ít ID hơn chưa chắc tốt hơn.", ""]

    L += ["## 5. Chạy trọn video với cặp đang dùng", ""]
    rows = []
    for v in data["videos"]:
        p = v.get("process")
        if not p:
            rows.append([v["name"], "-", "-", "-", "-", "-", "-", "-", v.get("process_error", "không chạy")])
            continue
        st = p["stage_ms"]
        vc = p["violations"]
        vio = ("đỏ %d / đè vạch %d / vỉa hè %d" % (vc.get("vuot_den_do", 0), vc.get("de_vach", 0), vc.get("len_via_he", 0))
               if p["has_scene"] else "không (chưa hiệu chỉnh)")
        rows.append([v["name"], "%s + %s" % (p["detector"], p["tracker"]), p["frames"], fmt(p["fps_pipeline"], "%.1f"),
                     fmt(p["fps_wall"], "%.1f"), "%.1f / %.1f / %.1f / %.1f" % (st["detect"], st["track"], st["scene"], st["draw"]),
                     p["track"]["unique_ids"], vio, ""])
    L += table(["Video", "Cặp", "Frame", "FPS pipeline", "FPS thực tế", "ms detect/track/cảnh/vẽ", "Số ID",
                "Vi phạm", "Ghi chú"], rows)
    L += ["", "FPS thực tế gồm cả đọc + giải mã video. Trên web còn thêm mã hóa JPEG cho stream MJPEG nên FPS hiển thị "
          "thấp hơn một chút.", ""]
    for v in data["videos"]:
        if (v.get("process") or {}).get("evidence_dir"):
            L.append("- Bằng chứng + CSV vi phạm của %s: `%s`" % (v["name"], short_path(cfg, v["process"]["evidence_dir"])))
    L.append("")

    L += ["## 6. Giả định và hạn chế (tự sinh, sửa lại trước khi đưa vào báo cáo)", ""]
    L += ["- Model YOLO dùng trọng số COCO, ánh xạ motorcycle/car/truck/bus sang 4 lớp; không huấn luyện lại.",
          "- Vượt đèn đỏ = xe ở phía trước vạch trong lúc đèn đỏ rồi đi qua hết vạch khi đèn vẫn đỏ; bỏ qua đèn vàng.",
          "- Trạng thái đèn đọc bằng màu HSV ở ô đèn cố định; cảnh quay khác góc phải hiệu chỉnh lại.",
          "- Đánh giá tracker không có ground truth ID, chỉ dùng số ID, track ngắn, độ dài track.",
          "- Ground truth được gán nhãn sơ bộ bằng yolo11s rồi sửa tay trên Roboflow; số box mỗi lớp lệch nhiều."]
    L.append("")
    return "\n".join(L)


# ---------------------------------------------------------------- chạy
def build_report(cfg, videos=None, skip_compare=False, skip_process=False, compare_frames=None,
                 process_max_frames=None, log=print, detector_factory=None):
    """detector_factory(name) -> detector: thay detector thật khi kiểm thử."""
    from src.evaluation.compare import run_compare
    from src.pipeline.process import run_process

    rcfg = cfg.get("report") or {}
    compare_frames = int(compare_frames if compare_frames is not None else rcfg.get("compare_frames", 900))
    process_max_frames = int(process_max_frames if process_max_frames is not None else rcfg.get("process_max_frames", 0))
    videos_dir = config_mod.get(cfg, "paths.videos_dir")
    if videos:
        paths = [v if os.path.isabs(v) else os.path.join(videos_dir, v) for v in videos]
    else:
        paths = list_videos(videos_dir)
    if not paths:
        raise IOError("Không có video nào trong %s" % videos_dir)

    data = {"version": str(config_mod.get(cfg, "project.version", "")), "created": time.strftime("%Y-%m-%d %H:%M:%S"),
            "env": env_info(), "videos": []}
    det_name = config_mod.get(cfg, "detector.active", "yolo11n")
    for path in paths:
        name = os.path.basename(path)
        log("\n######## %s" % name)
        item = {"name": name, "probe": probe_video(path), "scene": scene_info(cfg, name)}
        if not item["probe"].get("opened"):
            item["process_error"] = "không mở được video"
            data["videos"].append(item)
            continue
        if not skip_process:
            log("-- process (%s)" % ("cả video" if not process_max_frames else "%d frame" % process_max_frames))
            try:
                item["process"] = run_process(cfg, name, max_frames=process_max_frames, log=log,
                                              detector_obj=detector_factory(det_name) if detector_factory else None,
                                              print_violations=False)
            except Exception as exc:
                item["process_error"] = "%s: %s" % (type(exc).__name__, exc)
                log("[FAIL] process: %s" % item["process_error"])
        if not skip_compare:
            log("-- compare (%d frame đầu)" % compare_frames)
            try:
                res, run_dir = run_compare(cfg, name, max_frames=compare_frames, log=log,
                                           detector_factory=detector_factory)
                res["run_dir"] = short_path(cfg, run_dir)
                item["compare"] = res
            except Exception as exc:
                log("[FAIL] compare: %s: %s" % (type(exc).__name__, exc))
        data["videos"].append(item)

    ev, ev_dir = latest_result(cfg, "eval", "summary.json")
    if ev:
        ev["run_dir"] = short_path(cfg, ev_dir)
        for res in ev.get("detectors", {}).values():  # bỏ phần nặng không cần cho báo cáo
            res.pop("pr_curves", None)
        data["eval"] = ev

    out_dir = config_mod.get(cfg, "report.report_dir") or os.path.join(config_mod.get(cfg, "paths.output_dir"), "report")
    os.makedirs(out_dir, exist_ok=True)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    md_path = os.path.join(out_dir, "report_%s.md" % stamp)
    with open(md_path, "w", encoding="utf-8") as f:
        f.write(render_markdown(data, cfg))
    with open(os.path.join(out_dir, "report_%s.json" % stamp), "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=1, default=str)
    return data, md_path


def main():
    parser = argparse.ArgumentParser(description="Tổng hợp số liệu cho báo cáo")
    parser.add_argument("--videos", nargs="*", default=None, help="mặc định: mọi video trong paths.videos_dir")
    parser.add_argument("--skip-compare", action="store_true")
    parser.add_argument("--skip-process", action="store_true")
    parser.add_argument("--compare-frames", type=int, default=None)
    parser.add_argument("--max-frames", type=int, default=None, help="giới hạn frame cho bước process (0 = cả video)")
    parser.add_argument("--config", default=None)
    args = parser.parse_args()
    cfg = config_mod.load_config(args.config)
    config_mod.ensure_dirs(cfg)
    try:
        _, md_path = build_report(cfg, args.videos, args.skip_compare, args.skip_process,
                                  args.compare_frames, args.max_frames)
    except Exception as exc:
        print("[FAIL] %s: %s" % (type(exc).__name__, exc))
        return 1
    print("\nĐã ghi %s (kèm .json số liệu thô)" % md_path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
