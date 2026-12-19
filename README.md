# traffic_monitor – Camera giám sát ngã tư trên Jetson Orin NX

Phiên bản: **v1.0**. Lịch sử thay đổi xem `CHANGELOG.md`.

Hệ thống đọc video quay sẵn ở ngã tư, phát hiện 4 loại xe (`xe_may`, `o_to_con`, `xe_tai`, `xe_buyt`), theo dõi
từng xe, đọc màu đèn giao thông và bắt hai loại vi phạm: **vượt đèn đỏ** và **lên vỉa hè** (thêm loại phụ "dừng đè
vạch"). Mỗi vi phạm có ảnh xe, ảnh toàn cảnh và một dòng CSV. Ngoài ra project so sánh hai detector
(YOLOv8n, YOLO11n) với ground truth gán trên Roboflow, và hai tracker (ByteTrack, DeepSORT) trên cùng video.
Tất cả xem và điều khiển qua một trang web (cổng 8080) có hai tab: *Giám sát* và *Đánh giá và so sánh*.

| Mốc | Nội dung | Trạng thái |
|---|---|---|
| v0.1 | Khung project, config, install/check/run, đọc video, web 2 tab rỗng | xong |
| v0.2 | Ground truth bước 1: cắt frame, gán sơ bộ yolo11s, zip phẳng cho Roboflow | xong |
| v0.3 | Detector YOLOv8n / YOLO11n (engine/pt), COCO → 4 lớp | xong |
| v0.4 | Tracker ByteTrack / DeepSORT (ReID theo lô trên GPU) | xong |
| v0.5 | Hiệu chỉnh cảnh: vạch dừng, vùng chờ, vùng đè vạch, làn, vỉa hè, đèn | xong |
| v0.6 | Vi phạm: vượt đèn đỏ, lên vỉa hè, lưu bằng chứng | xong |
| v0.7 | Nhập export Roboflow, tính chỉ số, so sánh detector/tracker, CSV | xong |
| v0.8 | Tab Đánh giá và so sánh hoàn chỉnh | xong |
| v1.0 | Vạch dừng mảnh, giữ vạch kẻ tay, profile DeepSORT, `./run.sh report`, README cho báo cáo | **bản này** |

### Kiến trúc

```
video (data/videos) ──► VideoSource ──► FramePipeline (mỗi frame) ───────────────► web: MJPEG + trạng thái
                                          │ 1. detector   YOLO11n / YOLOv8n (TensorRT, lớp COCO → 4 lớp)
                                          │ 2. cảnh       đọc màu đèn chính (HSV) trong ô đèn
                                          │ 3. tracker    ByteTrack / DeepSORT → track_id + quỹ đạo
                                          │ 4. vi phạm    luật theo vạch dừng, vùng chờ, vỉa hè, màu đèn
                                          │ 5. vẽ + lưu   ảnh bằng chứng + violations.csv
cảnh của video  ◄── calibrate (ảnh nền frame sạch + phát hiện biên + quỹ đạo xe 60 s đầu) ◄── sửa kéo thả trên web
ground truth    ──► gt-import ──► eval (mAP, P/R/F1, nhầm lẫn) ──┐
cùng video      ──► compare (2 detector × 2 tracker) ────────────┴──► tab Đánh giá, CSV/PNG, ./run.sh report
```

Cảnh (vạch dừng, vùng, làn, vỉa hè, ô đèn) tính **một lần cho mỗi video** và lưu ra JSON; lúc giám sát chỉ đọc lại.
Mọi tham số nằm trong `config/default.yaml`.

### Làm từ đầu tới báo cáo (tóm tắt)

```bash
./run.sh check                         # môi trường + model + video
./run.sh calibrate video_moi.mp4       # tìm cảnh tự động, rồi sửa trên web nếu sai (mục 4b)
./run.sh web                           # xem giám sát, vi phạm
./run.sh gt-extract                    # -> Roboflow sửa nhãn -> export YOLOv8 (mục 5)
./run.sh gt-import data/ground_truth/<export>.zip
./run.sh eval                          # detector so với ground truth
./run.sh report                        # process + compare mọi video, gom số liệu ra outputs/report/*.md
```

---

## 1. Môi trường (đã có sẵn, không cài lại)

- Waveshare Jetson Orin NX 16GB, JetPack 5.1.x (L4T R35.6.0), CUDA 11.4, TensorRT 8.5.2.2, Python 3.8.10
- venv `~/envs/traffic` (system-site-packages): torch 2.1.0a0 nv23.06 (CUDA), torchvision 0.16.1,
  ultralytics 8.3.61, transformers 4.46.3, deep-sort-realtime, numpy 1.23.5, OpenCV 4.2 hệ thống (GStreamer), Flask 1.1.1 hệ thống
- User không có sudo, máy không có `curl`.

Những thứ **không** nằm trong zip, chỉ trỏ đường dẫn trong `config/default.yaml`:

| Thứ | Đường dẫn mặc định |
|---|---|
| Engine TensorRT | `~/traffic_project/models/yolo11n.engine`, `yolov8n.engine` |
| Trọng số .pt | `~/traffic_project/yolo11n.pt`, `yolov8n.pt`, `yolo11s.pt` |
| Video mới | `~/traffic_monitor/data/videos/` |
| Kết quả | `~/traffic_monitor/outputs/` |

## 2. Cài đặt

```bash
cd ~
python3 -m zipfile -e traffic_monitor_v1.0.zip ~/      # giải nén ra ~/traffic_monitor/
cd ~/traffic_monitor
chmod +x install.sh run.sh scripts/*.sh check_env.py   # python zipfile không giữ quyền chạy
./install.sh
./run.sh check
```

`install.sh` chỉ cài gói nào đang thiếu (PyYAML, Flask, scipy, deep-sort-realtime `--no-deps`), giữ nguyên numpy 1.23.5 qua `constraints.txt`,
rồi in kết quả kiểm tra torch (CUDA), cv2 (GStreamer), numpy. Gói nào có thể kéo theo `opencv-python`
hoặc torch bản CPU luôn được cài bằng `--no-deps` (xem `requirements.txt`).

## 3. Các lệnh

| Lệnh | Việc làm |
|---|---|
| `./run.sh web` | Chạy web, mở `http://192.168.0.47:8080` trên laptop |
| `./run.sh check` | Kiểm tra môi trường, model, video (`--quick` bỏ đo tốc độ, `--models` nạp thử 2 detector, `--camera` mở thử camera) |
| `./run.sh probe <video>` | Đọc thử một video, đo fps đọc, lưu ảnh vào `outputs/snapshots/` |
| `./run.sh probe camera` | Như trên với camera C270 |
| `./run.sh convert <video>` | Chuyển HEVC → H.264 (GStreamer phần cứng, lỗi thì ffmpeg) |
| `./run.sh convert --all --fps 30` | Chuyển mọi video HEVC, đồng thời giảm còn 30 fps |
| `./run.sh selftest` | Tự kiểm tra code bằng video giả, không cần GPU |
| `./run.sh gt-extract` | Ground truth bước 1: cắt frame + gán sơ bộ + zip Roboflow (mục 5) |
| `./run.sh bench <video>` | Đo tốc độ YOLO11n và YOLOv8n trên cùng N frame (`--frames 300`), lưu `outputs/evaluation/bench_detectors_<video>.csv` |
| `./run.sh gt-import <zip>` | Nhập file export Roboflow (mục 5.3) |
| `./run.sh eval` | Đánh giá YOLO11n và YOLOv8n với ground truth (mục 6). `--min-box-size 8` bỏ qua xe quá nhỏ |
| `./run.sh compare <video>` | So sánh 2 detector × 2 tracker trên cùng video (mục 6). `--max-frames 0` = cả video |
| `./run.sh process <video>` | Chạy trọn video không cần web: lưu vi phạm + CSV, in tổng kết, FPS TB (`--detector`, `--tracker`, `--save-video`, `--max-frames`) |
| `./run.sh calibrate <video>` | Hiệu chỉnh cảnh tự động (mục 4b). `--no-track` bỏ bước tracking (ảnh nền khi đó chỉ dùng chuyển động), `--track-seconds 60`, `--keep-stop-line` giữ vạch dừng đã kẻ tay |
| `./run.sh bench-bg <video>` | So sánh ảnh nền v1.0 và v1.1 (mục 4b): `--detector yolo11n` hoặc `--gt data/ground_truth/gt [--drop 0.3]`; `./run.sh bench-bg --synthetic` chạy trên video giả có ảnh nền thật |
| `./run.sh bench-track <video>` | Đo ByteTrack và DeepSORT trên cùng detection (`--frames 300`, `--detector yolov8n`): ms track, ms ReID, số ID, tỉ lệ track ngắn; lưu `bench_trackers_<video>_<detector>.csv`. `--profile` in thêm 15 hàm tốn thời gian nhất (cProfile) |
| `./run.sh report` | Gom số liệu cho báo cáo (mục 7). `--videos a.mp4`, `--skip-compare`, `--max-frames N`, `--compare-frames 900` |
| `./run.sh help` | Danh sách lệnh |

Đổi file config: `CONFIG=config/khac.yaml ./run.sh web`.

### Web
- **Tab Giám sát**: chọn video trong `data/videos/` hoặc camera, chọn detector và tracker, bấm *Bắt đầu*.
  Upload video từ laptop bằng nút *Upload video* (file lưu thẳng vào `data/videos/`).
  Video được xử lý **từng frame, không bỏ frame**: nếu xử lý nhanh hơn fps gốc thì phát đúng tốc độ gốc,
  nếu chậm hơn thì video phát chậm lại. Camera luôn lấy frame mới nhất.
- Chỉ chạy **một** cặp detector + tracker tại một thời điểm. So sánh các cặp dùng `./run.sh compare`.
- **Detector**: ưu tiên `.engine` (TensorRT FP16, imgsz 640), lỗi thì tự dùng `.pt` (FP16 trên GPU).
  Đổi YOLO11n ↔ YOLOv8n ngay khi đang chạy bằng ô *Detector*; cả hai model được nạp sẵn khi bấm *Bắt đầu*
  (`detector.preload_all`) và giữ lại cho mọi phiên, nên đổi khi đang chạy không phải nạp lại. Box tô màu theo lớp (chú thích dưới nút Bắt đầu), khung *Trạng thái*
  hiện backend (`engine`/`pt`), thời gian detect và số xe từng lớp trong frame.
- **Tracker**: chọn ByteTrack hoặc DeepSORT **trước khi** bấm *Bắt đầu* (ô Tracker bị khóa khi đang chạy,
  mỗi lần chạy ID đánh lại từ 1). Box có nhãn `#ID lớp`, vệt màu là quỹ đạo điểm tiếp đất của xe.
  Khung *Trạng thái* → *Tracker*: tổng số ID, số track đang theo, tỉ lệ track ngắn (track đã kết thúc
  với ít hơn `tracker.short_track_frames` frame), thời gian ReID (DeepSORT).
  - ByteTrack: bản tự viết trong `src/trackers/bytetrack.py` (Kalman + ghép 2 vòng điểm cao/điểm thấp,
    Hungarian của scipy), không cần gói `lap`. Detector chạy với conf = `track_low_thresh` (0.1).
  - DeepSORT: gói deep-sort-realtime, ReID MobileNetV2 (trọng số đi kèm gói) tính theo lô: mọi crop của
    một frame ghép thành một tensor, một lần forward FP16. Đặc trưng giống hệt cách tính gốc của gói.
    Kích thước lô được đệm lên mức cố định (8/16/32/64/128) và chạy thử lúc khởi tạo để GPU không gặp
    kích thước mới giữa chừng. `nn_budget=100`. Detector chạy với conf = `tracker.deepsort.det_conf` (0.25).
- Ánh xạ COCO → đề tài: motorcycle → `xe_may`, car → `o_to_con`, truck → `xe_tai`, bus → `xe_buyt`.
  COCO không có lớp xe bán tải/van riêng, chúng thường bị nhận là `car`; đây là giới hạn của trọng số COCO.
- **Tab Đánh giá và so sánh**: xem mục 6.

## 4. Video mới

Chép video vào `~/traffic_monitor/data/videos/` (kéo thả trong VS Code hoặc `scp`), tên không dấu,
không khoảng trắng (ví dụ `nga_tu_01.mp4`). Khuyến nghị khi quay:
- Máy cố định (chân máy), không zoom, không lia: ảnh nền và vị trí vạch dừng cần khung hình đứng yên.
- Quay ngang, 1080p, 30 fps, ưu tiên H.264 (iPhone: Định dạng → Tương thích nhất; Android: tắt HEVC).
- Khung hình có vạch dừng, đèn của hướng đang quay, một đoạn vỉa hè, các làn đường.
- Mỗi video ít nhất 2–3 phút để có vài chu kỳ đèn.

Kiểm tra bằng `./run.sh check`. Nếu video là HEVC hoặc giải mã chậm, chạy `./run.sh convert <ten_file>`:
file mới tên `<ten>_h264.mp4` nằm trong `data/videos/`, file gốc chuyển sang `data/videos_original/`.
OpenCV 4.2 không tự xoay theo metadata của điện thoại; `check` sẽ báo nếu video có metadata xoay.

## 4b. Hiệu chỉnh cảnh

Toàn bộ vùng tìm bằng **phát hiện biên** (Canny + Hough) trên ảnh nền đã xóa xe; sai thì **kéo thả trên web**.

Chạy: `./run.sh calibrate video_moi.mp4` hoặc nút **Chạy hiệu chỉnh tự động** ở cuối tab Giám sát
(khoảng 1–3 phút). Kết quả: `outputs/scene/video_moi.json` và thư mục `outputs/scene/video_moi/`
(`background.jpg`, `confidence.jpg`, `overview.jpg`, `hough.jpg`, `edges.jpg`, `lights_heat.jpg`, `calibrate.log`).

| Bước | Cách làm |
|---|---|
| Ảnh nền (v1.1) | **Trung vị trên các frame sạch**: 80 frame lấy mẫu phân tầng trên cả video, bỏ vùng chuyển động + box xe YOLO, bù phơi sáng, lấy cụm màu đông nhất trong các frame sạch; kèm bản đồ tin cậy `confidence.jpg`. Chi tiết và số đo: mục *Ảnh nền v1.1* ngay dưới |
| Biên | CLAHE + Gaussian, Canny với ngưỡng = (1 ∓ 0.33) × trung vị độ sáng, HoughLinesP |
| Vạch dừng | (a) Cặp biên gần ngang song song cách nhau 3–25 px, ở giữa sáng hơn hai bên (vạch sơn). (b) Vạch mảnh (1–4 px, v1.0): Canny chỉ thấy một mép, nên thử dải sơn dày 1.5/2/3/4 px ở hai phía của từng biên đơn. Ngưỡng sáng tự hạ 30 → 20 → 12; ưu tiên vạch **liền** (vạch qua đường đứt đều bị điểm thấp); khi cả hai cách cùng thấy một vạch thì ưu tiên (a). Kéo dài tới hết phần sơn, sau đó đo **độ dày thật** bằng mặt cắt dọc (bề rộng ở nửa chiều cao đỉnh sáng) và căn đường giữa vào giữa phần sơn |
| Chọn vạch + phía xe tới | Chạy YOLO + ByteTrack 60 s, chọn ứng viên có nhiều xe đi qua nhất; phía xe tới = phía xe ở trước khi qua vạch |
| Vùng chờ | Dải trước vạch dừng, sâu 2 × chiều cao xe lúc qua vạch (không có xe: 15% chiều cao ảnh) |
| Vùng đè vạch | Dải bao vạch dừng, dày = độ dày vạch + 2 × 4 px |
| Làn | Đoạn Hough dốc (≥ 25°), có sơn sáng hơn hai bên, nối vạch đứt (khe lớn); đánh dấu liền / đứt |
| Vỉa hè | Mép bó vỉa = đường biên dốc dài nằm ngoài mặt đường (mặt đường lấy từ điểm tiếp đất của xe; không có xe thì ngoài vạch làn ngoài cùng), gần mặt đường nhất; vỉa hè = phần giữa mép đó và mép ảnh |
| Đèn | 200 frame trong 60 s: pixel sáng + đậm màu (HSV), đèn thật sáng 5–95% thời gian; ghép đốm đỏ + đốm xanh gần nhau và ngược pha |
| Đèn chính | Đèn có tỉ lệ **xanh** cao nhất lúc xe đi qua vạch dừng (cần ≥ 3 lần qua) |

### Ảnh nền v1.1: vì sao bỏ trung vị thường

**Vấn đề của trung vị.** Trung vị theo thời gian chỉ đúng khi tại *mọi* pixel, mặt đường lộ ra ở hơn 50% số frame
mẫu. Ở vạch dừng điều này hay sai: xe chờ đèn đỏ đứng đè vạch gần hết pha đỏ (pha đỏ thường dài hơn pha xanh), giờ
cao điểm còn tắc liên tục, nên trung vị ra chính chiếc xe và vạch dừng bị che hoặc cụt. Lần chạy calibrate đầu trên
Jetson (trước v1.0) ảnh nền `video_moi` còn ô tô đỏ, ô tô trắng, xe máy nằm trên vạch và báo 0 ứng viên vạch dừng.
Bản vá v1.0 (trung vị bỏ pixel trong box xe) vẫn chỉ lấy mẫu trong 60 s đầu: nếu 60 s đó tắc thì pixel nào cũng bị
box che, code rơi về trung vị thường; xe mà detector bỏ sót vẫn bị tính vào trung vị.

**Thuật toán mới** (`src/scene/background.py`, hàm `estimate_background`):

1. **Lấy mẫu phân tầng trên cả video**: chia video thành 80 khoảng bằng nhau, mỗi khoảng lấy 1 frame lệch ngẫu nhiên
   khỏi tâm (seed cố định nên chạy lại ra y hệt). Phủ nhiều chu kỳ đèn, không bị trùng nhịp với chu kỳ đèn như lấy
   cách đều.
2. **Đánh dấu tiền cảnh** mỗi frame mẫu = vùng chuyển động (|frame t − frame t+3| > 20, nở 15 px; bắt cả người đi bộ,
   xe detector bỏ sót) ∪ box xe của YOLO (ngưỡng 0.2, nới 15%; bắt xe **đứng yên** chờ đèn mà chuyển động không thấy).
3. **Bù phơi sáng**: mỗi frame nhân một hệ số = trung vị tỉ số độ sáng so với ảnh tham chiếu, chỉ tính trên phần
   không phải tiền cảnh (camera tự chỉnh sáng, mây che nắng).
4. **Chọn frame sạch theo ô 16×16**: ô có < 5% pixel tiền cảnh là sạch; mỗi pixel giữ các frame sạch (ít nhất 10% số
   frame sạch nhất), bỏ pixel nằm trong tiền cảnh. Chọn theo ô để các pixel cạnh nhau lấy cùng thời điểm, không ra
   ảnh "nửa xe nửa đường".
5. **Cụm màu đông nhất thay cho trung vị của tất cả**: trong các frame đã giữ, lấy histogram độ sáng Y và hai kênh
   sắc (B−G, R−G), chọn cửa sổ đông nhất ở cả ba kênh, ảnh nền = trung vị màu trong cụm đó. Xe bỏ sót mỗi lúc một
   màu, mặt đường lúc nào cũng một màu, nên mặt đường thắng kể cả khi chiếm dưới 50% số mẫu.
6. **Bản đồ tin cậy** = min(1, số frame sạch / K) × tỉ lệ mẫu thuộc cụm thắng. `confidence.jpg` tô đỏ vùng kém tin
   cậy; calibrate cảnh báo khi > 10% ảnh kém tin cậy hoặc khi vạch dừng nằm trong vùng kém tin cậy
   (`stop_line.bg_confidence` trong JSON cảnh).

Điều kiện để đúng: **trung vị cũ** cần mặt đường lộ ra > 50% thời gian tại mọi pixel; **cách mới** cần mặt đường là
cụm màu đông nhất trong các frame sạch và có ít nhất K frame sạch, tức khoảng 10% thời gian khi có box xe.

**Số đo** (`./run.sh bench-bg`, kết quả trong `outputs/bg_compare/`):

| Kịch bản | Trung vị v1.0 | Trung vị bỏ box v1.0 | v1.1 chỉ chuyển động | v1.1 chuyển động + box |
|---|---|---|---|---|
| Video giả tắc 60 s đầu, box đúng 100%: MAE vùng vạch dừng / số ứng viên vạch | 23.9 / 0 | 23.9 / 0 | 11.5 / 1 | **4.6 / 1** |
| Như trên, bỏ ngẫu nhiên 30% box (detector sót xe) | 23.9 / 0 | 26.2 / 0 | 11.5 / 1 | **6.3 / 1** |
| `video_moi.mp4`, box từ 100 frame ground truth | còn 2 ô tô + xe máy trên vạch | sạch | còn vết xe máy | sạch, tin cậy TB 0.98 |

MAE tính trên thang 0–255 so với ảnh nền thật của video giả (vùng quanh vạch dừng 440×100 px). Video giả: 90 s,
3 ô tô luôn đè vạch suốt 60 s đầu (5 s đổi xe khác màu), sau đó 70% thời gian là pha đỏ; có xe máy chạy liên tục,
người đi bộ (không có box) và độ sáng dao động ±12%. Thời gian ước lượng ảnh nền: khoảng 10 s cho 80–100 frame 886×390
trên CPU x86 4 nhân (chưa đo trên Jetson; cộng thêm YOLO trên 80 frame).

Chạy lại: `./run.sh bench-bg --synthetic`; `./run.sh bench-bg video_moi.mp4 --gt data/ground_truth/gt [--drop 0.3]`
(box lấy từ ground truth, chạy được cả khi không có GPU); trên Jetson: `./run.sh bench-bg video_moi.mp4 --detector yolo11n`.
Tham số trong `scene.background` của `config/default.yaml`; `method: median` để quay về trung vị thường khi cần so sánh.

**Giữ vạch dừng đã kẻ tay** (v1.0): nếu đã sửa vạch dừng trên web mà muốn chạy lại phần còn lại (làn, vỉa hè, đèn,
phía xe tới), dùng `./run.sh calibrate video_moi.mp4 --keep-stop-line` hoặc tick ô *giữ vạch dừng đã kẻ/sửa tay*
cạnh nút *Chạy hiệu chỉnh tự động*. Vạch được giữ nguyên tọa độ (ghi `mode: manual`), vùng chờ và vùng đè vạch tính lại.

**Sửa trên web** (cuối tab Giám sát): chọn video ở ô Nguồn video → *Tải cảnh*. Kéo chấm tròn để sửa vạch dừng,
vùng, làn, vỉa hè, góc ô đèn. *Tính lại vùng chờ + đè vạch* sau khi dời vạch dừng; *Đảo phía xe tới* nếu mũi tên
"xe tới" chỉ sai phía; *Thêm/Xóa* làn, vỉa hè, ô đèn; chọn *Đèn chính*; **Lưu cảnh**. Phiên giám sát đang chạy tự
nạp cảnh mới sau khoảng 1 giây. Video giám sát vẽ vùng mờ (vàng = vùng chờ, cam = đè vạch, đỏ = vỉa hè, xanh lam
= làn) và ô đèn màu theo trạng thái; khung Trạng thái → *Đèn giao thông* hiện màu đèn chính.

Hạn chế đã biết: chỉ xét vùng phía xe đi tới (một hướng); mép vỉa hè mờ, bị xe đỗ che hoặc góc ngã tư cong dễ sai;
đèn cần ít nhất một lần đổi đỏ ↔ xanh trong 60 s đầu (tăng `scene.traffic_light.search_seconds` nếu chu kỳ dài).

## 4c. Vi phạm

Cần: video **đã hiệu chỉnh cảnh** (mục 4b) và một tracker. Xét theo **điểm tiếp đất** của xe (giữa cạnh dưới box).
Gọi dải vạch dừng = vạch ± (độ dày/2 + 4 px).

| Vi phạm | Điều kiện |
|---|---|
| **Vượt đèn đỏ** | Xe ở **trước** vạch trong lúc đèn chính đã ĐỎ, sau đó đi qua **hết** dải vạch khi đèn vẫn ĐỎ. Đèn đỏ = trạng thái đã lọc ổn định **và** màu đọc ở chính frame đó đều đỏ. Xe đã nằm trên vạch lúc đèn vừa chuyển đỏ không bị tính. **Đèn vàng bỏ qua.** |
| **Dừng đè vạch** | Khi đèn đỏ, xe đứng yên (≤ 3 px/frame) trên dải vạch ≥ 15 frame liên tiếp. Ghi là loại riêng, không phải vượt đèn. |
| **Lên vỉa hè** | Xe **đã từng ở mặt đường**, sau đó điểm tiếp đất nằm trong vùng vỉa hè ≥ 8 frame liên tiếp. Xe đỗ sẵn trên vỉa hè không tính. |

Mỗi xe (track) chỉ ghi một lần cho mỗi loại. Độ tin cậy = trung bình độ tin cậy detect của track trong 10 frame
gần nhất (heuristic).

**Bằng chứng**: `outputs/violations/<video>/<thời điểm bắt đầu phiên>/`
- `NNNN_<loại>_t<track>_crop.jpg`: ảnh xe (box nới 30%, ảnh gốc).
- `NNNN_<loại>_t<track>_scene.jpg`: ảnh toàn cảnh (vùng, đèn, xe vi phạm khung đỏ + nhãn + thời điểm).
- `violations.csv` (UTF-8 có BOM, mở bằng Excel đúng dấu): id, loại, tên vi phạm, thời điểm trong video (giây và
  mm:ss), frame, thời gian thực, video, track, loại xe, độ tin cậy, trạng thái đèn, bbox, detector, tracker, tên ảnh.

**Trên web**: khung *Vi phạm* (bên phải tab Giám sát): số lượng từng loại, lọc theo loại, danh sách mới nhất trước
(ảnh xe, bấm vào để mở ảnh toàn cảnh), link *Tải CSV*. Trên video, xe vi phạm có khung đỏ và chữ VUOT DO / DE VACH /
VIA HE. Nếu khung báo "Đang tắt" thì video chưa được hiệu chỉnh cảnh.

## 5. Quy trình ground truth trên Roboflow

### 5.1 Trên Jetson: tạo zip để upload

```bash
cd ~/traffic_monitor
./run.sh gt-extract
```

Lệnh này chạy 4 bước:
1. **Cắt frame**: mỗi video trong `data/videos/` lấy `ground_truth.frames_per_video` ảnh (mặc định 100) rải đều,
   bỏ `skip_start_sec` giây đầu (2 s) và `skip_end_sec` giây cuối (1 s). Đọc tuần tự nên số frame chính xác.
   Tên ảnh `<video>_f<so_frame>.jpg`, ví dụ `video_moi_f000060.jpg`.
2. **Gán nhãn sơ bộ** bằng `yolo11s.pt`, imgsz 1280 (model khác YOLOv8n/YOLO11n để không thiên vị).
   COCO motorcycle/car/truck/bus được đổi sang `xe_may`(0), `o_to_con`(1), `xe_tai`(2), `xe_buyt`(3).
3. **Ảnh xem trước** có vẽ box: `data/ground_truth/preview/` (mở trong VS Code để xem nhanh).
4. **Zip phẳng**: `data/ground_truth/roboflow_upload.zip`, trong đó ảnh và `.txt` cùng tên nằm cạnh nhau,
   kèm `data.yaml` và `classes.txt`. Script tự kiểm tra zip (không có thư mục con, ảnh nào cũng có `.txt`).

Thống kê in ra màn hình và lưu ở `data/ground_truth/prelabel_stats.txt`; `manifest.csv` ghi ảnh lấy từ
video nào, frame số mấy, giây thứ mấy, bao nhiêu box.

Tùy chọn: `--frames 150` (đổi số ảnh mỗi video), `--videos video_moi.mp4` (chỉ một video),
`--skip-prelabel` (không gán sơ bộ), `--no-preview`. Chạy lại lệnh sẽ **xóa và tạo lại** `frames/`,
`labels_prelabel/`, `preview/` và zip; nhãn đã sửa trên Roboflow không bị ảnh hưởng.

**Tải zip về laptop**: trong VS Code, khung Explorer, chuột phải `data/ground_truth/roboflow_upload.zip` → *Download...*.
Hoặc từ PowerShell trên laptop:
```bash
scp nhom1_ml@192.168.0.47:~/traffic_monitor/data/ground_truth/roboflow_upload.zip .
```

### 5.2 Trên Roboflow (laptop, trình duyệt)

Tên nút trên Roboflow có thể khác đôi chút tùy thời điểm; nếu không thấy đúng chữ thì chụp màn hình gửi lại.


1. Đăng nhập app.roboflow.com → **New Project** → loại **Object Detection**. Đặt tên, ví dụ `nga_tu_4_lop`.
   Ô *What are you detecting* ghi `xe`. Không cần tạo lớp trước, lớp lấy từ file nhãn.
2. **Upload**: kéo thả nguyên file `roboflow_upload.zip` vào trang Upload. Đợi Roboflow đọc xong,
   màn hình xem trước phải thấy ảnh **có box màu**. Bấm **Save and Continue**.
3. Nếu hỏi cách chia train/valid/test: chia kiểu gì cũng được (`gt-import` gộp lại hết).
4. Kiểm tra mục **Annotate** / **Dataset**: ảnh phải nằm ở **Annotated**. Nếu toàn bộ nằm ở *Unannotated*
   tức là nhãn không được nhận, dừng lại và gửi ảnh chụp màn hình.
5. Kiểm tra **Classes** có đúng 4 lớp `xe_may`, `o_to_con`, `xe_tai`, `xe_buyt`. Nếu thấy lớp lạ
   (ví dụ `0`, `1`) thì báo lại.
6. **Sửa tay** từng ảnh theo quy tắc bên dưới: thêm box bị sót (nhất là xe máy nhỏ ở xa), xóa box sai,
   sửa lớp sai, chỉnh box lệch.
7. **Generate** → **Create new version**:
   - Preprocessing: **xóa Resize** (bấm vào và chọn xóa), **chỉ giữ Auto-Orient**.
   - Augmentation: **không thêm gì**.
   - Bấm **Create**.
8. **Export Dataset** → định dạng **YOLOv8** (hoặc **YOLOv11**) → chọn **Download zip to computer**
   (không chọn *Show download code*). Giữ file zip này cho bước 5.3.

### 5.3 Nhập lại vào project

1. Trên Roboflow: Export **YOLOv8** (hoặc YOLOv11) → **Download zip to computer** (laptop).
2. Chép zip lên Jetson: kéo thả vào `~/traffic_monitor/data/ground_truth/` trong VS Code, hoặc từ laptop:
   `scp ten_file.zip nhom1_ml@192.168.0.47:~/traffic_monitor/data/ground_truth/`
3. `./run.sh gt-import data/ground_truth/ten_file.zip`

Lệnh này kiểm tra zip có `data.yaml` và có file `.txt` (báo lỗi rõ nếu export nhầm định dạng chỉ có ảnh), gộp
train/valid/test, ánh xạ lớp **theo tên** (Roboflow sắp tên lớp theo ABC: `o_to_con, xe_buyt, xe_may, xe_tai`),
tách tên gốc từ tên Roboflow (`video_moi_f000060_jpg.rf.<mã>.jpg` → `video_moi_f000060`), lấy lại ảnh gốc
trong `frames/` (cùng điểm ảnh lúc cắt). Nếu version trên Roboflow **còn bước Resize** (vd. 512x512), lệnh tự nhận
ra kiểu resize (kéo giãn hoặc thu nhỏ + viền) bằng cách so ảnh export với ảnh gốc, đưa nhãn về ảnh gốc và đánh giá
trên ảnh gốc, nên **không cần export lại** (dòng "Roboflow đã resize: ..." trong báo cáo nhập). Điều kiện: `frames/`
vẫn là bộ ảnh đã upload (đừng chạy lại `gt-extract` sau khi đã gán nhãn). Kết quả: `data/ground_truth/gt/` (`images/`, `labels/`,
`gt_manifest.csv`, `import_report.txt`). Đọc kỹ các dòng CẢNH BÁO (ảnh thiếu `.txt`, lớp lạ, ảnh trùng do augmentation,
ảnh khác tỉ lệ do Resize).

### 5.4 Quy tắc gán nhãn

- Xe máy: khoanh **cả người ngồi trên xe** (từ đầu người tới bánh xe).
- Xe bán tải, van chở hàng: `xe_tai`. Xe khách từ 16 chỗ trở lên: `xe_buyt`. Taxi, xe 7 chỗ, xe 9 chỗ: `o_to_con`.
- Xe bị che vẫn gán nếu thấy được khoảng 1/3 xe trở lên; box chỉ bao phần nhìn thấy.
- Không gán xe đạp, người đi bộ (chỉ 4 lớp trên).
- Xe nhỏ ở xa vẫn gán nếu còn nhận ra được loại xe; khi đánh giá có thể lọc bằng `evaluation.min_box_size`.
- (Đề xuất, chưa phải quy tắc đã chốt) Xe đỗ bên đường cũng gán, vì detector vẫn sẽ phát hiện chúng.

## 6. Đánh giá và so sánh

**`./run.sh eval`**: chạy từng detector trên mọi ảnh ground truth (ngưỡng 0.001 để đủ đường PR), rồi tính:

| Chỉ số | Cách tính |
|---|---|
| Precision, Recall, F1 | Tại ngưỡng làm việc `detector.conf` (0.25), IoU ≥ 0.5, ghép theo từng lớp |
| AP50, AP50-95 | Theo lớp; nội suy 101 điểm + hình thang **giống ultralytics** (đã đối chiếu với `ap_per_class` của ultralytics 8.3.61: trùng 4 chữ số). Dự đoán hoàn hảo cho 0.995 (không phải 1.0), giống ultralytics |
| mAP | Trung bình AP các lớp có GT |
| Ma trận nhầm lẫn | Ghép không phân biệt lớp (IoU ≥ 0.5): hàng = GT, cột = dự đoán, cột "Nền" = bỏ sót (FN), hàng "Nền" = dự đoán thừa (FP) |
| Recall theo kích thước | √diện tích GT < 32 px = nhỏ, 32–96 = vừa, ≥ 96 = lớn (theo COCO) |
| Bỏ qua xe quá nhỏ | `--min-box-size N`: GT có cạnh ngắn < N px không tính; dự đoán trúng chúng không bị tính FP |
| Ảnh lỗi | 12 ảnh nhiều FP + FN nhất mỗi detector: GT trúng xanh lá, TP xanh dương, FP đỏ, FN vàng |

**`./run.sh compare video_moi.mp4`**: mỗi detector detect một lần (ngưỡng thấp nhất các tracker cần), cả hai tracker
dùng đúng kết quả đó. Đo ms detect, ms track (DeepSORT: tách riêng ReID), FPS pipeline = 1000 / (ms detect + ms track),
số ID, tỉ lệ track ngắn, độ dài track TB. Mặc định 1800 frame đầu (`--max-frames 0` = cả video; DeepSORT chậm nên lâu).
Không có ground truth tracking nên số ID / track ngắn là **chỉ số gián tiếp**: ít ID hơn chưa chắc tốt hơn.

Kết quả: `outputs/evaluation/eval_<thời điểm>/` và `compare_<video>_<thời điểm>/` (CSV dùng cho báo cáo, mở bằng
Excel đúng dấu; biểu đồ PNG).

### Tab "Đánh giá và so sánh"

Hàng trên cùng: chọn **lần đánh giá** và **lần so sánh** (xem lại mọi lần chạy cũ), lọc **detector** và **lớp**,
**Tải gói (zip)** = cả thư mục kết quả (CSV + PNG + ảnh lỗi) để đưa vào báo cáo. Các phần:

1. Tổng quan: cột mAP50 / mAP50-95 / P / R / F1 theo detector + bảng (TP/FP/FN, ms/ảnh, FPS detect).
2. Theo lớp: chọn chỉ số (AP50, AP50-95, P, R, F1); cảnh báo lớp có ít box GT.
3. Đường PR mỗi detector: rê chuột -> đường dóng, hiện P, R và ngưỡng conf của từng lớp tại recall đó.
4. Ma trận nhầm lẫn dạng bản đồ nhiệt: rê chuột vào ô -> "GT A → dự đoán B: n".
5. Recall theo kích thước (nhỏ / vừa / lớn) + bảng theo lớp có số lượng n.
6. Ảnh lỗi: bấm để xem lớn, phím ← → chuyển ảnh, Esc đóng.
7. So sánh detector × tracker: FPS, ms track, số ID, tỉ lệ track ngắn (mỗi đại lượng một biểu đồ, không dùng trục kép) + bảng.

Biểu đồ vẽ bằng SVG (không cần mạng). Màu cố định theo đối tượng: yolo11n xanh, yolov8n cam; lớp: xe máy xanh ngọc,
ô tô vàng, xe tải hồng, xe buýt xanh lá (bảng màu đã kiểm tra cho người mù màu). Mọi số liệu trong tooltip đều có
trong bảng bên cạnh; rê chuột hoặc Tab bằng bàn phím đều xem được.

## 7. Số liệu cho báo cáo: `./run.sh report` (v1.0)

Lệnh chạy lần lượt cho **mọi video** trong `data/videos/` (hoặc `--videos a.mp4 b.mp4`):

1. probe: độ phân giải, fps, thời lượng, codec.
2. Trạng thái cảnh: có vạch dừng không, tìm bằng cách nào (`pair` / `single_edge` / `manual`), độ dày, số xe qua
   vạch lúc hiệu chỉnh, số vạch làn, vỉa hè, ô đèn, cảnh tự động hay đã sửa tay.
3. `process` với cặp đang dùng (`detector.active` + `tracker.active`) trên cả video: FPS pipeline, FPS thực tế
   (gồm đọc video), ms từng phần (detect / track / cảnh / vẽ), số vi phạm từng loại, số ID. Ảnh bằng chứng + CSV
   lưu như khi chạy web.
4. `compare` 2 detector × 2 tracker trên `report.compare_frames` frame đầu (mặc định 900).

Sau đó đọc kết quả `eval` **mới nhất** (không chạy lại), thông tin môi trường (`/etc/nv_tegra_release`, GPU, phiên
bản thư viện, `OPENBLAS_NUM_THREADS`) và ghi `outputs/report/report_<thời điểm>.md` + `.json` (số liệu thô).
Lớp có dưới `report.min_gt_per_class` (30) box GT bị đánh dấu `*` "AP chưa ổn định". Ô nào không có dữ liệu ghi
`-`, không tự điền số. Mục cuối của file .md là danh sách giả định/hạn chế tự sinh, cần đọc và sửa lại trước khi dán
vào báo cáo.

Thời gian chạy phụ thuộc độ dài video: process chạy hết video một lần, compare chạy 900 frame × 2 detector rồi
4 lượt tracker (DeepSORT chậm nhất). Muốn nhanh: `--skip-compare` hoặc `--max-frames 1800`.

**Tìm chỗ chậm của DeepSORT**: `./run.sh bench-track video_moi.mp4 --trackers deepsort --profile` in hai bảng
cProfile (theo `cumulative` = gồm hàm con, theo `tottime` = chỉ thân hàm) và lưu
`outputs/evaluation/profile_deepsort_<video>_<detector>.txt` (+ `.prof`). Nếu đứng đầu là các hàm của `reid.py` /
torch thì nghẽn ở ReID trên GPU; nếu là `linear_assignment`, `distance`, `_nn_cosine_distance` hay các hàm
numpy/scipy thì nghẽn ở phần ghép cặp trên CPU (thường do OpenBLAS nhiều luồng). Profile làm chậm thêm khoảng
10–30%, chỉ dùng để so tỉ lệ giữa các hàm.

## 8. Cấu trúc thư mục

```
traffic_monitor/
├── README.md, CHANGELOG.md, requirements.txt, constraints.txt
├── install.sh            cài gói thiếu (không sudo), kiểm tra torch/cv2/numpy
├── run.sh                lệnh chạy chính
├── check_env.py          kiểm tra môi trường, in PASS/WARN/FAIL
├── config/default.yaml   mọi đường dẫn, ngưỡng, cổng web, lựa chọn detector/tracker
├── scripts/convert_hevc.sh
├── tests/selftest.py     tự kiểm tra bằng video giả
├── tests/fake_roboflow.py    zip giả giống export YOLOv8 của Roboflow (test gt-import)
├── tests/synthetic_scene.py  video ngã tư giả (vạch, vỉa hè, đèn đổi pha, kẹt xe đè vạch) để test hiệu chỉnh cảnh
├── tests/bg_synthetic_bench.py  so sánh ảnh nền v1.0 / v1.1 trên video giả có ảnh nền thật (./run.sh bench-bg --synthetic)
└── src/
    ├── common/           config, logger, video_source (file/camera), drawing, convert_video
    ├── detectors/        base.py (interface), class_map.py, yolo_detector.py (engine/pt), bench.py
    ├── trackers/         base.py, bytetrack.py (tự viết), deepsort_tracker.py, reid.py (ReID theo lô), stats.py, bench.py
    ├── scene/            geometry, background (ảnh nền v1.1), bench_background, edges, stop_line, lanes, sidewalk, traffic_light, zones, scene_io, calibrate, overlay, runtime
    ├── violations/       rules.py (luật vi phạm), evidence.py (ảnh + CSV)
    ├── ground_truth/     extract_frames, pre_label, pack_roboflow, cli, import_roboflow
    ├── evaluation/       det_metrics.py (AP, P/R/F1, nhầm lẫn, kích thước), evaluate.py, compare.py, plots.py
    ├── pipeline/         frame_pipeline.py (xử lý 1 frame), session.py (luồng nền + JPEG), process.py (chạy trọn video)
    ├── report/           build_report.py (./run.sh report)
    └── web/              app.py (Flask) + static/ (index.html, app.js, scene_editor.js, violations.js, charts.js, evaluation.js, style.css)
```

Thư mục do chương trình tự tạo (không có trong zip): `data/videos`, `data/videos_original`,
`data/ground_truth/{frames, labels_prelabel, preview, gt}`, `outputs/{logs, snapshots, scene, violations, evaluation, processed, report, bg_compare}`.

## 9. Đọc kết quả

- `./run.sh check`: **PASS** đạt, **WARN** lưu ý (thiếu thứ của mốc sau, video HEVC…), **FAIL** phải sửa.
  Cuối cùng in tổng số PASS/WARN/FAIL. Mã thoát 1 nếu có FAIL.
- Tab Giám sát, khung *Trạng thái*: *FPS xử lý tối đa* là tốc độ pipeline nếu không bị giới hạn theo fps gốc;
  *Thời gian (ms)* tách thời gian đọc frame, xử lý, mã hóa JPEG.
- Log: `outputs/logs/<ngày>.log`.
- **Chỉ số detector** (eval): mAP50 là chỉ số chính để so hai detector; P/R/F1 ở conf 0.25 cho biết lúc chạy thật
  detector bỏ sót (R thấp) hay báo thừa (P thấp). Recall theo kích thước giải thích xe máy nhỏ ở xa có bị bỏ sót
  nhiều không. Ma trận nhầm lẫn cho biết nhầm lớp nào sang lớp nào (vd. xe tải ↔ ô tô). AP của lớp ít box GT
  (xe tải, xe buýt trong bộ GT hiện tại) chỉ mang tính tham khảo.
- **Chỉ số tracker** (compare): không có ground truth ID nên không tính được MOTA/IDF1. Dùng số ID (gần số xe thật
  là tốt), tỉ lệ track ngắn (ID hay bị đứt) và độ dài track TB, cộng với xem tận mắt trên web.
- **FPS**: `compare` = 1000/(ms detect + ms track), chỉ phần lõi. `process` / report có thêm cảnh, vi phạm, vẽ và FPS
  thực tế gồm cả đọc video. Web còn thêm mã hóa JPEG. Khi báo cáo nên ghi rõ đang nói FPS nào.
- **Vi phạm**: kiểm tra từng ảnh `*_scene.jpg` để đếm báo đúng / báo nhầm; số trong CSV là số hệ thống báo, chưa
  phải số vi phạm thật.

## 10. Lỗi hay gặp

| Hiện tượng | Cách xử lý |
|---|---|
| `./run.sh: Permission denied` | `chmod +x run.sh install.sh check_env.py scripts/*.sh` |
| `numpy == 1.23.5` FAIL | Có gói vừa nâng numpy. `pip install numpy==1.23.5 --no-deps`, tìm gói gây ra và cài lại bằng `--no-deps` |
| `OpenCV có GStreamer` FAIL / có `opencv-python` từ pip | `pip uninstall opencv-python opencv-python-headless opencv-contrib-python` để dùng lại OpenCV hệ thống |
| Video FAIL "OpenCV không đọc được" | `./run.sh convert <ten_file>` |
| Web vẫn hiện giao diện cũ sau khi cập nhật | Bấm **Ctrl+F5** trên trình duyệt (sau mỗi lần cập nhật phiên bản) |
| Web không mở được từ laptop | Kiểm tra `./run.sh web` đang chạy, đúng IP `192.168.0.47`, cổng 8080; cổng bị chiếm thì `./run.sh web --port 8081` |
| Web chạy nhưng tắt khi đóng VS Code | Chạy trong `tmux`/`screen`, hoặc `nohup ./run.sh web > outputs/logs/web.out 2>&1 &` |
| Camera không mở | `ls /dev/video*`; thử `camera.backend: v4l2` trong config |
| Trạng thái *Lỗi* ngay sau *Bắt đầu*, có chữ `Không nạp được` | Engine và .pt đều lỗi; chạy `./run.sh check --models` và gửi output |
| `check --models` báo WARN "đang dùng .pt" | Engine không nạp được (thường do build bằng TensorRT khác); vẫn chạy được nhưng chậm hơn, gửi dòng lỗi để xử lý |
| Mọi thứ chậm bất thường, nhất là DeepSORT "ghép cặp" hàng trăm ms | Kiểm tra `OPENBLAS_NUM_THREADS` (run.sh mặc định đặt 1); đừng chạy python trực tiếp mà bỏ qua run.sh |
| Chọn DeepSORT thì video chậm hẳn | Bình thường nếu ReID tốn nhiều ms (xem *Tracker* → ReID); video phát chậm lại chứ không bỏ frame. Đo bằng `./run.sh bench-track` |
| Lỗi `No module named pkg_resources` khi dùng DeepSORT | `pip install "setuptools<70"` trong venv |
| Calibrate: "Không tìm thấy vạch dừng" | Xem `background.jpg` / `edges.jpg`; thêm vạch dừng bằng nút trên web rồi kéo hai đầu, Lưu, sau đó chạy lại với `--keep-stop-line` |
| Vạch dừng tìm được bị ngắn / lệch | Xem `background.jpg` có còn xe che vạch không; kéo hai đầu trên web, rồi `--keep-stop-line` |
| Calibrate: "ảnh nền có độ tin cậy thấp" / vạch dừng ở vùng kém tin cậy | Xem `confidence.jpg` (vùng đỏ = ít frame sạch). Video quá ngắn hoặc tắc suốt: quay dài hơn; nếu chạy `--no-track` thì chạy lại có detector; tăng `scene.background_frames` |
| DeepSORT chậm dù đã OPENBLAS 1 luồng | `./run.sh bench-track video_moi.mp4 --trackers deepsort --profile` và gửi phần bảng in ra |
| Calibrate: không tìm thấy đèn | Xem `lights_heat.jpg`; tăng `scene.traffic_light.search_seconds`, hoặc *Thêm ô đèn* trên web và kéo ô quanh đèn |
| Đèn đọc sai màu (vd. đèn xanh ngả lam) | Chỉnh dải Hue trong `scene.traffic_light.hsv`, hoặc thu nhỏ ô đèn cho chỉ ôm bóng đèn |
| `gt-import`: "KHÔNG có file nhãn .txt" | Export nhầm định dạng: Export lại chọn **YOLOv8** |
| `gt-import`: "export ... không khớp ảnh gốc" | `frames/` đã bị tạo lại sau khi upload (ảnh khác): cần đúng bộ ảnh đã upload, hoặc tạo version Roboflow không Resize |
| `eval`: mAP rất thấp ở lớp xe tải / xe buýt | Xem cột GT: lớp quá ít box thì AP dao động mạnh, ghi chú trong báo cáo |
| Khung Vi phạm báo "Đang tắt" | Chạy hiệu chỉnh cảnh cho video đó (mục 4b), rồi bấm Bắt đầu lại |
| Báo vượt đèn đỏ / đè vạch sai hàng loạt | Thường do vạch dừng lệch hoặc mũi tên "xe tới" sai phía: sửa trong trình sửa cảnh, *Tính lại vùng*, Lưu |
| Xe đỗ trên vỉa hè bị báo lên vỉa hè | Track bị đứt rồi nối nhầm với xe đi trên đường; tăng `violations.sidewalk.min_frames_on_sidewalk` |
| `gt-extract` báo không thấy model gán sơ bộ | Kiểm tra `models.prelabel.weights` trong config trỏ đúng `yolo11s.pt` |
| `gt-extract` lỗi khi import ultralytics | Gửi log; không cài lại ultralytics có kèm deps (sẽ kéo opencv-python) |
| Roboflow để ảnh ở *Unannotated* | Kiểm tra đã upload nguyên file zip (không giải nén); gửi ảnh chụp màn hình |
| `convert` bằng gst lỗi | Dùng `./run.sh convert <file> --method ffmpeg` (chậm hơn, CPU) |

## 11. Hạn chế và giả định (dùng cho báo cáo)

Hạn chế của phương pháp:
- Detector dùng trọng số **COCO**, không huấn luyện lại trên dữ liệu ngã tư Việt Nam. COCO không có lớp xe bán tải /
  van riêng (thường bị nhận là `car`), xe máy chở nhiều người hoặc chở hàng dễ bị bỏ sót hoặc tách box.
- Ground truth chỉ 100 frame của một video; số box xe tải và xe buýt rất ít nên AP của hai lớp này không ổn định.
  GT được gán sơ bộ bằng yolo11s rồi sửa tay, có thể còn sót xe nhỏ ở xa.
- Không có ground truth ID nên tracker chỉ so bằng chỉ số gián tiếp (số ID, track ngắn, độ dài track).
- Ảnh nền (v1.1): vật đứng yên suốt cả video mà detector không nhận ra (xe đỗ hẳn, rào chắn) vẫn thành nền; chạy
  không có detector (`--no-track`) thì xe đứng chờ quá lâu có thể còn vết trên ảnh nền (được tô đỏ trong `confidence.jpg`).
- Cảnh hiệu chỉnh cho **một hướng xe tới** và một đèn chính. Camera phải đứng yên; rung hoặc đổi góc là phải hiệu
  chỉnh lại. Mép vỉa hè mờ, bị xe đỗ che hoặc góc ngã tư cong dễ tìm sai (sửa tay trên web).
- Màu đèn đọc bằng ngưỡng HSV trong ô đèn cố định: lóa nắng, đèn LED nhấp nháy theo tần số máy quay, hoặc đèn bị
  che có thể đọc sai. Đèn vàng bị bỏ qua (không tính vượt đèn vàng).
- Vi phạm xét theo **điểm tiếp đất** (giữa cạnh dưới box): box bị che một phần làm điểm này nhảy, có thể gây báo
  nhầm hoặc bỏ sót. Độ tin cậy ghi trong CSV là độ tin cậy detect trung bình, không phải xác suất vi phạm.
- DeepSORT chạy ReID trên GPU dùng chung với detector, nên FPS thấp hơn ByteTrack nhiều trên Jetson.

Giả định chưa kiểm chứng được trên Jetson của nhóm:
- Pipeline GStreamer chuyển HEVC (`nvv4l2decoder` → `nvv4l2h264enc` → `mp4mux`), chế độ `video.decoder: gstreamer_hw`
  và bảng góc xoay → `flip-method` (90° → 3).
- Các ngưỡng `scene.*` và `violations.*` được chỉnh trên video ngã tư giả (`tests/synthetic_scene.py`, vạch dừng dày
  1/2/3/7 px đều tìm được) và một lần chạy video thật trước v1.0; chưa chỉnh lại trên video thật sau các sửa đổi v1.0.
- Tham số `scene.background` (v1.1) chọn trên video giả và trên `video_moi` với box lấy từ ground truth; chưa chạy
  calibrate v1.1 với YOLO thật trên Jetson, chưa đo thời gian trên Jetson.
- Tham số ByteTrack/DeepSORT là giá trị mặc định của bài báo / gói, chưa tinh chỉnh cho video ngã tư.
- `OPENBLAS_NUM_THREADS=1` làm phần ghép cặp DeepSORT nhanh hơn trên máy đóng gói; trên Jetson chưa có số đo
  (lần đo với 8 luồng: 127 ms/frame).
- Nếu engine không lưu tên lớp, code giả định thứ tự lớp COCO (đúng với engine export từ `yolo*n.pt`).
- Bitrate 10 Mbps cho H.264 1080p30 là giá trị ước lượng.
