# CHANGELOG

## v1.1 – 2026-12-19 – Ảnh nền: thay trung vị bằng "trung vị trên frame sạch" + bản đồ tin cậy

Lý do: trung vị theo thời gian chỉ đúng khi mặt đường lộ ra > 50% thời gian tại mọi pixel; ở vạch dừng xe chờ đèn đỏ
đè vạch gần hết pha đỏ, giờ cao điểm còn tắc liên tục, nên ảnh nền còn xe và vạch dừng bị che (góp ý của cô). Bản vá
v1.0 (bỏ box xe) vẫn chỉ dùng 60 s đầu và rơi về trung vị thường khi 60 s đó tắc.

Thay đổi:
- `src/scene/background.py`: hàm mới `estimate_background` - lấy mẫu phân tầng trên cả video (seed cố định), tiền
  cảnh = chuyển động (frame t so với t+3) ∪ box xe YOLO, bù phơi sáng, chọn frame sạch theo ô 16×16 (ít nhất 10% số
  frame), lấy cụm màu đông nhất (Y, B−G, R−G) trong các frame sạch rồi trung vị trong cụm; trả thêm bản đồ tin cậy.
  `median_background`, `masked_median_background` giữ lại để so sánh.
- `calibrate`: nạp detector trước, tính ảnh nền một lần bằng cách mới (bỏ bước tính lại trung vị bỏ box sau tracking),
  ghi `confidence.jpg`, `stats.background`, `stop_line.bg_confidence`; cảnh báo khi > 10% ảnh nền kém tin cậy, khi vạch
  dừng nằm ở vùng kém tin cậy, hoặc khi chỉ có chuyển động (không có detector). Tách `analyse_background()` dùng chung.
- Config mới `scene.background` (mặc định `method: clean`; `method: median` để quay lại cách cũ); `background_frames` 60 → 80.
- Lệnh mới `./run.sh bench-bg <video>` (`src/scene/bench_background.py`): so sánh 4 cách (trung vị v1.0, trung vị bỏ box
  v1.0, v1.1 chỉ chuyển động, v1.1 đầy đủ) - số ứng viên vạch dừng, độ tin cậy, MAE nếu có ảnh nền thật; box xe lấy từ
  detector hoặc từ ground truth (`--gt`, `--drop` để giả lập detector bỏ sót). `./run.sh bench-bg --synthetic` chạy
  trên video giả kẹt xe có ảnh nền thật (`tests/bg_synthetic_bench.py`).
- `tests/synthetic_scene.py`: video kẹt xe (`make_queue_video`, xe đè vạch, người đi bộ không có box, độ sáng dao động);
  `FakeDetector.detect_at` để lấy box theo số frame khi lấy mẫu không liên tiếp.
- Web: danh sách ảnh kiểm tra của cảnh có thêm `confidence.jpg`.
- `edges.hough_segments`: đọc được kết quả HoughLinesP của cả OpenCV 4.x (N,1,4) và OpenCV 5 (N,4).

Số đo (`outputs/bg_compare/`): video giả tắc 60 s đầu - MAE vùng vạch dừng: trung vị v1.0 23.9, trung vị bỏ box v1.0
23.9 (cả hai 0 ứng viên vạch dừng), v1.1 4.6 (tìm được vạch); bỏ 30% box: v1.0 26.2, v1.1 6.3. `video_moi.mp4` với box
từ ground truth: trung vị v1.0 còn 2 ô tô + xe máy trên vạch, v1.1 sạch, tin cậy trung bình 0.98.

Đã tự kiểm tra: selftest 95 PASS, 1 FAIL trên máy không có GPU/DeepSORT (mục `report: có số eval + compare + process`
cần DeepSORT; bản v1.0 trên cùng máy cũng FAIL đúng mục này: 90 PASS, 1 FAIL). 5 kiểm tra mới cho ảnh nền đều PASS.
Chưa kiểm tra trên Jetson: calibrate v1.1 với YOLO TensorRT thật, thời gian chạy.

## v1.0 – 2026-11-21 – Vạch dừng mảnh, giữ vạch kẻ tay, report cho báo cáo

Sửa từ lần chạy video thật (calibrate báo 0 ứng viên vạch dừng):
- Vạch dừng mảnh (1–4 px): Canny chỉ thấy một mép nên cách ghép cặp hai mép không bao giờ ra. Thêm chế độ
  **biên đơn** (`scene.stop_line.single_edge`): với mỗi biên gần ngang, thử dải sơn dày 1.5/2/3/4 px ở hai phía và
  kiểm tra sơn sáng hơn hai bên như cũ. Ảnh biên dùng để tìm vạch dừng làm mờ nhẹ hơn (`blur: 3`) để không xóa mất
  vạch mảnh. Khi hai cách cùng thấy một vạch thì ưu tiên ghép cặp.
- Vạch bị cụt vì xe dừng chờ đèn đỏ đè lên vạch trong ảnh trung vị: sau bước tracking, tính lại ảnh nền bằng trung
  vị **bỏ pixel trong box xe** (`background.masked_median_background`), rồi tìm lại vạch dừng, làn, vỉa hè trên ảnh
  nền mới (ghi lại `background.jpg`, `edges.jpg`).
- Độ dày vạch đo bằng mặt cắt dọc (`measure_thickness`), đường giữa được căn vào giữa phần sơn. Trước đây độ dày
  lấy theo khoảng cách hai mép nên vạch mảnh bị ghi sai, vùng đè vạch sai theo.
- Đèn chính: lúc xe qua vạch dùng màu đọc ngay ở frame đó (nếu rõ) thay vì trạng thái đã lọc (trễ vài frame lúc
  đổi đèn).
- `calibrate --keep-stop-line` và ô *giữ vạch dừng đã kẻ/sửa tay* trên web: giữ vạch dừng của cảnh đang có
  (`mode: manual`), tính lại phần còn lại. Nếu không có xe nào qua vạch thì giữ cả phía xe tới cũ.

Thêm:
- `./run.sh bench-track ... --profile`: cProfile quanh `tracker.update`, in 15 hàm nặng nhất (theo cumulative và
  tottime), lưu `profile_<tracker>_<video>_<detector>.txt/.prof`. Dùng để tìm chỗ chậm của DeepSORT trên Jetson.
- `./run.sh report` (`src/report/build_report.py`): với mọi video: probe, trạng thái cảnh, process cả video (FPS,
  ms từng phần, vi phạm), compare 2×2; đọc eval mới nhất; thông tin môi trường. Ghi `outputs/report/report_<ts>.md`
  + `.json`. Lớp ít GT được đánh dấu. Config mới: mục `report`.
- `src/pipeline/process.py` tách thành `run_process()` trả về dict tổng kết (dùng chung cho `process` và `report`);
  tổng kết in thêm FPS thực tế và ms từng phần.
- README bản cuối: tổng quan, sơ đồ kiến trúc, quy trình từ đầu tới báo cáo, cách đọc từng chỉ số, hạn chế và giả định.

Đã tự kiểm tra: selftest 93/93 PASS (thêm: vạch dừng 2 px, ảnh nền che xe, `--keep-stop-line`, `run_process`,
report với detector giả, bảng profile); trên video giả vạch dày 1/2/3/7 px đều tìm được, độ dày đo 2.0/2.0/3.0/7.0
(vạch 1 px đo thành 2.0, có thể do nén video làm nhòe), tâm vạch lệch ≤ 0.5 px.
Chưa kiểm tra trên Jetson: toàn bộ phần mới với video thật, profile DeepSORT, thời gian chạy report.

## v0.8 – 2026-11-21 – Tab Đánh giá và so sánh hoàn chỉnh

Thêm:
- `src/web/static/charts.js`: biểu đồ SVG không cần thư viện ngoài: cột nhóm, đường PR có đường dóng theo chuột,
  bản đồ nhiệt; một tooltip dùng chung (giá trị trước, tên sau), xem được bằng chuột và phím Tab; tên lấy từ dữ liệu
  chèn bằng textContent; vùng bắt chuột rộng hơn chính cột; chữ không chặn chuột.
- Tab Đánh giá: chọn lần chạy eval / compare cũ, lọc detector và lớp (màu không đổi khi lọc), 7 phần
  (tổng quan, theo lớp có chọn chỉ số, đường PR, ma trận nhầm lẫn, recall theo kích thước, ảnh lỗi phóng to
  có phím ← → / Esc, so sánh detector × tracker), cảnh báo lớp ít box GT, tải zip trọn một lần chạy.
- API: `/api/evaluation/runs`, `/api/evaluation/summary?eval=&compare=&full=1`, `/api/evaluation/zip/<run>`; `/favicon.ico`.
- Bảng màu: detector xanh/cam, 4 lớp xanh ngọc/vàng/hồng/xanh lá (đã chạy kiểm tra phân biệt màu cho người mù màu).

Sửa trong lúc làm (thấy qua ảnh chụp trình duyệt): biểu đồ đầu mỗi hàng đôi bị thu nhỏ (đo bề rộng trước khi
lưới đủ ô); chữ "Precision" đè số 1.0; số trong ô ma trận chặn tooltip; nhãn trục "10" hiện thành "1".

Đã tự kiểm tra: selftest 85/85 PASS; thử bằng Chrome: tooltip cột / đường PR / ô ma trận, lọc detector và lớp,
đổi chỉ số, ảnh lỗi phóng to + phím, Tab bàn phím, tải zip; không có lỗi JS.

## v0.7.1 – 2026-11-21 – Sửa đánh giá sai khi Roboflow còn bước Resize

Lần chạy đầu trên Jetson: export Roboflow là 512x512 (version còn Resize) trong khi ảnh gốc 886x390. v0.7 dùng
ảnh export đã bị kéo méo để đánh giá -> xe bị bóp ngang, YOLO bỏ sót gần hết xe máy (recall xe máy 0.2%),
số liệu không phản ánh đúng model.

Sửa:
- `gt-import` tự nhận ra kiểu resize của Roboflow (kéo giãn / thu nhỏ + viền) bằng cách so ảnh export với ảnh gốc,
  đưa nhãn về tọa độ ảnh gốc và dùng ảnh gốc trong `frames/` để đánh giá. Không cần export lại.
- Báo cáo nhập có dòng "Roboflow đã resize: ..."; cột `roboflow_resize` trong `gt_manifest.csv`.
- Thông báo lỗi tách riêng "Không tìm thấy file" và "Không phải file zip hợp lệ".
- `tests/fake_roboflow.py` mô phỏng resize stretch / letterbox 512x512; selftest 79/79 PASS (nhãn về ảnh gốc sai lệch 0).

## v0.7 – 2026-11-21 – Ground truth bước 2, đánh giá detector, so sánh detector × tracker

Thêm:
- `./run.sh gt-import <zip>` (`src/ground_truth/import_roboflow.py`): kiểm tra data.yaml + file .txt (báo rõ nếu
  export chỉ có ảnh), gộp train/valid/test, ánh xạ lớp theo TÊN, tách tên gốc khỏi tên Roboflow (`_jpg.rf.<mã>`),
  dùng lại ảnh gốc trong frames/, cảnh báo ảnh thiếu nhãn / lớp lạ / ảnh trùng / khác tỉ lệ; báo cáo nhập.
- `./run.sh eval` (`src/evaluation/`): P/R/F1 tại conf 0.25, AP50 & AP50-95 theo lớp (cách tính giống ultralytics,
  đã đối chiếu `ap_per_class`: trùng 4 chữ số), ma trận nhầm lẫn có lớp nền, đường PR, recall theo kích thước,
  bỏ qua xe nhỏ (`--min-box-size`), ảnh lỗi TP/FP/FN, CSV + biểu đồ PNG.
- `./run.sh compare <video>`: 2 detector × 2 tracker trên cùng detection: FPS, ms detect/track/ReID, số ID,
  tỉ lệ track ngắn, độ dài TB; CSV + biểu đồ.
- Tab **Đánh giá và so sánh**: bảng tổng hợp, bảng theo lớp, biểu đồ, ảnh lỗi, bảng detector × tracker, link CSV.
- `check_env` báo số ảnh GT bước 1 / bước 2.
- `tests/fake_roboflow.py`; selftest 77/77 PASS (export giả với tên lớp ABC, zip thiếu nhãn, detector hoàn hảo
  -> mAP50 0.995 và P = R = 1, detector bỏ sót -> recall đúng giá trị mong đợi, compare, API web).

Biểu đồ: bảng màu phân loại đã kiểm tra cho người mù màu; có chú thích + nhãn trực tiếp + CSV đi kèm.
**Chưa** chạy trên export Roboflow thật của bạn.

## v0.6 – 2026-11-21 – Phát hiện vi phạm + lưu bằng chứng

Theo lựa chọn của bạn: chỉ ghi khi đèn ĐỎ, **bỏ qua đèn vàng**.

Thêm:
- `src/violations/rules.py`: vượt đèn đỏ (trước vạch lúc đã đỏ -> qua hết dải vạch khi vẫn đỏ), dừng đè vạch
  (đứng yên trên dải vạch khi đỏ >= 15 frame), lên vỉa hè (từ mặt đường vào vùng vỉa hè >= 8 frame; xe đỗ sẵn không tính);
  mỗi track ghi 1 lần mỗi loại.
- `src/violations/evidence.py`: ảnh xe, ảnh toàn cảnh có đánh dấu, `violations.csv` (UTF-8 BOM cho Excel).
- Tab Giám sát: khung Vi phạm (đếm, lọc, ảnh xe, mở ảnh toàn cảnh, tải CSV); xe vi phạm khung đỏ trên video.
- `./run.sh process <video>`: chạy trọn video không cần web, có `--save-video`.
- `tests/synthetic_scene.py` thêm xe vượt đỏ, xe đè vạch, xe leo vỉa hè, xe đỗ vỉa hè; selftest 68/68 PASS.

Sửa trong lúc làm (phát hiện bằng video giả):
- Xe đã nằm trên vạch đúng lúc đèn chuyển đỏ bị báo vượt đỏ -> nay phải ở TRƯỚC vạch lúc đã đỏ.
- Xe đè vạch xuất phát lúc đèn vừa xanh bị báo vượt đỏ (bộ lọc đèn trễ 5 frame) -> nay cần cả màu đọc ở frame đó là đỏ.
- Hiệu chỉnh cảnh: xe đỗ / leo vỉa hè làm sai "rìa mặt đường" -> nay chỉ dùng xe đã đi qua vạch dừng.

Kết quả trên video giả: bắt đúng 3/3 vi phạm, 0 báo nhầm. **Chưa** chạy trên video_moi.mp4.

## v0.5 – 2026-11-21 – Hiệu chỉnh cảnh bằng phát hiện biên

Theo lựa chọn của bạn: vượt đèn đỏ = đi qua hết vạch dừng khi đỏ (dừng trên vạch chỉ là "đè vạch");
vùng chờ = dải trước vạch dừng; mọi vùng tìm bằng **phát hiện biên** (bỏ SegFormer); sai thì **kéo thả trên web**.

Thêm:
- `src/scene/`: ảnh nền trung vị; Canny ngưỡng tự tính + Hough; vạch dừng (cặp biên song song có sơn sáng ở giữa,
  tự hạ ngưỡng sáng, ưu tiên vạch liền, kéo dài tới hai đầu); vạch làn (Hough dốc, nối vạch đứt, liền/đứt);
  vỉa hè (mép bó vỉa bằng biên + vùng xe chạy); đèn (đốm đỏ + đốm xanh ngược pha theo thời gian, HSV, lọc
  ổn định); vùng chờ + vùng đè vạch; chọn vạch dừng / phía xe tới / đèn chính bằng YOLO + ByteTrack.
- `./run.sh calibrate <video>`: lưu `outputs/scene/<video>.json` + ảnh kiểm tra.
- Web: khung **Hiệu chỉnh cảnh** cuối tab Giám sát: chạy calibrate (tiến trình riêng, có tiến độ), trình sửa
  kéo thả (vạch dừng, vùng chờ, vùng đè vạch, làn, vỉa hè, ô đèn), tính lại vùng, đảo phía xe tới, chọn đèn chính, lưu.
- Tab Giám sát vẽ vùng + ô đèn theo màu, dòng *Đèn giao thông* hiện màu đèn chính; tự nạp lại cảnh khi lưu.
- `check_env` báo video nào chưa hiệu chỉnh cảnh / thiếu vạch dừng, đèn chính, vỉa hè.
- `tests/synthetic_scene.py`: video ngã tư giả; selftest thêm 15 mục (60/60 PASS).

Đã tự kiểm tra trên video giả: vạch dừng y=203.2 (thật 203.5), không nhầm vạch qua đường; 1 đèn duy nhất (bỏ biển
đỏ cố định và đèn hậu xe); 2 vạch làn (tâm vạch đứt 450 px, đúng); mép vỉa hè lệch < 1 px cả khi có và không có dữ
liệu xe; đọc đèn 400 frame không sai; web: chạy calibrate, kéo vạch, tính lại vùng, lưu, giám sát hiện "ĐỎ".
Sửa trong lúc làm: khi không có dữ liệu xe, vạch làn sơn liền từng bị chọn nhầm làm mép vỉa hè.
**Chưa** chạy trên video_moi.mp4: ngưỡng có thể phải chỉnh.

## v0.4.3 – 2026-11-19 – Sửa bước ghép cặp DeepSORT chậm, sửa lỗi ghi CSV của bench-track

Số đo v0.4.2 trên Jetson (video_moi.mp4, 300 frame) cho thấy giả thuyết của v0.4.2 KHÔNG phải nguyên nhân chính:
cắt ảnh 8.5 ms, ReID GPU 32 ms, nhưng **ghép cặp bên trong DeepSORT 150 ms** (p95 401 ms), trong khi cùng
bước đó chỉ khoảng 1.6 ms ở môi trường đóng gói.

Sửa:
- Đặt `OPENBLAS_NUM_THREADS=1` (trong `run.sh`, `src/__init__.py`, `check_env.py`) trước khi nạp numpy.
  GIẢ THUYẾT: OpenBLAS nhiều luồng tranh CPU với PyTorch/OpenCV làm phép nhân ma trận nhỏ chậm hàng trăm lần.
  Đổi được bằng biến môi trường, ví dụ `OPENBLAS_NUM_THREADS=4 ./run.sh bench-track ...` để so sánh.
- `bench-track` in giá trị OPENBLAS_NUM_THREADS ở đầu output.
- `bench-track` / `bench` lỗi `ValueError: dict contains fields not in fieldnames` khi ghi CSV (dòng DeepSORT
  có thêm cột chi tiết): nay gộp cột của mọi dòng.
- Giữ lại phần đệm lô ReID của v0.4.2 (không hại, giúp GPU ổn định).

## v0.4.2 – 2026-11-19 – Sửa DeepSORT chậm, sửa web hiện giao diện cũ

Sửa:
- DeepSORT trên Jetson đo được khoảng 343 ms/frame (khoảng 3 fps). Nghi nguyên nhân: số xe thay đổi mỗi frame
  nên kích thước lô ReID luôn đổi, mỗi kích thước mới GPU phải chọn thuật toán / dịch kernel lần đầu.
  Cách sửa: đệm lô ReID lên các mức cố định 8/16/32/64/128 và chạy thử (warmup) mọi mức lúc khởi tạo.
  Đây là GIẢ THUYẾT, cần số đo trên Jetson để xác nhận.
- Đo tách thời gian DeepSORT: cắt ảnh (CPU), GPU (có đồng bộ), phần ghép cặp của DeepSORT; hiện trong
  `bench-track` (dòng "chi tiết") và trên web (dòng Tracker).
- Web hiện giao diện cũ sau khi cập nhật: Flask 1.1 cho trình duyệt giữ file tĩnh 12 giờ. Nay đặt
  `SEND_FILE_MAX_AGE_DEFAULT = 0`, trang chủ không cache, đường dẫn JS/CSS có `?v=<phiên bản>`.
  Lần đầu sau khi cập nhật vẫn cần **Ctrl+F5** một lần để bỏ bản cũ đã lưu.

Đã tự kiểm tra: selftest 45/45 PASS; ReID cho đúng số đặc trưng với 1, 7, 9, 20, 150 crop (150 chia nhiều lô).

## v0.4.1 – 2026-11-19 – Sửa khựng khi đổi detector trên web

Sửa:
- Đổi YOLO11n ↔ YOLOv8n khi đang chạy bị khựng ở lần đổi đầu tiên, do detector thứ hai mới được nạp
  (engine + warmup) đúng lúc đổi. Nay **nạp sẵn cả hai detector khi bấm Bắt đầu** (`detector.preload_all: true`):
  bấm Bắt đầu chậm hơn một chút, nhưng đổi khi đang chạy chỉ là đổi con trỏ, không nạp lại.
- Khung Trạng thái → Detector hiện "lần đổi gần nhất X ms" để kiểm tra.
- Sửa dòng hướng dẫn trên web (tracker chỉ đổi khi bấm Bắt đầu).

Đã tự kiểm tra: selftest 44/44 PASS; web với `yolo11n.pt`/`yolov8n.pt` thật, đổi 3 lần liên tiếp: 0.0 ms mỗi lần.

## v0.4 – 2026-11-19 – Tracker ByteTrack / DeepSORT

Thêm:
- `src/trackers/bytetrack.py`: ByteTrack tự viết (theo lựa chọn của bạn): Kalman (cx, cy, a, h), ghép 2 vòng
  (box điểm cao, rồi box điểm thấp cho xe bị che), track mới phải ghép được ở frame sau mới hiện, giữ track
  mất dấu `track_buffer` frame, lớp của track bầu theo điểm detect; ghép cặp bằng `scipy.optimize.linear_sum_assignment`.
- `src/trackers/reid.py`: ReID MobileNetV2 của deep-sort-realtime, tiền xử lý cả khối bằng numpy và một lần
  forward FP16 mỗi frame; mô hình nạp một lần dùng chung.
- `src/trackers/deepsort_tracker.py`: DeepSort(embedder=None, nn_budget=100), truyền đặc trưng tự tính;
  chỉ trả track đã xác nhận và được ghép ở frame hiện tại.
- `src/trackers/stats.py`: số ID, track đang theo, track kết thúc, tỉ lệ track ngắn, độ dài TB, quỹ đạo.
- Tab Giám sát: vẽ `#ID lớp` + quỹ đạo, dòng *Tracker* trong khung Trạng thái, thời gian track/ReID;
  ô Tracker khóa khi đang chạy (chỉ đổi khi bấm Bắt đầu, theo lựa chọn của bạn).
- `./run.sh bench-track <video>`: detect một lần, chạy cả 2 tracker trên cùng detection, lưu CSV.
- `install.sh` cài scipy (<1.11) và deep-sort-realtime 1.3.2 `--no-deps` nếu thiếu; `check_env` kiểm tra scipy.
- Detector nhận ngưỡng conf theo từng lần gọi (ByteTrack cần 0.1, DeepSORT 0.25).

Sửa:
- Khối chữ trên video nhỏ hơn, nền trong hơn, cỡ chữ theo bề rộng ảnh (không che box như v0.3).

Đã tự kiểm tra: selftest 43/43 PASS (thêm test 2 xe giả, một xe bị che 5 frame: cả 2 tracker giữ đúng ID).
Đặc trưng ReID theo lô so với `MobileNetv2_Embedder.predict` gốc: cosine 1.0, sai khác 0.0. Chạy thật
`bench-track` và web với `yolo11n.pt` + DeepSORT (CPU). **Chưa** có số ms trên GPU Jetson.

## v0.3 – 2026-11-19 – Detector YOLOv8n / YOLO11n

Thêm:
- `src/detectors/yolo_detector.py`: một lớp `YoloDetector` cho cả hai model; thử `.engine` trước rồi `.pt`,
  warmup 3 lần, chỉ giữ 4 lớp COCO và đổi tên sang lớp đề tài, kiểm tra model đúng là COCO, đo thời gian detect.
- Tab Giám sát: vẽ box theo màu lớp kèm độ tin cậy, đếm xe từng lớp, hiện backend và ms detect;
  đổi detector khi đang chạy (`POST /api/monitor/detector`), trạng thái "Đang nạp model".
- Bộ nhớ đệm detector dùng chung cho mọi phiên: bấm Bắt đầu nhiều lần không nạp lại model.
- `./run.sh bench <video>`: đo ms/frame, FPS detect, số box theo lớp của 2 detector trên cùng frame, lưu CSV.
- `./run.sh check --models`: nạp thử 2 detector, báo engine hay .pt.
- Config: `detector.max_det`, `detector.draw_conf`; version 0.3.

Sửa:
- Thông báo lỗi phiên giám sát có thêm tên loại lỗi.

Đã tự kiểm tra: selftest 38/38 PASS (Python 3.8, Flask 1.1.1, OpenCV 4.2, numpy 1.23.5). Chạy thật với
ultralytics 8.3.61 + `yolo11n.pt`/`yolov8n.pt`/`yolo11s.pt` trên CPU: fallback engine → .pt, lọc người, nhận
xe buýt, `bench`, `check --models`, đổi detector trên web (chụp màn hình bằng Chrome). **Chưa** kiểm tra được
nạp `.engine` (cần TensorRT trên Jetson). Số ms đo trên CPU ở môi trường đóng gói không đại diện cho Jetson.

## v0.2 – 2026-11-19 – Ground truth bước 1

Thêm:
- `./run.sh gt-extract`: cắt frame → gán nhãn sơ bộ → ảnh xem trước → zip phẳng Roboflow.
- `src/ground_truth/extract_frames.py`: chọn frame cách đều (bỏ 2 s đầu, 1 s cuối), đọc tuần tự bằng
  `grab()`/`retrieve()` nên số frame chính xác; tên ảnh `<video>_f<so_frame>.jpg`; `manifest.csv`.
- `src/ground_truth/pre_label.py`: gán sơ bộ bằng `yolo11s.pt` imgsz 1280 (cảnh báo nếu lỡ dùng model
  được đánh giá), ánh xạ COCO → `xe_may`, `o_to_con`, `xe_tai`, `xe_buyt`, file `.txt` rỗng cho ảnh không có xe.
- `src/ground_truth/pack_roboflow.py`: zip phẳng (ảnh + `.txt` cạnh nhau, `data.yaml`, `classes.txt`),
  tự kiểm tra zip, vẽ ảnh xem trước.
- README mục 5: quy trình Roboflow từng bước, cách tải zip về laptop, quy tắc gán nhãn chi tiết hơn.
- selftest thêm 9 mục cho ground truth (dùng predictor giả).

Sửa:
- `config/default.yaml`: version 0.2. Giữ 100 frame/video theo lựa chọn của bạn.

Đã tự kiểm tra: `py_compile`, `vermin` (Python 3.8), selftest 33/33 PASS trên Python 3.8 + Flask 1.1.1 +
OpenCV 4.2 + numpy 1.23.5. **Chưa** chạy được lời gọi ultralytics thật (môi trường đóng gói không tải được torch).

## v0.1 – 2026-11-19 – Khung project

Bản đầu tiên, làm lại từ đầu (không dùng code `~/traffic_project`).

Thêm:
- Cấu trúc module `src/common, detectors, trackers, scene, violations, ground_truth, evaluation, pipeline, web`.
- `config/default.yaml`: mọi đường dẫn (model trỏ sang `~/traffic_project`), ngưỡng, cổng web 8080,
  lựa chọn detector/tracker, tham số cắt frame (100 frame/video, bỏ 2 s đầu), tham số các mốc sau (giả định).
- `install.sh`: cài gói thiếu không cần sudo, ghim numpy bằng `constraints.txt`, kiểm tra torch/cv2/numpy.
- `check_env.py`: PASS/WARN/FAIL cho Python, thư viện, opencv-python từ pip, config, model, từng video
  (độ phân giải, codec, đọc frame đầu/giữa, tốc độ giải mã, video dọc, metadata xoay, HEVC), camera,
  gst/ffmpeg/ffprobe, ground truth, cổng web, dung lượng.
- `run.sh`: `web`, `check`, `probe`, `convert`, `selftest`; các lệnh của mốc sau in thông báo.
- Đọc video file (OpenCV/FFmpeg, tùy chọn GStreamer phần cứng) và camera C270 (GStreamer MJPG hoặc V4L2,
  luồng riêng lấy frame mới nhất).
- Chuyển HEVC → H.264: GStreamer phần cứng, dự phòng ffmpeg; chuyển file gốc sang `data/videos_original/`.
- Interface `BaseDetector`/`Detection`, `BaseTracker`/`Track`, ánh xạ COCO → 4 lớp.
- Phiên giám sát chạy nền: xử lý từng frame, giới hạn tốc độ theo fps gốc, stream MJPEG.
- Web Flask một cổng: tab Giám sát (chọn/upload video, chọn detector/tracker, xem video, trạng thái),
  tab Đánh giá và so sánh (khung rỗng). Tương thích Flask 1.1.1 có sẵn trên Jetson.
- `tests/selftest.py`: kiểm tra config, đọc video giả, phiên giám sát, mọi API web, check_env.

Đã tự kiểm tra trước khi đóng gói (môi trường làm việc, không phải Jetson):
- `py_compile` toàn bộ file `.py`; `vermin` xác nhận cú pháp tương thích Python 3.8.
- `selftest` 24/24 PASS trên Python 3.8.20 + Flask 1.1.1 + Werkzeug 0.16.1 + OpenCV 4.2.0 + numpy 1.23.5.
- Chạy web thật, gọi API và chụp màn hình giao diện bằng Chrome headless, không có lỗi JS.
