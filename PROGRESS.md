# PROGRESS — web_alpr_system

## Trạng thái hiện tại (cập nhật 2026-11-26 21:35 — xem mục "Train biển số bằng dataset Kaggle" mục 7 cho số mới nhất)
- Phase đã xong: **P0–P6 ✅ (A1–A8 ✅; A9/A10 thật cần webhook của người dùng) · P7 ✅ trong giới hạn đo được** — xem mục "P7".
- 17:20: chạy thử thật có người xem → sửa 7 lỗi (mục "Chạy thử thật có người xem"); `main.py --view` hiện khung YOLO.
- Test: `python -m pytest` → **219 passed** (26/11 17:18, gồm tích hợp đầu-cuối trên GPU với cả config mẫu và khối detector của config.yaml thật).
- Nguồn camera thật: app **iHanoi** trên Galaxy A34 (Android 16) qua USB/adb, xoay vòng **220 camera** (data/ihanoi_cameras.json).
- Watchlist `data/stolen_vehicles.txt` đang RỖNG → người dùng phải tự ghi biển xe bị mất.
- Discord: chưa đặt `ALPR_DISCORD_WEBHOOK` (cần người dùng tạo webhook — xem README) → A9/A10 chờ người dùng.

## Kết quả kiểm tra môi trường — `python tools/check_env.py`
| # | Mục | Kết quả |
|---|---|---|
| 1 | GPU | PASS — RTX 5050 Laptop, CC 12.0, driver 591.44 (CUDA 13.1), 8 GB |
| 2 | torch sm_120 | PASS — torch 2.11.0+cu128, cuDNN 9.19 |
| 3 | paddle GPU | FAIL (không dùng) — **Smart App Control chặn DLL Paddle** → Plan B |
| 4 | torch+paddle | SKIP |
| 5 | TensorRT | WARN — chưa cài (gói 1–2 GB); dùng ONNX |
| 6 | mss + DPI | PASS — 2560x1440, scale 150% |
| 7 | ổ đĩa | PASS |
| 8 | ONNX Runtime GPU | PASS — onnxruntime-gpu 1.32.0 (CUDA 13 qua pip extras) |
| 9 | torch + ORT chung process | PASS |
| 10 | RapidOCR GPU | PASS — PP-OCRv6 small, ~5 ms/crop |
| 11 | OCR GPU = CPU (chung cuDNN) | PASS — 24/24 chuỗi trùng, lệch score ≤ 0.007 |
Mục bắt buộc với `ocr.backend: rapidocr`: 1, 2, 8, 9, 10, 11.

## Quyết định kỹ thuật đã chốt
- **OCR: RapidOCR (Plan B)** — Paddle bị Smart App Control chặn; người dùng chọn Plan B.
- **Detector: ONNX** (yolo11n.onnx + plate_det.onnx, tự chọn theo .engine → .onnx → .pt). ONNX nhanh hơn PyTorch FP16
  (21.6 vs 25.6 ms/frame p50) và box trùng PyTorch ±1px (kể cả lô 8). TensorRT chưa cài.
- **Model biển: HF `Cuonglam/vn-lp-y26`** (MIT, YOLO26n, 1 lớp) — người dùng chọn; đã quét tĩnh pickle trước khi nạp.
- **Nguồn: điện thoại + adb screencap** (`phone_rotation.capture: adb`, 3 luồng ≈ 3–6 fps), KHÔNG cần cửa sổ trên PC.
  Cửa sổ scrcpy + mss (~10 fps) vẫn hỗ trợ (`capture: window`) nhưng chạy 24/24 thì người dùng thu nhỏ cửa sổ
  (đo được 713/750 nhịp rỗng). `tools/phone_mirror.py awake --keep-alive` giữ điện thoại thức (scrcpy --no-window).
- **change_threshold = 0.3** (đặc tả 2.0): đo trên camera iHanoi thật (video LIVE, 26/11): ngưỡng 2.0 bỏ 60/178 = 34%
  frame MỚI; 0.3 bỏ 0; ảnh y hệt có điểm 0 nên vẫn bị loại. GPU dư sức (~40 fps vs nguồn 3–6 fps).
- **Thứ tự DLL**: torch nạp trước, rồi `ort.preload_dlls(cudnn=False)` — `modules/gpu_env.prepare_gpu()` (mọi chỗ
  dùng ORT phải gọi). Ngược lại → torch lỗi `cudnn_cnn64_9.dll procedure not found`; preload cả cuDNN CUDA 13 → ngoại lệ
  0xc0000139.
- **Shape cố định** (mỗi shape mới tốn ~1.7–2s ở torch cuDNN v9 và ORT): predict `rect=False` (letterbox vuông 640),
  lô biển theo bucket (1,4,8,16), lô OCR bucket (4,8,16,32,48) độn ảnh xám 127, **1 model xe chung + BYTETracker riêng
  mỗi camera**, warm-up bằng ảnh CÓ box (bus.jpg + biển vẽ), **warm-up chạy TRONG thread T1** (cache cuDNN của PyTorch
  là thread_local), T0 chỉ bắt đầu khi T1 sẵn sàng.
- **Watchlist được chuẩn hoá** khi nạp (normalize — "51O-123.45" → 51D12345 để khớp chính xác được), cảnh báo theo số dòng.
- **Deskew**: projection profile (minAreaRect trên toàn điểm cạnh của Mục 5.3 trả 0° cho biển nghiêng 10° vì nền chi phối);
  sai số median 0.19°, p90 0.77°; chỉ xoay khi đỉnh ≥ 1.25× góc 0.
- **Biển 2 dòng cắt tại KHE thật** (projection ít mực nhất 30–70% chiều cao, chồng lấn 4%; không thấy khe → cắt giữa 8%):
  2 bộ × 120 biển giả: ≥ cắt giữa ở mọi cỡ (tổng +2/+3). Biển 2 dòng vẫn là điểm yếu: 18px ~3%, 24px ~45%, ≥32px ~90–100%
  (biển 1 dòng: ≥18px 96–100%) — giới hạn vật lý (mỗi dòng chữ chỉ 8–11px).
- **Discord khi ổ đầy (<500MB)**: không ghi ảnh nhưng VẪN gửi tin CHỮ (body JSON — Discord chỉ nhận payload_json trong multipart).
- **Vận hành 24/24**: main.py tự giữ điện thoại thức (`phone_rotation.keep_awake`, scrcpy ẩn, tự chạy lại), giữ PC không
  ngủ (SetThreadExecutionState, tự huỷ khi thoát), health_check: 15 phút không mở được camera → ERROR rõ ràng.
- find_code chịu nhầm OCR trong mã camera (CO69.1O, dấu phẩy, khoảng trắng) + đọc lại màn kết quả 1 lần nếu chưa thấy.
- OCR chọn kết quả `max_conf` (đúng Mục 5.3); "vote giữa biến thể" thử rồi — không hơn (trong nhiễu).
- Python 3.12.10; opencv-contrib-python 4.10.0.84 duy nhất; `lap` cho ByteTrack; YOLO_AUTOINSTALL=false + tắt telemetry
  ultralytics trong process (`modules/yolo_env.py`).

## Số liệu đo được
| Hạng mục | Kết quả |
|---|---|
| Capture (P2) | mss 10.01 fps, CPU 0.1%; adb screencap 3 luồng 5.7 fps (đo riêng), ~2.8 fps khi chạy cùng pipeline |
| Detector (P3, benchmark.py replay) | ONNX: xe p50 10.5 / p95 16.7 ms · biển 10.5/17.0 · tổng 21.6/33.0 ms · VRAM ~0.6 GB ≤ 2 GB ✅ |
| OCR (P4, evaluate.py 500 biển GIẢ) | raw 69.4% exact · clahe 63.6 · sharp 63.8 · bin 55.6 · combined 68.8% · theo chiều cao: 12–15px ~28%, 16–19 ~49%, 20–27 ~70%, 28–39 ~99%, ≥40 100% · ~8 ms/biển (3 biến thể) |
| Watchlist 50k biển | match p50 3.1 ms |
| Tích hợp đầu-cuối (A5) | đúng 1 ALERT, 2 file evidence, CSV SHA khớp, Discord (server giả) 1 tin 2 ảnh, trễ frame→ALERT ≤ 1.5s ✅ |
| Zero-disk (A1, test) | watchlist không khớp → 0 file được tạo ✅; soak 1h trên thiết bị thật: đang chạy |
| VRAM app (A3) | 2.93 GB (bộ đếm Windows theo tiến trình, chạy thật) ≤ 5 GB ✅ |
| Tự phục hồi (A6) | test Supervisor ✅; chạy thật: tắt adb server giữa chừng → scrcpy-awake tự mở lại, xoay vòng tự hồi phục, pipeline không dừng ✅ |
| Thoát sạch (A7) | main.py + Ctrl+Break → mã 0, ≤ 5s ✅ (test_main.py) |
| Xoay vòng camera | mở camera 14–48s/lần; app tự thoát màn camera sau ~90s → dwell 80s; 220 camera ≈ 6.4 giờ/vòng |

## P7 — train YOLO trên camera thật (bắt đầu 26/11 02:25)
Đo trên 53 khung video ĐÊM thật (iHanoi, 26/11 ~02:20) qua đúng `Detector` (tracker + ngưỡng 0.35):
| Cấu hình | Xe | Biển | ms/khung p50 |
|---|---|---|---|
| imgsz 640 (cũ) | 20 | 0 | 9.8 |
| tầng xe 704x1088 | 40 | 0 | 10.6 |
| 704x1088 + gộp người lái (`riders`) | 62 (40 ô tô + 22 xe 2 bánh) | 0 | 10.8 |
- Nguyên nhân bỏ sót: (1) thu 1080→640 làm xe máy xa còn vài px; (2) **ban đêm YOLO COCO nhận người lái là "person"**
  (0.67) chứ không phải "motorcycle" → pipeline chỉ lấy lớp xe nên bỏ hết xe máy. Sửa: `detector.vehicle_imgsz`,
  `detector.riders` + `merge_riders` (người chồng lên xe máy → 1 xe máy; người lẻ → "rider", box kéo xuống 35%; người
  trong ô tô → bỏ).
- **Biển ban đêm: 0** ở mọi cấu hình (kể cả CLAHE, gamma, phóng 2x, TTA). Ô tô gần nhất (box 169x212) có biển ~22x12 px,
  nhoè + chói đèn pha → ký tự ~2px: giới hạn vật lý của luồng iHanoi ban đêm, không train được.
- Thêm lọc biển phải nhỏ hơn xe (≤70% rộng, ≤50% cao): model biển từng trả "biển" = cả thùng xe tải.
- Dữ liệu: `main.py --collect-train` lưu frame mỗi 6s/camera → `debug_crops/train/images` (24h/500MB). Nhãn giả:
  `tools/pseudo_label.py` (3 lượt × WBF, ngưỡng 0.22 chọn bằng kiểm mắt: 0.30 bỏ sót người lái + ô tô gần). Train:
  `tools/train_yolo.py` (val = camera khác, ignore tô xám, degrade, freeze 10, AdamW lr 0.002). So sánh:
  `tools/compare_models.py`. Không tải gì thêm (chặn ultralytics tự tải Arial.ttf + model AMP).
- Model cũ (onnx 1088 + riders) so với nhãn thầy trên 134 khung (mỗi ảnh 1 phiên tracker — khung train cách nhau 6s,
  không thì ByteTrack chưa "xác nhận" track và che mất phát hiện): **vehicle_conf 0.35 → recall 0.46 / precision 0.70;
  0.25 → recall 0.80 / precision 0.73** → đổi `vehicle_conf: 0.25` (đặc tả 0.35). Dưới 0.25 không có tác dụng vì
  ByteTrack chỉ tạo track mới khi conf ≥ new_track_thresh 0.25. Xe báo nhầm chỉ tốn ~5 ms tầng biển; bỏ sót xe = mất biển.
- **Sự cố 05:22–05:49**: iHanoi "không phản hồi" (ANR) → vòng xoay kẹt 20 phút. logcat: "Input dispatching timed out
  (Application does not have a focused window)" — sau khi app mở lại, Android hiện hộp thoại xin quyền THÔNG BÁO, bộ xoay
  bấm Back/chạm khi app chưa có cửa sổ focus. Sửa: màn `anr` → force-stop + mở lại; màn `perm` → bấm "Không cho phép"
  (không cấp quyền); không gửi phím khi chưa có cửa sổ focus; 4 lần mở hỏng liên tiếp → khởi động lại app. Thử máy thật OK.
- Dữ liệu đêm 02:36–05:22: 1003 khung / 95 camera → 1178 nhãn xe giả (car 632, rider 347, truck 90, motorcycle 90,
  bus 19), biển 1 nhãn.
- **Fine-tune YOLO xe với thầy = chính yolo11n (02:30–07:00): KHÔNG hơn model gốc** (sau đó thầy yolo11x thì HƠN — xem dưới).
  v1 (nhãn đã gộp người lái): recall 0.51 → 0.42 (box bị gộp/kéo 2 lần). v2 (nhãn kiểu COCO, 1169 khung, 40 epoch,
  val = 15 camera chưa thấy): mAP50 0.58; qua đúng Detector: ở cùng precision ~0.72 recall 0.335 so với gốc 0.479; kiểm mắt
  4 khung ban ngày: hoà (v2 tách được 2 xe máy xa nhưng báo nhầm thân cây). Lý do: thầy = chính model nhỏ → không có kiến
  thức mới. Cần thầy lớn hơn (yolo11x.pt ~110MB, Ultralytics) — lệnh tải bị hệ thống chặn → chờ người dùng cho phép.
- **Chia ô lúc chạy (`detector.vehicle_tiles: 2`)** = cách "thầy" làm nhưng chạy thật: khung đầy đủ + 2x2 ô chồng 20% @704x1088,
  gộp NMS (bỏ box bị mép ô cắt). Val 163 khung: recall 0.48 → **0.74**, precision 0.72 → 0.60 (kiểm mắt: thêm người lái/xe máy
  xa thật + vài box nhầm ở rào chắn — xe nhầm chỉ tốn tầng biển vài ms), 17 → 65 ms/khung (nguồn chỉ 3–6 khung/s).
  Test tích hợp với đúng khối detector của config.yaml: 1 ALERT, trễ ≤ 1.5s ✅.
- **Biển — giới hạn của nguồn (đo 26/11 ban ngày):** 150 khung / 790 xe → model biển phát hiện 13, OCR hợp lệ 0; hạ
  plate_conf 0.30 → 0.06 chỉ thêm 2 biển. Biển thật cao 12–22 px (xe máy 2 dòng ~23x18 px: mỗi dòng ~8 px). Thầy OCR
  (PP-OCR det+rec trên crop phóng 4x) tìm 4 "biển" — cả 4 là dòng NGÀY GIỜ của camera. Thử độ phân giải logic 2x
  (`wm size 2160x4680`, đã trả lại 1080x2340 + density 400 của người dùng): ảnh KHÔNG nét hơn (Laplacian 132 vs 159) → luồng
  iHanoi chỉ chi tiết ≤ 1080 px + nén nặng. Màn camera của app chỉ dọc (khoá xoay ngang không xoay; đã trả auto-rotate).
  → Chỉ camera đặt gần/thấp mới cho biển đọc được: `tools/rank_cameras.py` chấm điểm camera (cỡ ô tô p90, biển phát hiện,
  OCR hợp lệ) → `data/camera_quality.json`; `phone_rotation.priority_file` → camera điểm ≥ 50 được ghé 3 lần/vòng (vẫn đủ
  220 camera, 234 lượt/vòng).
- Chấm lại 07:10 (1425 khung / 96 camera, cấu hình cuối có chia ô): biển phát hiện 13 → **34**, OCR hợp lệ **1** — biển ô tô
  THẬT 74x27 px ở `cam_c102_01` (kiểm mắt: biển trắng đọc được), camera này lên hạng 1 (điểm 80). Các biển xanh xe buýt ở
  đây bị model biển khoanh thiếu nửa trái → OCR không đủ ký tự. 12 camera điểm ≥ 50.
- Thêm chặn: box biển có tâm trong dải 8% trên cùng khung bị bỏ (dòng ngày giờ của camera OCR ra "biển hợp lệ").
- **12:05 người dùng đồng ý tải yolo11x.pt** (114.6 MB, Ultralytics v8.3.0, sha256 7bc158aa…, quét pickle sạch) làm THẦY.
  Gán nhãn lại 1429 khung: **8857 nhãn xe** (car 2940, motorcycle 1928, person 3363, truck 409, bus 217) — gấp 4.4 lần
  thầy yolo11n. Train YOLO11n (freeze 0, AdamW lr0 0.001, 40 epoch, ~70 phút; val = 22 camera chưa thấy, 1505 vật):
  mAP50 0.37 (epoch 1) → **0.559**. Qua đúng pipeline (chia ô 2x2, 299 khung val, nhãn thầy yolo11x — thước đo độc lập
  với yolo11n): **recall 0.648 → 0.724**, precision 0.666 → 0.646; ban ngày 56 khung: recall 0.641 → 0.738. 8/9 "biển" của
  model gốc là BIỂN HIỆU KFC trên mặt tiền bị nhận là "xe tải" — model mới hết lỗi này. Kiểm mắt ngã tư đông: model mới
  bắt thêm xe xa trong dòng xe, conf cao hơn (xe máy 0.82, buýt 0.9). → **ĐÃ THAY**: `detector.vehicle_model:
  data/models/vehicle_vn.engine` (→ vehicle_vn.onnx 704x1088, giống hệt .pt: recall 0.724). 202 test pass.
- **Chấm 217 camera (14:10, 2222 khung thật, model xe mới):** biển phát hiện 85, OCR "hợp lệ" 21 — kiểm mắt TỪNG lần:
  biển 1 dòng 14/14 ĐÚNG; biển 2 dòng 0/5 đúng (cao 21–32 px; vd "30X-xxx.xx" → <chuỗi sai>). Thử PP-OCR det+rec tự tách
  dòng (phóng 4–6x) trên 27 crop 2 dòng: không ra gì. → thêm `ocr.min_two_line_h_px: 32` (biển 2 dòng thấp hơn → không
  OCR, "không đoán" Mục 5.3). Chấm lại: **15 lần đọc hợp lệ, 15/15 đúng** (<biển thật, đã ẩn> ×9 …), 4 camera đọc được biển
  (cam_c041_08, c096_11, c075_08, c102_01), 29 camera điểm ≥ 50 → vòng xoay 278 lượt / 220 camera. 203 test pass.
- Thử nới box biển trước OCR (369 khung ban ngày, 25 biển phát hiện, cao 13–65 px): nới 12%/15% → "hợp lệ" 1 → 2 NHƯNG
  kiểm mắt: lượt thêm là ĐÈN HẬU bị OCR bịa ra chuỗi đúng định dạng, còn biển thật duy nhất (đọc đúng khi không nới) bị đọc
  SAI khi nới → KHÔNG áp dụng. (Model biển cũng hay khoanh nhầm đèn hậu/vành xe với conf 0.6–0.7 ngang biển thật.)
- 08:19: thu dữ liệu đợt 3 (125 camera chưa chấm) KHÔNG chạy được — điện thoại đã TỰ KHOÁ (màn khoá có bảo mật) sau
  khi soak dừng lúc 08:09 (scrcpy giữ thức tắt theo). Thêm `AdbDevice.is_locked()` (dumpsys window policy:
  showing=true + secure=true) → vòng xoay log ERROR rõ "đang KHOÁ — mở khoá bằng tay", bật sáng màn hình, chờ; KHÔNG
  thử mở khoá. Pin điện thoại 55% (02:28) → 24% (08:20) dù cắm USB của PC → health_check cảnh báo pin mỗi 10 phút
  (≤ 30% và đang giảm, hoặc ≤ 15%).
- Quyết định KHÔNG làm bộ đọc "đoán" ký tự ~8 px (train trên biển tổng hợp font khác, không có nhãn thật để kiểm, khuôn
  định dạng biển dễ "tưởng tượng" ra biển → báo nhầm người vô tội).

## Chạy thử thật có người xem (26/11 16:55–17:20) — lỗi tìm thấy và đã sửa
Chạy `main.py` trên điện thoại thật (220 camera iHanoi), theo dõi log + cửa sổ, sửa từng lỗi rồi chạy lại:
1. **Không có cách xem khung YOLO của hệ thống đang chạy** (`tools/live_view.py` chạy pipeline riêng, tranh điện thoại)
   → `main.py --view` (`modules/viewer.py`): T1 gửi khung MỚI NHẤT (chỉ giữ tham chiếu trong RAM), thread chính vẽ +
   `cv2.imshow`/`waitKey` thay cho sleep. Không ghi đĩa, không vẽ chuỗi biển. q/Esc đóng cửa sổ, hệ thống vẫn chạy.
   Đặt DPI-aware (không thì Windows phóng 150%, mờ) + đẩy cửa sổ lên trên 1 lần. Đo màu trong RAM: có khung ô tô/xe
   máy/người lái/biển, cập nhật liên tục.
2. **Video trong app đứng hình**: C069.10 có 51/54 khung y hệt nhau trong 30s (~45s/80s bị phí). Thêm
   `phone_rotation.freeze_skip_s: 20` — `RotatingSource` so khung với khung trước (xám 160x90, ngưỡng = change_threshold),
   không có khung mới ≥ 20s → `PhoneCameraRotator` bỏ sang camera kế (`stats.frozen_skips`, log WARNING).
3. **Lấy hình chậm**: khi app phát video, điện thoại nén PNG mất ~1.4s/ảnh (RAM máy 7.4/7.6 GB) → 3 luồng chỉ ~2 ảnh/s
   (soak 3 sáng nay cũng 1.6/s; số "5.7 fps" cũ đo trên màn tĩnh). `phone_rotation.adb_format: raw` +
   `adb_raw_rows: 1160`: `screencap | head -c N` lấy RGBA không nén của hàng 0..1160 (video 224..928 + tên/mã/địa chỉ
   camera y≈984–1118 → bằng chứng vẫn là vùng màn hình THẬT). Đo cùng điều kiện: **2.88 ảnh/s vs PNG 1.48**; chạy thật
   ~2.9 khung/s (trước ~2). Định dạng lạ → tự về PNG; màn đổi kích thước → thăm dò lại.
4. Test ghi lẫn vào `logs/app.log` thật (test A7 chạy main.py) → `ALPR_LOG_DIR` (test đặt thư mục tạm; từ 28/12 thay bằng `ALPR_ROOT`, gồm cả evidences/, outbox/, debug_crops/).
5. Ctrl+C in nhầm "Nguồn đã hết dữ liệu" → kiểm `stop_event` trước.
6. Console nhiễu mỗi lần chạy: ORT in "PyTorch uses CUDA 12.x ... install PyTorch for CUDA 13.x" và 5 dòng
   "[W:onnxruntime] No registered plugin EP device found for 'CUDAExecutionProvider'" (vô hại, CUDA EP vẫn chạy) →
   `gpu_env.prepare_gpu` nuốt dòng (a), `ort.set_default_logger_severity(3)` (lỗi thật vẫn hiện).
7. Log "Ưu tiên 29 camera..." in 2 lần (camera_meta đọc lại catalog) → dùng lại danh sách của bộ xoay.
- Không phải lỗi: mỗi lượt camera = 80s xem + 17–31s mở (điều hướng app). RAM ổn định 4.1–4.2 GB; 2 lần nhảy lên ~5.2–5.4 GB
  (17:05, 17:17) đều trùng lúc pytest chạy song song trên cùng GPU, sau đó tự giảm (nghi WDDM đẩy VRAM sang RAM khi
  tranh GPU) — không tăng dần. Raw screencap: lúc đang xem camera ~3.3 khung/s (PNG ~2.2). Ban đêm/chiều tối biển phát hiện ít, chưa đọc được biển hợp lệ nào trong lần chạy này.

## Train biển số bằng dataset Kaggle (26/11 17:45–19:20) — người dùng yêu cầu "nhấn mạnh biển số"
Người dùng đồng ý tải 3 bộ (tải công khai, không cần đăng nhập): tanhphp/vietnamese-license-plates (Apache 2.0, 1.11 GB),
miahuynh04/vietnamese-license-plate-detection (MIT, 366 MB), topkek69/vietnamese-license-plate-ocr (Apache 2.0, 36 MB,
có nhãn chữ). Giải nén an toàn vào `..\datasets_ext\kaggle\` (ngoài debug_crops — janitor). Không tải bộ license Unknown.
1. **Đo trước: OCR là khâu yếu nhất.** `tools/eval_ocr.py` (đúng PlateReader) trên 400 rồi 1007 biển thật có nhãn:
   rapidocr chỉ đúng **71.5%** trong các lần đọc "hợp lệ" (cỡ gốc), 45% ở 20 px, 36% ở 14 px — lỗi chủ yếu MẤT ký tự,
   nhầm 6→5, 9→5, D→0. Trên iHanoi thật cũng có 1/15 lần đọc SAI ("<biển thật, đã ẩn>" → <đọc sai 1 số>).
2. **Lỗi 1 dòng/2 dòng** (cả train lẫn chạy thật): chỉ dựa w/h < 2.0 → biển 1 dòng cắt rộng (w/h 1.5–2.0) bị cắt đôi.
   `find_line_gap` cũ "thấy khe" ở 250/250 biển 1 dòng → vô dụng. Mới: `enhancer.two_line_score` (mật độ chữ dải giữa /
   hàng nhiều chữ: xe máy 2 dòng 95% < 0.35, biển 1 dòng chắc chắn 6%) + `line_layout` (tỉ lệ rõ thì quyết; chưa chắc
   thì đọc CẢ 2 cách, định dạng biển VN chọn; w/h ≥ 2 luôn thử 1 dòng — bản đầu ép 2 dòng làm mất 4/15 lần đọc đúng).
3. **Model phát hiện biển** `plate_vn` (YOLO26n từ plate_det, `tools/build_plate_dataset.py` + `train_yolo.py --keep-split`,
   15607 ảnh train gồm bản "camera xa"): val camera xa R 0.869 → **0.989**, mAP50 0.913 → 0.995; iHanoi 85 → **1022** biển
   phát hiện. Xem `data/models/plate_vn.SOURCE.txt`.
4. **Bộ đọc CRNN biển VN** (`modules/plate_crnn.py`, `tools/train_plate_ocr.py`, 2.06M tham số, ONNX khớp torch 1e-5):
   riêng nó kém rapidocr (đúng/hợp lệ 52%), nhưng 2 bộ đọc sai KHÁC nhau → `ocr.backend: consensus` (phải ra cùng chữ):
   | 1007 biển thật chưa thấy | gốc | 28 px | 20 px | 14 px |
   |---|---|---|---|---|
   | rapidocr: đúng/hợp lệ · đọc được | 0.715 · 0.469 | 0.610 · 0.328 | 0.451 · 0.159 | 0.357 · 0.056 |
   | consensus | **0.982** · 0.378 | **0.974** · 0.258 | **0.962** · 0.126 | 0.911 · 0.041 |
   Biển 2 dòng với consensus: 20 px đúng 22/22, 28 px 143/146 → `ocr.min_two_line_h_px` 32 → **20**.
5. **iHanoi thật, 2222 khung / 217 camera, kiểm mắt từng lần đọc** (tấm ghép đã xoá):
   | cấu hình | biển phát hiện | đọc hợp lệ | đúng | sai | biển khác nhau đúng |
   |---|---|---|---|---|---|
   | cũ: plate_det + rapidocr | 85 | 15 | 14 | 1 | 5 |
   | plate_vn + rapidocr | 1024 | 21 | 16 | 5 | 7 |
   | **mới: plate_vn.onnx + consensus + 2 dòng ≥20 px** | 1022 | 15 | **15** | **0** | **6** (có 1 biển 2 dòng) |
   → config.yaml dùng cấu hình mới (quay về: `plate_model: data/models/plate_det.engine`, `ocr.backend: rapidocr`,
   `min_two_line_h_px: 32`). Hạn chế vẫn là nguồn hình: biển iHanoi p50 cao 17 px.
6. Lỗi khác sửa trong lúc làm: train_yolo ghép đường dẫn tương đối 2 lần (`datasets_ext/datasets_ext`) → resolve();
   CLAHE không pickle được trong worker Windows → tạo lại trong worker; script val thiếu `if __name__` treo 1 giờ;
   screencap PNG bị cắt ngang khi dừng → `png_complete()` (hết "libpng error").
- Điện thoại: theo yêu cầu người dùng bật `stay_on_while_plugged_in 7` (cắm sạc → không tắt màn hình, không tự khoá;
  PIN giữ nguyên). Test: **235 passed** (19:17).
7. **Hoàn tất train (19:33–21:30)**: YOLO biển train ĐỦ 30 epoch (`train_yolo.py --resume`; best epoch 17: val gộp
   mAP50-95 .737, camera xa R .991 / mAP50-95 .742). CRNN v2 (`--synth 8000` biển giả vẽ lại mỗi epoch + wd 5e-4):
   val dòng đúng .540 → .551; cả biển, một mình: P .524 → .540 (gốc), .279 → .298 (20 px); consensus gốc R .378 → .391.
   CRNN v1 với ngưỡng conf ≈ rapidocr ở cùng độ đúng (gốc t0.9: P .898 R .430 vs .900/.436; t0.95: R .409 vs .375).
   ONNX biển FP16 mất 3/18 lần đọc iHanoi → xuất **FP32** (`export_engines.py --fp32`, không chậm hơn).
   **iHanoi thật, cấu hình cuối** (plate_vn 30 epoch FP32 + consensus rapidocr/CRNN v2 + 2 dòng ≥ 20 px):
   1187 biển phát hiện, **18 lần đọc / 7 biển**, kiểm mắt 15 đúng chắc + 3 lần 1 biển 2 dòng rất nhỏ hợp lý, 0 sai rõ
   (gốc 15 lần/14 đúng/1 sai/5 biển). Sự cố: phiên Antigravity train cùng GPU (chậm 12x) → người dùng tạm dừng nó.
   open_camera đọc lại kết quả tìm 3 lần (~4% lần mở thất bại vì tải chậm). Test **239 passed** (21:31).

## Bảng nghiệm thu (Mục 10)
| # | Trạng thái |
|---|---|
| A1 zero-disk | ✅ test tích hợp; **soak 3 thật 1 giờ (07:08–08:09, cấu hình cuối, 220 camera iHanoi): 0 file mới / 0 file mất** (so 5130 file), evidences/ outbox/ rỗng |
| A2 RAM ≤ +10%/1h | ✅ soak 3 (1 giờ): private 9048 → 9376 MB (**+3.6%**), working set 4104 → 4409 MB; 35 lần mở camera, 34 078 lượt xe, 434 biển phát hiện |
| A3 VRAM ≤ 5GB | ✅ 3.01 GB (soak 3, có chia ô) |
| A4 trễ ≤ 1.5s | ✅ (test tích hợp) |
| A5 đúng 1 ALERT + evidence + SHA | ✅ |
| A6 tự phục hồi | ✅ |
| A7 Ctrl+C ≤ 5s | ✅ |
| A8 pytest | ✅ |
| A9 điện thoại nhận Discord ≤ 5s | ⏳ cần người dùng tạo webhook + chạy `tools/test_discord.py` (logic đã test bằng server giả) |
| A10 mất mạng → outbox → gửi lại | ✅ test server giả (mất kết nối → outbox → flush đúng thứ tự, không trùng); thử thật cần webhook |

## Việc tiếp theo (cho AI kế tiếp)
1. Đọc kết quả soak (`../soak.log`, scratchpad soak_mem.csv nếu còn, `logs/app.log`): A1 (so danh sách file), A2 (RAM).
2. Người dùng: ghi biển xe vào `data/stolen_vehicles.txt`, tạo Discord webhook, chạy `tools/test_discord.py`.
3. Ban ngày: chạy `main.py --view` để xem trực tiếp khung xe/biển trên camera thật.
4. P7 (tuỳ chọn): thu ảnh biển thật có nhãn (debug.save_unmatched_crops — dữ liệu cá nhân, xin phép) → fine-tune.

## Vấn đề còn tồn đọng / đã thử nhưng thất bại
- Paddle bị Smart App Control chặn — đừng thử lại trừ khi người dùng tự tắt SAC (không bật lại được).
- Roboflow Universe chặn bot (Cloudflare) — không tải dataset tự động được.
- Tên/địa chỉ camera trong danh mục là OCR (model "ch" làm rơi chữ có dấu, vd "Phung Ba Đình") — chỉ để hiển thị; mở
  camera dùng MÃ (đáng tin). Cải thiện: model OCR tiếng Việt (cần tải thêm).
- Ảnh biển trên camera iHanoi ban đêm: rất ít xe → chưa đo được tỉ lệ đọc thật.
- Change detection ngưỡng 2.0 (đặc tả) bỏ sót xe máy nhỏ đơn lẻ (0.35–0.69) → đã hạ 0.3 theo số đo thật.
