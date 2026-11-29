# web_alpr_system — ALPR local truy tìm xe mất cắp qua camera giao thông

Phần mềm chạy **hoàn toàn trên máy** (Windows + GPU NVIDIA RTX 5050 Laptop, Blackwell sm_120): lấy hình camera giao
thông → phát hiện xe → phát hiện biển số → làm nét + đọc chữ (OCR) → gộp nhiều lần đọc của cùng 1 xe → đối chiếu
**danh sách xe mất cắp** → báo động trên máy + gửi ảnh bằng chứng về điện thoại qua Discord.
Đặc tả: `../PROMPT_ALPR_v2.1.md` · Nhật ký & số đo: `PROGRESS.md` · Bàn giao: `../HANDOFF.md`.

**Nguồn camera hiện tại:** camera giao thông Hà Nội chỉ xem được trong **app iHanoi trên điện thoại Android**, nên hệ
thống điều khiển điện thoại qua USB (adb), **tự xoay vòng 220 camera** trong app (app tự thoát màn camera sau ~90s →
mỗi camera xem 80s rồi chuyển), lấy hình bằng `adb screencap` (không cần cửa sổ nào trên PC).

> **Muốn hệ thống báo động, bạn phải ghi biển xe bị mất vào `data/stolen_vehicles.txt`** (mỗi dòng 1 biển, vd
> `51F-123.45`). Danh sách rỗng thì hệ thống vẫn chạy nhưng không báo gì.

## Không có trong repo
- **Model** (`data/models/*.pt|.onnx`, ~200 MB, giấy phép riêng): xem từng `data/models/*.SOURCE.txt` để tải hoặc
  train lại (`tools/train_yolo.py`, `tools/train_plate_ocr.py`, `tools/export_engines.py`).
- **Dữ liệu cá nhân**: ảnh camera, ảnh bằng chứng, log, danh sách xe (`data/stolen_vehicles.txt` — chép từ
  `data/stolen_vehicles.example.txt`). Bí mật (webhook, token) chỉ đặt qua biến môi trường.

## Chạy nhanh (máy đã cài xong)

```powershell
cd web_alpr_system
.\.venv\Scripts\python.exe tools\phone_mirror.py check   # điện thoại đã kết nối?
.\.venv\Scripts\python.exe main.py                       # chạy hệ thống (Ctrl+C để dừng, ≤ 5s)
.\.venv\Scripts\python.exe main.py --view                # như trên + cửa sổ xem khung YOLO (xe/biển) trực tiếp
```
`main.py` tự giữ điện thoại thức (scrcpy chạy ẩn, không cửa sổ; tắt bằng `phone_rotation.keep_awake: false`).
Điện thoại đã bật **"Giữ màn hình sáng khi sạc"** (26/11 theo yêu cầu người dùng: `adb shell settings put global
stay_on_while_plugged_in 7`) → còn cắm sạc là màn hình không tắt, KHÔNG tự khoá (mã PIN vẫn giữ). Màn AMOLED sáng liên
tục lâu ngày có thể lưu ảnh — hạ độ sáng màn hình. Tắt lại: `adb shell settings put global stay_on_while_plugged_in 0`.
Thời gian tắt màn hình cũng đặt tối đa (`settings put system screen_off_timeout 2147483647`, trước là 600000 = 10 phút)
→ sáng cả khi rút sạc (tốn pin). Trả lại: `adb shell settings put system screen_off_timeout 600000`.
- Đăng nhập app iHanoi trên điện thoại 1 lần (hệ thống không đăng nhập thay bạn).
- Xem trực tiếp khung phát hiện xe/biển: `main.py --view` mở cửa sổ "ALPR - YOLO nhan dien" sau khi camera đầu tiên mở
  xong (~30s: warm-up model + mở camera ~20–27s). Khung màu: vàng cam = ô tô, xanh lá = xe máy, xanh ngọc = người lái,
  tím = xe tải, xanh dương = xe buýt, **đỏ = biển số**. Chỉ hiển thị (không ghi ảnh, không vẽ chuỗi biển). `q`/Esc đóng
  cửa sổ, hệ thống vẫn chạy. Muốn xem màn hình điện thoại cùng lúc (chỉ xem, không điều khiển):
  `..\tools_ext\scrcpy\scrcpy.exe --no-control --no-audio --max-size 1100` (đặt `$env:ADB_LIBUSB='1'` trước).
  `tools\live_view.py` là bản cũ chạy pipeline riêng — đừng chạy cùng lúc với `main.py` (hai bên cùng điều khiển điện thoại).
- Mỗi 30s log 1 dòng số liệu (fps, ms, VRAM, RAM, số ALERT...) vào `logs\app.log`.

## Cài đặt (Windows, PowerShell)

Yêu cầu: driver NVIDIA hỗ trợ CUDA ≥ 12.9 (`nvidia-smi`), Python 3.10–3.12 (máy này: 3.12.10).

```powershell
cd web_alpr_system
py -3.12 -m venv .venv
.\.venv\Scripts\activate
python -m pip install -U pip
pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu128   # PyTorch cho Blackwell
pip install -r requirements.txt
pip install --no-deps rapidocr==3.10.0
# ultralytics kéo opencv-python, rapidocr đòi opencv-python-headless — cả hai ghi đè module cv2. Gỡ rồi cài lại contrib:
pip uninstall -y opencv-python opencv-python-headless opencv-contrib-python
pip install --no-deps --force-reinstall opencv-contrib-python==4.10.0.84
python -c "import cv2; print(cv2.__version__, hasattr(cv2, 'dnn_superres'))"   # mong đợi: 4.10.0 True
```
Model: `data/models/yolo11n.pt` (ultralytics/assets) và `data/models/plate_det.pt` (HF `Cuonglam/vn-lp-y26`, MIT —
nguồn gốc + SHA-256 trong `data/models/plate_det.SOURCE.txt`). `tools/export_engines.py` xuất ONNX (đang dùng, nhanh hơn
~15%) / TensorRT nếu có. scrcpy 5.0.1 ở `..\tools_ext\scrcpy\`.

OCR dùng **RapidOCR + onnxruntime-gpu** (Plan B): PaddlePaddle bị **Smart App Control** của Windows chặn DLL trên máy này.

## Kiểm tra môi trường & test

```powershell
.\.venv\Scripts\python.exe tools\check_env.py      # PASS/WARN/FAIL 11 mục (GPU, torch sm_120, ORT GPU, OCR GPU = CPU...)
.\.venv\Scripts\python.exe -m pytest               # ~170 test, gồm test đầu-cuối pipeline thật trên GPU
```

## Cài điện thoại (Android, 1 lần)

1. Cài đặt → Thông tin điện thoại → Thông tin phần mềm → chạm 7 lần **Số hiệu bản tạo** → Tùy chọn nhà phát triển →
   bật **Gỡ lỗi USB**.
2. Cắm cáp USB (loại truyền dữ liệu), mở khoá máy, chọn **Luôn cho phép** gỡ lỗi từ máy tính này.
3. Mở app iHanoi, đăng nhập. Hệ thống tự mở mục Camera giao thông và tự chuyển camera.
4. Danh mục camera: `data/ihanoi_cameras.json` (220 camera). Quét lại khi app thêm camera:
   `.\.venv\Scripts\python.exe tools\scan_ihanoi_catalog.py`.
5. Chỉ theo dõi vài phường: trong `config.yaml` đặt `phone_rotation.catalog_wards: ["cau giay", "nghia do"]`, hoặc khai
   báo tay vài camera trong `phone_rotation.cameras` (id, code, search, name, location). Ít camera → mỗi camera được xem
   lại thường xuyên hơn (220 camera ≈ 6,4 giờ/vòng; 5 camera ≈ 9 phút).

Ghi chú: máy Samsung này cần adb chạy backend libusb (`ADB_LIBUSB=1`, các tool tự đặt). Lấy hình kiểu cửa sổ
(`phone_rotation.capture: window` + `tools\phone_mirror.py run`) nhanh hơn (~10 fps) nhưng cửa sổ phải luôn hiện.

## Cảnh báo vào cuộc trò chuyện với Claude (đang dùng từ 26/11)
Người dùng chọn bỏ Discord (`alert.discord.enabled: false`). Cảnh báo vẫn có âm thanh + popup + ảnh bằng chứng trên
máy; ngoài ra Claude chạy nền `tools\watch_alerts.py` — lệnh chờ dòng MỚI trong `logs\detections_YYYY-MM.csv` (chỉ
ALERT/SUSPECT, tức biển khớp watchlist) rồi in `ALERT_JSON {...}` và thoát → Claude gửi ảnh bằng chứng + biển, camera,
giờ vào khung chat, rồi chạy lại lệnh. Chỉ hoạt động khi phiên Claude đang mở; đóng phiên thì cảnh báo vẫn ghi đủ trên
máy (evidences\, logs\detections_*.csv). Thử đầu-cuối 26/11 bằng biển GIẢ trong thư mục tạm: ảnh tới chat OK.

## Cảnh báo về điện thoại qua Discord (Mục 5.11) — đang TẮT theo yêu cầu người dùng

1. Discord → tạo **server riêng** (chỉ có mình bạn) → tạo kênh `#canh-bao-xe`.
2. Vào kênh → ⚙️ Edit Channel → **Integrations → Webhooks → New Webhook** → **Copy Webhook URL**.
3. Bật Developer Mode (User Settings → Advanced), chuột phải vào tên mình → **Copy User ID**.
4. Đặt biến môi trường (PowerShell, 1 lần), rồi **mở lại terminal**:
   ```powershell
   setx ALPR_DISCORD_WEBHOOK "https://discord.com/api/webhooks/...."
   setx ALPR_DISCORD_USER_ID "123456789012345678"
   ```
5. Điện thoại: cài app Discord → vào kênh → 🔔 Notification Settings → **All Messages**; bật thông báo Discord trong
   cài đặt điện thoại.
6. Gửi tin thử (biển giả `99Z-999.99`): `.\.venv\Scripts\python.exe tools\test_discord.py` → điện thoại phải rung.

Mỗi cảnh báo gồm: biển đọc được + biển trong danh sách, mức độ (ALERT khớp chính xác / SUSPECT cần xác minh), camera,
địa điểm (+ Google Maps nếu có toạ độ), giờ VN lúc chụp, SHA-256 ảnh nguyên bản, 2 ảnh (ảnh đánh dấu + ảnh nguyên bản
toàn màn hình). Mất mạng → tin vào `outbox\`, có mạng lại tự gửi đúng thứ tự.

> **Bảo mật:** ai có link webhook đều gửi được tin vào kênh. Không commit link lên GitHub, không chụp màn hình có
> link. Lộ thì xoá webhook, tạo cái mới. Bí mật CHỈ đọc từ biến môi trường, không bao giờ ghi vào `config.yaml`.
> Telegram (tuỳ chọn, mặc định tắt): `ALPR_TG_TOKEN`, `ALPR_TG_CHAT_ID`.

## Dữ liệu được lưu (zero-disk)

- Frame/crop chỉ nằm trong RAM. Biển KHÔNG khớp danh sách: không lưu, không log, không gửi (đã kiểm chứng bằng test).
- Chỉ khi ALERT/SUSPECT: `evidences\YYYY-MM-DD\evidence_<biển>_<giờ>_<camera>.jpg` (+ `_raw.jpg` nguyên bản),
  `logs\detections_YYYY-MM.csv` (SHA-256 cả 2 ảnh). Janitor xoá evidence > 30 ngày hoặc > 2 GB (trừ ảnh outbox chưa gửi).
- `debug.save_unmatched_crops` (mặc định TẮT) lưu crop biển không khớp để thu dữ liệu train — dữ liệu cá nhân, tự xoá
  sau 24h/500MB, chỉ bật khi thật cần.
- `main.py --collect-train` (= `debug.save_train_frames`, mặc định TẮT) lưu khung hình camera mỗi 6s/camera vào
  `debug_crops\train\images\` để train YOLO — dữ liệu cá nhân, janitor tự xoá sau 24h/500MB; nhãn/crop sinh ra từ đó
  cũng nằm trong `debug_crops\`. Chỉ trọng số model (`data\models\*.pt`) được giữ lâu dài.

## Train lại YOLO trên camera thật (P7)

Model gốc (YOLO11n COCO + model biển HF) chưa từng thấy camera giao thông Hà Nội qua app điện thoại. Quy trình 4 bước,
không cần gán nhãn tay, không tải gì thêm:

```powershell
# 1. Thu khung hình (pipeline vẫn chạy bình thường); nên thu cả ban ngày — ban đêm biển không đọc được
.\.venv\Scripts\python.exe main.py --collect-train --duration 21600 --no-sound --no-popup
# 2. Gán nhãn giả bằng "thầy" (model hiện có chạy 3 lượt: TTA, phóng to, chia ô 2x2 → gộp WBF)
.\.venv\Scripts\python.exe tools\pseudo_label.py --preview 12 --preview-dir <thư mục tạm>
# 3. Fine-tune (val = camera không có trong train; ảnh làm xấu ngẫu nhiên giống luồng điện thoại)
.\.venv\Scripts\python.exe tools\train_yolo.py --task vehicle --epochs 40
.\.venv\Scripts\python.exe tools\train_yolo.py --task plate --epochs 60
# 4. So với model cũ trên camera chưa thấy; tốt hơn thì sửa config.yaml (vehicle_model / plate_model) rồi xuất ONNX
.\.venv\Scripts\python.exe tools\compare_models.py --vehicle data\models\vehicle_vn_candidate.pt --viz-dir <thư mục tạm>
.\.venv\Scripts\python.exe tools\export_engines.py --only onnx --model xe
```

Kết quả đo 26/11 trên camera thật:
- **Xe**: tầng xe chạy ở độ phân giải gốc 704x1088 (`vehicle_imgsz`), gộp người lái với xe máy (`riders` — ban đêm YOLO chỉ
  thấy người), ngưỡng 0.25, thêm lượt chia 2x2 ô (`vehicle_tiles`) → so với cấu hình ban đầu (640, ngưỡng 0.35) bắt
  được nhiều xe hơn hẳn (53 khung đêm: 20 → 62 xe; val 163 khung: recall 0.48 → 0.74). Model xe đang dùng
  `data\models\vehicle_vn` = YOLO11n fine-tune trên 1429 khung iHanoi với thầy `yolo11x.pt` (nhãn giả): trên 22 camera
  chưa thấy recall 0.648 → 0.724 so với YOLO11n gốc, hết lỗi nhận mặt tiền cửa hàng là xe tải (xem
  `data\models\vehicle_vn.SOURCE.txt`; quay về gốc: `vehicle_model: data/models/yolo11n.engine`). Tự-gán-nhãn bằng
  chính YOLO11n thì KHÔNG hơn gốc — thầy phải là model lớn hơn.
- **Biển**: luồng video trong app iHanoi chỉ chi tiết cỡ ≤ 1080 px và nén rất nặng (thử chụp ở độ phân giải gấp đôi
  không nét hơn; màn camera của app chỉ chạy dọc). Biển thường chỉ cao 10–22 px: 1355 khung / 96 camera → OCR hợp lệ 0.
  Ban đêm biển gần nhất ~22x12 px và chói đèn. Xe máy Việt Nam chỉ có biển SAU; biển 2 dòng cần ≥ 32 px để OCR đúng
  ≥ 90% (`ocr.min_two_line_h_px: 32` — biển 2 dòng nhỏ hơn không được OCR). Đo thật 26/11 trên 217 camera: 15 lần
  đọc biển hợp lệ, kiểm mắt 15/15 đúng, ở 4 camera đặt gần. Hệ thống KHÔNG đoán biển từ ký tự vài pixel (sẽ báo nhầm
  người vô tội). Biển đọc được chỉ có ở camera đặt
  gần/thấp → `tools\rank_cameras.py` chấm điểm và vòng xoay ghé các camera đó nhiều hơn. Muốn đọc biển đều đặn cần
  nguồn hình tốt hơn (luồng gốc độ phân giải cao của camera, hoặc camera riêng đặt gần làn xe).

### Train biển số bằng dataset ngoài (Kaggle, 26/11)
Dataset (người dùng đồng ý tải; ảnh có biển thật — chỉ để trên máy này) nằm ở `..\datasets_ext\kaggle\`:
`tanhphp/vietnamese-license-plates` (Apache 2.0), `miahuynh04/vietnamese-license-plate-detection` (MIT),
`topkek69/vietnamese-license-plate-ocr` (Apache 2.0, có nhãn chữ). KHÔNG đặt dataset trong `debug_crops\` (janitor xoá).
```powershell
# giải nén an toàn + gộp tập train tầng biển (thêm bản "camera xa": biển thu về 10–28 px, nén JPEG, phóng lại)
.\.venv\Scripts\python.exe -I tools\build_plate_dataset.py extract <archive.zip> <thư mục>
.\.venv\Scripts\python.exe -I tools\build_plate_dataset.py build --src <thư mục 1> <thư mục 2> --out ..\datasets_ext\plate_train
.\.venv\Scripts\python.exe tools\train_yolo.py --task plate --data-dir ..\datasets_ext\plate_train --keep-split --epochs 30 --freeze 0 --lr0 0.001 --name plate_vn_kaggle
# bộ đọc chữ biển VN tự train (CRNN+CTC) → data\models\plate_ocr_crnn.onnx
.\.venv\Scripts\python.exe tools\train_plate_ocr.py --real-csv <crop_labels.csv> --real-dir <cropped> --gen-csv <gen_labels.csv> --gen-dir <generated>
# đo độ chính xác ĐỌC biển (đúng PlateReader của hệ thống) trên crop có nhãn, ở cỡ gốc và thu nhỏ cỡ camera
.\.venv\Scripts\python.exe -I tools\eval_ocr.py --csv <crop_labels.csv> --images <cropped> --names data\models\plate_ocr_crnn.val_names.txt --backend rapidocr|crnn|consensus
```
Model đang dùng: `data\models\plate_vn.onnx` (YOLO26n, 30 epoch, xuất **FP32**: `tools\export_engines.py --only onnx
--model bien --fp32` — FP16 mất 3/18 lần đọc trên iHanoi) + `data\models\plate_ocr_crnn_v2.onnx` (`--synth 8000
--weight-decay 5e-4`). Train dở bị dừng: `tools\train_yolo.py ... --name <tên> --resume`.
`ocr.backend`: `rapidocr` (chữ chung PP-OCRv6) · `crnn` (bộ đọc biển VN tự train) · `consensus` (cả hai phải đọc ra
CÙNG chữ mới nhận — ít báo nhầm nhất). Biển 1 dòng/2 dòng giờ xét cả tỉ lệ lẫn khe giữa 2 dòng (`enhancer.line_layout`);
chưa chắc thì đọc theo cả hai cách và để kiểm tra định dạng biển VN chọn.

## Công cụ

| Lệnh | Việc |
|---|---|
| `tools\check_env.py` | Kiểm tra môi trường |
| `main.py --view` | Xem khung YOLO (xe/biển) trực tiếp trên hệ thống đang chạy |
| `tools\live_view.py` | Xem khung xe/biển (pipeline riêng, không chạy cùng `main.py`) |
| `tools\benchmark.py --replay <thư mục>` | ms/frame p50/p95 + VRAM detector |
| `tools\evaluate.py [--labels data\samples\labels.csv \| --synthetic 500]` | Độ chính xác OCR theo từng biến thể |
| `tools\measure_change.py --minutes 1.2` | Đo hành vi thay đổi ảnh để chọn `change_threshold` |
| `tools\export_engines.py` | Xuất ONNX/TensorRT + kiểm tra |
| `tools\scan_ihanoi_catalog.py` | Lập danh mục camera iHanoi |
| `tools\phone_mirror.py check\|awake\|run\|fit\|pick-crop` | Điện thoại: kết nối, giữ thức, chiếu màn hình |
| `tools\test_discord.py` | Gửi tin Discord thử |
| `tools\select_roi.py`, `tools\bench_capture.py` | Nguồn web/cửa sổ (chọn ROI, đo nhịp chụp) |
| `tools\pseudo_label.py`, `tools\train_yolo.py`, `tools\compare_models.py` | Train lại YOLO trên camera thật (P7) |
| `tools\rank_cameras.py` | Chấm điểm camera theo khả năng đọc biển → `data\camera_quality.json` (vòng xoay ưu tiên camera tốt) |
| `tools\build_plate_dataset.py extract\|build` | Giải nén an toàn + gộp dataset biển ngoài (YOLO) có bản "camera xa" |
| `tools\train_plate_ocr.py` | Train bộ đọc chữ biển VN (CRNN) → `data\models\plate_ocr_crnn.onnx` |
| `tools\eval_ocr.py` | Đo độ chính xác đọc biển trên crop có nhãn (theo cỡ, theo cổng an toàn, theo backend) |
| `tools\eval_fusion.py` | Đo lợi ích trộn nhiều khung cùng biển (`ocr.fusion`): đúng/sai/không ra theo track, theo cỡ biển |
| `tools\video_sharpness.py [--full]` | Đo độ phân giải hiệu dụng của video iHanoi trên điện thoại (màn dọc vs toàn màn hình) |
| `tools\watch_alerts.py [--timeout N]` | Chờ cảnh báo mới (CSV) → in ALERT_JSON rồi thoát (Claude chuyển vào chat) |
| `tools\send_discord_image.py <ảnh...> [--text ...] [--dry-run]` | Gửi ảnh (≤10) về Discord qua webhook trong ENV; chặn ảnh `debug_crops\` (biển không khớp) |

## Xử lý sự cố

| Dấu hiệu | Cách xử lý |
|---|---|
| `adb không thấy điện thoại` | Cáp dữ liệu, bật Gỡ lỗi USB, "Luôn cho phép"; `phone_mirror.py check` |
| App iHanoi hỏi đăng nhập | Đăng nhập trên điện thoại rồi để hệ thống chạy tiếp |
| App iHanoi "không phản hồi" / hộp thoại xin quyền thông báo | Tự xử lý: đóng hẳn + mở lại app; hộp thoại quyền → tự chọn "Không cho phép" (không cấp quyền nào) |
| Log ERROR "Điện thoại đang KHOÁ màn hình" | Mở khoá điện thoại bằng tay (hệ thống không bao giờ nhập mật khẩu). Khi main.py chạy, màn hình được giữ sáng nên không tự khoá; máy chỉ khoá lại khi main.py đã dừng |
| Log WARNING "Pin điện thoại …% và đang giảm" | Cổng USB của máy tính sạc không kịp khi chạy 24/24 (đo được: tụt ~5%/giờ) → dùng củ sạc hoặc hub USB có nguồn riêng |
| Log "không mở được camera" liên tục | Mở app iHanoi bằng tay xem có lỗi mạng; quét lại danh mục |
| OCR chạy CPU (log WARNING providers) | Chạy `check_env.py --only 8 10 11` |
| `cudnn_cnn64_9.dll ... procedure could not be found` | Thứ tự nạp DLL: mọi chỗ dùng onnxruntime phải qua `modules/gpu_env.prepare_gpu()` |
| `cv2` lỗi / thiếu `dnn_superres` | Cài lại opencv-contrib (xem Cài đặt) |
| Ổ đĩa < 500MB | Hệ thống tạm ngừng ghi evidence nhưng vẫn báo động; dọn ổ |

## Nguyên tắc pháp lý & sử dụng

- **Luật Bảo vệ dữ liệu cá nhân số 91/2025/QH15** có hiệu lực từ 01/01/2026. **Nghị định 356/2025/NĐ-CP** hướng dẫn luật này liệt kê **số biển số xe là dữ liệu cá nhân**. Do đó:
  - Thiết kế **data minimization** (C6, Mục 4.2) là bắt buộc, không phải tuỳ chọn.
  - Không lưu, không log, không gửi đi bất kỳ biển số nào không khớp watchlist.
  - Gửi evidence qua Discord/Telegram là chuyển dữ liệu ra dịch vụ bên thứ ba. Vì vậy **chỉ gửi khi có ALERT/SUSPECT**, chỉ gửi vào **server/kênh riêng của người dùng**, và không bao giờ gửi xe không khớp.
- Watchlist chỉ chứa biển của **xe bị mất cắp có căn cứ** (xe của chính người dùng, hoặc thông tin truy tìm do cơ quan chức năng/chủ xe công bố). **Không dùng để theo dõi người khác.**
- Phần mềm chỉ **gợi ý**: ALERT/SUSPECT luôn cần người xác minh bằng mắt. Khi phát hiện xe nghi là xe mất cắp, **báo cho Công an (113 hoặc cơ quan công an nơi gần nhất) kèm evidence**, không tự tiếp cận hay xử lý.
- Tôn trọng điều khoản sử dụng của website camera. Không tạo thêm tải hay request so với việc xem trang bình thường.
- Riêng nguồn iHanoi: hệ thống điều khiển app như 1 người xem (1 luồng xem tại 1 thời điểm, tự mở lại khi app thoát sau
  ~90s). Việc tự động hoá app có thể không phù hợp điều khoản của app — người dùng đã được thông báo và tự chịu trách nhiệm.
  Muốn trích xuất đoạn ghi camera quá khứ: chỉ Công an/cơ quan quản lý camera làm được.

## Làm nét: trộn nhiều khung cùng biển (`ocr.fusion`)

Biển nhỏ trên video nén mạnh: mỗi khung nhiễu một kiểu. `modules/fusion.py` giữ tối đa 6 crop gần nhất của CÙNG một xe
(theo track, chỉ trong RAM, tự xoá sau 3 s), căn chỉnh bằng ECC, lấy trung bình rồi đọc lại khi khung hiện tại đọc
không ra. Không dùng AI phóng to (dễ tự vẽ sai ký tự). Ảnh bằng chứng vẫn là crop gốc. Đo 29/11 bằng
`tools\eval_fusion.py` (400 biển Kaggle giữ riêng, mỗi biển 5 khung giả lập): số track đọc đúng 28 px 128→141,
20 px 57→74, 16 px 28→35; đọc sai 3→6, 7→9, 1→2.

## Lấy hình nhanh hơn: luồng video scrcpy (`phone_rotation.capture: scrcpy`)

Video camera trong app iHanoi chỉ cập nhật khoảng 4–8 khung/giây, nên 60 fps là không thể. Cách chụp từng ảnh
`adb screencap` chỉ lấy được khoảng 1,7–2,9 ảnh/s. `modules/sources/scrcpy_source.py` chạy scrcpy-server (file có sẵn
cạnh `adb.exe`) để điện thoại nén H.264 bằng phần cứng, rồi giải mã bằng FFmpeg có sẵn trong OpenCV, không cần cài
thêm gì. Luồng tự dựng lại khi rớt USB. Đo 29/11 trên cùng vòng camera ban đêm: khung nhận 105 → 355/phút,
khung đưa vào YOLO 76 → 294/phút, biển phát hiện 27 → 136/phút. Muốn quay về cách cũ thì đặt `capture: adb`.
