# web_alpr_system — Local ALPR for finding stolen vehicles via traffic cameras

This software runs **entirely locally** (Windows + NVIDIA RTX 5050 Laptop GPU, Blackwell sm_120): capture traffic camera frames → detect vehicles → detect license plates → sharpen and read text (OCR) → merge multiple reads of the same vehicle → match against the **stolen vehicle watchlist** → sound a local alarm and send evidence photos to a phone via Discord.
Spec: `../PROMPT_ALPR_v2.1.md` · Log & measurements: `PROGRESS.md` · Handoff: `../HANDOFF.md`.

**Current camera source:** Hanoi traffic cameras are viewable only inside the **iHanoi app on an Android phone**. The system controls the phone over USB (adb) and **automatically rotates through 220 cameras** in the app (the app closes the camera screen after ~90s, so the system watches each camera for 80s before switching). It captures frames with `adb screencap` (no PC window required).

> **To trigger alerts, add stolen license plates to `data/stolen_vehicles.txt`** (one plate per line, e.g.,
> `51F-123.45`). If the list is empty, the system still runs but raises no alerts.

## Not in the repo
- **Models** (`data/models/*.pt|.onnx`, ~200 MB, separate licenses): see each `data/models/*.SOURCE.txt` to download or retrain them (`tools/train_yolo.py`, `tools/train_plate_ocr.py`, `tools/export_engines.py`).
- **Personal data**: camera frames, evidence images, logs, and the vehicle list (`data/stolen_vehicles.txt` — copy from `data/stolen_vehicles.example.txt`). Set secrets (webhooks, tokens) through environment variables only.

## Quick start (already set up)

```powershell
cd web_alpr_system
.\.venv\Scripts\python.exe tools\phone_mirror.py check   # is the phone connected?
.\.venv\Scripts\python.exe main.py                       # run the system (Ctrl+C to stop, ≤ 5s)
.\.venv\Scripts\python.exe main.py --view                # same as above + live YOLO bounding-box window (vehicles/plates)
```
`main.py` keeps the phone awake automatically (scrcpy runs hidden with no window; disable with `phone_rotation.keep_awake: false`).
The phone has **"Stay awake"** enabled (26 November, at the user's request: `adb shell settings put global stay_on_while_plugged_in 7`). While plugged in, the screen stays on and does NOT auto-lock (the PIN remains active). Continuous display on an AMOLED screen can cause burn-in — lower the screen brightness. To turn it off: `adb shell settings put global stay_on_while_plugged_in 0`.
The screen timeout is also set to maximum (`settings put system screen_off_timeout 2147483647`, previously 600,000 = 10 minutes), so the screen stays on even when unplugged (draining the battery). To restore it: `adb shell settings put system screen_off_timeout 600000`.
- Sign in to the iHanoi app on the phone once (the system does not sign in for you).
- View live vehicle/plate detection boxes: `main.py --view` opens the "ALPR - YOLO nhan dien" (ALPR - YOLO detection) window after the first camera finishes opening (~30s: model warm-up + ~20–27s to open the camera). Box colors: orange-yellow = car, green = motorbike, cyan = rider, purple = truck, blue = bus, **red = license plate**. Display only (saves no images, draws no plate text). Press `q` or Esc to close the window; the system keeps running. To view the phone screen at the same time (view-only, no control): `..\tools_ext\scrcpy\scrcpy.exe --no-control --no-audio --max-size 1100` (set `$env:ADB_LIBUSB='1'` first). `tools\live_view.py` is an older script running a separate pipeline — do not run it alongside `main.py` (both control the phone).
- Every 30s, the system logs one metrics line (fps, ms, VRAM, RAM, ALERT count, etc.) to `logs\app.log`.

## Installation (Windows, PowerShell)

Requirements: NVIDIA driver supporting CUDA ≥ 12.9 (`nvidia-smi`), Python 3.10–3.12 (this machine: 3.12.10).

```powershell
cd web_alpr_system
py -3.12 -m venv .venv
.\.venv\Scripts\activate
python -m pip install -U pip
pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu128   # PyTorch for Blackwell
pip install -r requirements.txt
pip install --no-deps rapidocr==3.10.0
# ultralytics pulls opencv-python and rapidocr requires opencv-python-headless — both overwrite the cv2 module. Uninstall them and reinstall contrib:
pip uninstall -y opencv-python opencv-python-headless opencv-contrib-python
pip install --no-deps --force-reinstall opencv-contrib-python==4.10.0.84
python -c "import cv2; print(cv2.__version__, hasattr(cv2, 'dnn_superres'))"   # expected: 4.10.0 True
```
Models: `data/models/yolo11n.pt` (ultralytics/assets) and `data/models/plate_det.pt` (HF `Cuonglam/vn-lp-y26`, MIT — provenance + SHA-256 in `data/models/plate_det.SOURCE.txt`). `tools/export_engines.py` exports ONNX (currently in use, ~15% faster) or TensorRT if available. scrcpy 5.0.1 is in `..\tools_ext\scrcpy\`.

OCR uses **RapidOCR + onnxruntime-gpu** (Plan B): Windows **Smart App Control** blocks PaddlePaddle DLLs on this machine.

## Environment check and tests

```powershell
.\.venv\Scripts\python.exe tools\check_env.py      # PASS/WARN/FAIL across 11 checks (GPU, torch sm_120, ORT GPU, OCR GPU = CPU...)
.\.venv\Scripts\python.exe -m pytest               # ~170 tests, including end-to-end real pipeline tests on GPU
```

## Phone setup (Android, one-time)

1. Settings → About phone → Software information → tap **Build number** 7 times → Developer options → enable **USB debugging**.
2. Connect a data-capable USB cable, unlock the phone, and select **Always allow** for debugging from this computer.
3. Open the iHanoi app and sign in. The system automatically opens the **Camera giao thông** (Traffic cameras) section and switches cameras.
4. Camera catalog: `data/ihanoi_cameras.json` (220 cameras). Rescan when the app adds cameras: `.\.venv\Scripts\python.exe tools\scan_ihanoi_catalog.py`.
5. To monitor only a few wards, set `phone_rotation.catalog_wards: ["cau giay", "nghia do"]` in `config.yaml`, or list specific cameras manually under `phone_rotation.cameras` (id, code, search, name, location). Fewer cameras mean the rotation revisits each camera more often (220 cameras ≈ 6.4 hours/cycle; 5 cameras ≈ 9 minutes).

Note: this Samsung phone requires adb to run with the libusb backend (`ADB_LIBUSB=1`, set automatically by the tools). Window capture (`phone_rotation.capture: window` + `tools\phone_mirror.py run`) is faster (~10 fps), but the window must stay visible.

## Alerts in Claude chat (in use since 26 November)
The user chose to disable Discord (`alert.discord.enabled: false`). Local alerts still include sound, popups, and evidence images on the PC. In addition, Claude runs `tools\watch_alerts.py` in the background — it waits for a NEW row in `logs\detections_YYYY-MM.csv` (ALERT/SUSPECT only, i.e., plates matching the watchlist), prints `ALERT_JSON {...}`, and exits. Claude then posts the evidence image along with the plate, camera, and timestamp to the chat, and restarts the command. This works only while a Claude session is open; when the session closes, the system still records full alerts locally (evidences\, logs\detections_*.csv). End-to-end test on 26 November with a FAKE plate in a temporary folder: image reached the chat OK.

## Phone alerts via Discord (Section 5.11) — currently OFF at the user's request

1. In Discord, create a **private server** (only yourself) and create a `#canh-bao-xe` channel.
2. Open the channel → ⚙️ Edit Channel → **Integrations → Webhooks → New Webhook** → **Copy Webhook URL**.
3. Enable Developer Mode (User Settings → Advanced), right-click your username → **Copy User ID**.
4. Set environment variables (PowerShell, one-time), then **reopen the terminal**:
   ```powershell
   setx ALPR_DISCORD_WEBHOOK "https://discord.com/api/webhooks/...."
   setx ALPR_DISCORD_USER_ID "123456789012345678"
   ```
5. Phone: install the Discord app → open the channel → 🔔 Notification Settings → **All Messages**; enable Discord notifications in the phone's settings.
6. Send a test message (fake plate `99Z-999.99`): `.\.venv\Scripts\python.exe tools\test_discord.py` → the phone should vibrate.

Each alert includes: the read plate + watchlist plate, severity level (ALERT exact match / SUSPECT needs verification), camera, location (+ Google Maps if coordinates are available), Vietnam capture time, SHA-256 of the raw image, and 2 images (annotated image + full-screen raw image). If the network drops, messages queue in `outbox\` and send automatically in order once the connection returns.

> **Security:** anyone with the webhook link can post messages to the channel. Do not commit the link to GitHub, and do not take screenshots containing the link. If leaked, delete the webhook and create a new one. The system reads secrets ONLY from environment variables and never writes them to `config.yaml`.
> Telegram (optional, off by default): `ALPR_TG_TOKEN`, `ALPR_TG_CHAT_ID`.

## Stored data (zero-disk)

- Frames and crops stay in RAM only. For plates that do NOT match the watchlist, the system never saves, logs, or sends them (verified by tests).
- Only on ALERT/SUSPECT: `evidences\YYYY-MM-DD\evidence_<plate>_<time>_<camera>.jpg` (+ raw `_raw.jpg`) and `logs\detections_YYYY-MM.csv` (SHA-256 of both images). The janitor deletes evidence older than 30 days or larger than 2 GB (except unsent outbox images).
- `debug.save_unmatched_crops` (OFF by default) saves unmatched plate crops to collect training data — this is personal data, auto-deleted after 24h/500MB; enable only when truly needed.
- `main.py --collect-train` (= `debug.save_train_frames`, OFF by default) saves camera frames every 6s/camera to `debug_crops\train\images\` for YOLO training — this is personal data, and the janitor auto-deletes it after 24h/500MB; labels and crops generated from it also live in `debug_crops\`. Only model weights (`data\models\*.pt`) are kept long-term.

## Retraining YOLO on real cameras (P7)

The base models (YOLO11n COCO + the HF plate model) have never seen Hanoi traffic cameras through a phone app. This 4-step workflow needs no manual labeling and no extra downloads:

```powershell
# 1. Collect frames (the pipeline keeps running normally); include daytime — plates are unreadable at night
.\.venv\Scripts\python.exe main.py --collect-train --duration 21600 --no-sound --no-popup
# 2. Pseudo-label with a "teacher" (the current model runs 3 passes: TTA, upscaled, 2x2 tiles → merged with WBF)
.\.venv\Scripts\python.exe tools\pseudo_label.py --preview 12 --preview-dir <temp_dir>
# 3. Fine-tune (val = cameras not in train; images are randomly degraded to match the phone stream)
.\.venv\Scripts\python.exe tools\train_yolo.py --task vehicle --epochs 40
.\.venv\Scripts\python.exe tools\train_yolo.py --task plate --epochs 60
# 4. Compare against the old model on unseen cameras; if better, update config.yaml (vehicle_model / plate_model) and export ONNX
.\.venv\Scripts\python.exe tools\compare_models.py --vehicle data\models\vehicle_vn_candidate.pt --viz-dir <temp_dir>
.\.venv\Scripts\python.exe tools\export_engines.py --only onnx --model xe
```

Measurements on 26 November on real cameras:
- **Vehicles**: the vehicle stage runs at native 704x1088 resolution (`vehicle_imgsz`), merges riders with motorbikes (`riders` — at night YOLO only detects people), uses a 0.25 threshold, and adds a 2x2 tile pass (`vehicle_tiles`). Compared to the initial config (640, threshold 0.35), it catches far more vehicles (53 night frames: 20 → 62 vehicles; 163 val frames: recall 0.48 → 0.74). The active vehicle model `data\models\vehicle_vn` is YOLO11n fine-tuned on 1,429 iHanoi frames with teacher `yolo11x.pt` (pseudo-labels): on 22 unseen cameras, recall rose from 0.648 to 0.724 compared to base YOLO11n, eliminating false detections of storefronts as trucks (see `data\models\vehicle_vn.SOURCE.txt`; to revert to base: `vehicle_model: data/models/yolo11n.engine`). Self-labeling with YOLO11n itself does NOT beat the base model — the teacher must be a larger model.
- **Plates**: the video stream in the iHanoi app has detail of only around ≤ 1,080 px and uses heavy compression (capturing at double resolution adds no sharpness; the app's camera screen runs in portrait mode only). Plates are usually only 10–22 px tall: 1,355 frames across 96 cameras yielded 0 valid OCR reads. At night, the closest plates are ~22x12 px and washed out by headlight glare. Vietnamese motorbikes have REAR plates only; 2-line plates need ≥ 32 px height for ≥ 90% OCR accuracy (`ocr.min_two_line_h_px: 32` — smaller 2-line plates skip OCR). Real-world measurement on 26 November across 217 cameras: 15 valid plate reads, 15/15 visually verified correct, across 4 close-range cameras. The system does NOT guess plates from characters a few pixels tall (which would falsely alert on innocent people). Readable plates appear only on close or low-mounted cameras → `tools\rank_cameras.py` scores them so the rotation visits those cameras more often. Consistent plate reading requires a better video source (native high-resolution camera feeds, or dedicated cameras mounted close to traffic lanes).

### Training plate models on external datasets (Kaggle, 26 November)
Datasets (downloaded with user consent; contain real plates — kept on this machine only) live in `..\datasets_ext\kaggle\`: `tanhphp/vietnamese-license-plates` (Apache 2.0), `miahuynh04/vietnamese-license-plate-detection` (MIT), and `topkek69/vietnamese-license-plate-ocr` (Apache 2.0, with text labels). Do NOT place datasets in `debug_crops\` (the janitor deletes it).
```powershell
# safe extraction + merge plate-stage training set (adds "far camera" copies: plates shrunk to 10–28 px, JPEG-compressed, upscaled back)
.\.venv\Scripts\python.exe -I tools\build_plate_dataset.py extract <archive.zip> <dir>
.\.venv\Scripts\python.exe -I tools\build_plate_dataset.py build --src <dir1> <dir2> --out ..\datasets_ext\plate_train
.\.venv\Scripts\python.exe tools\train_yolo.py --task plate --data-dir ..\datasets_ext\plate_train --keep-split --epochs 30 --freeze 0 --lr0 0.001 --name plate_vn_kaggle
# custom-trained Vietnamese plate reader (CRNN+CTC) → data\models\plate_ocr_crnn.onnx
.\.venv\Scripts\python.exe tools\train_plate_ocr.py --real-csv <crop_labels.csv> --real-dir <cropped> --gen-csv <gen_labels.csv> --gen-dir <generated>
# measure plate READING accuracy (using the system's exact PlateReader) on labeled crops, at original size and downscaled to camera size
.\.venv\Scripts\python.exe -I tools\eval_ocr.py --csv <crop_labels.csv> --images <cropped> --names data\models\plate_ocr_crnn.val_names.txt --backend rapidocr|crnn|consensus
```
Active models: `data\models\plate_vn.onnx` (YOLO26n, 30 epochs, exported as **FP32**: `tools\export_engines.py --only onnx --model bien --fp32` — FP16 lost 3/18 reads on iHanoi) + `data\models\plate_ocr_crnn_v2.onnx` (`--synth 8000 --weight-decay 5e-4`). To resume an interrupted training run: `tools\train_yolo.py ... --name <name> --resume`.
`ocr.backend`: `rapidocr` (general PP-OCRv6 text) · `crnn` (custom-trained Vietnamese plate reader) · `consensus` (both must produce the SAME text to accept — fewest false positives). 1-line vs 2-line classification now checks both aspect ratio and the gap between the 2 lines (`enhancer.line_layout`); when uncertain, the system reads both ways and lets the Vietnamese plate format validator choose.

## Tools

| Command | Purpose |
|---|---|
| `tools\check_env.py` | Check the environment |
| `main.py --view` | View live YOLO boxes (vehicles/plates) on the running system |
| `tools\live_view.py` | View vehicle/plate boxes (separate pipeline; do not run alongside `main.py`) |
| `tools\benchmark.py --replay <dir>` | ms/frame p50/p95 + detector VRAM |
| `tools\evaluate.py [--labels data\samples\labels.csv \| --synthetic 500]` | OCR accuracy by variant |
| `tools\measure_change.py --minutes 1.2` | Measure frame-change behavior to choose `change_threshold` |
| `tools\export_engines.py` | Export ONNX/TensorRT and verify |
| `tools\scan_ihanoi_catalog.py` | Build the iHanoi camera catalog |
| `tools\phone_mirror.py check\|awake\|run\|fit\|pick-crop` | Phone: check connection, keep awake, mirror screen |
| `tools\test_discord.py` | Send a test Discord message |
| `tools\select_roi.py`, `tools\bench_capture.py` | Web/window source (select ROI, benchmark capture rate) |
| `tools\pseudo_label.py`, `tools\train_yolo.py`, `tools\compare_models.py` | Retrain YOLO on real cameras (P7) |
| `tools\rank_cameras.py` | Score cameras by plate readability → `data\camera_quality.json` (rotation prioritizes better cameras) |
| `tools\build_plate_dataset.py extract\|build` | Safely extract and merge external plate datasets (YOLO) with "far camera" copies |
| `tools\train_plate_ocr.py` | Train the Vietnamese plate reader (CRNN) → `data\models\plate_ocr_crnn.onnx` |
| `tools\eval_ocr.py` | Measure plate reading accuracy on labeled crops (by size, safety gate, and backend) |
| `tools\eval_fusion.py` | Measure the gain from fusing multiple frames of the same plate (`ocr.fusion`): correct/wrong/no-read by track and by plate size |
| `tools\video_sharpness.py [--full]` | Measure effective resolution of iHanoi video on the phone (portrait vs full-screen) |
| `tools\watch_alerts.py [--timeout N]` | Wait for a new alert (CSV) → print ALERT_JSON and exit (Claude forwards it to chat) |
| `tools\send_discord_image.py <images...> [--text ...] [--dry-run]` | Send images (≤10) to Discord via webhook from ENV; blocks images from `debug_crops\` (unmatched plates) |

## Troubleshooting

| Symptom | Fix |
|---|---|
| `adb không thấy điện thoại` (adb does not see the phone) | Use a data cable, enable USB debugging, select "Always allow"; run `phone_mirror.py check` |
| iHanoi app prompts for login | Sign in on the phone and let the system continue running |
| iHanoi app "isn't responding" / notification permission dialog | Handled automatically: force-stops and reopens the app; permission dialog → automatically selects "Don't allow" (grants no permissions) |
| Log ERROR "Điện thoại đang KHOÁ màn hình" (Phone screen is LOCKED) | Unlock the phone manually (the system never enters passwords). While main.py runs, the screen stays awake and does not auto-lock; the phone only locks after main.py stops |
| Log WARNING "Pin điện thoại …% và đang giảm" (Phone battery is …% and dropping) | A PC USB port cannot charge fast enough when running 24 hours a day (measured: ~5%/hour drop) → use a wall charger or a powered USB hub |
| Repeated log "không mở được camera" (cannot open camera) | Open the iHanoi app manually to check for network errors; rescan the catalog |
| OCR runs on CPU (WARNING providers log) | Run `check_env.py --only 8 10 11` |
| `cudnn_cnn64_9.dll ... procedure could not be found` | DLL load order: all code using onnxruntime must call `modules/gpu_env.prepare_gpu()` |
| `cv2` error / missing `dnn_superres` | Reinstall opencv-contrib (see Installation) |
| Disk space < 500MB | The system pauses saving evidence but keeps alerting; free up disk space |

## Legal and usage principles

- **Personal Data Protection Law No. 91/2025/QH15** took effect on 1 January 2026. **Decree No. 356/2025/NĐ-CP**, which guides this law, lists **vehicle license plate numbers as personal data**. Therefore:
  - The **data minimization** design (C6, Section 4.2) is mandatory, not optional.
  - Do not save, log, or send any license plate that does not match the watchlist.
  - Sending evidence via Discord or Telegram transfers data to a third-party service. Therefore, **send only on ALERT/SUSPECT**, send only to **the user's private server/channel**, and never send unmatched vehicles.
- The watchlist may contain only plates of **stolen vehicles with documented grounds** (the user's own vehicle, or a search notice published by authorities or the vehicle owner). **Do not use it to track other people.**
- The software provides **suggestions only**: ALERT/SUSPECT always requires human visual verification. If you spot a suspected stolen vehicle, **report it to the police (113 or the nearest police station) with the evidence**; do not approach or intervene yourself.
- Respect the terms of service of camera websites. Do not generate extra load or requests beyond normal page viewing.
- Specifically for the iHanoi source: the system controls the app like 1 human viewer (1 active stream at a time, reopening after the app exits at ~90s). Automating the app may violate the app's terms of service — the user has been informed and assumes full responsibility. To extract past camera recordings, only the police or the camera-operating authority can do so.

## Sharpening: fusing multiple frames of the same plate (`ocr.fusion`)

Small plates in heavily compressed video have different noise in each frame. `modules/fusion.py` keeps up to the last 6 crops of the SAME vehicle (per track, in RAM only, auto-deleted after 3 s), aligns them with ECC, averages them, and retries OCR when the current frame fails to read. It does not use AI upscaling (which tends to hallucinate wrong characters). The evidence image stays the original crop. Measured on 29 November with `tools\eval_fusion.py` (400 held-out Kaggle plates, 5 simulated frames each): correctly read tracks at 28 px rose 128→141, 20 px 57→74, 16 px 28→35; misreads changed 3→6, 7→9, 1→2.

## Faster capture: scrcpy video stream (`phone_rotation.capture: scrcpy`)

Camera video in the iHanoi app updates only at about 4–8 frames/second, so 60 fps is impossible. Single-frame capture via `adb screencap` achieves only about 1.7–2.9 images/s. `modules/sources/scrcpy_source.py` runs scrcpy-server (already bundled next to `adb.exe`) so the phone encodes H.264 in hardware, then decodes it with OpenCV's built-in FFmpeg with no extra install required. The stream rebuilds automatically if USB drops. Measured on 29 November on the same night camera rotation: frames received 105 → 355/min, frames sent to YOLO 76 → 294/min, plates detected 27 → 136/min. To switch back to the old method, set `capture: adb`.
