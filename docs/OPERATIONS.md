# Operating guide

Read [Privacy and legal limits](../README.md#privacy-and-legal-limits) first. Commands assume an activated virtual environment in the project folder.

## Running

```powershell
python main.py                 # uses config.yaml, Ctrl+C to stop
python main.py --view          # also shows a window with the detected boxes; q or Esc closes it
python main.py --replay <dir>  # reads pictures from a folder
python main.py --duration 60 --no-sound --no-popup
```

`config.yaml` expects the project's own weights (see [Training](#training)). `config.public.yaml` works with public ones. For each model the program looks for `.engine` (TensorRT), then `.onnx`, then `.pt`.

`source.type` selects the input: `phone`, `mss` (screen region), `playwright` (web page) or `replay` (pictures).

Put watchlist plates in `data/stolen_vehicles.txt`, one per line. `data/stolen_vehicles.example.txt` shows the format. With an empty list the program runs and never alerts.

Every 30 seconds one line of metrics goes to `logs\app.log`.

## Phone source

1. On the Android phone, enable Developer options and **USB debugging**.
2. Connect a data cable, unlock the phone and allow debugging from this computer.
3. Install [scrcpy](https://github.com/Genymobile/scrcpy), which includes adb, and set `phone_rotation.adb_path` in the config to its `adb.exe`.
4. Open the iHanoi app and sign in yourself. The program never enters passwords.
5. Check the connection with `python tools\phone_mirror.py check`.

The program watches each camera in `data/ihanoi_cameras.json` for 80 seconds. A full round of 220 cameras takes about 6.4 hours, so limit it with `phone_rotation.catalog_wards` or `phone_rotation.cameras`. `tools\rank_cameras.py` scores cameras by how readable their plates are, and better ones are visited more often.

| `phone_rotation.capture` | Notes |
|---|---|
| `scrcpy` | H.264 stream, about 355 frames per minute in the test. Default |
| `adb` | Screenshots, about 105 frames per minute in the same test |
| `window` | Captures a scrcpy window, which must stay visible |

Some Samsung phones need `ADB_LIBUSB=1`; the tools set it. A PC USB port may not charge the phone fast enough for all-day use.

## Alerts and stored data

- **ALERT** is an exact match and **SUSPECT** a near match. Both need a human check.
- A match writes the picture, the raw frame and a row with SHA-256 hashes to `evidences\` and `logs\detections_YYYY-MM.csv`.
- At startup and every 10 minutes the program deletes files in `evidences\` older than 30 days or beyond 2 GB, except those still waiting to be sent. Move anything you must keep.
- `debug.save_unmatched_crops` and `--collect-train` save pictures of vehicles that are not on the watchlist. They are off by default and deleted after 24 hours or 500 MB.

### Discord (off by default)

Sending a picture to Discord passes personal data to a third party. Use a private channel only.

1. Create a webhook in the channel settings and copy its URL.
2. Set `ALPR_DISCORD_WEBHOOK` and `ALPR_DISCORD_USER_ID` as environment variables. Never put them in `config.yaml`.
3. Set `alert.discord.enabled: true` and test with `python tools\test_discord.py`, which sends a fake plate.

Messages wait in `outbox\` while the network is down. Anyone who has the webhook URL can post to the channel, so delete it if it leaks. Telegram works the same way with `ALPR_TG_TOKEN` and `ALPR_TG_CHAT_ID`.

`tools\watch_alerts.py` waits for the next alert, prints it as JSON and exits, for connecting other programs.

## Training

### Vehicle and plate detectors, from your own camera

```powershell
python main.py --collect-train --duration 21600 --no-sound --no-popup
python tools\pseudo_label.py --preview 12 --preview-dir <dir>
python tools\train_yolo.py --task vehicle --epochs 40
python tools\compare_models.py --vehicle data\models\vehicle_vn_candidate.pt --viz-dir <dir>
python tools\export_engines.py --only onnx --model xe
```

The labelling model must be larger than the one you train. YOLO11n trained on its own labels did not improve; YOLO11x as the teacher did.

### Plate detector and reader, from public datasets

Used here: `tanhphp/vietnamese-license-plates` (Apache-2.0), `miahuynh04/vietnamese-license-plate-detection` (MIT) and `topkek69/vietnamese-license-plate-ocr` (Apache-2.0), all on Kaggle. They contain real plates, so do not publish them again.

```powershell
python -I tools\build_plate_dataset.py extract <archive.zip> <dir>
python -I tools\build_plate_dataset.py build --src <dir1> <dir2> --out <dataset>
python tools\train_yolo.py --task plate --data-dir <dataset> --keep-split --epochs 30 --freeze 0 --lr0 0.001 --name plate_vn_kaggle
python tools\export_engines.py --only onnx --model bien --fp32
python tools\train_plate_ocr.py --real-csv <crops.csv> --real-dir <crops> --gen-csv <generated.csv> --gen-dir <generated> --synth 8000 --weight-decay 5e-4
python -I tools\eval_ocr.py --csv <crops.csv> --images <crops> --names data\models\plate_ocr_crnn.val_names.txt --backend consensus
```

The build step adds copies shrunk to 10-28 px and compressed again, to imitate distant cameras. Export the plate model as FP32: FP16 lost 3 of 18 reads.

`ocr.backend` can be `rapidocr`, `crnn` or `consensus` (both must agree). Two-line plates shorter than `ocr.min_two_line_h_px` are skipped: use 32 with `rapidocr` and 20 with `consensus`.

`data/models/*.SOURCE.txt` records where each model came from.

## Tools

| Command | Purpose |
|---|---|
| `tools\check_env.py` | Check the GPU, libraries and OCR |
| `tools\benchmark.py --replay <dir>` | Time per frame and GPU memory |
| `tools\evaluate.py`, `tools\eval_ocr.py`, `tools\eval_fusion.py` | OCR accuracy, by size and by mode |
| `tools\measure_change.py` | Choose the threshold for skipping unchanged frames |
| `tools\scan_ihanoi_catalog.py` | Rebuild the camera list |
| `tools\select_roi.py`, `tools\bench_capture.py` | Set up and time screen capture |
| `tools\video_sharpness.py` | Measure the real resolution of the phone video |

## Troubleshooting

| Problem | Fix |
|---|---|
| adb does not see the phone | Use a data cable, enable USB debugging, choose "Always allow" |
| Log says the phone is locked | Unlock it by hand |
| A camera cannot be opened | Open the app by hand and check for network errors, then rescan the list |
| OCR runs on the CPU | Run `tools\check_env.py --only 8 10 11` |
| `cudnn_cnn64_9.dll ... procedure could not be found` | Code that uses onnxruntime must call `modules/gpu_env.prepare_gpu()` first |
| `cv2` has no `dnn_superres` | Reinstall opencv-contrib as in the README |
| Less than 500 MB of disk space | Evidence is paused and alerts continue; free some space |
