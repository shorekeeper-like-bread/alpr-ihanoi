# ALPR iHanoi: Vietnamese licence plate recognition on low-quality traffic video

[![CI](https://github.com/shorekeeper-like-bread/alpr-ihanoi/actions/workflows/ci.yml/badge.svg)](https://github.com/shorekeeper-like-bread/alpr-ihanoi/actions/workflows/ci.yml)

Reads Vietnamese licence plates from traffic camera video on one Windows PC and raises an alert when a plate is on a watchlist of stolen vehicles. Everything runs locally on an NVIDIA GPU.

The hard part is the video. Hanoi's public traffic cameras are shown inside a phone app, heavily compressed, and half of the detected plates are 17 pixels tall or less. The project is mostly about reading what can be read and **refusing to guess the rest**, because a wrong plate points at an innocent person.

> **Research project, not a service.** It is not affiliated with iHanoi or any authority. Read [Privacy and legal limits](#privacy-and-legal-limits) before running it on real cameras.

## How it works

```
video source ─► detect and track ─► sharpen and OCR ─► vote over frames ─► compare with watchlist ─► alert
(phone, screen,   YOLO, vehicles      RapidOCR + own     one answer per       exact or near match      picture, sound,
 image folder)    then plates         CRNN must agree    vehicle                                       popup
```

Each stage runs in its own thread with bounded queues, and a supervisor restarts a stage that crashes.

- **Two readers must agree.** A plate counts only when a general OCR model and a CRNN trained for this project on Vietnamese plates return the same text, and the text is a valid plate format.
- **Several frames of the same plate are averaged** after alignment when a single frame cannot be read. No AI upscaling, because it invents characters.
- **The vehicle detector was fine-tuned** on 1,429 camera frames that a larger model (YOLO11x) labelled.

## Measured results (November 2026)

**Reading accuracy** on 1,007 real plates kept out of training. The figures are the share of *accepted* reads that are correct:

![Accuracy of accepted reads by plate height: requiring both readers to agree gives 91 to 98 percent, general OCR alone 36 to 72 percent](docs/images/accuracy.svg)

| Plate height | General OCR alone | Both readers must agree |
|---|---|---|
| original size | 71.5% | **98.2%** |
| 28 px | 61.0% | **97.4%** |
| 20 px | 45.1% | **96.2%** |
| 14 px | 35.7% | **91.1%** |

The price is coverage: at original size the strict mode gives an answer for 37.8% of the plates and stays silent on the rest.

**On the real cameras** (2,222 frames from 217 cameras): 1,187 plates detected, 18 reads accepted. Checked by eye, 15 were clearly correct, 3 plausible and none clearly wrong. All 18 reads came from 7 vehicles on close-up cameras, so most cameras are useless for reading plates.

**Vehicle detection** on 22 cameras not used in training: recall rose from 0.648 to 0.724, measured against the larger model's labels and not human ones.

## Try it on your own pictures

You need Windows, an NVIDIA GPU (tested on an RTX 5050 Laptop) and Python 3.12.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\activate
pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
pip install --no-deps rapidocr==3.10.0
# ultralytics and rapidocr each bring their own OpenCV; keep only the contrib build
pip uninstall -y opencv-python opencv-python-headless opencv-contrib-python
pip install --no-deps --force-reinstall opencv-contrib-python==4.10.0.84
```

The weights trained for this project are not in the repository. `config.public.yaml` uses two public models instead. Put them in `data/models/`:

| Save as | Source |
|---|---|
| `yolo11n.pt` | [Ultralytics assets](https://github.com/ultralytics/assets/releases) |
| `plate_det.pt` | `best.pt` from [Cuonglam/vn-lp-y26](https://huggingface.co/Cuonglam/vn-lp-y26) (MIT) |

```powershell
$env:PYTHONUTF8 = "1"
python main.py --config config.public.yaml --replay path\to\pictures --view
```

This setup uses the general OCR alone, so expect the middle column of the table above and not the right one. To train your own weights, see [docs/OPERATIONS.md](docs/OPERATIONS.md#training).

Tests: `python -m pytest`. The end-to-end tests need the two models above and a GPU; without them they are skipped, and that is how CI runs them.

## Privacy and legal limits

Under Vietnam's Personal Data Protection Law (91/2025/QH15) and Decree 356/2025/NĐ-CP, licence plates are personal data.

- **Plates that are not on the watchlist are never saved, logged or sent.** They exist only in memory. Tests check this. Two switches that save pictures for debugging or training are off by default, and what they save is deleted after 24 hours.
- Evidence pictures are written only for a match and deleted after 30 days.
- The watchlist is only for stolen vehicles with documented grounds: your own, or one in a published search notice. **Do not use it to follow people.**
- An alert is a hint for a human to check. Report a suspected stolen vehicle to the police (113 in Vietnam) and do not approach it.
- **Automating the iHanoi app may break its terms of use.** The code shows one camera at a time, as one viewer would, but that is not permission. Get the operator's consent, or use your own camera or recordings.

The repository contains no camera pictures, no plate data and no model weights.

## Limits

- Night glare makes nearly all plates unreadable.
- A plate shorter than about 14 px is not worth reading. A camera closer to the road helps more than any model.
- One hour of daytime running gave 223 reads that nobody has checked, so there is no accuracy figure for long runs.
- Log messages and code comments are in Vietnamese.

## Documentation

- [docs/OPERATIONS.md](docs/OPERATIONS.md): phone source, alerts, training, tools and troubleshooting
- [PROGRESS.md](PROGRESS.md): dated measurement log (Vietnamese)

## License

[AGPL-3.0](LICENSE), the same license as Ultralytics YOLO, which this project is built on.
