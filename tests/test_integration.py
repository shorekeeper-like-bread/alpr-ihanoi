"""Tích hợp đầu-cuối (P5 DoD, A5, A1, A7): pipeline THẬT (YOLO xe + YOLO biển + RapidOCR trên GPU, 6 thread) chạy trên
replay: ảnh mẫu bus.jpg của ultralytics + biển VN giả "51F-123.45" dán lên đầu xe.

- watchlist có biển → đúng 1 ALERT, đúng 1 evidence (annotated + raw), 1 dòng CSV, SHA-256 khớp file, Discord (server
  giả) nhận đúng 1 tin có 2 ảnh.
- watchlist KHÔNG có biển → không file nào được tạo ở bất cứ đâu (zero-disk).
- dừng pipeline (giả lập Ctrl+C) ≤ 5s.
Chạy chậm (~30–60s, cần GPU + model): bỏ qua nếu thiếu model.
"""
import copy
import csv
import hashlib
import json
import time
from pathlib import Path

import cv2
import numpy as np
import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
pytestmark = pytest.mark.skipif(not (ROOT / "data/models/plate_det.pt").is_file()
                                or not (ROOT / "data/models/yolo11n.pt").is_file(),
                                reason="cần data/models/yolo11n.pt và plate_det.pt")


def make_frames(d: Path, n: int = 4, plate_text="51F-123.45"):
    from ultralytics.utils import ASSETS
    from tools.synth_plates import render
    bus = cv2.imread(str(ASSETS / "bus.jpg"))
    plate = render([plate_text], False)
    w = 160
    h = int(w * plate.shape[0] / plate.shape[1])
    d.mkdir(parents=True)
    rng = np.random.default_rng(0)
    for i in range(n):
        img = bus.copy()
        x, y = 320 + 6 * i, 650 + 2 * i                         # xe "nhích" dần giữa các lần web refresh
        img[y:y + h, x:x + w] = cv2.resize(plate, (w, h), interpolation=cv2.INTER_AREA)
        img = np.clip(img.astype(np.int16) + rng.integers(-3, 4, img.shape), 0, 255).astype(np.uint8)
        cv2.imwrite(str(d / f"frame_{i:02d}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 95])


def make_cfg(tmp: Path, watch: str, production_detector: bool = False):
    from modules.config import parse_config
    raw = yaml.safe_load((ROOT / "tests/fixtures/config_sample.yaml").read_text(encoding="utf-8"))
    raw = copy.deepcopy(raw)
    if production_detector:     # đúng khối detector của config.yaml đang chạy thật (imgsz xe, chia ô, riders, ngưỡng)
        prod = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))
        raw["detector"] = copy.deepcopy(prod["detector"])
    raw["source"].update({"type": "replay", "replay_path": str(tmp / "replay"), "replay_refresh_s": 0.4,
                          "change_threshold": 0.5, "cameras": [{"id": "cam_test", "name": "Ngã tư thử",
                                                                "roi": [0, 0, 810, 1080], "location": "Hà Nội",
                                                                "lat": 21.0465, "lon": 105.7983}]})
    raw["detector"]["vehicle_model"] = str(ROOT / "data/models/yolo11n.pt")
    raw["detector"]["plate_model"] = str(ROOT / "data/models/plate_det.pt")
    raw["watchlist"]["path"] = str(tmp / "stolen.txt")
    raw["aggregator"]["track_timeout_s"] = 3
    raw["alert"]["popup"] = False
    (tmp / "stolen.txt").write_text(watch, encoding="utf-8")
    return parse_config(raw)


@pytest.fixture(scope="module")
def ocr_backend():
    from modules.ocr_engine import RapidOcrBackend
    return RapidOcrBackend(16)


def run_pipeline(tmp: Path, watch: str, ocr_backend, discord_url: str | None, production_detector: bool = False):
    from main import Pipeline
    from modules.notifier_discord import DiscordNotifier
    from modules.sources.replay_source import ReplaySource
    cfg = make_cfg(tmp, watch, production_detector)
    env = {"ALPR_DISCORD_WEBHOOK": discord_url, "ALPR_DISCORD_USER_ID": "42"} if discord_url else {}
    notifier = DiscordNotifier(cfg.alert.discord, tmp / "outbox", env=env, sleep=lambda s: None)
    src = ReplaySource(tmp / "replay", refresh_s=0.4, cameras=cfg.source.cameras)
    p = Pipeline(cfg, tmp, source=src, ocr_backend=ocr_backend, notifier=notifier, sound=False, popup=False,
                 console=False, start_janitor=False)
    p.start()
    t0 = time.monotonic()
    while not p.finished() and time.monotonic() - t0 < 120:
        time.sleep(0.2)
        assert p.supervisor.check()
    finished = p.finished()
    stop_s = p.stop()
    return p, finished, stop_s


def all_files(root: Path, exclude=()):
    return sorted(str(p.relative_to(root)) for p in root.rglob("*") if p.is_file()
                  and not any(str(p.relative_to(root)).startswith(e) for e in exclude))


@pytest.mark.parametrize("production_detector", [False, True], ids=["config_mau", "config_that"])
def test_end_to_end_alert_exactly_once(tmp_path, ocr_backend, production_detector):
    from tests.test_discord import FakeDiscord
    make_frames(tmp_path / "replay")
    fake = FakeDiscord()
    try:
        p, finished, stop_s = run_pipeline(tmp_path, "51F-123.45  # xe thử\n", ocr_backend, fake.url,
                                           production_detector)
    finally:
        fake.close()
    assert finished, "pipeline chưa chạy hết replay trong 120s"
    assert stop_s <= 5.0
    st = p.det_worker.stats
    assert st["vehicles"] >= 1 and st["plates"] >= 1, f"detector không thấy xe/biển: {st}"
    assert p.alerter.stats["alerts"] == 1, f"cần đúng 1 ALERT, có {p.alerter.stats} · agg {p.agg.stats}"
    ev_files = sorted((tmp_path / "evidences").rglob("*.jpg"))
    assert len(ev_files) == 2, ev_files
    ann = [f for f in ev_files if not f.stem.endswith("_raw")][0]
    raw = [f for f in ev_files if f.stem.endswith("_raw")][0]
    assert ann.name.startswith("evidence_51F12345_") and ann.name.endswith("_cam_test.jpg")
    rows = list(csv.DictReader(open(next((tmp_path / "logs").glob("detections_*.csv")), encoding="utf-8-sig")))
    assert len(rows) == 1
    r = rows[0]
    assert r["level"] == "ALERT" and r["plate_read"] == "51F12345" and r["plate_watch"] == "51F12345"
    assert r["camera_name"] == "Ngã tư thử" and r["discord_status"] == "sent"
    assert r["evidence_sha256"] == hashlib.sha256(ann.read_bytes()).hexdigest()
    assert r["raw_sha256"] == hashlib.sha256(raw.read_bytes()).hexdigest()
    # ảnh nguyên bản = cả cửa sổ, không vẽ gì; ảnh đánh dấu có khung đỏ
    rimg, aimg = cv2.imread(str(raw)), cv2.imread(str(ann))
    assert rimg.shape == (1080, 810, 3)
    red = (aimg[..., 2] > 200) & (aimg[..., 1] < 80) & (aimg[..., 0] < 80)
    assert red.sum() > 500
    # Discord nhận đúng 1 tin với 2 ảnh
    assert len(fake.received) == 1
    parts = fake.received[0]["parts"]
    assert set(parts) == {"payload_json", "files[0]", "files[1]"}
    pj = json.loads(parts["payload_json"][1])
    assert "51F-123.45" in json.dumps(pj, ensure_ascii=False) and pj["content"].startswith("<@42>")
    # độ trễ frame → ALERT (A4) ≤ 1.5s
    assert max(p.alerter.latencies) <= 1.5, p.alerter.latencies
    # zero-disk: ngoài evidence + CSV + log ứng dụng không có file nào khác
    assert all_files(tmp_path, exclude=("replay", "stolen.txt", "evidences", "logs")) == []


def test_end_to_end_no_match_writes_nothing(tmp_path, ocr_backend):
    make_frames(tmp_path / "replay")
    p, finished, _ = run_pipeline(tmp_path, "30A-999.99\n", ocr_backend, None)
    assert finished
    assert p.det_worker.stats["plates"] >= 1                 # có thấy biển, nhưng không khớp
    assert p.alerter.stats["alerts"] == 0 and p.alerter.stats["suspects"] == 0
    assert p.agg.stats["none"] >= 1 and p.agg.buffers == {}  # buffer đã xoá
    # A1: không file nào được tạo (kể cả CSV) — chỉ còn dữ liệu đầu vào của test
    assert all_files(tmp_path, exclude=("replay", "stolen.txt")) == []
