"""P5 — Alerter (T4): evidence annotated + raw (byte gốc), SHA-256 trong CSV, không ghi đè cùng giây, ổ đầy → không ghi
ảnh nhưng vẫn ghi CSV + vẫn gửi Discord dạng chữ."""
import csv
import hashlib
import time
from pathlib import Path

import cv2
import numpy as np
import yaml

from modules.aggregator import AlertEvent
from modules.alerter import CSV_COLUMNS, Alerter, StorageGuard
from modules.config import parse_config

ROOT = Path(__file__).resolve().parents[1]


def cfg():
    raw = yaml.safe_load((ROOT / "tests/fixtures/config_sample.yaml").read_text(encoding="utf-8"))
    return parse_config(raw)


def jpg(img):
    return cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 92])[1].tobytes()


def event(level="ALERT", ts=None):
    frame = np.full((360, 640, 3), 90, np.uint8)
    full = np.full((720, 1280, 3), 60, np.uint8)
    crop = np.full((24, 90, 3), 230, np.uint8)
    return AlertEvent(level, "51F12345", "51F12345", 100.0, 0.97, 3, "cam01", ts or time.time(),
                      jpg(frame), jpg(full), jpg(crop), (200, 220, 290, 244), (150, 120, 420, 300), "car")


class StubNotifier:
    def __init__(self):
        self.msgs = []

    def send(self, m):
        self.msgs.append(m)
        return "sent"


def make(tmp_path, free=10 * 1024**3):
    n = StubNotifier()
    a = Alerter(cfg(), tmp_path, {"cam01": {"name": "Ngã tư A", "location": "Q.7", "lat": 10.7, "lon": 106.7}}, n,
                StorageGuard(tmp_path, free_fn=lambda p: free), sound=False, popup=False, console=False)
    return a, n


def read_csv(tmp_path):
    f = next((tmp_path / "logs").glob("detections_*.csv"))
    with open(f, encoding="utf-8-sig", newline="") as fh:
        return list(csv.DictReader(fh))


def test_evidence_files_sha_and_csv(tmp_path):
    a, n = make(tmp_path)
    ev = event()
    row = a.handle(ev)
    ann, raw = Path(row["evidence_path"]), Path(row["raw_path"])
    assert ann.is_file() and raw.is_file() and raw.name.endswith("_raw.jpg")
    assert ann.parent.name == time.strftime("%Y-%m-%d", time.localtime(ev.timestamp))
    assert raw.read_bytes() == ev.raw_jpeg                        # nguyên bản: đúng từng byte, không nén lại
    rows = read_csv(tmp_path)
    assert list(rows[0].keys()) == CSV_COLUMNS and len(rows) == 1
    r = rows[0]
    assert r["evidence_sha256"] == hashlib.sha256(ann.read_bytes()).hexdigest()
    assert r["raw_sha256"] == hashlib.sha256(raw.read_bytes()).hexdigest()
    assert r["camera_name"] == "Ngã tư A" and r["discord_status"] == "sent" and r["level"] == "ALERT"
    m = n.msgs[0]
    assert m.annotated_path == str(ann) and m.sha256_raw == r["raw_sha256"] and m.location == "Q.7"
    img = cv2.imread(str(ann))
    red = (img[..., 2] > 200) & (img[..., 1] < 80) & (img[..., 0] < 80)
    assert red.sum() > 200                                        # khung đỏ ALERT


def test_same_second_events_do_not_overwrite(tmp_path):
    a, _ = make(tmp_path)
    ts = time.time()
    p1 = a.handle(event(ts=ts))["evidence_path"]
    p2 = a.handle(event(ts=ts))["evidence_path"]
    assert p1 != p2 and Path(p1).is_file() and Path(p2).is_file()
    assert len(read_csv(tmp_path)) == 2


def test_suspect_yellow(tmp_path):
    a, _ = make(tmp_path)
    img = cv2.imread(a.handle(event("SUSPECT"))["evidence_path"])
    yellow = (img[..., 2] > 200) & (img[..., 1] > 180) & (img[..., 0] < 90)
    assert yellow.sum() > 200


def test_disk_full_no_images_but_csv_and_text_alert(tmp_path):
    a, n = make(tmp_path, free=100 * 1024**2)                     # < 500MB
    row = a.handle(event())
    assert row["evidence_path"] == "" and not (tmp_path / "evidences").exists()
    assert read_csv(tmp_path)[0]["level"] == "ALERT"
    assert n.msgs and n.msgs[0].annotated_path is None            # vẫn báo về điện thoại (tin chữ)
    assert a.stats["evidence_skipped_disk"] == 1
