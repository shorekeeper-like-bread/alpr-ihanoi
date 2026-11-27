"""alerter.py — Thread T4: MỌI I/O của cảnh báo (Mục 5.8). Đây là nơi DUY NHẤT ghi ảnh xuống đĩa (C6).

Với mỗi AlertEvent (ALERT/SUSPECT đã xác nhận):
- evidences/YYYY-MM-DD/evidence_{plate}_{YYYYmmdd_HHMMSS}_{camera}.jpg (JPEG q90): frame tốt nhất, khung ĐỎ (ALERT) /
  VÀNG (SUSPECT) quanh xe và biển, dải nền đen góc trên trái (biển đọc, biển watchlist, score, camera, thời gian),
  crop biển phóng to dán góc phải.
- ..._raw.jpg: ảnh NGUYÊN BẢN cả cửa sổ (byte JPEG giữ trong RAM ghi thẳng, không vẽ, không nén lại).
- SHA-256 của cả 2 file → logs/detections_YYYY-MM.csv (chỉ ALERT/SUSPECT) với đúng các cột Mục 5.8.
- Âm thanh (winsound: file wav / Beep; ALERT dài, SUSPECT ngắn), popup MessageBoxW TOPMOST trong thread daemon riêng,
  Discord (kênh chính), Telegram (tuỳ chọn, ENV), dòng màu trên console.
- Ổ đĩa < 500MB (StorageGuard) → tạm ngừng ghi evidence nhưng vẫn báo âm thanh/popup/console.
"""
from __future__ import annotations

import csv
import hashlib
import logging
import os
import queue
import sys
import threading
import time
from pathlib import Path
from typing import Callable

import cv2
import numpy as np

from modules.notifier_discord import AlertMessage, display_plate, vn_time

log = logging.getLogger(__name__)

CSV_COLUMNS = ["timestamp_iso", "level", "camera_id", "camera_name", "location", "lat", "lon", "plate_read",
               "plate_watch", "score", "ocr_conf", "n_reads", "evidence_path", "evidence_sha256", "raw_path",
               "raw_sha256", "discord_status"]
RED, YELLOW = (40, 40, 230), (40, 215, 245)


def sha256_file(p: str | Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _ascii(s: str) -> str:
    """cv2.putText không vẽ được chữ có dấu."""
    from modules.phone_rotator import fold
    return fold(s).encode("ascii", "ignore").decode() if s else ""


def _dec(b: bytes) -> np.ndarray | None:
    if not b:
        return None
    return cv2.imdecode(np.frombuffer(b, np.uint8), cv2.IMREAD_COLOR)


def annotate(ev, camera_name: str = "") -> np.ndarray:
    """Vẽ ảnh evidence đã đánh dấu từ AlertEvent."""
    img = _dec(ev.frame_jpeg)
    if img is None:
        img = np.zeros((360, 640, 3), np.uint8)
    img = img.copy()
    color = RED if ev.level == "ALERT" else YELLOW
    H, W = img.shape[:2]
    t = max(2, int(round(min(H, W) / 240)))
    vx1, vy1, vx2, vy2 = ev.vehicle_box
    px1, py1, px2, py2 = ev.plate_box
    cv2.rectangle(img, (vx1, vy1), (vx2, vy2), color, t)
    cv2.rectangle(img, (px1, py1), (px2, py2), color, t + 1)
    # crop biển phóng to ở góc phải
    crop = _dec(ev.crop_jpeg)
    if crop is not None and crop.size:
        tw = max(80, min(W // 3, crop.shape[1] * 6))
        th = max(20, int(crop.shape[0] * tw / crop.shape[1]))
        th = min(th, H // 2)
        big = cv2.resize(crop, (tw, th), interpolation=cv2.INTER_CUBIC)
        x0, y0 = W - tw - 6, 6
        img[y0:y0 + th, x0:x0 + tw] = big
        cv2.rectangle(img, (x0 - 1, y0 - 1), (x0 + tw, y0 + th), color, 2)
    # dải thông tin nền đen góc trên trái
    lines = [f"{ev.level}  doc: {display_plate(ev.plate_read)}  DS: {display_plate(ev.plate_watch)}  "
             f"score {ev.score:.0f}%",
             f"camera: {_ascii(ev.camera_id)} {_ascii(camera_name)[:40]}",
             f"luc chup: {time.strftime('%H:%M:%S %d/%m/%Y', time.localtime(ev.timestamp))}  "
             f"so lan doc: {ev.n_reads}"]
    fs = max(0.45, min(0.8, W / 1400))
    lh = int(26 * fs / 0.6)
    bw = max(cv2.getTextSize(s, cv2.FONT_HERSHEY_SIMPLEX, fs, 1)[0][0] for s in lines) + 14
    cv2.rectangle(img, (0, 0), (min(W, bw), lh * len(lines) + 10), (0, 0, 0), -1)
    for i, s in enumerate(lines):
        cv2.putText(img, s, (7, lh * (i + 1)), cv2.FONT_HERSHEY_SIMPLEX, fs,
                    color if i == 0 else (255, 255, 255), 1, cv2.LINE_AA)
    return img


class StorageGuard:
    """Kiểm tra dung lượng trống: < warn_gb cảnh báo; < pause_mb tạm ngừng ghi evidence (Mục 5.9)."""

    def __init__(self, path: str | Path, warn_gb: float = 2.0, pause_mb: float = 500.0,
                 free_fn: Callable[[str], int] | None = None):
        import shutil
        self.path = str(path)
        self.warn_b, self.pause_b = warn_gb * 1024**3, pause_mb * 1024**2
        self.free_fn = free_fn or (lambda p: shutil.disk_usage(p).free)
        self._warned = False

    def free(self) -> int:
        try:
            return int(self.free_fn(self.path))
        except OSError:
            return 1 << 62

    def can_write(self) -> bool:
        f = self.free()
        if f < self.pause_b:
            log.error("Ổ đĩa chỉ còn %.0f MB — TẠM NGỪNG ghi evidence (vẫn báo động)", f / 1024**2)
            return False
        if f < self.warn_b and not self._warned:
            log.warning("Ổ đĩa sắp đầy: còn %.2f GB", f / 1024**3)
            self._warned = True
        return True


class Alerter:
    def __init__(self, cfg, root: str | Path = ".", cameras_meta: dict | None = None, notifier=None,
                 guard: StorageGuard | None = None, sound: bool = True, popup: bool | None = None,
                 console: bool = True):
        self.cfg = cfg
        self.root = Path(root)
        self.ev_dir = self.root / cfg.storage.evidence_dir
        self.log_dir = self.root / "logs"
        self.meta = cameras_meta or {}
        self.notifier = notifier
        self.guard = guard or StorageGuard(self.root)
        self.sound = sound and sys.platform == "win32"
        self.popup = cfg.alert.popup if popup is None else popup
        self.popup = self.popup and sys.platform == "win32"
        self.console = console
        self._csv_lock = threading.Lock()
        self.latencies: list[float] = []
        self.stats = {"alerts": 0, "suspects": 0, "evidence_written": 0, "evidence_skipped_disk": 0,
                      "errors": 0}

    # ------------------------------------------------------------------ evidence
    def write_evidence(self, ev, camera_name: str) -> tuple[Path | None, Path | None]:
        if not self.guard.can_write():
            self.stats["evidence_skipped_disk"] += 1
            return None, None
        lt = time.localtime(ev.timestamp)
        day = self.ev_dir / time.strftime("%Y-%m-%d", lt)
        day.mkdir(parents=True, exist_ok=True)
        cam = "".join(c if c.isalnum() or c in "-_" else "_" for c in ev.camera_id)
        base = f"evidence_{ev.plate_read}_{time.strftime('%Y%m%d_%H%M%S', lt)}_{cam}"
        p = day / f"{base}.jpg"
        k = 1
        while p.exists():                      # 2 sự kiện cùng giây → không ghi đè bằng chứng cũ
            p = day / f"{base}_{k}.jpg"
            k += 1
        ok, buf = cv2.imencode(".jpg", annotate(ev, camera_name), [cv2.IMWRITE_JPEG_QUALITY, 90])
        if not ok:
            raise RuntimeError("không mã hoá được ảnh evidence")
        p.write_bytes(buf.tobytes())
        raw = None
        if ev.raw_jpeg:
            raw = p.with_name(p.stem + "_raw.jpg")
            raw.write_bytes(ev.raw_jpeg)       # nguyên bản: ghi thẳng byte, không vẽ, không nén lại
        self.stats["evidence_written"] += 1
        return p, raw

    def append_csv(self, row: dict) -> Path:
        self.log_dir.mkdir(parents=True, exist_ok=True)
        p = self.log_dir / f"detections_{time.strftime('%Y-%m')}.csv"
        with self._csv_lock:
            new = not p.exists()
            with open(p, "a", encoding="utf-8-sig" if new else "utf-8", newline="") as f:
                w = csv.DictWriter(f, fieldnames=CSV_COLUMNS)
                if new:
                    w.writeheader()
                w.writerow(row)
        return p

    # ------------------------------------------------------------------ báo động trên PC
    def _beep(self, level: str) -> None:
        if not self.sound:
            return
        def run():
            try:
                import winsound
                wav = self.root / self.cfg.alert.sound_file
                if level == "ALERT" and wav.is_file():
                    winsound.PlaySound(str(wav), winsound.SND_FILENAME | winsound.SND_ASYNC)
                elif level == "ALERT":
                    for _ in range(3):
                        winsound.Beep(1800, 350); winsound.Beep(1200, 250)
                else:
                    winsound.Beep(1000, 200)
            except Exception:  # noqa: BLE001
                log.debug("Không phát được âm thanh", exc_info=True)
        threading.Thread(target=run, name="T4-sound", daemon=True).start()

    def _popup(self, ev, camera_name: str, location: str) -> None:
        if not self.popup:
            return
        msg = (f"{'PHÁT HIỆN XE NGHI BỊ MẤT CẮP' if ev.level == 'ALERT' else 'XE NGHI BỊ MẤT CẮP — CẦN XÁC MINH'}\n\n"
               f"Biển đọc được: {display_plate(ev.plate_read)}\nKhớp danh sách: {display_plate(ev.plate_watch)} "
               f"({ev.score:.0f}%)\nCamera: {ev.camera_id} {camera_name}\nĐịa điểm: {location or '—'}\n"
               f"Thời gian: {vn_time(ev.timestamp)}\n\nXác minh bằng mắt rồi báo Công an (113). Không tự tiếp cận xe.")
        def run():
            try:
                import ctypes
                ctypes.windll.user32.MessageBoxW(0, msg, "ALPR ALERT", 0x40000 | 0x30)  # TOPMOST | WARNING
            except Exception:  # noqa: BLE001
                pass
        threading.Thread(target=run, name="T4-popup", daemon=True).start()

    def _console(self, ev, camera_name: str, status: str) -> None:
        if not self.console:
            return
        try:
            from rich.console import Console
            Console(stderr=True).print(
                f"[bold {'red' if ev.level == 'ALERT' else 'yellow'}]{ev.level}[/] "
                f"{display_plate(ev.plate_read)} ≈ {display_plate(ev.plate_watch)} ({ev.score:.0f}%) · "
                f"{ev.camera_id} {camera_name} · {vn_time(ev.timestamp)} · discord={status}")
        except Exception:  # noqa: BLE001
            pass

    def _telegram(self, ev, text: str, photo: Path | None) -> None:
        tg = self.cfg.alert.telegram
        if not tg.enabled:
            return
        from modules.env_secrets import get_secret
        token, chat = get_secret("ALPR_TG_TOKEN"), get_secret("ALPR_TG_CHAT_ID")
        if not token or not chat:
            log.warning("Telegram bật nhưng thiếu ALPR_TG_TOKEN/ALPR_TG_CHAT_ID")
            return
        import requests
        for i, wait in enumerate((2, 4, 8, None)):
            try:
                if tg.send_photo and photo is not None:
                    with open(photo, "rb") as f:
                        r = requests.post(f"https://api.telegram.org/bot{token}/sendPhoto",
                                          data={"chat_id": chat, "caption": text[:1024]}, files={"photo": f},
                                          timeout=10)
                else:
                    r = requests.post(f"https://api.telegram.org/bot{token}/sendMessage",
                                      data={"chat_id": chat, "text": text}, timeout=10)
                if r.ok:
                    return
            except Exception:  # noqa: BLE001
                pass
            if wait is None:
                log.warning("Telegram gửi thất bại sau %d lần", i + 1)
                return
            time.sleep(wait)

    # ------------------------------------------------------------------ xử lý 1 sự kiện
    def handle(self, ev) -> dict:
        meta = self.meta.get(ev.camera_id, {})
        name, location = meta.get("name", ""), meta.get("location", "")
        lat, lon = meta.get("lat"), meta.get("lon")
        self.stats["alerts" if ev.level == "ALERT" else "suspects"] += 1
        self.latencies.append(time.time() - (getattr(ev, "trigger_ts", 0.0) or ev.timestamp))   # A4: frame → ALERT
        del self.latencies[:-1000]
        self._beep(ev.level)
        self._popup(ev, name, location)
        ann = raw = None
        ann_sha = raw_sha = ""
        try:
            ann, raw = self.write_evidence(ev, name)
            if ann is not None:
                ann_sha = sha256_file(ann)
            if raw is not None:
                raw_sha = sha256_file(raw)
        except Exception:  # noqa: BLE001
            self.stats["errors"] += 1
            log.exception("Lỗi ghi evidence")
        status = "disabled"
        if self.notifier is not None:              # không ghi được ảnh (ổ đầy) → vẫn gửi tin CHỮ (Mục 5.9)
            status = self.notifier.send(AlertMessage(
                ev.level, ev.plate_read, ev.plate_watch, ev.score, ev.camera_id, name, location, lat, lon,
                ev.timestamp, raw_sha, ev.n_reads, str(ann) if ann else None, str(raw) if raw else None))
        row = {"timestamp_iso": time.strftime("%Y-%m-%dT%H:%M:%S%z", time.localtime(ev.timestamp)),
               "level": ev.level, "camera_id": ev.camera_id, "camera_name": name, "location": location,
               "lat": "" if lat is None else lat, "lon": "" if lon is None else lon,
               "plate_read": ev.plate_read, "plate_watch": ev.plate_watch, "score": f"{ev.score:.1f}",
               "ocr_conf": f"{ev.ocr_conf:.3f}", "n_reads": ev.n_reads,
               "evidence_path": str(ann) if ann else "", "evidence_sha256": ann_sha,
               "raw_path": str(raw) if raw else "", "raw_sha256": raw_sha, "discord_status": status}
        try:
            self.append_csv(row)
        except Exception:  # noqa: BLE001
            self.stats["errors"] += 1
            log.exception("Lỗi ghi CSV")
        self._console(ev, name, status)
        text = (f"{ev.level}: {display_plate(ev.plate_read)} (DS {display_plate(ev.plate_watch)}, "
                f"{ev.score:.0f}%) · {ev.camera_id} {name} · {location} · {vn_time(ev.timestamp)}")
        try:
            self._telegram(ev, text, ann)
        except Exception:  # noqa: BLE001
            log.debug("Telegram lỗi", exc_info=True)
        return row


class AlerterWorker:
    """T4: alert_q → Alerter.handle; mỗi flush_every_s gọi notifier.flush_outbox(). Sentinel None → dừng."""

    def __init__(self, alerter: Alerter, alert_q: "queue.Queue", stop_event: threading.Event,
                 flush_every_s: float = 60.0):
        self.alerter, self.alert_q, self.stop_event, self.flush_every_s = alerter, alert_q, stop_event, flush_every_s
        self._next_flush = time.monotonic() + 5

    def run(self) -> None:
        while not self.stop_event.is_set():
            try:
                ev = self.alert_q.get(timeout=0.5)
            except queue.Empty:
                ev = False
            if ev is None:
                break
            if ev is not False:
                try:
                    self.alerter.handle(ev)
                except Exception:  # noqa: BLE001
                    log.exception("Lỗi xử lý cảnh báo")
            n = self.alerter.notifier
            if n is not None and time.monotonic() >= self._next_flush:
                self._next_flush = time.monotonic() + self.flush_every_s
                try:
                    n.flush_outbox()
                except Exception:  # noqa: BLE001
                    log.exception("Lỗi flush outbox")
