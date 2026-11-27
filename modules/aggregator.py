"""aggregator.py — Thread T3: gộp nhiều lần đọc của cùng 1 xe, bầu chọn, đối chiếu watchlist (Mục 5.6, 5.7, 4.2).

- TrackBuffer theo key (camera_id, track_id): các lần đọc (text, conf), best evidence (lần đọc conf cao nhất: ảnh camera
  + ảnh NGUYÊN BẢN cả cửa sổ, nén JPEG trong RAM ~200–400KB), first/last_seen.
- Khi ID ByteTrack không tin cậy (track_id None hoặc frame cách nhau > 2s): gán track theo camera + chuỗi biển tương tự
  (≥ 85) trong cửa sổ track_timeout_s (Mục 5.2 fallback).
- FAST PATH: 1 lần đọc khớp CHÍNH XÁC watchlist → ALERT ngay, không chờ finalize.
- Finalize khi: không thấy thêm track_timeout_s · đủ max_reads_per_track lần đọc · vượt max_active_tracks (đóng track
  cũ nhất). Finalize: vote(reads) → watchlist.match → ALERT / SUSPECT (chỉ báo khi ≥ suspect_min_hits lần trong 10 phút,
  khác frame hoặc khác camera) / NONE → XOÁ toàn bộ buffer, không log biển (C6).
- Cooldown: cùng (plate_watch, camera_id) không báo lại trong alert.cooldown_s.
- WatchlistManager: nạp lại file khi mtime đổi (mỗi reload_every_s); biển trong file được CHUẨN HOÁ như biển đọc được
  (normalize, vd "51O-123.45" → "51D12345") để khớp chính xác được; dòng bị sửa/sai format → cảnh báo theo SỐ DÒNG.
"""
from __future__ import annotations

import logging
import queue
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import cv2
import numpy as np
from rapidfuzz import fuzz

from modules.capture import put_drop_oldest
from modules.plate_format import clean, normalize
from modules.watchdog import Watchlist, vote

log = logging.getLogger(__name__)

SUSPECT_WINDOW_S = 600.0       # Mục 5.7: ≥ suspect_min_hits lần trong 10 phút
FALLBACK_SIMILARITY = 85.0
JPEG_Q_EVIDENCE = 90


# ====================================================================== watchlist hot-reload
class WatchlistManager:
    def __init__(self, path: str | Path, fuzzy_threshold: float = 85.0, reload_every_s: float = 30.0,
                 clock: Callable[[], float] = time.monotonic):
        self.path = Path(path)
        self.fuzzy_threshold, self.reload_every_s, self.clock = fuzzy_threshold, reload_every_s, clock
        self._mtime: float | None = None
        self._next_check = 0.0
        self.watchlist = Watchlist([], fuzzy_threshold)
        self.loads = 0
        self.reload(force=True)

    @staticmethod
    def parse(text: str) -> tuple[list[str], list[str]]:
        """→ (biển đã chuẩn hoá, cảnh báo theo số dòng). Không đưa chuỗi biển vào cảnh báo."""
        plates, warns = [], []
        for no, line in enumerate(text.splitlines(), 1):
            raw = line.split("#")[0].strip()
            if not raw:
                continue
            c = clean(raw)
            n = normalize(c)
            if n.valid:
                if n.text != c:
                    warns.append(f"dòng {no}: đã tự sửa {n.corrections} ký tự cho đúng format biển VN "
                                 "(vd chữ O → D, I → 1) — kiểm tra lại dòng này")
                plates.append(n.text)
            else:
                warns.append(f"dòng {no}: không đúng format biển VN — vẫn dùng nguyên văn nhưng có thể không bao giờ "
                             "khớp chính xác")
                plates.append(c)
        return plates, warns

    def reload(self, force: bool = False) -> bool:
        now = self.clock()
        if not force and now < self._next_check:
            return False
        self._next_check = now + self.reload_every_s
        try:
            mtime = self.path.stat().st_mtime
        except OSError:
            if self._mtime is not None or force:
                log.warning("Không đọc được watchlist %s — giữ danh sách hiện tại (%d biển)", self.path,
                            len(self.watchlist.plates))
            return False
        if not force and mtime == self._mtime:
            return False
        try:
            plates, warns = self.parse(self.path.read_text(encoding="utf-8-sig"))
        except (OSError, UnicodeDecodeError) as e:
            log.error("Lỗi đọc watchlist %s: %s — giữ danh sách cũ", self.path, e)
            return False
        self.watchlist = Watchlist(plates, self.fuzzy_threshold)
        self._mtime = mtime
        self.loads += 1
        for w in warns:
            log.warning("Watchlist %s", w)
        log.info("Đã nạp watchlist: %d biển (lần %d)", len(self.watchlist.plates), self.loads)
        return True

    def match(self, plate: str):
        return self.watchlist.match(plate)


# ====================================================================== sự kiện cảnh báo
@dataclass
class AlertEvent:
    level: str                    # "ALERT" | "SUSPECT"
    plate_read: str
    plate_watch: str
    score: float
    ocr_conf: float
    n_reads: int
    camera_id: str
    timestamp: float              # lúc CHỤP frame tốt nhất (wall clock) — hiển thị trong cảnh báo
    frame_jpeg: bytes             # ảnh camera (ROI) của frame tốt nhất
    raw_jpeg: bytes               # ảnh NGUYÊN BẢN cả cửa sổ (không vẽ gì) — bằng chứng
    crop_jpeg: bytes              # crop biển
    plate_box: tuple
    vehicle_box: tuple
    vehicle_cls: str
    detected_at: float = field(default_factory=time.time)   # lúc hệ thống ra quyết định
    first_read_at: float = 0.0
    trigger_ts: float = 0.0       # lúc chụp frame GÂY RA cảnh báo (fast path: lần đọc khớp; finalize: lần thấy cuối)


def _jpeg(img: np.ndarray | None, q: int = JPEG_Q_EVIDENCE) -> bytes:
    if img is None:
        return b""
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, q])
    return buf.tobytes() if ok else b""


@dataclass
class TrackBuffer:
    camera_id: str
    key: tuple
    reads: list = field(default_factory=list)          # [(text, conf)]
    first_seen: float = 0.0
    last_seen: float = 0.0
    best_conf: float = -1.0
    best: dict | None = None                          # evidence của lần đọc tốt nhất (JPEG trong RAM)
    alerted: set = field(default_factory=set)         # plate_watch đã báo qua fast path

    def add(self, item, keep_evidence: bool = True) -> None:
        self.reads.append((item.text, float(item.conf)))
        self.last_seen = max(self.last_seen, item.timestamp)
        if not self.first_seen:
            self.first_seen = item.timestamp
        if item.conf > self.best_conf:
            self.best_conf = item.conf
            if keep_evidence:
                fr = item.frame
                self.best = {
                    "text": item.text, "conf": float(item.conf), "timestamp": item.timestamp,
                    "frame_jpeg": _jpeg(getattr(fr, "image", None)),
                    "raw_jpeg": _jpeg(getattr(fr, "full_window", None)),
                    "crop_jpeg": _jpeg(item.crop, 95),
                    "plate_box": tuple(item.plate_box), "vehicle_box": tuple(item.vehicle_box),
                    "vehicle_cls": item.vehicle_cls,
                }


class Aggregator:
    """Logic T3 thuần (không thread) — dễ test với đồng hồ giả. emit(AlertEvent) được gọi khi cần báo."""

    def __init__(self, watchlist: WatchlistManager, emit: Callable[[AlertEvent], None], track_timeout_s: float = 4.0,
                 max_reads_per_track: int = 8, max_active_tracks: int = 50, suspect_min_hits: int = 2,
                 cooldown_s: float = 300.0, clock: Callable[[], float] = time.time,
                 on_unmatched: Callable[[TrackBuffer], None] | None = None):
        self.wl, self.emit = watchlist, emit
        self.track_timeout_s, self.max_reads = track_timeout_s, max_reads_per_track
        self.max_active, self.suspect_min_hits, self.cooldown_s = max_active_tracks, suspect_min_hits, cooldown_s
        self.clock = clock
        self.on_unmatched = on_unmatched
        self.buffers: dict[tuple, TrackBuffer] = {}
        self._fallback_seq = 0
        self._cooldown: dict[tuple, float] = {}
        self._suspect_hits: dict[str, deque] = {}
        self.stats = {"reads": 0, "tracks_finalized": 0, "alerts": 0, "suspects": 0, "suspect_pending": 0,
                      "none": 0, "cooldown_suppressed": 0, "forced_finalize": 0}

    # ------------------------------------------------------------------ gán track
    def _key_for(self, item) -> tuple:
        if item.track_id is not None and item.tracking_reliable:
            return (item.camera_id, int(item.track_id))
        # fallback: cùng camera + chuỗi tương tự trong cửa sổ track_timeout_s
        best_key, best_sim = None, 0.0
        for k, b in self.buffers.items():
            if b.camera_id != item.camera_id or item.timestamp - b.last_seen > self.track_timeout_s:
                continue
            ref = b.best["text"] if b.best else (b.reads[-1][0] if b.reads else "")
            sim = fuzz.ratio(ref, item.text)
            if sim >= FALLBACK_SIMILARITY and sim > best_sim:
                best_key, best_sim = k, sim
        if best_key is not None:
            return best_key
        self._fallback_seq += 1
        return (item.camera_id, f"fb{self._fallback_seq}")

    # ------------------------------------------------------------------ báo
    def _fire(self, level: str, m, b: TrackBuffer, plate_read: str, conf: float, trigger_ts: float = 0.0) -> bool:
        if b.best is None:
            return False
        ck = (m.plate_watch, b.camera_id)
        now = self.clock()
        if now - self._cooldown.get(ck, float("-inf")) < self.cooldown_s:
            self.stats["cooldown_suppressed"] += 1
            return False
        self._cooldown[ck] = now
        ev = AlertEvent(level, plate_read, m.plate_watch, float(m.score), float(conf), len(b.reads), b.camera_id,
                        b.best["timestamp"], b.best["frame_jpeg"], b.best["raw_jpeg"], b.best["crop_jpeg"],
                        b.best["plate_box"], b.best["vehicle_box"], b.best["vehicle_cls"],
                        detected_at=time.time(), first_read_at=b.first_seen, trigger_ts=trigger_ts or b.last_seen)
        self.stats["alerts" if level == "ALERT" else "suspects"] += 1
        self.emit(ev)
        return True

    # ------------------------------------------------------------------ API
    def add(self, item) -> None:
        self.stats["reads"] += 1
        key = self._key_for(item)
        b = self.buffers.get(key)
        if b is None:
            if len(self.buffers) >= self.max_active:          # giới hạn RAM: đóng track cũ nhất
                oldest = min(self.buffers.values(), key=lambda x: x.last_seen)
                self.stats["forced_finalize"] += 1
                self.finalize(oldest.key)
            b = self.buffers[key] = TrackBuffer(item.camera_id, key)
        b.add(item)
        # FAST PATH: 1 lần đọc khớp chính xác → báo ngay
        m = self.wl.match(item.text)
        if m.level == "ALERT" and m.plate_watch not in b.alerted:
            b.alerted.add(m.plate_watch)
            self._fire("ALERT", m, b, item.text, item.conf, trigger_ts=item.timestamp)
        if len(b.reads) >= self.max_reads:
            self.finalize(key)

    def finalize(self, key: tuple) -> str:
        b = self.buffers.pop(key, None)
        if b is None:
            return "NONE"
        self.stats["tracks_finalized"] += 1
        v = vote(b.reads)
        level = "NONE"
        if v is not None:
            text, conf = v
            m = self.wl.match(text)
            level = m.level
            if m.level == "ALERT":
                if m.plate_watch not in b.alerted:
                    self._fire("ALERT", m, b, text, conf)
            elif m.level == "SUSPECT":
                now = self.clock()
                hits = self._suspect_hits.setdefault(m.plate_watch, deque())
                hits.append(now)
                while hits and now - hits[0] > SUSPECT_WINDOW_S:
                    hits.popleft()
                if len(hits) >= self.suspect_min_hits:
                    self._fire("SUSPECT", m, b, text, conf)
                else:
                    self.stats["suspect_pending"] += 1
        if level == "NONE":
            self.stats["none"] += 1
            if self.on_unmatched is not None:
                self.on_unmatched(b)              # chỉ dùng cho debug.save_unmatched_crops
        b.reads.clear()
        b.best = None                             # Mục 4.2: xoá crop, frame, các lần đọc
        return level

    def tick(self) -> None:
        """Đóng các track không thấy thêm trong track_timeout_s."""
        now = self.clock()
        for k in [k for k, b in self.buffers.items() if now - b.last_seen > self.track_timeout_s]:
            self.finalize(k)

    def flush(self) -> None:
        for k in list(self.buffers):
            self.finalize(k)


class AggregatorWorker:
    """T3: read_q → Aggregator → alert_q. tick mỗi 0.5s; nạp lại watchlist theo mtime; sentinel None → flush, chuyển None."""

    def __init__(self, agg: Aggregator, read_q: "queue.Queue", alert_q: "queue.Queue", stop_event: threading.Event):
        self.agg, self.read_q, self.alert_q, self.stop_event = agg, read_q, alert_q, stop_event
        self.stats = {"errors": 0}

    def run(self) -> None:
        try:
            while not self.stop_event.is_set():
                try:
                    item = self.read_q.get(timeout=0.5)
                except queue.Empty:
                    item = False
                if item is None:
                    self.agg.flush()
                    break
                try:
                    self.agg.wl.reload()
                    if item is not False:
                        self.agg.add(item)
                    self.agg.tick()
                except Exception:  # noqa: BLE001
                    self.stats["errors"] += 1
                    log.exception("Lỗi aggregator")
        except BaseException:
            raise                      # crash: KHÔNG gửi sentinel — supervisor sẽ khởi động lại thread
        else:                          # thoát bình thường (sentinel / stop / hết dữ liệu) → báo thread sau
            put_drop_oldest(self.alert_q, None)
