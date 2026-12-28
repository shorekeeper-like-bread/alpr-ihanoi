"""storage.py — Thread T5: janitor dọn evidence / debug crop quá hạn (Mục 5.9).

Mỗi janitor_interval_s:
- Xoá file evidence cũ hơn retention_days — TRỪ ảnh đang được outbox/*.json tham chiếu (chưa gửi Discord xong).
- Tổng evidences/ > max_evidence_gb → xoá từ cũ nhất tới khi ≤ 90% mức trần (vẫn chừa ảnh outbox).
- debug_crops/: xoá file > 24h; tổng > 500MB → xoá cũ nhất.
- Xoá thư mục ngày rỗng.
Log xoay vòng (app.log 10MB×5) do logging_setup lo; detections tách theo tháng do alerter lo.
"""
from __future__ import annotations

import json
import logging
import threading
import time
from pathlib import Path
from typing import Callable

log = logging.getLogger(__name__)

DEBUG_MAX_AGE_S = 24 * 3600
DEBUG_MAX_BYTES = 500 * 1024**2
QUOTA_TARGET = 0.90


def outbox_refs(outbox_dir: str | Path) -> set[str]:
    refs: set[str] = set()
    d = Path(outbox_dir)
    if not d.is_dir():
        return refs
    for f in d.glob("*.json"):
        try:
            j = json.loads(f.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001
            continue
        for k in ("annotated_path", "raw_path"):
            if j.get(k):
                refs.add(str(Path(j[k]).resolve()))
    return refs


def _files(root: Path) -> list[tuple[float, int, Path]]:
    out = []
    if not root.is_dir():
        return out
    for p in root.rglob("*"):
        if p.is_file() and p.name != ".gitkeep":      # file giữ chỗ của Git, không phải dữ liệu
            try:
                st = p.stat()
                out.append((st.st_mtime, st.st_size, p))
            except OSError:
                pass
    out.sort()                     # cũ nhất trước
    return out


def _rm(p: Path) -> int:
    try:
        size = p.stat().st_size
        p.unlink()
        return size
    except OSError:
        return 0


def _prune_empty_dirs(root: Path) -> None:
    if not root.is_dir():
        return
    for d in sorted((x for x in root.rglob("*") if x.is_dir()), key=lambda x: -len(x.parts)):
        try:
            d.rmdir()              # chỉ thành công khi rỗng
        except OSError:
            pass


class Janitor:
    def __init__(self, evidence_dir: str | Path, outbox_dir: str | Path, retention_days: float = 30,
                 max_evidence_gb: float = 2.0, debug_dir: str | Path | None = None,
                 clock: Callable[[], float] = time.time):
        self.ev = Path(evidence_dir)
        self.outbox = Path(outbox_dir)
        self.retention_s = retention_days * 86400
        self.max_bytes = int(max_evidence_gb * 1024**3)
        self.debug = Path(debug_dir) if debug_dir else None
        self.clock = clock
        self.stats = {"runs": 0, "deleted_age": 0, "deleted_quota": 0, "deleted_debug": 0, "protected": 0}

    def run_once(self) -> dict:
        now = self.clock()
        refs = outbox_refs(self.outbox)
        files = _files(self.ev)
        kept = []
        for mtime, size, p in files:
            if str(p.resolve()) in refs:
                if now - mtime > self.retention_s:
                    self.stats["protected"] += 1
                kept.append((mtime, size, p))
                continue
            if now - mtime > self.retention_s:
                _rm(p)
                self.stats["deleted_age"] += 1
            else:
                kept.append((mtime, size, p))
        total = sum(s for _, s, _ in kept)
        if total > self.max_bytes:
            target = int(self.max_bytes * QUOTA_TARGET)
            for mtime, size, p in kept:                    # cũ nhất trước
                if total <= target:
                    break
                if str(p.resolve()) in refs:
                    continue
                total -= _rm(p)
                self.stats["deleted_quota"] += 1
            log.warning("Evidence vượt quota %.1f GB → đã dọn còn %.2f GB", self.max_bytes / 1024**3, total / 1024**3)
        _prune_empty_dirs(self.ev)
        if self.debug is not None:
            dfiles = _files(self.debug)
            dtotal = sum(s for _, s, _ in dfiles)
            for mtime, size, p in dfiles:
                if now - mtime > DEBUG_MAX_AGE_S or dtotal > DEBUG_MAX_BYTES:
                    dtotal -= _rm(p)
                    self.stats["deleted_debug"] += 1
            _prune_empty_dirs(self.debug)
        self.stats["runs"] += 1
        return dict(self.stats)


class JanitorWorker:
    """T5: chạy janitor ngay khi khởi động rồi mỗi interval_s. Dừng ngay khi stop_event."""

    def __init__(self, janitor: Janitor, stop_event: threading.Event, interval_s: float = 600.0):
        self.janitor, self.stop_event, self.interval_s = janitor, stop_event, interval_s

    def run(self) -> None:
        while not self.stop_event.is_set():
            try:
                self.janitor.run_once()
            except Exception:  # noqa: BLE001
                log.exception("Lỗi janitor")
            self.stop_event.wait(self.interval_s)
