"""metrics.py — Số liệu vận hành, log 1 dòng mỗi 30s (Mục 5.10). KHÔNG BAO GIỜ chứa biển số (C6).

fps_capture, frames_skipped_unchanged, frames_dropped_queue, det_ms_p50/p95, ocr_ms_p50/p95, queue_depths,
active_tracks, vram_used_mb (NVML toàn máy + torch reserved của process), ram_mb (psutil), alerts, suspects,
alert_latency_p95_s (frame → ALERT, tiêu chí A4).
"""
from __future__ import annotations

import logging
import time

import numpy as np

log = logging.getLogger("metrics")


def pct(a, q) -> float | None:
    a = list(a)
    return round(float(np.percentile(a, q)), 1) if a else None


def process_vram_mb(pid: int | None = None) -> float | None:
    """VRAM dedicated của RIÊNG 1 tiến trình (mặc định tiến trình này) qua bộ đếm Windows
    \\GPU Process Memory(pid_<pid>_*)\\Dedicated Usage (API PDH). NVML trên WDDM không báo theo tiến trình."""
    import os
    import sys
    if sys.platform != "win32":
        return None
    import ctypes
    from ctypes import wintypes
    pid = pid or os.getpid()
    try:
        pdh = ctypes.WinDLL("pdh")
        q, c = ctypes.c_void_p(), ctypes.c_void_p()
        if pdh.PdhOpenQueryW(None, None, ctypes.byref(q)) != 0:
            return None
        try:
            path = f"\\GPU Process Memory(pid_{pid}_*)\\Dedicated Usage"
            if pdh.PdhAddEnglishCounterW(q, ctypes.c_wchar_p(path), None, ctypes.byref(c)) != 0:
                return None
            if pdh.PdhCollectQueryData(q) != 0:
                return None
            PDH_FMT_LARGE, PDH_MORE_DATA = 0x00000400, 0x800007D2
            size, count = wintypes.DWORD(0), wintypes.DWORD(0)
            rc = pdh.PdhGetFormattedCounterArrayW(c, PDH_FMT_LARGE, ctypes.byref(size), ctypes.byref(count), None)
            if (rc & 0xFFFFFFFF) != PDH_MORE_DATA or size.value == 0:
                return 0.0 if count.value == 0 else None

            class Val(ctypes.Structure):
                _fields_ = [("CStatus", wintypes.DWORD), ("largeValue", ctypes.c_longlong)]

            class Item(ctypes.Structure):
                _fields_ = [("szName", wintypes.LPWSTR), ("FmtValue", Val)]
            buf = (ctypes.c_byte * size.value)()
            if pdh.PdhGetFormattedCounterArrayW(c, PDH_FMT_LARGE, ctypes.byref(size), ctypes.byref(count), buf) != 0:
                return None
            items = ctypes.cast(buf, ctypes.POINTER(Item))
            return sum(items[i].FmtValue.largeValue for i in range(count.value)) / 2**20
        finally:
            pdh.PdhCloseQuery(q)
    except Exception:  # noqa: BLE001
        return None


def vram_mb() -> tuple[float | None, float | None]:
    """(VRAM dùng toàn GPU theo NVML, VRAM torch reserved của process). Windows WDDM không báo theo process."""
    used = None
    try:
        import pynvml
        pynvml.nvmlInit()
        used = pynvml.nvmlDeviceGetMemoryInfo(pynvml.nvmlDeviceGetHandleByIndex(0)).used / 2**20
    except Exception:  # noqa: BLE001
        pass
    reserved = None
    try:
        import torch
        if torch.cuda.is_available():
            reserved = torch.cuda.memory_reserved() / 2**20
    except Exception:  # noqa: BLE001
        pass
    return used, reserved


class Metrics:
    def __init__(self, pipeline, interval_s: float = 30.0):
        import psutil
        self.p = pipeline
        self.interval_s = interval_s
        self.proc = psutil.Process()
        self._last_t = time.monotonic()
        self._last_ticks = 0
        self.history: list[dict] = []

    def snapshot(self) -> dict:
        p = self.p
        now = time.monotonic()
        cap = p.capture.stats
        dt = max(1e-6, now - self._last_t)
        fps = (cap.ticks - self._last_ticks) / dt
        self._last_t, self._last_ticks = now, cap.ticks
        det = p.det_worker.stats
        ocr = p.reader.stats
        used, reserved = vram_mb()
        snap = {
            "t": time.time(),
            "fps_capture": round(fps, 2),
            "frames_seen": cap.frames_seen,
            "frames_passed": cap.frames_passed,
            "frames_skipped_unchanged": cap.frames_skipped_unchanged,
            "frames_dropped_queue": cap.frames_dropped_queue,
            "det_ms_p50": pct(det["det_ms"], 50), "det_ms_p95": pct(det["det_ms"], 95),
            "plate_ms_p50": pct(det["plate_ms"], 50),
            "ocr_ms_p50": pct(ocr.ms, 50), "ocr_ms_p95": pct(ocr.ms, 95),
            "queue_depths": {k: q.qsize() for k, q in p.queues.items()},
            "active_tracks": len(p.agg.buffers),
            "vram_app_mb": (round(v) if (v := process_vram_mb()) is not None else None),   # A3: VRAM của app
            "vram_used_mb": round(used) if used else None,                                  # toàn GPU (mọi app)
            "vram_torch_reserved_mb": round(reserved) if reserved is not None else None,
            "ram_mb": round(self.proc.memory_info().rss / 2**20),
            "vehicles": det["vehicles"], "plates": det["plates"],
            "ocr_valid": ocr.valid, "ocr_invalid": ocr.invalid, "ocr_too_small": ocr.too_small,
            "alerts": p.alerter.stats["alerts"], "suspects": p.alerter.stats["suspects"],
            "alert_latency_p95_s": pct(p.alerter.latencies, 95),
            "thread_restarts": p.supervisor.restarts_total if p.supervisor else 0,
        }
        ow = getattr(p, "ocr_worker", None)
        if ow is not None and getattr(ow, "history", None) is not None:
            snap["fused_tried"], snap["fused_valid"] = ow.stats["fused_tried"], ow.stats["fused_valid"]
        if getattr(p, "train_frames_saved", 0):
            snap["train_frames_saved"] = p.train_frames_saved
        rot = getattr(p.source, "rotator", None)
        if rot is not None:
            snap["rotator_opened"] = rot.stats.opened
            snap["rotator_failures"] = rot.stats.open_failures
            snap["rotator_frozen_skips"] = rot.stats.frozen_skips
        self.history.append(snap)
        del self.history[:-2000]
        return snap

    def log_line(self) -> dict:
        s = self.snapshot()
        q = s["queue_depths"]
        log.info("fps %.1f · thấy %d qua %d bỏ(không đổi) %d bỏ(queue) %d · det p50/p95 %s/%s ms · ocr p50/p95 %s/%s ms · "
                 "queue f%d c%d r%d a%d · track %d · VRAM app %s MB (GPU %s, torch %s) · RAM %d MB · xe %d biển %d · "
                 "đọc được %d · ALERT %d SUSPECT %d · trễ p95 %s s",
                 s["fps_capture"], s["frames_seen"], s["frames_passed"], s["frames_skipped_unchanged"],
                 s["frames_dropped_queue"], s["det_ms_p50"], s["det_ms_p95"], s["ocr_ms_p50"], s["ocr_ms_p95"],
                 q.get("frame", 0), q.get("crop", 0), q.get("read", 0), q.get("alert", 0), s["active_tracks"],
                 s["vram_app_mb"], s["vram_used_mb"], s["vram_torch_reserved_mb"], s["ram_mb"], s["vehicles"],
                 s["plates"], s["ocr_valid"],          # số lần đọc ra chuỗi đúng định dạng biển (chỉ đếm, không log chuỗi)
                 s["alerts"], s["suspects"], s["alert_latency_p95_s"])
        if s.get("fused_tried"):
            log.info("Trộn khung: thử %d ảnh trộn, đọc ra %d (khi khung riêng lẻ không đọc được)",
                     s["fused_tried"], s["fused_valid"])
        if "train_frames_saved" in s:
            log.info("Thu dữ liệu train: đã lưu %d frame vào debug_crops/train/images", s["train_frames_saved"])
        return s
