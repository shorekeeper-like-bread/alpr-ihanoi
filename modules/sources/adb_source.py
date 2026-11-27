"""adb_source.py — Lấy hình TRỰC TIẾP từ điện thoại qua `adb exec-out screencap -p` (không cần cửa sổ nào trên PC).

Vì sao (2026-11-26): nguồn cửa sổ scrcpy + mss buộc cửa sổ phải LUÔN HIỆN, không bị che/thu nhỏ — chạy 24/24 thì người
dùng thu nhỏ nó (đo được: 713/750 nhịp rỗng) và nó chiếm màn hình. Screencap không phụ thuộc màn hình PC.
Hiệu năng đo được: 1 luồng 1.9 fps · 2 luồng 4.0 · 3 luồng 5.7 · 4 luồng 6.6 fps (PNG; raw RGBA chậm hơn 0.8 fps vì
10MB/ảnh qua USB). Điện thoại nén PNG là nút cổ chai → chạy N luồng song song.

- Mỗi ảnh gắn thời điểm BẮT ĐẦU chụp; chỉ giao ảnh MỚI NHẤT và đúng thứ tự thời gian (ByteTrack cần frame tuần tự),
  ảnh về muộn hơn ảnh đã giao thì bỏ.
- Frame.image = vùng video (crop W,H,X,Y theo pixel gốc điện thoại); Frame.full_window = TOÀN màn hình điện thoại
  (có tên camera do chính app hiển thị → bằng chứng nguyên bản).
- set_active(False) tạm dừng chụp (vd đang chuyển camera) để không tranh adb với bộ xoay vòng.
- fmt="raw" (chạy thật 26/11 17:12): khi app phát video, nén PNG trên điện thoại mất ~1.4s/ảnh (RAM máy gần đầy) → 3 luồng
  chỉ ~1.5–2 ảnh/s, không phải 5.7 như đo trên màn tĩnh. `screencap | head -c N` gửi ảnh RGBA KHÔNG nén và chỉ lấy
  `raw_rows` hàng ĐẦU màn hình (0..1160 = thanh trạng thái + video + tên/mã/địa chỉ camera, bỏ danh sách camera lân cận):
  đo cùng điều kiện 2.88 ảnh/s so với PNG 1.48. full_window khi đó = đúng vùng màn hình thật đó (không ghép ảnh).
  Định dạng lạ (không phải RGBA_8888) → tự quay về PNG.
- Ảnh chỉ nằm trong RAM (C6).
"""
from __future__ import annotations

import logging
import os
import subprocess
import threading
import time

import cv2
import numpy as np

from modules.sources.base import Frame

log = logging.getLogger(__name__)


class AdbScreenSource:
    def __init__(self, adb: str, crop: tuple[int, int, int, int] | None, camera_id: str = "phone",
                 workers: int = 3, serial: str | None = None, timeout_s: float = 10.0, fmt: str = "png",
                 raw_rows: int | None = None):
        self.adb, self.serial, self.timeout_s = str(adb), serial, timeout_s
        self.fmt = fmt if fmt in ("png", "raw") else "png"
        self.raw_rows = raw_rows
        self._raw_geom: tuple[int, int, int] | None = None     # (rộng, cao, số byte header) của screencap raw
        self._probe_lock = threading.Lock()
        self.crop = tuple(crop) if crop else None          # (W, H, X, Y) pixel gốc điện thoại
        self.camera_id = camera_id
        self.exhausted = False
        self.env = dict(os.environ)
        self.env.setdefault("ADB_LIBUSB", "1")
        self._lock = threading.Lock()
        self._latest: tuple[float, float, np.ndarray] | None = None   # (thứ tự perf_counter, giờ wall, ảnh)
        self._delivered_order = 0.0
        self._active = threading.Event()
        self._active.set()
        # Thế hệ: tăng mỗi lần tạm dừng. Ảnh chụp dở từ thế hệ cũ (vd màn camera TRƯỚC khi chuyển) bị bỏ — nếu không,
        # ảnh camera A có thể bị giao ra sau khi đã chuyển sang camera B và gắn nhầm nhãn B (lỗi tranh chấp thật,
        # test_pause_drops_stale_and_stops_capturing 2026-11-26).
        self._gen = 0
        self._stop = threading.Event()
        self.stats = {"captured": 0, "errors": 0, "stale_dropped": 0, "delivered": 0}
        self._threads = [threading.Thread(target=self._worker, name=f"T0-adb{i}", daemon=True)
                         for i in range(max(1, int(workers)))]
        self._started = False
        self._last_err_log = 0.0

    # ------------------------------------------------------------------ luồng chụp
    def _base(self) -> list[str]:
        return [self.adb] + (["-s", self.serial] if self.serial else []) + ["exec-out"]

    def _cmd(self) -> list[str]:
        return self._base() + ["screencap", "-p"]

    def _run(self, args: list[str]) -> bytes | None:
        r = subprocess.run(self._base() + args, capture_output=True, timeout=self.timeout_s, env=self.env)
        return r.stdout if r.returncode == 0 and r.stdout else None

    def _grab(self) -> np.ndarray | None:
        if self.fmt == "raw":
            g = self._raw_geometry()
            if g is not None:
                return self._grab_raw(*g)
            if self.fmt == "raw":                      # thăm dò chưa được (adb rớt...) → lần sau thử lại
                return None
        out = self._run(["screencap", "-p"])
        from modules.phone_rotator import png_complete
        if not png_complete(out):                      # bị cắt ngang (dừng hệ thống / rớt USB) → bỏ, không 'libpng error'
            return None
        return cv2.imdecode(np.frombuffer(out, np.uint8), cv2.IMREAD_COLOR)

    def _raw_geometry(self) -> tuple[int, int, int] | None:
        """Thăm dò 1 lần: chụp raw cả màn → (rộng, cao, header). Định dạng không hỗ trợ → chuyển hẳn sang PNG."""
        with self._probe_lock:
            if self._raw_geom is not None or self.fmt != "raw":
                return self._raw_geom
            b = self._run(["screencap"])
            if b is None or len(b) < 16:
                return None
            w, h, f = (int(v) for v in np.frombuffer(b[:12], "<u4"))
            hdr = len(b) - w * h * 4
            if f != 1 or hdr not in (12, 16) or w <= 0 or h <= 0:
                log.warning("screencap raw có định dạng không hỗ trợ (%dx%d, format %d, header %d byte) — dùng PNG",
                            w, h, f, hdr)
                self.fmt = "png"
                return None
            self._raw_geom = (w, h, hdr)
            log.info("adb screencap raw: màn %dx%d, lấy %d hàng đầu (%.1f MB/ảnh, không nén)", w, h,
                     min(self.raw_rows or h, h), min(self.raw_rows or h, h) * w * 4 / 2**20)
            return self._raw_geom

    def _grab_raw(self, w: int, h: int, hdr: int) -> np.ndarray | None:
        rows = min(self.raw_rows or h, h)
        n = hdr + rows * w * 4
        b = self._run([f"screencap | head -c {n}"])
        if b is None or len(b) < n:
            return None
        if tuple(int(v) for v in np.frombuffer(b[:12], "<u4")) != (w, h, 1):
            with self._probe_lock:                     # xoay màn / đổi độ phân giải → thăm dò lại lần sau
                self._raw_geom = None
            return None
        rgba = np.frombuffer(b, np.uint8, count=rows * w * 4, offset=hdr).reshape(rows, w, 4)
        return cv2.cvtColor(rgba, cv2.COLOR_RGBA2BGR)

    def _worker(self) -> None:
        while not self._stop.is_set():
            if not self._active.wait(0.5):
                continue
            gen = self._gen
            order, t_start = time.perf_counter(), time.time()   # thứ tự theo perf_counter (time.time trên Windows
            try:                                                # phân giải thô → 2 ảnh trùng mốc, ảnh mới bị bỏ nhầm)
                img = self._grab()
            except Exception as e:  # noqa: BLE001 — adb rớt / timeout: không được chết, thử lại
                img = None
                if time.monotonic() - self._last_err_log > 30:
                    self._last_err_log = time.monotonic()
                    log.warning("adb screencap lỗi: %s", e)
            if img is None:
                self.stats["errors"] += 1
                self._stop.wait(1.0)
                continue
            self.stats["captured"] += 1
            with self._lock:
                if gen != self._gen or not self._active.is_set():
                    self.stats["stale_dropped"] += 1        # chụp ở thế hệ cũ / lúc đã tạm dừng → bỏ
                elif self._latest is None or order > self._latest[0]:
                    self._latest = (order, t_start, img)
                else:
                    self.stats["stale_dropped"] += 1

    def start(self) -> None:
        if not self._started:
            self._started = True
            for t in self._threads:
                t.start()

    def set_active(self, on: bool) -> None:
        if on:
            self._active.set()
        elif self._active.is_set():
            with self._lock:
                self._active.clear()
                self._gen += 1
                self._latest = None              # bỏ ảnh của màn trước (danh sách/tìm kiếm/camera cũ)

    # ------------------------------------------------------------------ FrameSource
    def read(self) -> list[Frame]:
        self.start()
        with self._lock:
            if not self._active.is_set():
                return []
            cur = self._latest
            if cur is None or cur[0] <= self._delivered_order:
                return []
            self._delivered_order = cur[0]
        _, ts, full = cur
        full.setflags(write=False)
        if self.crop:
            W, H, X, Y = self.crop
            fh, fw = full.shape[:2]
            if X + W > fw or Y + H > fh:         # xoay màn hình / crop sai → dùng cả màn
                img = full
            else:
                img = full[Y:Y + H, X:X + W]
        else:
            img = full
        self.stats["delivered"] += 1
        return [Frame(self.camera_id, img, ts, full_window=full)]

    def close(self) -> None:
        self._stop.set()
        self._active.set()
        for t in self._threads:
            if t.is_alive():
                t.join(timeout=2)
