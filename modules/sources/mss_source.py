"""mss_source.py — Chụp cửa sổ trình duyệt bằng mss rồi cắt từng ROI camera (Mục 5.1.2, 5.1.3, 5.1.5).

- Mỗi nhịp chụp CẢ cửa sổ 1 lần (1 lần grab), cắt ROI bằng numpy slicing. Ảnh toàn cửa sổ (`full_window`)
  dùng chung cho mọi ROI cùng nhịp, làm bằng chứng nguyên bản nếu sau này khớp watchlist.
- Đối tượng mss.MSS được tạo LƯỜI trong chính thread gọi read() (T0) — không chia sẻ giữa các thread.
- Cửa sổ minimized → cảnh báo, trả [] (tạm dừng). Mất cửa sổ → cứ `refind_every_s` giây tìm lại 1 lần.
- Ảnh trả về là read-only: crop ROI là view chung bộ nhớ với full_window, không ai được ghi đè.
- Chỉ log trạng thái/cảnh báo, không bao giờ log nội dung ảnh hay biển số.
"""
from __future__ import annotations

import logging
import sys
import threading
import time
from typing import Callable, Sequence

import cv2
import numpy as np

from modules.capture import WindowInfo, _window_rect, clip_roi, get_browser_window, set_dpi_awareness, user32
from modules.sources.base import Frame

log = logging.getLogger(__name__)


class _RateLimitedLog:
    """Log 1 thông điệp tối đa mỗi `every_s` giây theo key (tránh spam log 10 lần/giây)."""

    def __init__(self, every_s: float = 60.0, clock: Callable[[], float] = time.monotonic):
        self.every_s, self.clock, self._last = every_s, clock, {}

    def __call__(self, key: str, level: int, msg: str, *args) -> None:
        now = self.clock()
        if now - self._last.get(key, float("-inf")) >= self.every_s:
            self._last[key] = now
            log.log(level, msg, *args)


def _window_alive(hwnd: int) -> bool:
    if sys.platform != "win32":
        return False
    u = user32()
    return bool(u.IsWindow(hwnd)) and bool(u.IsWindowVisible(hwnd))


def _refresh_window(win: WindowInfo) -> WindowInfo:
    """Cập nhật vị trí/kích thước/minimized của cùng hwnd (cửa sổ có thể bị kéo, đổi kích thước)."""
    left, top, width, height = _window_rect(win.hwnd)
    minimized = bool(user32().IsIconic(win.hwnd))
    return WindowInfo(win.hwnd, win.title, left, top, width, height, minimized, win.active)


class MssSource:
    def __init__(self, window_title: str, cameras: Sequence, refind_every_s: float = 5.0,
                 expected_window_size: tuple[int, int] | None = None,
                 black_threshold: float = 1.0,
                 window_finder: Callable[[str], WindowInfo | None] = get_browser_window,
                 clock: Callable[[], float] = time.monotonic):
        if not window_title:
            raise ValueError("MssSource cần window_title")
        self.window_title = window_title
        self.cameras = list(cameras)
        if not self.cameras:
            log.warning("MssSource: config không có camera nào — sẽ không có frame (chạy tools/select_roi.py)")
        self.refind_every_s = refind_every_s
        self.expected_window_size = tuple(expected_window_size) if expected_window_size else None
        self.black_threshold = black_threshold
        self.window_finder = window_finder
        self.clock = clock
        self.exhausted = False  # nguồn live không bao giờ hết

        self._local = threading.local()
        self._all_sct: list = []
        self._lock = threading.Lock()
        self._win: WindowInfo | None = None
        self._last_find = float("-inf")
        self._was_minimized = False
        self._warned_size: tuple | None = None
        self._warned_roi: set[str] = set()
        self._rl = _RateLimitedLog(60.0, clock)
        set_dpi_awareness()  # trước mọi thao tác toạ độ

    # ---------------------------------------------------------------- mss theo thread
    def _sct(self):
        sct = getattr(self._local, "sct", None)
        if sct is None:
            import mss
            sct = mss.MSS()
            self._local.sct = sct
            with self._lock:
                self._all_sct.append(sct)
        return sct

    # ---------------------------------------------------------------- cửa sổ
    def _locate_window(self) -> WindowInfo | None:
        if self._win is not None:
            if _window_alive(self._win.hwnd):
                self._win = _refresh_window(self._win)
                return self._win
            log.warning("Mất cửa sổ trình duyệt '%s' — sẽ tìm lại mỗi %.0fs", self.window_title, self.refind_every_s)
            self._win = None
            self._last_find = self.clock()
            return None
        now = self.clock()
        if now - self._last_find < self.refind_every_s:
            return None
        self._last_find = now
        win = self.window_finder(self.window_title)
        if win is None:
            self._rl("notfound", logging.WARNING,
                     "Không tìm thấy cửa sổ có tiêu đề chứa '%s' — mở trang camera trên trình duyệt", self.window_title)
            return None
        log.info("Đã khoá cửa sổ: '%s' hwnd=%s tại (%d,%d) %dx%d", win.title, win.hwnd,
                 win.left, win.top, win.width, win.height)
        self._win = win
        return win

    # ---------------------------------------------------------------- API
    def grab_full_window(self) -> tuple[np.ndarray, WindowInfo] | None:
        """Chụp cả cửa sổ → (ảnh BGR read-only, WindowInfo). None nếu không chụp được lúc này."""
        win = self._locate_window()
        if win is None:
            return None
        if win.minimized:
            if not self._was_minimized:
                log.warning("Cửa sổ trình duyệt đang minimized — tạm dừng chụp")
                self._was_minimized = True
            return None
        if self._was_minimized:
            log.info("Cửa sổ trình duyệt đã hiện lại — tiếp tục chụp")
            self._was_minimized = False
        if win.width <= 0 or win.height <= 0:
            return None

        size = (win.width, win.height)
        if self.expected_window_size and size != self.expected_window_size and self._warned_size != size:
            log.warning("Kích thước cửa sổ %s khác lúc chọn ROI %s — ROI có thể lệch, chạy lại select_roi.py",
                        size, self.expected_window_size)
            self._warned_size = size

        try:
            shot = self._sct().grab(win.bbox)
        except Exception as e:  # noqa: BLE001 — mss.ScreenShotError, lỗi GDI tạm thời...
            self._rl("grab", logging.WARNING, "mss.grab lỗi: %s", e)
            return None
        bgra = np.asarray(shot)                       # (H, W, 4) BGRA, view trên bộ đệm của mss
        full = cv2.cvtColor(bgra, cv2.COLOR_BGRA2BGR)  # bản copy BGR liên tục
        if float(full.mean()) < self.black_threshold:
            self._rl("black", logging.WARNING,
                     "Ảnh chụp gần như đen hoàn toàn — tắt hardware acceleration của trình duyệt "
                     "hoặc dùng windows-capture (Mục 11)")
        full.setflags(write=False)
        return full, win

    def read(self) -> list[Frame]:
        got = self.grab_full_window()
        if got is None:
            return []
        full, _ = got
        ts = time.time()
        out = []
        for cam in self.cameras:
            r = clip_roi(tuple(cam.roi), full.shape)
            if r is None:
                if cam.id not in self._warned_roi:
                    log.warning("Camera %s: ROI %s nằm ngoài cửa sổ %dx%d — bỏ qua", cam.id, list(cam.roi),
                                full.shape[1], full.shape[0])
                    self._warned_roi.add(cam.id)
                continue
            if r != tuple(cam.roi) and cam.id not in self._warned_roi:
                log.warning("Camera %s: ROI %s bị cắt bớt thành %s vì vượt khỏi cửa sổ", cam.id, list(cam.roi), list(r))
                self._warned_roi.add(cam.id)
            x, y, w, h = r
            out.append(Frame(cam.id, full[y:y + h, x:x + w], ts, full_window=full))
        return out

    def close(self) -> None:
        with self._lock:
            for sct in self._all_sct:
                try:
                    sct.close()
                except Exception:  # noqa: BLE001
                    pass
            self._all_sct.clear()
        self._local = threading.local()
