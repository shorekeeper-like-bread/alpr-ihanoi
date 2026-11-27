"""capture.py — Thread T0: tìm cửa sổ trình duyệt, DPI awareness, change detection, đẩy frame vào frame_q.

Mục 5.1 của PROMPT_ALPR_v2.1:
- 5.1.2 `get_browser_window(keyword)`: SetProcessDpiAwareness(2) trước mọi thao tác toạ độ; nhiều cửa sổ
  khớp → chọn cửa sổ đang active, không thì cửa sổ lớn nhất; minimized → cảnh báo & tạm dừng.
- 5.1.4 Change detection: resize ROI về 160x90 gray, che ignore_masks, mean(absdiff) < change_threshold → bỏ.
  Luôn cho qua ít nhất 1 frame mỗi force_every_s giây.
- 4.1: frame_q đầy → bỏ frame CŨ nhất. Tắt bằng stop_event + sentinel None.

Ghi chú thiết kế (đã chốt ở P2):
- Frame được so với frame ĐÃ CHO QUA gần nhất của camera đó (không phải frame vừa thấy). Nhờ vậy thay đổi
  chậm, tích luỹ dần (xe nhích từng chút) vẫn vượt ngưỡng sau vài nhịp thay vì bị bỏ mãi.
- mean(absdiff) chỉ tính trên pixel KHÔNG bị che (cv2.mean có mask), để vùng che lớn không làm loãng điểm.
- Toạ độ cửa sổ lấy bằng DwmGetWindowAttribute(DWMWA_EXTENDED_FRAME_BOUNDS): khớp đúng pixel nhìn thấy.
  GetWindowRect (pygetwindow dùng) tính cả viền resize vô hình ~7px trên Windows 10/11 → ROI bị lệch.
"""
from __future__ import annotations

import logging
import queue
import sys
import threading
import time
from dataclasses import dataclass, field
from typing import Callable, Iterable

import cv2
import numpy as np

log = logging.getLogger(__name__)

CD_W, CD_H = 160, 90  # kích thước ảnh so sánh của change detection

# ============================================================== DPI & cửa sổ (Windows)
_dpi_set = False


def set_dpi_awareness() -> bool:
    """Đặt PROCESS_PER_MONITOR_DPI_AWARE (2). Gọi trước mọi thao tác lấy toạ độ. Idempotent.

    Trả True nếu process đang ở chế độ per-monitor aware (kể cả đã được đặt từ trước).
    """
    global _dpi_set
    if _dpi_set:
        return True
    if sys.platform != "win32":
        return False
    import ctypes
    try:
        hr = ctypes.windll.shcore.SetProcessDpiAwareness(2)
    except (AttributeError, OSError):
        hr = -1
    aw = ctypes.c_int(-1)
    try:
        ctypes.windll.shcore.GetProcessDpiAwareness(None, ctypes.byref(aw))
    except (AttributeError, OSError):
        pass
    # hr != 0 cũng có thể do đã đặt từ trước (E_ACCESSDENIED) → tin vào GetProcessDpiAwareness
    _dpi_set = (hr == 0) or aw.value == 2
    if not _dpi_set:
        log.warning("Không đặt được DPI awareness per-monitor (hr=%s, awareness=%s) — ROI có thể lệch", hr, aw.value)
    return _dpi_set


_U32 = None


def user32():
    """user32 riêng (WinDLL instance mới) với argtypes/restype khai báo đúng kiểu HWND 64-bit.

    Không sửa ctypes.windll.user32 dùng chung (pygetwindow cũng dùng). Thiếu argtypes, ctypes truyền int
    Python dạng C int 32-bit → handle/hằng số âm như HWND_TOPMOST=-1 bị sai trên Windows 64-bit
    (đã gặp ở P2: SetWindowPos(HWND_TOPMOST) không có tác dụng).
    """
    global _U32
    if _U32 is None:
        import ctypes
        from ctypes import wintypes
        u = ctypes.WinDLL("user32", use_last_error=True)
        H = wintypes.HWND
        for name, args, res in [
            ("GetForegroundWindow", [], H),
            ("IsWindow", [H], wintypes.BOOL),
            ("IsWindowVisible", [H], wintypes.BOOL),
            ("IsIconic", [H], wintypes.BOOL),
            ("GetWindowRect", [H, ctypes.POINTER(wintypes.RECT)], wintypes.BOOL),
            ("GetClientRect", [H, ctypes.POINTER(wintypes.RECT)], wintypes.BOOL),
            ("ClientToScreen", [H, ctypes.POINTER(wintypes.POINT)], wintypes.BOOL),
            ("FindWindowW", [wintypes.LPCWSTR, wintypes.LPCWSTR], H),
            ("SetWindowPos", [H, H, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, wintypes.UINT],
             wintypes.BOOL),
            ("GetWindowLongPtrW", [H, ctypes.c_int], ctypes.c_ssize_t),
            ("ShowWindow", [H, ctypes.c_int], wintypes.BOOL),
        ]:
            f = getattr(u, name)
            f.argtypes, f.restype = args, res
        _U32 = u
    return _U32


@dataclass(frozen=True)
class WindowInfo:
    hwnd: int
    title: str
    left: int
    top: int
    width: int
    height: int
    minimized: bool = False
    active: bool = False

    @property
    def area(self) -> int:
        return max(0, self.width) * max(0, self.height)

    @property
    def bbox(self) -> dict:
        """Dạng monitor dict cho mss.grab()."""
        return {"left": self.left, "top": self.top, "width": self.width, "height": self.height}


def _window_rect(hwnd: int) -> tuple[int, int, int, int]:
    """(left, top, width, height) của phần cửa sổ nhìn thấy, theo pixel vật lý."""
    import ctypes
    from ctypes import wintypes
    rect = wintypes.RECT()
    DWMWA_EXTENDED_FRAME_BOUNDS = 9
    try:
        dwm = ctypes.WinDLL("dwmapi")
        f = dwm.DwmGetWindowAttribute
        f.argtypes = [wintypes.HWND, wintypes.DWORD, ctypes.c_void_p, wintypes.DWORD]
        f.restype = ctypes.c_long  # HRESULT
        hr = f(hwnd, DWMWA_EXTENDED_FRAME_BOUNDS, ctypes.byref(rect), ctypes.sizeof(rect))
    except (AttributeError, OSError):
        hr = -1
    if hr != 0:
        user32().GetWindowRect(hwnd, ctypes.byref(rect))
    return rect.left, rect.top, rect.right - rect.left, rect.bottom - rect.top


def find_windows(keyword: str) -> list[WindowInfo]:
    """Mọi cửa sổ hiển thị có tiêu đề chứa `keyword` (không phân biệt hoa thường)."""
    if sys.platform != "win32":
        return []
    import pygetwindow as gw
    set_dpi_awareness()
    u = user32()
    active = u.GetForegroundWindow() or 0
    out = []
    for w in gw.getWindowsWithTitle(keyword):
        hwnd = int(w._hWnd)
        if not u.IsWindowVisible(hwnd):
            continue
        minimized = bool(u.IsIconic(hwnd))
        left, top, width, height = _window_rect(hwnd)
        out.append(WindowInfo(hwnd, w.title, left, top, width, height, minimized, hwnd == active))
    return out


def choose_window(cands: Iterable[WindowInfo]) -> WindowInfo | None:
    """Chọn 1 cửa sổ: ưu tiên cửa sổ active (không minimized), sau đó cửa sổ lớn nhất.

    Nếu tất cả đều minimized thì trả về 1 cái minimized (để caller log cảnh báo và tạm dừng).
    """
    cands = list(cands)
    if not cands:
        return None
    normal = [c for c in cands if not c.minimized and c.area > 0]
    if normal:
        for c in normal:
            if c.active:
                return c
        return max(normal, key=lambda c: c.area)
    return cands[0]


def restore_window(hwnd: int) -> bool:
    """Khôi phục cửa sổ đang minimized mà KHÔNG giành focus (SW_SHOWNOACTIVATE). Trả True nếu đã hết minimized.

    Chỉ dùng ở công cụ người dùng chủ động chạy (live_view, phone_mirror fit) — MssSource chỉ cảnh báo, không tự khôi phục.
    """
    if sys.platform != "win32":
        return False
    u = user32()
    if u.IsIconic(hwnd):
        SW_SHOWNOACTIVATE = 4
        u.ShowWindow(hwnd, SW_SHOWNOACTIVATE)
        time.sleep(0.4)
    return not u.IsIconic(hwnd)


def get_browser_window(title_keyword: str) -> WindowInfo | None:
    """Mục 5.1.2. Trả None nếu không tìm thấy."""
    return choose_window(find_windows(title_keyword))


# ============================================================== ROI
def clip_roi(roi: tuple[int, int, int, int], shape: tuple[int, ...]) -> tuple[int, int, int, int] | None:
    """Cắt ROI (x, y, w, h) cho nằm trong ảnh có shape (H, W, ...). Trả None nếu rỗng."""
    H, W = shape[:2]
    x, y, w, h = roi
    x0, y0 = max(0, x), max(0, y)
    x1, y1 = min(W, x + w), min(H, y + h)
    if x1 <= x0 or y1 <= y0:
        return None
    return x0, y0, x1 - x0, y1 - y0


# ============================================================== change detection
def _to_gray(img: np.ndarray) -> np.ndarray:
    if img.ndim == 2:
        return img
    if img.shape[2] == 4:
        return cv2.cvtColor(img, cv2.COLOR_BGRA2GRAY)
    if img.shape[2] == 3:
        return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return img[..., 0]


def build_keep_mask(roi_shape: tuple[int, ...], ignore_masks: Iterable[tuple[int, int, int, int]],
                    size: tuple[int, int] = (CD_W, CD_H)) -> np.ndarray:
    """Mask uint8 kích thước `size` (W, H): 255 = pixel được so sánh, 0 = bị che.

    ignore_masks tính theo pixel của ảnh ROI gốc (x, y, w, h); được co theo tỉ lệ về `size`.
    Làm tròn ra ngoài (floor đầu, ceil cuối) để vùng che không bao giờ bị thu nhỏ đi.
    """
    W, H = size
    rh, rw = roi_shape[:2]
    keep = np.full((H, W), 255, np.uint8)
    sx, sy = W / rw, H / rh
    for (x, y, w, h) in ignore_masks:
        x0 = max(0, int(np.floor(x * sx)))
        y0 = max(0, int(np.floor(y * sy)))
        x1 = min(W, int(np.ceil((x + w) * sx)))
        y1 = min(H, int(np.ceil((y + h) * sy)))
        if x1 > x0 and y1 > y0:
            keep[y0:y1, x0:x1] = 0
    return keep


@dataclass
class _CamState:
    ref: np.ndarray | None = None      # ảnh 160x90 gray của frame đã cho qua gần nhất
    keep: np.ndarray | None = None     # mask so sánh (theo shape ROI hiện tại)
    roi_shape: tuple | None = None
    last_pass: float = float("-inf")
    warned_all_masked: bool = False


class ChangeDetector:
    """Change detection theo từng camera (Mục 5.1.4). Không thread-safe — chỉ dùng trong T0."""

    def __init__(self, threshold: float = 2.0, force_every_s: float = 10.0,
                 ignore_masks: dict[str, list[tuple[int, int, int, int]]] | None = None,
                 default_masks: list[tuple[int, int, int, int]] | None = None):
        """default_masks: dùng cho camera_id không có trong ignore_masks (vd xoay vòng camera iHanoi: mọi camera
        dùng chung 1 khung video → chung vùng che badge LIVE / nút toàn màn)."""
        self.threshold = float(threshold)
        self.force_every_s = float(force_every_s)
        self.ignore_masks = {k: [tuple(m) for m in v] for k, v in (ignore_masks or {}).items()}
        self.default_masks = [tuple(m) for m in (default_masks or [])]
        self._state: dict[str, _CamState] = {}

    def reset(self, camera_id: str | None = None) -> None:
        if camera_id is None:
            self._state.clear()
        else:
            self._state.pop(camera_id, None)

    def score(self, camera_id: str, image: np.ndarray) -> float | None:
        """mean(absdiff) giữa `image` và frame đã cho qua gần nhất; None nếu chưa có frame tham chiếu."""
        st = self._state.get(camera_id)
        if st is None or st.ref is None or st.roi_shape != image.shape[:2]:
            return None
        small = cv2.resize(_to_gray(image), (CD_W, CD_H), interpolation=cv2.INTER_AREA)
        return float(cv2.mean(cv2.absdiff(st.ref, small), mask=st.keep)[0])

    def check(self, camera_id: str, image: np.ndarray, now: float) -> tuple[bool, str, float]:
        """Quyết định cho frame qua hay không.

        Trả (passed, reason, score). reason ∈ {"first", "resized", "changed", "forced", "unchanged"}.
        `now` là đồng hồ đơn điệu (time.monotonic) — dùng cho force_every_s.
        """
        st = self._state.setdefault(camera_id, _CamState())
        small = cv2.resize(_to_gray(image), (CD_W, CD_H), interpolation=cv2.INTER_AREA)
        shape = image.shape[:2]

        if st.ref is None or st.roi_shape != shape:
            reason = "first" if st.ref is None else "resized"
            st.roi_shape = shape
            st.keep = build_keep_mask(shape, self.ignore_masks.get(camera_id, self.default_masks))
            if not st.keep.any() and not st.warned_all_masked:
                log.warning("Camera %s: ignore_masks che toàn bộ ROI — chỉ còn force_every_s cho qua", camera_id)
                st.warned_all_masked = True
            st.ref, st.last_pass = small, now
            return True, reason, float("inf")

        score = float(cv2.mean(cv2.absdiff(st.ref, small), mask=st.keep)[0]) if st.keep.any() else 0.0
        if score >= self.threshold:
            st.ref, st.last_pass = small, now
            return True, "changed", score
        if now - st.last_pass >= self.force_every_s:
            st.ref, st.last_pass = small, now
            return True, "forced", score
        return False, "unchanged", score


# ============================================================== queue
def put_drop_oldest(q: "queue.Queue", item, retries: int = 8) -> int:
    """put không chặn; queue đầy thì bỏ phần tử CŨ nhất. Trả số phần tử đã bị bỏ.

    An toàn khi có consumer lấy song song (vòng lặp thử lại khi get/put bị tranh chấp).
    """
    dropped = 0
    for _ in range(retries):
        try:
            q.put_nowait(item)
            return dropped
        except queue.Full:
            try:
                old = q.get_nowait()
                if old is None:            # không bao giờ nuốt sentinel tắt máy
                    q.put_nowait(None)
                    return dropped
                dropped += 1
            except (queue.Empty, queue.Full):
                pass
    log.warning("put_drop_oldest: không đưa được item vào queue sau %d lần thử", retries)
    return dropped


# ============================================================== thread T0
@dataclass
class CaptureStats:
    ticks: int = 0                      # số nhịp chụp
    frames_seen: int = 0                # số frame ROI đọc được
    frames_passed: int = 0              # số frame đã đưa vào frame_q
    frames_skipped_unchanged: int = 0
    frames_dropped_queue: int = 0
    empty_reads: int = 0                # nhịp không có frame (mất cửa sổ, minimized, lỗi grab...)
    read_errors: int = 0
    pass_reasons: dict = field(default_factory=dict)

    def snapshot(self) -> dict:
        d = dict(self.__dict__)
        d["pass_reasons"] = dict(self.pass_reasons)
        return d


class CaptureWorker:
    """Vòng lặp T0: source.read() → change detection → frame_q (drop-oldest), nhịp capture_fps.

    `clock`/`sleep` cho phép test xác định (không phụ thuộc thời gian thật).
    Khi kết thúc (stop_event hoặc source hết dữ liệu) đưa sentinel None vào frame_q.
    """

    def __init__(self, source, frame_q: "queue.Queue", stop_event: threading.Event,
                 capture_fps: float = 10.0, detector: ChangeDetector | None = None,
                 clock: Callable[[], float] = time.monotonic,
                 sleep: Callable[[float], None] = time.sleep,
                 send_sentinel: bool = True):
        if capture_fps <= 0:
            raise ValueError("capture_fps phải > 0")
        self.source = source
        self.frame_q = frame_q
        self.stop_event = stop_event
        self.period = 1.0 / capture_fps
        self.detector = detector or ChangeDetector()
        self.clock = clock
        self.sleep = sleep
        self.send_sentinel = send_sentinel
        self.stats = CaptureStats()

    def step(self) -> int:
        """1 nhịp chụp. Trả số frame đã đưa vào queue."""
        st = self.stats
        st.ticks += 1
        try:
            frames = self.source.read()
        except Exception:  # noqa: BLE001 — T0 không được chết vì 1 lần chụp lỗi
            st.read_errors += 1
            log.exception("Lỗi khi đọc frame từ source")
            return 0
        if not frames:
            st.empty_reads += 1
            return 0
        now = self.clock()
        n = 0
        for fr in frames:
            st.frames_seen += 1
            passed, reason, _ = self.detector.check(fr.camera_id, fr.image, now)
            if not passed:
                st.frames_skipped_unchanged += 1
                continue                      # huỷ ngay, không vào queue (Mục 4.2)
            st.pass_reasons[reason] = st.pass_reasons.get(reason, 0) + 1
            st.frames_dropped_queue += put_drop_oldest(self.frame_q, fr)
            st.frames_passed += 1
            n += 1
        return n

    def run(self) -> None:
        next_t = self.clock()
        try:
            while not self.stop_event.is_set():
                if getattr(self.source, "exhausted", False):
                    log.info("Source đã hết dữ liệu — T0 dừng")
                    break
                self.step()
                next_t += self.period
                delay = next_t - self.clock()
                if delay > 0:
                    # chờ bằng stop_event khi chạy thật để Ctrl+C phản hồi ngay
                    if self.sleep is time.sleep:
                        self.stop_event.wait(delay)
                    else:
                        self.sleep(delay)
                elif delay < -self.period:
                    next_t = self.clock()     # trễ quá 1 nhịp → không cố "đuổi" (tránh burst)
        except BaseException:
            raise                      # crash: KHÔNG gửi sentinel — supervisor sẽ khởi động lại thread
        else:                          # thoát bình thường (sentinel / stop / hết dữ liệu) → báo thread sau
            if self.send_sentinel:
                put_drop_oldest(self.frame_q, None)
