"""phone_rotator.py — Xoay vòng camera trong app iHanoi trên điện thoại (qua adb), gắn đúng camera cho từng frame.

Bối cảnh (2026-11-25): camera giao thông Hà Nội chỉ xem được trong app iHanoi; app TỰ THOÁT màn xem camera sau
~90s (đo được 87–92s). Muốn theo dõi nhiều camera thì phải lần lượt: mở camera A → xem `dwell_s` (< 90s) → mở B ...
Người dùng đã đồng ý cách làm này. Mỗi lần mở chỉ là thao tác giống người xem bình thường (1 luồng xem tại 1 thời điểm).

Điều hướng KHÔNG bấm mù theo toạ độ: mỗi bước chụp màn hình điện thoại (trong RAM), OCR (RapidOCR), phân loại màn
hình (home / list / search / detail / other), rồi mới bấm. Chọn camera theo MÃ CAMERA duy nhất (vd "C161.14") đọc
được trên danh sách kết quả tìm kiếm, và xác minh lại mã trên màn chi tiết trước khi bắt đầu tính frame.

Toạ độ biểu tượng không có chữ (kính lúp) đo trên Galaxy A34 1080x2340, quy đổi theo chiều rộng màn hình.
Ảnh chụp màn hình điện thoại chỉ nằm trong RAM, không ghi đĩa, không log nội dung ngoài tên màn/mã camera.
"""
from __future__ import annotations

import logging
import os
import re
import subprocess
import threading
import time
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Protocol

import numpy as np

log = logging.getLogger(__name__)

APP_PACKAGE = "com.viettel.citizens.hanoi"
REF_W = 1080                               # toạ độ dưới đây đo trên màn rộng 1080
TAP_SEARCH_ON_LIST = (892, 150)            # kính lúp trên màn "Camera giao thông"
TAP_SEARCH_ON_HOME = (756, 150)            # kính lúp trên trang chủ iHanoi
KEY_BACK, KEY_ENTER = 4, 66


def fold(s: str) -> str:
    """Bỏ dấu tiếng Việt + viết thường, để so khớp chữ OCR (OCR hay đọc sai/thiếu dấu)."""
    s = unicodedata.normalize("NFKD", s.replace("đ", "d").replace("Đ", "D"))
    return "".join(c for c in s if not unicodedata.combining(c)).lower()


def adb_text_arg(s: str) -> str:
    """`adb shell input text` không gõ được ký tự có dấu và khoảng trắng → bỏ dấu, thay space bằng %s."""
    return re.sub(r"[^A-Za-z0-9%.\-]", "", fold(s).replace(" ", "%s"))


@dataclass(frozen=True)
class OcrLine:
    text: str
    cx: int
    cy: int
    score: float


@dataclass
class RotCam:
    id: str
    code: str                 # mã camera duy nhất, vd "C161.14"
    search: str               # từ khoá tìm (tên đường), vd "Nguyen Van Huyen"
    name: str = ""
    location: str = ""
    lat: float | None = None
    lon: float | None = None


class Device(Protocol):
    def screencap(self) -> np.ndarray | None: ...
    def tap(self, x: int, y: int) -> None: ...
    def text(self, s: str) -> None: ...
    def key(self, code: int) -> None: ...
    def foreground_package(self) -> str | None: ...
    def launch_app(self, package: str) -> None: ...
    def force_stop(self, package: str) -> None: ...
    def focused_package(self) -> str | None: ...
    def is_locked(self) -> bool: ...
    def screen_width(self) -> int: ...


_PNG_SIG = b"\x89PNG\r\n\x1a\n"
_PNG_END = b"IEND\xaeB`\x82"


def png_complete(buf: bytes | None) -> bool:
    """Đủ 1 file PNG (chữ ký đầu + khối IEND cuối) — screencap bị cắt ngang thì giải mã sẽ in 'libpng error'."""
    return bool(buf) and buf[:8] == _PNG_SIG and buf.rstrip(b"\r\n")[-8:] == _PNG_END


class AdbDevice:
    """Điều khiển điện thoại qua adb (ADB_LIBUSB=1 — xem tools/phone_mirror.py)."""

    def __init__(self, adb: str | Path, serial: str | None = None):
        self.adb = str(adb)
        self.serial = serial
        self.env = dict(os.environ)
        self.env.setdefault("ADB_LIBUSB", "1")
        self._w: int | None = None

    def _run(self, *args: str, timeout: float = 20, binary: bool = False):
        cmd = [self.adb] + (["-s", self.serial] if self.serial else []) + list(args)
        r = subprocess.run(cmd, capture_output=True, timeout=timeout, env=self.env)
        return r.stdout if binary else r.stdout.decode("utf-8", "replace")

    def screencap(self) -> np.ndarray | None:
        import cv2
        png = self._run("exec-out", "screencap", "-p", binary=True)
        if not png_complete(png):              # bị cắt giữa chừng (Ctrl+C, rớt USB) → bỏ, khỏi "libpng error" (26/11)
            return None
        return cv2.imdecode(np.frombuffer(png, np.uint8), cv2.IMREAD_COLOR)

    def tap(self, x: int, y: int) -> None:
        self._run("shell", "input", "tap", str(int(x)), str(int(y)))

    def text(self, s: str) -> None:
        self._run("shell", "input", "text", adb_text_arg(s))

    def key(self, code: int) -> None:
        self._run("shell", "input", "keyevent", str(code))

    def foreground_package(self) -> str | None:
        out = self._run("shell", "dumpsys", "activity", "activities")
        m = re.search(r"topResumedActivity=ActivityRecord\{\S+ \S+ ([\w.]+)/", out)
        return m.group(1) if m else None

    def launch_app(self, package: str) -> None:
        self._run("shell", "monkey", "-p", package, "-c", "android.intent.category.LAUNCHER", "1")

    def force_stop(self, package: str) -> None:
        """Đóng hẳn app (= bấm "Đóng ứng dụng" trên hộp thoại treo). Phiên đăng nhập của app vẫn giữ."""
        self._run("shell", "am", "force-stop", package)

    def is_locked(self) -> bool:
        """Màn khoá CÓ BẢO MẬT đang hiện (PIN/mật khẩu/hình vẽ). Không tự mở được — người dùng phải mở bằng tay."""
        out = self._run("shell", "dumpsys", "window", "policy")
        return bool(re.search(r"showing=true", out)) and bool(re.search(r"\bsecure=true", out))

    def battery(self) -> tuple[int, bool] | None:
        """(mức pin %, đang cắm nguồn) từ `dumpsys battery`; None nếu không đọc được."""
        out = self._run("shell", "dumpsys", "battery")
        lv = re.search(r"^\s*level:\s*(\d+)", out, re.M)
        plugged = any(re.search(rf"^\s*{k} powered:\s*true", out, re.M) for k in ("AC", "USB", "Wireless"))
        return (int(lv.group(1)), plugged) if lv else None

    def wake(self) -> None:
        """Bật sáng màn hình (KEYCODE_WAKEUP) để người dùng thấy cần mở khoá. Không nhập gì vào màn khoá."""
        self._run("shell", "input", "keyevent", "224")

    def focused_package(self) -> str | None:
        """App đang giữ CỬA SỔ focus (nhận phím/chạm). None khi chưa có cửa sổ nào (app đang khởi động)."""
        out = self._run("shell", "dumpsys", "window", "displays")
        m = re.search(r"mCurrentFocus=Window\{\S+ \S+ ([\w.]+)", out)
        return m.group(1) if m else None

    def screen_width(self) -> int:
        if self._w is None:
            out = self._run("shell", "wm", "size")
            m = re.findall(r"(\d+)x(\d+)", out)
            self._w = int(m[-1][0]) if m else REF_W
        return self._w


class ScreenReader:
    """OCR toàn màn hình điện thoại bằng RapidOCR (det+rec, GPU nếu có). ~115 ms/lần sau khi khởi động."""

    def __init__(self):
        from modules.gpu_env import prepare_gpu
        prepare_gpu()                           # torch trước, rồi preload DLL ORT (xem gpu_env.py)
        from rapidocr import RapidOCR
        self.eng = RapidOCR(params={"EngineConfig.onnxruntime.use_cuda": True, "Global.log_level": "error"})

    def read(self, img: np.ndarray) -> list[OcrLine]:
        r = self.eng(img)
        if r.boxes is None or r.txts is None:
            return []
        return [OcrLine(t, int(np.mean(b[:, 0])), int(np.mean(b[:, 1])), float(s))
                for b, t, s in zip(r.boxes, r.txts, r.scores)]


# Model OCR (PP-OCRv6 "ch") hay LÀM RƠI chữ có dấu: "Thành phố Hà Nội" → "Thành ph Hà Ni", "Chi tiết" → "Chi tit"
# (quan sát thật 2026-11-25) → mọi mẫu đều chịu được việc mất ký tự có dấu.
_RE_DETAIL = re.compile(r"chi\s*ti\w*\s*camera")
_RE_LIST = re.compile(r"camera\s*giao\s*th")
_RE_HOME = re.compile(r"thanh\s*ph\w*\s*h")
_RE_CODE = re.compile(r"c\d{3}[.,]\d{2}")
_RE_KHONG_TIM_THAY = re.compile(r"kh\w*ng\s*t\w*m\s*th")
# Hộp thoại Android "iHanoi không phản hồi — Đóng ứng dụng / Đợi" (ANR). Gặp thật 26/11 05:22: app treo, vòng xoay kẹt
# 20 phút vì Back không đóng được hộp thoại này.
_RE_ANR = re.compile(r"kh\w*ng\s*ph\w*n\s*h\w*i|not\s*respond|isn.?t\s*respond")
# Hộp thoại Android xin quyền ("Cho phép iHanoi gửi thông báo cho bạn?" — Cho phép / Không cho phép): hiện lại mỗi lần
# app khởi động sau force-stop (26/11 05:45). Bấm Back không trả lời → app không có cửa sổ focus → chạm tiếp gây ANR.
# Luôn chọn "Không cho phép" (không cấp thêm quyền nào — lựa chọn riêng tư nhất); Android thôi hỏi sau 2 lần từ chối.
_RE_PERM_DENY = re.compile(r"^\s*(kh\w*ng\s*cho\s*ph\w*p|don.?t\s*allow|deny)\s*$")


def exit_toast(lines: list[OcrLine]) -> bool:
    """Toast "Nhấn BACK lần nữa để thoát" đang hiện → tuyệt đối không bấm Back nữa."""
    return any("back" in fold(l.text) and "thoat" in fold(l.text) for l in lines)


def perm_deny_button(lines: list[OcrLine]) -> OcrLine | None:
    """Nút "Không cho phép" / "Don't allow" của hộp thoại xin quyền Android (nếu đang hiện)."""
    return next((l for l in lines if _RE_PERM_DENY.match(fold(l.text))), None)


def classify(lines: list[OcrLine], screen_h: int = 2340) -> str:
    """Phân loại màn hình iHanoi từ chữ OCR: anr | detail | list | search | home | other."""
    top = [fold(l.text) for l in lines if l.cy < screen_h * 0.09]
    alltxt = " ".join(fold(l.text) for l in lines)
    if _RE_ANR.search(alltxt):
        return "anr"               # hộp thoại "không phản hồi" phủ lên mọi màn → phải đóng app mở lại
    if perm_deny_button(lines) is not None:
        return "perm"              # hộp thoại xin quyền của Android → bấm "Không cho phép"
    if any(_RE_DETAIL.search(t) for t in top):
        return "detail"
    if any(_RE_LIST.search(t) for t in top):
        return "list"
    if _RE_KHONG_TIM_THAY.search(alltxt) or _RE_CODE.search(alltxt):
        return "search"            # có mã camera nhưng không có tiêu đề list/detail → kết quả tìm kiếm
    if any(_RE_HOME.search(t) for t in top) or exit_toast(lines):
        return "home"
    return "other"


def find_code(lines: list[OcrLine], code: str, min_y: int = 260) -> OcrLine | None:
    """Dòng OCR chứa mã camera (bỏ qua khác biệt '.'/',' và khoảng trắng do OCR).

    Bỏ qua thanh tiêu đề / Ô TÌM KIẾM (cy < min_y): khi tìm theo mã, ô tìm kiếm cũng chứa chính mã đó — chạm vào
    nó không mở camera (lỗi thật 2026-11-26: 17/17 lần mở thất bại).
    """
    want = _code_key(code)
    for l in sorted(lines, key=lambda l: l.cy):
        if l.cy < min_y:
            continue
        for m in _CODE_LOOSE.finditer(l.text):
            if _code_key(m.group(0)) == want:
                return l
    return None


# Mã camera "C069.10": OCR hay đọc nhầm số ↔ chữ trong phần số (O/0, I/l/1, S/5, B/8, Z/2) và dấu "." ↔ ","/" "
_CODE_LOOSE = re.compile(r"[cC]\s*[0-9OoIlSBZ]{3}\s*[.,·]?\s*[0-9OoIlSBZ]{2}")
_DIGIT_FIX = str.maketrans({"O": "0", "o": "0", "I": "1", "l": "1", "S": "5", "B": "8", "Z": "2"})


def _code_key(s: str) -> str:
    s = re.sub(r"[\s.,·]", "", s)
    return "c" + s[1:].translate(_DIGIT_FIX) if s else s


@dataclass
class RotatorStats:
    opened: int = 0
    open_failures: int = 0
    app_restarts: int = 0
    frozen_skips: int = 0                         # số lần bỏ camera sớm vì video đứng hình
    cycles: int = 0
    last_error: str = ""
    per_camera_s: dict = field(default_factory=dict)


class PhoneCameraRotator:
    """Vòng lặp xoay camera. current() trả camera đang xem ỔN ĐỊNH (đã xác minh mã + qua settle_s) hoặc None.

    session tăng mỗi lần mở camera → Frame.session để detector reset tracker (cảnh mới, track cũ vô nghĩa).
    """

    def __init__(self, device: Device, reader, cameras: list[RotCam], dwell_s: float = 80.0,
                 settle_s: float = 4.0, clock: Callable[[], float] = time.monotonic,
                 sleep: Callable[[float], None] = time.sleep, max_nav_steps: int = 8,
                 restart_after_fails: int = 4, freeze_skip_s: float = 0.0):
        if not cameras:
            raise ValueError("Danh sách camera xoay vòng rỗng")
        if dwell_s >= 88:
            log.warning("dwell_s=%.0fs ≥ ~88s: app iHanoi tự thoát màn camera sau ~90s", dwell_s)
        self.dev, self.reader, self.cameras = device, reader, cameras
        self.dwell_s, self.settle_s = dwell_s, settle_s
        self.clock, self.sleep = clock, sleep
        self.max_nav_steps = max_nav_steps
        self.restart_after_fails = restart_after_fails
        self.freeze_skip_s = freeze_skip_s
        self.stats = RotatorStats()
        self._lock = threading.Lock()
        self._cur: RotCam | None = None
        self._watch_from = float("inf")
        self._last_motion = float("-inf")
        self.session = 0

    # ---------------------------------------------------------------- trạng thái cho source
    def current(self) -> tuple[RotCam, int] | None:
        with self._lock:
            if self._cur is None or self.clock() < self._watch_from:
                return None
            return self._cur, self.session

    def _set(self, cam: RotCam | None) -> None:
        with self._lock:
            self._cur = cam
            if cam is not None:
                self.session += 1
                self._watch_from = self.clock() + self.settle_s
                self._last_motion = self._watch_from
            else:
                self._watch_from = float("inf")

    def note_motion(self, session: int) -> None:
        """RotatingSource báo: vừa có khung KHÁC khung trước (video đang chạy) của phiên `session`."""
        with self._lock:
            if session == self.session and self._cur is not None:
                self._last_motion = self.clock()

    def frozen_for(self) -> float:
        """Số giây video của camera đang xem không đổi (0 khi chưa qua settle / không xem camera nào)."""
        with self._lock:
            if self._cur is None:
                return 0.0
            return max(0.0, self.clock() - self._last_motion)

    # ---------------------------------------------------------------- điều hướng
    def _sx(self, xy: tuple[int, int]) -> tuple[int, int]:
        k = self.dev.screen_width() / REF_W
        return int(xy[0] * k), int(xy[1] * k)

    def _screen(self) -> tuple[str, list[OcrLine]]:
        img = self.dev.screencap()
        if img is None:
            return "other", []
        lines = self.reader.read(img)
        return classify(lines, img.shape[0]), lines

    def restart_app(self, reason: str) -> None:
        """Đóng hẳn rồi mở lại iHanoi (app treo / kẹt ở màn lạ). Không đụng gì khác trên điện thoại."""
        log.warning("Xoay vòng: khởi động lại iHanoi (%s)", reason)
        self.stats.app_restarts += 1
        self.dev.force_stop(APP_PACKAGE)
        self.sleep(2)
        self.dev.launch_app(APP_PACKAGE)
        self.sleep(8)                            # app khởi động + tải trang chủ

    def _app_has_focus(self) -> bool:
        fp = getattr(self.dev, "focused_package", None)
        return True if fp is None else fp() == APP_PACKAGE

    def _locked(self) -> bool:
        """Điện thoại đang KHOÁ màn hình có bảo mật (gặp thật 26/11 08:19: scrcpy giữ thức tắt theo pipeline → máy tự
        khoá → vòng xoay chỉ lặp 'mở app'). Báo rõ + bật sáng màn hình, KHÔNG thử mở khoá (cần PIN của người dùng)."""
        il = getattr(self.dev, "is_locked", None)
        if il is None or not il():
            self._lock_warned = False
            return False
        if not getattr(self, "_lock_warned", False):
            log.error("Điện thoại đang KHOÁ màn hình — hãy mở khoá bằng tay (hệ thống không nhập mật khẩu). Nên để điện "
                      "thoại cắm sạc và để main.py giữ màn hình sáng (phone_rotation.keep_awake).")
            self._lock_warned = True
        w = getattr(self.dev, "wake", None)
        if w is not None:
            w()
        self.stats.last_error = "điện thoại đang khoá màn hình (cần mở khoá bằng tay)"
        return True

    def ensure_list(self) -> bool:
        """Đưa app về màn danh sách "Camera giao thông" từ bất kỳ màn nào."""
        if self._locked():
            self.sleep(10)
            return False
        for _ in range(self.max_nav_steps):
            kind, lines = self._screen()
            # Hộp thoại hệ thống phủ lên app (foreground lúc này là trình cấp quyền / hộp thoại ANR) → xử lý TRƯỚC khi
            # kết luận "app không ở foreground" (không thì cứ mở lại app → hộp thoại hiện lại mãi, 26/11 05:45).
            if kind == "anr":
                self.restart_app("hộp thoại 'không phản hồi'")
                continue
            if kind == "perm":
                b = perm_deny_button(lines)
                log.info("Hộp thoại xin quyền của Android → chọn '%s' (không cấp quyền)", b.text)
                self.dev.tap(b.cx, b.cy)
                self.sleep(2)
                continue
            if self.dev.foreground_package() != APP_PACKAGE:
                log.info("iHanoi không ở foreground — mở app")
                self.dev.launch_app(APP_PACKAGE)
                self.sleep(6)
                continue
            if kind == "list":
                return True
            if kind == "home":
                self.dev.tap(*self._sx(TAP_SEARCH_ON_HOME)); self.sleep(1.2)
                self.dev.text("camera"); self.sleep(2.0)
                _, lines = self._screen()
                hit = next((l for l in lines if "camera giao thong" in fold(l.text)
                            or ("camera" in fold(l.text) and l.cy > 300)), None)
                if hit:
                    self.dev.tap(hit.cx, hit.cy); self.sleep(3.0)
                else:
                    self.dev.key(KEY_BACK); self.sleep(1.0)
                continue
            # detail / search / other → lùi lại (không bao giờ bấm khi toast "để thoát" đang hiện)
            if exit_toast(lines):
                self.sleep(2.5)
                continue
            if kind == "other" and not self._app_has_focus():
                # app đang khởi động, chưa có cửa sổ focus: gửi phím lúc này → Android báo ANR "Input dispatching timed
                # out (Application does not have a focused window)" (logcat thật 26/11 05:46) → chờ, không bấm.
                self.sleep(2)
                continue
            self.dev.key(KEY_BACK)
            self.sleep(1.2)
        self.stats.last_error = "không về được màn danh sách camera"
        return False

    def open_camera(self, cam: RotCam) -> bool:
        """Từ danh sách: tìm theo `search`, chạm đúng dòng có mã `code`, xác minh mã trên màn chi tiết."""
        if not self.ensure_list():
            return False
        self.dev.tap(*self._sx(TAP_SEARCH_ON_LIST)); self.sleep(1.2)
        self.dev.text(cam.search); self.sleep(0.4)
        self.dev.key(KEY_ENTER); self.sleep(2.5)
        kind, lines = self._screen()
        hit = find_code(lines, cam.code)
        for wait in (2.5, 4.0):                 # kết quả có thể chưa tải xong (mạng chậm, ~4% lần mở 26/11) → chờ, đọc lại
            if hit is not None:
                break
            self.sleep(wait)
            kind, lines = self._screen()
            hit = find_code(lines, cam.code)
        if hit is None:
            self.stats.last_error = f"không thấy mã {cam.code} khi tìm '{cam.search}' (màn {kind})"
            return False
        self.dev.tap(hit.cx, hit.cy)
        self.sleep(3.0)
        kind, lines = self._screen()
        if kind != "detail" or find_code(lines, cam.code) is None:
            self.stats.last_error = f"mở {cam.code} nhưng màn là '{kind}' / không thấy mã trên màn chi tiết"
            return False
        return True

    # ---------------------------------------------------------------- vòng lặp
    def run(self, stop_event: threading.Event) -> None:
        idx = 0
        fails_in_row = 0
        try:
            while not stop_event.is_set():
                cam = self.cameras[idx % len(self.cameras)]
                self._set(None)
                t0 = self.clock()
                ok = False
                try:
                    ok = self.open_camera(cam)
                except Exception as e:  # noqa: BLE001 — adb rớt, OCR lỗi... không được chết
                    self.stats.last_error = f"{type(e).__name__}: {e}"
                if ok:
                    fails_in_row = 0
                    self.stats.opened += 1
                    log.info("Xoay vòng: đang xem %s (%s) — mở mất %.1fs", cam.id, cam.code, self.clock() - t0)
                    self._set(cam)
                    start = self.clock()
                    end = start + self.dwell_s
                    while not stop_event.is_set() and self.clock() < end:
                        self.sleep(0.5)
                        if self.freeze_skip_s and self.frozen_for() >= self.freeze_skip_s:
                            self.stats.frozen_skips += 1
                            log.warning("Xoay vòng: %s (%s) đứng hình %.0fs (video không đổi) — chuyển camera sớm",
                                        cam.id, cam.code, self.frozen_for())
                            break
                    self.stats.per_camera_s[cam.id] = (self.stats.per_camera_s.get(cam.id, 0.0)
                                                       + min(self.dwell_s, self.clock() - start))
                else:
                    fails_in_row += 1
                    self.stats.open_failures += 1
                    log.warning("Xoay vòng: không mở được %s (%s): %s", cam.id, cam.code, self.stats.last_error)
                    if self.restart_after_fails and fails_in_row % self.restart_after_fails == 0:
                        try:                    # kẹt nhiều lần liền (app treo / màn lạ) → đóng hẳn app, mở lại
                            self.restart_app(f"{fails_in_row} lần mở thất bại liên tiếp")
                        except Exception as e:  # noqa: BLE001
                            log.warning("Không khởi động lại được iHanoi: %s", e)
                    if fails_in_row >= 2 * len(self.cameras):
                        log.error("Xoay vòng: %d lần thất bại liên tiếp — chờ 60s rồi thử lại", fails_in_row)
                        end = self.clock() + 60
                        while not stop_event.is_set() and self.clock() < end:
                            self.sleep(0.5)
                        fails_in_row = 0
                idx += 1
                if idx % len(self.cameras) == 0:
                    self.stats.cycles += 1
        finally:
            self._set(None)


class PhoneKeepAwake:
    """Giữ điện thoại thức + màn hình sáng khi đang cắm, KHÔNG mở cửa sổ: chạy `scrcpy --no-window --no-video
    --stay-awake` (scrcpy tự khôi phục cài đặt điện thoại khi thoát). Tự khởi động lại khi scrcpy thoát (rớt USB...)."""

    def __init__(self, adb: str | Path, serial: str | None = None):
        self.scrcpy = Path(adb).with_name("scrcpy.exe")
        self.serial = serial
        self._stop = threading.Event()
        self._proc: subprocess.Popen | None = None
        self._thread: threading.Thread | None = None
        self.restarts = 0

    def _cmd(self) -> list[str]:
        cmd = [str(self.scrcpy), "--no-window", "--no-video", "--no-audio", "--stay-awake",
               "--screen-off-timeout=86400", "--mouse=disabled", "--keyboard=disabled"]
        return cmd + ([f"--serial={self.serial}"] if self.serial else [])

    def _run(self) -> None:
        env = dict(os.environ)
        env.setdefault("ADB_LIBUSB", "1")
        flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        while not self._stop.is_set():
            try:
                self._proc = subprocess.Popen(self._cmd(), env=env, stdout=subprocess.DEVNULL,
                                              stderr=subprocess.DEVNULL, creationflags=flags)
                while self._proc.poll() is None and not self._stop.is_set():
                    self._stop.wait(1.0)
            except OSError as e:
                log.warning("Không chạy được scrcpy để giữ điện thoại thức: %s", e)
            if self._stop.is_set():
                break
            self.restarts += 1
            log.info("scrcpy (giữ thức) đã thoát — chạy lại sau 5s (lần %d)", self.restarts)
            self._stop.wait(5.0)

    def start(self) -> bool:
        if not self.scrcpy.is_file():
            log.warning("Không thấy %s — không tự giữ điện thoại thức (chạy tools/phone_mirror.py awake)", self.scrcpy)
            return False
        self._thread = threading.Thread(target=self._run, name="T0c-keepawake", daemon=True)
        self._thread.start()
        return True

    def stop(self) -> None:
        self._stop.set()
        p = self._proc
        if p is not None and p.poll() is None:
            p.terminate()
            try:
                p.wait(timeout=3)
            except subprocess.TimeoutExpired:
                p.kill()


class RotatingSource:
    """FrameSource: frame của cửa sổ chiếu (MssSource, 1 ROI) được gắn camera_id của camera ĐANG xem ổn định.

    Trong lúc chuyển camera (đang ở danh sách/tìm kiếm/tải video) → không trả frame nào.
    """

    def __init__(self, inner, rotator: PhoneCameraRotator, own_thread: bool = True, keep_awake=None,
                 motion_diff: float = 0.3):
        self.inner, self.rotator = inner, rotator
        self.own_thread = own_thread
        self.keep_awake = keep_awake
        self.motion_diff = motion_diff               # = source.change_threshold: cùng nghĩa "khung mới" với T0
        self._sig: tuple[int, np.ndarray] | None = None
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    @property
    def exhausted(self) -> bool:
        return False

    def start(self) -> None:
        if self.keep_awake is not None and self._thread is None:
            self.keep_awake.start()
        if self.own_thread and self._thread is None:
            self._thread = threading.Thread(target=self.rotator.run, args=(self._stop,), name="T0b-rotator",
                                            daemon=True)
            self._thread.start()

    def read(self):
        self.start()
        cur = self.rotator.current()
        if hasattr(self.inner, "set_active"):
            self.inner.set_active(cur is not None)    # adb: không chụp lúc đang chuyển camera
        if cur is None:
            return []
        cam, session = cur
        frames = self.inner.read()
        if self.rotator.current() != cur:      # vừa chuyển camera trong lúc chụp → bỏ frame cho chắc
            return []
        for f in frames:
            if self._moved(session, f.image):
                self.rotator.note_motion(session)
        from modules.sources.base import Frame
        return [Frame(cam.id, f.image, f.timestamp, full_window=f.full_window, session=session) for f in frames]

    def _moved(self, session: int, img) -> bool:
        """Khung khác khung trước của cùng phiên? (ảnh xám 160x90, trung bình |chênh| > motion_diff — như ChangeDetector)."""
        import cv2
        if img is None or getattr(img, "size", 0) == 0:
            return False
        g = cv2.resize(img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), (160, 90),
                       interpolation=cv2.INTER_AREA)
        prev, self._sig = self._sig, (session, g)
        if prev is None or prev[0] != session:
            return True
        return float(cv2.absdiff(g, prev[1]).mean()) > self.motion_diff

    def close(self) -> None:
        self._stop.set()
        if self.keep_awake is not None:
            self.keep_awake.stop()
        if self._thread is not None:
            self._thread.join(timeout=30)   # có thể đang giữa 1 thao tác adb/OCR
        self.inner.close()


def load_catalog(path: str | Path, wards: list[str] | None = None) -> list[RotCam]:
    """Đọc data/ihanoi_cameras.json → [RotCam] (tìm theo mã). wards: lọc theo phường (không dấu, chứa chuỗi)."""
    import json
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    want = [fold(w) for w in (wards or [])]
    out = []
    for c in data.get("cameras", []):
        if not re.fullmatch(r"C\d{3}\.\d{2}", c.get("code", "")):
            continue
        if want and not any(w in fold(c.get("ward") or "") for w in want):
            continue
        out.append(RotCam(c.get("id") or "cam_" + c["code"].lower().replace(".", "_"), c["code"],
                          c.get("search") or c["code"], c.get("name", ""), c.get("location", "")))
    return out


def rotation_cameras(pr, root: str | Path = ".") -> list[RotCam]:
    """cameras khai báo tay (ưu tiên, giữ thứ tự) + camera trong catalog (bỏ trùng mã)."""
    cams = [RotCam(c.id, c.code, c.search, c.name, c.location, c.lat, c.lon) for c in pr.cameras]
    if pr.catalog:
        p = Path(pr.catalog)
        if not p.is_absolute():
            p = Path(root) / p
        seen = {c.code for c in cams}
        cams += [c for c in load_catalog(p, pr.catalog_wards) if c.code not in seen and not seen.add(c.code)]
    if not cams:
        raise ValueError("Danh sách xoay vòng rỗng (kiểm tra phone_rotation.cameras / catalog / catalog_wards)")
    pf = getattr(pr, "priority_file", None)
    if pf:
        p = Path(pf)
        if not p.is_absolute():
            p = Path(root) / p
        cams = prioritize(cams, load_scores(p), pr.priority_min_score, pr.priority_repeat)
    return cams


def load_scores(path: str | Path) -> dict[str, float]:
    """data/camera_quality.json (tools/rank_cameras.py) → {camera_id: điểm 0..100}. Không có / lỗi → {}."""
    import json
    try:
        d = json.loads(Path(path).read_text(encoding="utf-8"))
        return {k: float(v.get("score", 0)) for k, v in d.get("cameras", {}).items()}
    except (OSError, ValueError, AttributeError):
        return {}


def prioritize(cams: list[RotCam], scores: dict[str, float], min_score: float = 50, repeat: int = 3) -> list[RotCam]:
    """Mỗi camera vẫn có mặt ≥ 1 lần/vòng; camera điểm ≥ min_score được chèn thêm (repeat-1) lần, rải đều giữa vòng
    → biển đọc được (camera gần/thấp) xuất hiện nhiều hơn mà không bỏ camera nào."""
    hi = [c for c in cams if scores.get(c.id, 0) >= min_score]
    if not hi or repeat <= 1:
        return cams
    hi_ids = {c.id for c in hi}
    n = len(cams)
    items = []                                   # (vị trí 0..1 trong vòng, camera); lượt thêm cách nhau 1/repeat vòng
    for i, c in enumerate(cams):
        items.append((i / n, i, c))
        if c.id in hi_ids:
            items += [(((i / n) + k / repeat) % 1.0, i, c) for k in range(1, repeat)]
    items.sort(key=lambda t: (t[0], t[1]))
    out = [c for _, _, c in items]
    for j in range(len(out) - 2):                # tránh ghé 1 camera 2 lần liền
        if out[j].id == out[j + 1].id:
            out[j + 1], out[j + 2] = out[j + 2], out[j + 1]
    log.info("Ưu tiên %d camera đọc biển tốt (điểm ≥ %.0f) — ghé %d lần/vòng · vòng %d lượt",
             len(hi_ids), min_score, repeat, len(out))
    return out


def _crop_from_mirror_json(root: str | Path):
    import json
    p = Path(root) / "phone_mirror.json"
    try:
        c = json.loads(p.read_text(encoding="utf-8"))["crop"]
        return tuple(int(v) for v in c) if len(c) == 4 else None
    except (OSError, ValueError, KeyError, TypeError):
        return None


def make_phone_capture(cfg, root: str | Path = ".", camera_id: str = "phone"):
    """Nguồn hình của điện thoại KHÔNG xoay vòng (camera đang mở sẵn): adb screencap hoặc cửa sổ scrcpy (mss)."""
    from modules.sources.mss_source import MssSource
    pr = cfg.phone_rotation
    if pr.capture in ("adb", "scrcpy"):
        from modules.sources.adb_source import AdbScreenSource
        adb = Path(pr.adb_path)
        if not adb.is_absolute():
            adb = (Path(root) / adb).resolve()
        crop = pr.video_crop or _crop_from_mirror_json(root)
        if crop is None:
            log.warning("Chưa có vùng video (phone_rotation.video_crop / phone_mirror.json) — dùng cả màn hình điện thoại")
        if pr.capture == "scrcpy":
            from modules.sources.scrcpy_source import ScrcpyStreamSource
            return ScrcpyStreamSource(str(adb), crop, camera_id=camera_id, serial=pr.serial, rows=pr.adb_raw_rows,
                                      max_fps=pr.scrcpy_max_fps, bit_rate=pr.scrcpy_bit_rate)
        return AdbScreenSource(str(adb), crop, camera_id=camera_id, workers=pr.adb_workers, serial=pr.serial,
                               fmt=pr.adb_format, raw_rows=pr.adb_raw_rows)
    return MssSource(cfg.source.window_title, cfg.source.cameras, expected_window_size=cfg.source.window_size)


def build_phone_source(cfg, root: str | Path = "."):
    """Tạo RotatingSource từ AppConfig (source.type = phone)."""
    from modules.sources.mss_source import MssSource
    root = Path(root)
    pr = cfg.phone_rotation
    adb = Path(pr.adb_path)
    if not adb.is_absolute():
        adb = (root / adb).resolve()
    if not adb.is_file():
        raise FileNotFoundError(f"Không thấy adb: {adb} (phone_rotation.adb_path)")
    cams = rotation_cameras(pr, root)
    log.info("Xoay vòng %d camera (dwell %.0fs) → mỗi camera được xem lại sau ~%.0f phút · lấy hình: %s",
             len(cams), pr.dwell_s, len(cams) * (pr.dwell_s + 30) / 60, pr.capture)
    inner = make_phone_capture(cfg, root)
    rot = PhoneCameraRotator(AdbDevice(adb, pr.serial), ScreenReader(), cams, pr.dwell_s, pr.settle_s,
                             freeze_skip_s=pr.freeze_skip_s)
    ka = PhoneKeepAwake(adb, pr.serial) if pr.keep_awake else None
    return RotatingSource(inner, rot, keep_awake=ka, motion_diff=cfg.source.change_threshold)
