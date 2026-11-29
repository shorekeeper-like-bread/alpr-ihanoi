"""scrcpy_source.py — Lấy hình điện thoại bằng LUỒNG VIDEO scrcpy (H.264) thay vì chụp từng ảnh `adb screencap`.

Vì sao (đo 29/11 trên camera iHanoi thật): video trong app cập nhật ~4–8 khung/giây, còn screencap raw chỉ lấy được
~2.3–2.9 ảnh/s (4.8 MB/ảnh qua USB) → bỏ lỡ 1/2–2/3 số khung. Luồng scrcpy: điện thoại tự nén H.264 bằng phần cứng,
PC giải mã bằng FFmpeg có sẵn trong OpenCV → bắt được ~7.2 khung video mới/giây (24 khung giải mã/s, phần trùng
bị capture bỏ qua như cũ). Video gốc chỉ nét ~400 điểm ngang (tools/video_sharpness.py) nên nén 16 Mbps ở 1080 điểm
ngang gần như không mất chi tiết.

Cách chạy (không cần cửa sổ, không cần cài gì thêm):
1. `adb push scrcpy-server` (file cạnh adb.exe) → /data/local/tmp; `adb forward tcp:PORT localabstract:scrcpy_<scid>`.
2. Chạy server: `app_process / com.genymobile.scrcpy.Server <phiên bản> tunnel_forward=true raw_stream=true
   audio=false control=false crop=W:H:0:0 ...` — raw_stream: chỉ có dữ liệu H.264 Annex B, không header.
3. `cv2.VideoCapture("tcp://127.0.0.1:PORT", CAP_FFMPEG)` đọc liên tục; luồng chết (rớt USB, server thoát) → tự dựng lại.

Cùng giao diện AdbScreenSource: read() trả khung MỚI NHẤT (Frame.image = vùng video, full_window = cả vùng đã lấy),
set_active(False) bỏ khung của màn trước khi chuyển camera. Ảnh chỉ nằm trong RAM (C6).
"""
from __future__ import annotations

import logging
import os
import random
import re
import subprocess
import threading
import time
from pathlib import Path

import cv2
import numpy as np

from modules.sources.base import Frame

log = logging.getLogger(__name__)

REMOTE_JAR = "/data/local/tmp/alpr-scrcpy-server.jar"
FFMPEG_OPTS = "fflags;nobuffer|flags;low_delay|probesize;32768|analyzeduration;0|f;h264"


def scrcpy_version(scrcpy_exe: Path) -> str | None:
    """Phiên bản scrcpy cạnh adb (server phải CÙNG phiên bản)."""
    try:
        out = subprocess.run([str(scrcpy_exe), "--version"], capture_output=True, text=True, timeout=10).stdout
    except (OSError, subprocess.TimeoutExpired):
        return None
    m = re.search(r"scrcpy\s+(\d+\.\d+(?:\.\d+)?)", out or "")
    return m.group(1) if m else None


def server_args(version: str, scid: str, crop: tuple[int, int, int, int] | None, max_fps: int,
                bit_rate: int) -> list[str]:
    a = ["CLASSPATH=" + REMOTE_JAR, "app_process", "/", "com.genymobile.scrcpy.Server", version, f"scid={scid}",
         "tunnel_forward=true", "audio=false", "control=false", "raw_stream=true", "cleanup=true",
         f"max_fps={int(max_fps)}", f"video_bit_rate={int(bit_rate)}", "log_level=warn"]
    if crop:
        w, h, x, y = crop
        a.append(f"crop={w}:{h}:{x}:{y}")
    return a


class ScrcpyStreamSource:
    def __init__(self, adb: str, crop: tuple[int, int, int, int] | None, camera_id: str = "phone",
                 serial: str | None = None, rows: int | None = None, max_fps: int = 30,
                 bit_rate: int = 16_000_000, port: int | None = None, open_timeout_s: float = 30.0):
        self.adb, self.serial = str(adb), serial
        self.server = Path(adb).with_name("scrcpy-server")
        self.crop = tuple(crop) if crop else None          # (W, H, X, Y) pixel gốc điện thoại — vùng video
        self.rows, self.max_fps, self.bit_rate = rows, max_fps, bit_rate
        self.port = port or random.randint(27200, 27999)
        self.open_timeout_s = open_timeout_s
        self.camera_id = camera_id
        self.exhausted = False
        self.env = dict(os.environ)
        self.env.setdefault("ADB_LIBUSB", "1")
        self._lock = threading.Lock()
        self._latest: tuple[float, float, np.ndarray] | None = None
        self._delivered_order = 0.0
        self._active = threading.Event()
        self._active.set()
        self._gen = 0
        self._stop = threading.Event()
        self._proc: subprocess.Popen | None = None
        self._cap = None
        self._version: str | None = None
        self.stats = {"captured": 0, "errors": 0, "stale_dropped": 0, "delivered": 0, "restarts": 0}
        self._thread = threading.Thread(target=self._worker, name="T0-scrcpy", daemon=True)
        self._started = False

    # ------------------------------------------------------------------ adb
    def _adb(self, *args: str, timeout: float = 20) -> subprocess.CompletedProcess:
        cmd = [self.adb] + (["-s", self.serial] if self.serial else []) + list(args)
        return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, env=self.env)

    def _screen_width(self) -> int | None:
        try:
            m = re.search(r"(\d+)x(\d+)", self._adb("shell", "wm", "size").stdout or "")
        except (OSError, subprocess.TimeoutExpired):
            return None
        return int(m.group(1)) if m else None

    def _stream_crop(self) -> tuple[int, int, int, int] | None:
        """Vùng điện thoại mã hoá: rows hàng đầu cả chiều ngang (như screencap raw) — chẵn cho bộ mã hoá H.264."""
        if not self.rows:
            return None
        w = self._screen_width()
        if not w:
            return None
        return (w - w % 2, int(self.rows) - int(self.rows) % 2, 0, 0)

    def _open(self) -> bool:
        if self._version is None:
            self._version = scrcpy_version(self.server.with_name("scrcpy.exe"))
            if self._version is None:
                log.error("Không đọc được phiên bản scrcpy (%s) — cần scrcpy.exe + scrcpy-server cạnh adb",
                          self.server.parent)
                return False
        if not self.server.is_file():
            log.error("Không thấy %s", self.server)
            return False
        scid = "%08x" % random.randrange(1, 0x7FFFFFFF)
        try:
            if self._adb("push", str(self.server), REMOTE_JAR).returncode != 0:
                return False
            if self._adb("forward", f"tcp:{self.port}", f"localabstract:scrcpy_{scid}").returncode != 0:
                return False
            cmd = [self.adb] + (["-s", self.serial] if self.serial else []) + ["shell"] + server_args(
                self._version, scid, self._stream_crop(), self.max_fps, self.bit_rate)
            self._proc = subprocess.Popen(cmd, env=self.env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                                          creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        except (OSError, subprocess.TimeoutExpired) as e:
            log.warning("Không khởi động được scrcpy server: %s", e)
            return False
        self._stop.wait(1.0)                              # server cần ~0.5–1 s để mở cổng
        os.environ.setdefault("OPENCV_FFMPEG_CAPTURE_OPTIONS", FFMPEG_OPTS)
        t0 = time.monotonic()
        cap = cv2.VideoCapture(f"tcp://127.0.0.1:{self.port}", cv2.CAP_FFMPEG)
        if not cap.isOpened():
            cap.release()
            log.warning("Không mở được luồng scrcpy (sau %.1fs)", time.monotonic() - t0)
            self._teardown()
            return False
        self._cap = cap
        log.info("Luồng scrcpy %s: mở sau %.1fs · vùng %s · ≤ %d fps · %.0f Mbps", self._version,
                 time.monotonic() - t0, self._stream_crop() or "cả màn", self.max_fps, self.bit_rate / 1e6)
        return True

    def _teardown(self) -> None:
        if self._cap is not None:
            try:
                self._cap.release()
            except Exception:  # noqa: BLE001
                pass
            self._cap = None
        if self._proc is not None:
            if self._proc.poll() is None:
                self._proc.terminate()
                try:
                    self._proc.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    self._proc.kill()
            self._proc = None
        try:
            self._adb("forward", "--remove", f"tcp:{self.port}", timeout=5)
        except (OSError, subprocess.TimeoutExpired):
            pass

    # ------------------------------------------------------------------ luồng đọc
    def _worker(self) -> None:
        backoff = 1.0
        while not self._stop.is_set():
            if self._cap is None:
                if not self._open():
                    self.stats["errors"] += 1
                    self._stop.wait(backoff)
                    backoff = min(backoff * 2, 30.0)
                    continue
                backoff = 1.0
            order, t_cap = time.perf_counter(), time.time()
            ok, img = self._cap.read()
            if not ok or img is None:
                self.stats["restarts"] += 1
                log.warning("Luồng scrcpy ngắt (rớt USB / server thoát) — dựng lại")
                self._teardown()
                continue
            self.stats["captured"] += 1
            with self._lock:
                if not self._active.is_set():
                    self.stats["stale_dropped"] += 1
                elif self._latest is None or order > self._latest[0]:
                    self._latest = (order, t_cap, img)

    def start(self) -> None:
        if not self._started:
            self._started = True
            self._thread.start()

    def set_active(self, on: bool) -> None:
        if on:
            self._active.set()
        elif self._active.is_set():
            with self._lock:
                self._active.clear()
                self._gen += 1
                self._latest = None              # bỏ khung của màn trước (danh sách/tìm kiếm/camera cũ)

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
        img = full
        if self.crop:
            W, H, X, Y = self.crop
            fh, fw = full.shape[:2]
            if X + W <= fw and Y + H <= fh:      # xoay màn hình / crop sai → dùng cả vùng
                img = full[Y:Y + H, X:X + W]
        self.stats["delivered"] += 1
        return [Frame(self.camera_id, img, ts, full_window=full)]

    def close(self) -> None:
        self._stop.set()
        self._active.set()
        proc = self._proc
        if proc is not None and proc.poll() is None:      # dừng server trước → cap.read() đang chờ trả về ngay
            proc.terminate()
        if self._thread.is_alive():
            self._thread.join(timeout=5)
        if not self._thread.is_alive():
            self._teardown()
