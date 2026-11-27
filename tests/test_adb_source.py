"""AdbScreenSource: chỉ giao ảnh MỚI NHẤT, đúng thứ tự thời gian; cắt vùng video; full_window = cả màn hình;
tạm dừng khi chuyển camera; adb lỗi không làm chết luồng."""
import threading
import time

import numpy as np

from modules.sources.adb_source import AdbScreenSource


class Scripted(AdbScreenSource):
    def __init__(self, frames, **kw):
        super().__init__("adb.exe", (100, 50, 10, 20), camera_id="cam", workers=1, **kw)
        self.frames = list(frames)
        self.lock2 = threading.Lock()

    def _grab(self):
        with self.lock2:
            if not self.frames:
                time.sleep(0.05)
                return None
            f = self.frames.pop(0)
        time.sleep(0.03)                              # giả lập điện thoại nén PNG
        if isinstance(f, Exception):
            raise f
        return f


def screen(v):
    return np.full((200, 150, 3), v, np.uint8)


def wait_frame(src, timeout=3):
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout:
        fr = src.read()
        if fr:
            return fr
        time.sleep(0.01)
    return []


def test_crop_and_full_window_and_no_duplicates():
    src = Scripted([screen(7)])
    try:
        fr = wait_frame(src)
        assert len(fr) == 1 and fr[0].camera_id == "cam"
        assert fr[0].image.shape == (50, 100, 3) and fr[0].full_window.shape == (200, 150, 3)
        assert np.shares_memory(fr[0].image, fr[0].full_window)
        time.sleep(0.2)
        assert src.read() == []                       # không giao lại ảnh cũ
    finally:
        src.close()


def test_survives_adb_errors_and_delivers_newest():
    src = Scripted([RuntimeError("adb rớt"), screen(1), screen(2)])
    try:
        src.start()
        time.sleep(1.8)                               # 1 lỗi (chờ 1s) rồi 2 ảnh
        fr = src.read()
        assert fr and int(fr[0].full_window[0, 0, 0]) == 2      # chỉ ảnh mới nhất
        assert src.stats["errors"] >= 1 and src.stats["captured"] == 2
    finally:
        src.close()


def test_pause_drops_stale_and_stops_capturing():
    src = Scripted([screen(5)] * 100)
    try:
        assert wait_frame(src)
        src.set_active(False)
        time.sleep(0.2)
        n = src.stats["captured"]
        time.sleep(0.5)
        assert src.read() == [] and src.stats["captured"] <= n + 1
        src.set_active(True)
        assert wait_frame(src)
    finally:
        src.close()


def test_crop_outside_screen_falls_back_to_full():
    src = Scripted([np.zeros((40, 40, 3), np.uint8)])
    try:
        fr = wait_frame(src)
        assert fr[0].image.shape == (40, 40, 3)
    finally:
        src.close()


class FakeAdb(AdbScreenSource):
    """_run giả: trả screencap raw (header 16 byte + RGBA) — 'head -c N' cắt đúng N byte như trên điện thoại."""

    def __init__(self, w=8, h=6, fmt_code=1, hdr=16, **kw):
        super().__init__("adb.exe", (8, 2, 0, 1), camera_id="cam", workers=1, fmt="raw", **kw)
        self.w, self.h, self.fmt_code, self.hdr = w, h, fmt_code, hdr
        self.calls = []
        rgba = np.zeros((h, w, 4), np.uint8)
        rgba[..., 0] = np.arange(h)[:, None] * 10          # R = số hàng * 10
        rgba[..., 2] = 200                                  # B = 200
        rgba[..., 3] = 255
        self.rgba = rgba

    def _run(self, args):
        self.calls.append(args)
        head = np.array([self.w, self.h, self.fmt_code, 0][: self.hdr // 4], "<u4").tobytes()
        full = head + self.rgba.tobytes()
        if args == ["screencap", "-p"]:
            import cv2
            return cv2.imencode(".png", np.zeros((self.h, self.w, 3), np.uint8))[1].tobytes()
        if args == ["screencap"]:
            return full
        n = int(args[0].rsplit(" ", 1)[1])                 # "screencap | head -c N"
        return full[:n]


def test_raw_screencap_top_rows_bgr_and_crop():
    src = FakeAdb(raw_rows=4)
    img = src._grab()
    assert src.calls[0] == ["screencap"]                    # thăm dò 1 lần
    assert src.calls[1] == [f"screencap | head -c {16 + 4 * 8 * 4}"]
    assert img.shape == (4, 8, 3)                           # chỉ 4 hàng đầu
    assert tuple(img[3, 0]) == (200, 0, 30)                 # RGBA → BGR
    src._grab()
    assert len(src.calls) == 3 and src.calls[2][0].startswith("screencap | head")   # không thăm dò lại


def test_raw_header_12_bytes_old_android():
    src = FakeAdb(hdr=12)
    img = src._grab()
    assert img.shape == (6, 8, 3) and src._raw_geom == (8, 6, 12)


def test_raw_unsupported_format_falls_back_to_png():
    src = FakeAdb(fmt_code=5)                              # không phải RGBA_8888
    img = src._grab()
    assert src.fmt == "png" and img.shape == (6, 8, 3)
    assert src.calls[-1] == ["screencap", "-p"]


def test_raw_geometry_change_reprobes():
    src = FakeAdb(raw_rows=3)
    assert src._grab() is not None
    src.w, src.h = 6, 8                                     # màn xoay / đổi độ phân giải
    src.rgba = np.zeros((8, 6, 4), np.uint8)
    assert src._grab() is None and src._raw_geom is None
    assert src._grab().shape == (3, 6, 3)


def test_raw_read_crops_video_and_keeps_screen_rows_as_full_window():
    src = FakeAdb(raw_rows=4)
    src.start()
    fr = wait_frame(src)
    src.close()
    assert fr and fr[0].image.shape == (2, 8, 3) and fr[0].full_window.shape == (4, 8, 3)
