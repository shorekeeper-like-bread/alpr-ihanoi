"""fake_camera_window.py — Cửa sổ "camera giao thông" giả để đo MssSource khi chưa có trang web thật.

- Cảnh (nền nhiễu + vài xe) đổi mỗi `--refresh` giây, giống web cập nhật ảnh vài giây một lần.
- Dòng giờ ở góc trên trái đổi MỖI GIÂY (để kiểm tra ignore_masks khi chụp thật).
- Cửa sổ always-on-top, tự đóng sau `--seconds` giây. Không ghi gì xuống đĩa.

    .venv\\Scripts\\python.exe tools\\fake_camera_window.py --seconds 70
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2
import numpy as np

TITLE = "ALPR FAKE CAMERA"
W, H = 640, 360


def render(k: int, stamp: str) -> np.ndarray:
    rng = np.random.default_rng(k)
    img = (rng.integers(60, 120, size=(H, W, 1)) * np.ones((1, 1, 3))).astype(np.uint8)
    cv2.rectangle(img, (0, H // 2 - 50), (W, H // 2 + 50), (90, 90, 90), -1)
    for _ in range(4):
        x = int(rng.integers(0, W - 120))
        y = int(rng.integers(H // 2 - 45, H // 2 + 5))
        color = tuple(int(c) for c in rng.integers(0, 256, 3))
        cv2.rectangle(img, (x, y), (x + int(rng.integers(40, 120)), y + 40), color, -1)
    cv2.rectangle(img, (0, 0), (220, 30), (0, 0, 0), -1)
    cv2.putText(img, stamp, (4, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)
    return img


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seconds", type=float, default=70)
    ap.add_argument("--refresh", type=float, default=3.0)
    ap.add_argument("--x", type=int, default=60)
    ap.add_argument("--y", type=int, default=60)
    a = ap.parse_args()
    if sys.platform == "win32":
        import ctypes
        try:
            ctypes.windll.shcore.SetProcessDpiAwareness(2)  # 1 pixel ảnh = 1 pixel màn hình
        except OSError:
            pass
    cv2.namedWindow(TITLE, cv2.WINDOW_AUTOSIZE)
    cv2.moveWindow(TITLE, a.x, a.y)
    t0 = time.monotonic()
    topmost_done = False
    while (el := time.monotonic() - t0) < a.seconds:
        k = int(el // a.refresh)
        cv2.imshow(TITLE, render(k, time.strftime("%Y-%m-%d %H:%M:%S")))
        if not topmost_done and sys.platform == "win32":
            from modules.capture import user32  # argtypes HWND đúng kiểu 64-bit
            u = user32()
            hwnd = u.FindWindowW(None, TITLE)
            if hwnd:
                HWND_TOPMOST, SWP_NOMOVE, SWP_NOSIZE, SWP_NOACTIVATE = -1, 0x2, 0x1, 0x10
                u.SetWindowPos(hwnd, HWND_TOPMOST, 0, 0, 0, 0, SWP_NOMOVE | SWP_NOSIZE | SWP_NOACTIVATE)
                WS_EX_TOPMOST = 0x8
                topmost_done = bool(u.GetWindowLongPtrW(hwnd, -20) & WS_EX_TOPMOST)
        if cv2.waitKey(100) == 27:
            break
    cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    sys.exit(main())
