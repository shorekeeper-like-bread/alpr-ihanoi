"""replay_source.py — Phát lại thư mục ảnh / file video / 1 ảnh, giả lập tốc độ refresh của web (Mục 5.1.1).

Web camera giao thông thường chỉ đổi ảnh vài giây một lần. ReplaySource giữ nguyên 1 ảnh trong
`refresh_s` giây rồi mới chuyển ảnh kế tiếp, nên T0 đọc ở capture_fps sẽ thấy cùng 1 ảnh lặp lại
→ change detection phải bỏ các bản lặp (đúng như khi chạy thật). Chạy được trên mọi OS.

Hai chế độ:
- `crop_rois=False` (mặc định): mỗi ảnh là ảnh của 1 camera. camera_id = id camera duy nhất trong config,
  hoặc "replay" nếu không có/ nhiều camera.
- `crop_rois=True`: mỗi ảnh là ảnh chụp CẢ cửa sổ trình duyệt; cắt ra từng ROI như MssSource.
"""
from __future__ import annotations

import logging
import math
import time
from pathlib import Path
from typing import Callable, Sequence

import cv2
import numpy as np

from modules.capture import clip_roi
from modules.sources.base import Frame

log = logging.getLogger(__name__)

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
VIDEO_EXTS = {".mp4", ".avi", ".mkv", ".mov", ".m4v", ".wmv", ".webm"}


def imread_unicode(path: str | Path) -> np.ndarray | None:
    """cv2.imread không đọc được đường dẫn có ký tự Unicode (tiếng Việt) trên Windows → dùng imdecode."""
    try:
        buf = np.fromfile(str(path), dtype=np.uint8)
    except OSError:
        return None
    if buf.size == 0:
        return None
    return cv2.imdecode(buf, cv2.IMREAD_COLOR)


def _readonly(a: np.ndarray) -> np.ndarray:
    a.setflags(write=False)
    return a


class ReplaySource:
    def __init__(self, path: str | Path, refresh_s: float = 3.0, cameras: Sequence | None = None,
                 crop_rois: bool = False, loop: bool = False,
                 clock: Callable[[], float] = time.monotonic,
                 wall_clock: Callable[[], float] = time.time):
        if refresh_s <= 0:
            raise ValueError("refresh_s phải > 0")
        self.path = Path(path)
        self.refresh_s = float(refresh_s)
        self.cameras = list(cameras or [])
        self.crop_rois = crop_rois
        self.loop = loop
        self.clock = clock
        self.wall_clock = wall_clock
        if crop_rois and not self.cameras:
            raise ValueError("crop_rois=True cần danh sách cameras có roi")

        self._files: list[Path] = []
        self._cap = None
        self._video_fps = 0.0
        self._video_frames = 0
        self._t0: float | None = None
        self._cur_key: int | None = None
        self._cur_img: np.ndarray | None = None
        self.exhausted = False

        if self.path.is_dir():
            self._files = sorted(p for p in self.path.iterdir()
                                 if p.is_file() and p.suffix.lower() in IMAGE_EXTS)
            if not self._files:
                log.warning("ReplaySource: thư mục %s không có ảnh nào", self.path)
                self.exhausted = True
        elif self.path.is_file() and self.path.suffix.lower() in IMAGE_EXTS:
            self._files = [self.path]
        elif self.path.is_file() and self.path.suffix.lower() in VIDEO_EXTS:
            self._open_video()
        else:
            raise FileNotFoundError(f"ReplaySource: không tìm thấy ảnh/video/thư mục: {self.path}")

        if len(self.cameras) == 1 and not crop_rois:
            self.camera_id = self.cameras[0].id
        else:
            self.camera_id = "replay"

    # ---------------------------------------------------------------- video
    def _open_video(self) -> None:
        cap = cv2.VideoCapture(str(self.path))
        if not cap.isOpened():
            raise OSError(f"ReplaySource: không mở được video {self.path}")
        self._cap = cap
        self._video_fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        self._video_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)

    def _video_frame(self, k: int) -> np.ndarray | None | bool:
        """Frame video tại thời điểm k*refresh_s. Trả False nếu đã hết video."""
        idx = int(round(k * self.refresh_s * self._video_fps))
        if self._video_frames and idx >= self._video_frames:
            if not self.loop:
                return False
            idx %= self._video_frames
        self._cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ok, img = self._cap.read()
        if not ok:
            return False if not self.loop else None
        return img

    # ---------------------------------------------------------------- API
    @property
    def n_items(self) -> int:
        if self._cap is not None:
            return max(1, math.ceil(self._video_frames / max(1.0, self.refresh_s * self._video_fps)))
        return len(self._files)

    def _current_image(self) -> np.ndarray | None:
        now = self.clock()
        if self._t0 is None:
            self._t0 = now
        k = int((now - self._t0) // self.refresh_s)

        if self._cap is None:
            n = len(self._files)
            if k >= n:
                if not self.loop:
                    self.exhausted = True
                    return None
                k %= n
        if k == self._cur_key:
            return self._cur_img                 # web chưa refresh → cùng 1 ảnh

        if self._cap is not None:
            img = self._video_frame(k)
            if img is False:
                self.exhausted = True
                return None
        else:
            img = imread_unicode(self._files[k])
            if img is None:
                log.warning("ReplaySource: không đọc được ảnh %s — bỏ qua", self._files[k].name)
        self._cur_key = k
        self._cur_img = _readonly(img) if img is not None else None
        return self._cur_img

    def read(self) -> list[Frame]:
        if self.exhausted:
            return []
        img = self._current_image()
        if img is None:
            return []
        ts = self.wall_clock()
        if not self.crop_rois:
            return [Frame(self.camera_id, img, ts, full_window=img)]
        out = []
        for cam in self.cameras:
            r = clip_roi(tuple(cam.roi), img.shape)
            if r is None:
                continue
            x, y, w, h = r
            out.append(Frame(cam.id, img[y:y + h, x:x + w], ts, full_window=img))
        return out

    def close(self) -> None:
        if self._cap is not None:
            self._cap.release()
            self._cap = None
        self._cur_img = None
