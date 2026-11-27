"""base.py — Interface chung cho mọi nguồn frame (Mục 5.1.1)."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import numpy as np


@dataclass
class Frame:
    camera_id: str
    image: np.ndarray          # BGR, ảnh ROI của camera
    timestamp: float           # time.time() lúc chụp
    full_window: np.ndarray | None = None  # ảnh nguyên bản cả cửa sổ (dùng chung cho mọi ROI cùng nhịp)
    session: int = 0                       # đổi khi nguồn xoay sang lượt xem mới (phone_rotator) → reset tracker


class FrameSource(Protocol):
    def read(self) -> list[Frame]:
        """Trả về các frame của 1 nhịp chụp (mỗi camera/ROI một Frame)."""
        ...

    def close(self) -> None: ...
