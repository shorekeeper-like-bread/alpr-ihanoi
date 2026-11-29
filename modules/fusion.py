"""fusion.py — Trộn NHIỀU khung hình của CÙNG một biển số (cùng xe, cùng track) thành 1 ảnh rõ hơn trước khi OCR.

Vì sao: camera iHanoi phát video nén mạnh, biển nhỏ (14–30 px) → mỗi khung một kiểu nhiễu/khối vỡ khác nhau. Căn
chỉnh các crop về cùng vị trí rồi lấy trung bình sẽ giảm nhiễu và vỡ khối ngẫu nhiên (≈ √N lần với N khung), giữ lại nét
chữ THẬT (có ở mọi khung). Khác AI phóng to (Real-ESRGAN...): không tự vẽ thêm chi tiết → không bịa ký tự.

Cách làm:
1. Chọn crop THAM CHIẾU = crop nét nhất (phương sai Laplacian lớn nhất, có tính cỡ ảnh).
2. Đưa mọi crop về cỡ tham chiếu, căn chỉnh bằng ECC (tịnh tiến; không hội tụ → affine); bỏ khung lệch/khác hẳn
   (tương quan ECC < min_corr) — vd crop bị che, crop của xe khác do track nhảy ID.
3. Trung bình các khung giữ lại (≥ min_frames, tính cả tham chiếu); tuỳ chọn unsharp nhẹ.
Ảnh trả về CÙNG CỠ tham chiếu → các cổng chiều cao (min_plate_h_px, min_two_line_h_px) vẫn áp như ảnh gốc.

FrameHistory: bộ đệm crop gần nhất theo (camera_id, track_id) — CHỈ trong RAM, tối đa max_frames crop/track, tự xoá
khi track quá max_age_s hoặc vượt max_tracks (Mục 4.2: không lưu biển không khớp).
"""
from __future__ import annotations

import logging
import time
from collections import OrderedDict, deque
from dataclasses import dataclass, field

import cv2
import numpy as np

log = logging.getLogger(__name__)


def sharpness(img: np.ndarray) -> float:
    g = img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    # nhân căn diện tích: crop to hơn (xe lại gần) được ưu tiên khi nét ngang nhau
    return float(cv2.Laplacian(g, cv2.CV_64F).var()) * float(np.sqrt(g.shape[0] * g.shape[1]))


def _gray32(img: np.ndarray) -> np.ndarray:
    g = img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return g.astype(np.float32) / 255.0


def align_to(ref_gray: np.ndarray, img: np.ndarray, iters: int = 60) -> tuple[np.ndarray | None, float]:
    """Căn img (BGR, đã cùng cỡ ref) vào ref → (ảnh đã căn, tương quan ECC). None nếu không căn được."""
    g = _gray32(img)
    crit = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, iters, 1e-4)
    h, w = ref_gray.shape
    # Tịnh tiến trước: ít bậc tự do → bền với nhiễu (đo trên biển 24 px nhiễu σ28 + JPEG 40: sai số 10.9 vs affine 11.2);
    # affine chỉ khi tịnh tiến không hội tụ.
    for mode in (cv2.MOTION_TRANSLATION, cv2.MOTION_AFFINE):
        warp = np.eye(2, 3, dtype=np.float32)
        try:
            corr, warp = cv2.findTransformECC(ref_gray, g, warp, mode, crit, None, 3)
        except cv2.error:
            continue
        # affine biến dạng quá mức (co/giãn > 15%) → không tin, thử tịnh tiến
        if mode == cv2.MOTION_AFFINE:
            sv = np.linalg.svd(warp[:, :2], compute_uv=False)
            if sv.max() > 1.15 or sv.min() < 0.85:
                continue
        if abs(warp[0, 2]) > 0.25 * w or abs(warp[1, 2]) > 0.35 * h:
            continue
        out = cv2.warpAffine(img, warp, (w, h), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                             borderMode=cv2.BORDER_REPLICATE)
        return out, float(corr)
    return None, 0.0


@dataclass
class FuseResult:
    image: np.ndarray
    used: int            # số khung đã trộn (gồm tham chiếu)
    ref_index: int


def fuse(crops: list[np.ndarray], min_frames: int = 3, min_corr: float = 0.75,
         sharpen: float = 0.5) -> FuseResult | None:
    """Trộn các crop của CÙNG 1 biển. None nếu không đủ min_frames khung căn được."""
    crops = [c for c in crops if c is not None and c.size and min(c.shape[:2]) >= 4]
    if len(crops) < min_frames:
        return None
    ref_i = max(range(len(crops)), key=lambda i: sharpness(crops[i]))
    ref = crops[ref_i]
    if ref.ndim == 2:
        ref = cv2.cvtColor(ref, cv2.COLOR_GRAY2BGR)
    h, w = ref.shape[:2]
    ref_gray = _gray32(ref)
    acc = ref.astype(np.float32)
    used = 1
    for i, c in enumerate(crops):
        if i == ref_i:
            continue
        if c.ndim == 2:
            c = cv2.cvtColor(c, cv2.COLOR_GRAY2BGR)
        # tỉ lệ khung khác hẳn (crop cắt lẹm / khác biển) → bỏ
        if abs((c.shape[1] / c.shape[0]) / (w / h) - 1) > 0.3:
            continue
        r = cv2.resize(c, (w, h), interpolation=cv2.INTER_AREA if c.shape[0] > h else cv2.INTER_CUBIC)
        al, corr = align_to(ref_gray, r)
        if al is None or corr < min_corr:
            continue
        acc += al.astype(np.float32)
        used += 1
    if used < min_frames:
        return None
    out = acc / used
    if sharpen > 0:
        blur = cv2.GaussianBlur(out, (0, 0), 1.0)
        out = cv2.addWeighted(out, 1 + sharpen, blur, -sharpen, 0)
    return FuseResult(np.clip(out, 0, 255).astype(np.uint8), used, ref_i)


@dataclass
class _Track:
    crops: deque
    last: float = field(default=0.0)


class FrameHistory:
    """Crop gần nhất theo track. add() trả về danh sách crop hiện có của track (gồm crop vừa thêm)."""

    def __init__(self, max_frames: int = 6, max_age_s: float = 3.0, max_tracks: int = 64,
                 clock=time.monotonic):
        self.max_frames, self.max_age_s, self.max_tracks, self.clock = max_frames, max_age_s, max_tracks, clock
        self._t: OrderedDict[tuple, _Track] = OrderedDict()

    def _expire(self, now: float) -> None:
        for k in [k for k, t in self._t.items() if now - t.last > self.max_age_s]:
            del self._t[k]
        while len(self._t) > self.max_tracks:
            self._t.popitem(last=False)

    def add(self, key: tuple, crop: np.ndarray) -> list[np.ndarray]:
        now = self.clock()
        self._expire(now)
        t = self._t.get(key)
        if t is None:
            t = self._t[key] = _Track(deque(maxlen=self.max_frames))
        else:
            # crop cũ quá → coi như lần thấy mới (xe quay lại / ID bị dùng lại)
            if now - t.last > self.max_age_s:
                t.crops.clear()
            self._t.move_to_end(key)
        t.crops.append(crop)
        t.last = now
        while len(self._t) > self.max_tracks:
            self._t.popitem(last=False)
        return list(t.crops)

    def clear(self) -> None:
        self._t.clear()

    def __len__(self) -> int:
        return len(self._t)
