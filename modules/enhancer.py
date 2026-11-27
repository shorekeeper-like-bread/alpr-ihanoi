"""enhancer.py — Tăng nét crop biển số trước OCR (Mục 5.3). Chỉ chạy trên crop biển (nhỏ) nên rẻ.

1. Deskew: minAreaRect trên cạnh Canny; chỉ xoay nếu góc lệch trong [3°, 25°].
2. Upscale ×N (mặc định 3): INTER_CUBIC, hoặc dnn_superres (FSRCNN/ESPCN) nếu bật và có file .pb.
3. Nhiều biến thể thay vì 1 pipeline cứng:
   raw (upscale, gray) · clahe (CLAHE kênh L của LAB) · sharp (unsharp mask sau CLAHE) · bin (adaptive threshold,
   mặc định TẮT vì binarize cứng hay xoá nét chữ khi ảnh mờ).
4. Biển 2 dòng (w/h < two_line_aspect_max): cắt đôi theo chiều ngang, chồng lấn 8% (Mục 5.4).

Giới hạn trung thực: không thuật toán nào phục hồi chữ camera chưa ghi lại — crop quá nhỏ thì bỏ (min_plate_h_px).
Mọi ảnh trả về là BGR 3 kênh (RapidOCR rec yêu cầu 3 kênh).
"""
from __future__ import annotations

import logging
from pathlib import Path

import cv2
import numpy as np

log = logging.getLogger(__name__)

ALL_VARIANTS = ("raw", "clahe", "sharp", "bin")
DESKEW_RANGE = (3.0, 25.0)
TWO_LINE_OVERLAP = 0.08
MIN_PEAK_RATIO = 1.25        # điểm projection ở góc tốt nhất phải ≥ 1.25 × điểm ở 0° mới xoay


def _bgr(img: np.ndarray) -> np.ndarray:
    if img.ndim == 2:
        return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    if img.shape[2] == 4:
        return cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
    return img


def _proj_score(edges: np.ndarray, ang: float) -> float:
    h, w = edges.shape
    m = cv2.getRotationMatrix2D((w / 2, h / 2), ang, 1.0)
    rot = cv2.warpAffine(edges, m, (w, h), flags=cv2.INTER_NEAREST, borderValue=0)
    prof = rot.sum(axis=1, dtype=np.float64)
    return float(np.var(prof))


def skew_angle(img: np.ndarray, max_deg: float = 25.0) -> float:
    """GÓC CẦN XOAY (độ, quy ước cv2.getRotationMatrix2D: dương = ngược chiều kim đồng hồ) để nắn thẳng biển.

    Phương pháp projection profile trên cạnh Canny: góc làm phương sai tổng theo hàng lớn nhất (viền + dòng chữ nằm
    ngang). Thay cho minAreaRect trên toàn bộ điểm cạnh của Mục 5.3: cách đó bị NỀN quanh biển chi phối và trả 0°
    cho biển nghiêng 10° (test_deskew_straightens_rotated_plate, 2026-11-26).
    """
    g = cv2.cvtColor(_bgr(img), cv2.COLOR_BGR2GRAY)
    # đưa về cao 64px: thu nhỏ cho nhanh, PHÓNG TO crop nhỏ (Canny trên ảnh 24px quá ít điểm → góc sai)
    s = 64 / max(1, g.shape[0])
    g = cv2.resize(g, (max(8, int(round(g.shape[1] * s))), 64),
                   interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC)
    edges = cv2.Canny(g, 50, 150)
    if int(np.count_nonzero(edges)) < 20:
        return 0.0
    coarse = np.arange(-max_deg, max_deg + 0.5, 1.0)
    best = max(coarse, key=lambda a: _proj_score(edges, a))
    fine = np.arange(best - 1.0, best + 1.0 + 1e-6, 0.25)
    best = max(fine, key=lambda a: _proj_score(edges, a))
    # chỉ tin khi đỉnh rõ hơn hẳn góc 0° — xoay sai còn hại hơn không xoay
    if _proj_score(edges, best) < MIN_PEAK_RATIO * max(_proj_score(edges, 0.0), 1e-9):
        return 0.0
    return float(round(best, 2))


def deskew(img: np.ndarray, rng: tuple[float, float] = DESKEW_RANGE) -> tuple[np.ndarray, float]:
    """Xoay thẳng nếu |góc| ∈ rng. Trả (ảnh, góc đã xoay — 0 nếu không xoay)."""
    ang = skew_angle(img)
    if not (rng[0] <= abs(ang) <= rng[1]):
        return img, 0.0
    h, w = img.shape[:2]
    m = cv2.getRotationMatrix2D((w / 2, h / 2), ang, 1.0)
    cos, sin = abs(m[0, 0]), abs(m[0, 1])
    nw, nh = int(h * sin + w * cos), int(h * cos + w * sin)
    m[0, 2] += nw / 2 - w / 2
    m[1, 2] += nh / 2 - h / 2
    out = cv2.warpAffine(img, m, (nw, nh), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    return out, ang


class Enhancer:
    def __init__(self, upscale: int = 3, variants=("raw", "clahe", "sharp"), superres_enabled: bool = False,
                 superres_model: str | Path | None = None):
        bad = [v for v in variants if v not in ALL_VARIANTS]
        if bad or not variants:
            raise ValueError(f"variants không hợp lệ: {list(variants)} (cho phép {ALL_VARIANTS})")
        self.upscale = int(upscale)
        self.variants = tuple(variants)
        self._sr = None
        if superres_enabled:
            self._sr = self._load_superres(superres_model)
        self._clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4))

    def _load_superres(self, path):
        p = Path(path) if path else None
        if p is None or not p.is_file():
            log.warning("superres.enabled nhưng không có model %s — dùng INTER_CUBIC", path)
            return None
        name = p.stem.split("_")[0].lower()          # FSRCNN_x3.pb → fsrcnn
        scale = int("".join(c for c in p.stem.split("_x")[-1] if c.isdigit()) or self.upscale)
        sr = cv2.dnn_superres.DnnSuperResImpl_create()
        sr.readModel(str(p))
        sr.setModel(name, scale)
        log.info("Super-resolution: %s ×%d (CPU)", name, scale)
        return sr

    def upscale_img(self, img: np.ndarray) -> np.ndarray:
        if self.upscale <= 1:
            return img
        if self._sr is not None:
            try:
                return self._sr.upsample(_bgr(img))
            except cv2.error as e:  # vd ảnh quá nhỏ cho mạng
                log.debug("superres lỗi (%s) — fallback INTER_CUBIC", e)
        return cv2.resize(img, None, fx=self.upscale, fy=self.upscale, interpolation=cv2.INTER_CUBIC)

    def variants_of(self, crop: np.ndarray) -> dict[str, np.ndarray]:
        """crop BGR → {tên biến thể: ảnh BGR}. Deskew + upscale làm 1 lần, dùng chung cho mọi biến thể."""
        img, _ = deskew(_bgr(crop))
        up = self.upscale_img(img)
        out: dict[str, np.ndarray] = {}
        gray = cv2.cvtColor(up, cv2.COLOR_BGR2GRAY)
        clahe_bgr = None
        if "clahe" in self.variants or "sharp" in self.variants:
            lab = cv2.cvtColor(up, cv2.COLOR_BGR2LAB)
            lab[..., 0] = self._clahe.apply(lab[..., 0])
            clahe_bgr = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
        for v in self.variants:
            if v == "raw":
                out[v] = _bgr(gray)
            elif v == "clahe":
                out[v] = clahe_bgr
            elif v == "sharp":
                blur = cv2.GaussianBlur(clahe_bgr, (0, 0), 1.0)
                out[v] = cv2.addWeighted(clahe_bgr, 1.5, blur, -0.5, 0)
            elif v == "bin":
                b = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 31, 10)
                out[v] = _bgr(b)
        return out


def is_two_line(crop: np.ndarray, aspect_max: float = 2.0) -> bool:
    h, w = crop.shape[:2]
    return h > 0 and (w / h) < aspect_max


def two_line_score(crop: np.ndarray) -> float:
    """Mật độ chữ ở dải GIỮA (35–65% chiều cao) / mật độ ở các hàng nhiều chữ nhất. Biển 2 dòng có khe giữa 2 dòng
    → điểm thấp; biển 1 dòng có chữ chạy qua giữa → điểm cao. Đo 26/11 trên 6643 crop thật có nhãn (Kaggle topkek69):
    biển xe máy (luôn 2 dòng) 95% < 0.35; biển 1 dòng chắc chắn (w/h > 2.6) chỉ 6% < 0.35."""
    g = cv2.cvtColor(_bgr(crop), cv2.COLOR_BGR2GRAY)
    if g.shape[0] < 4 or g.shape[1] < 4:
        return 1.0
    g = cv2.resize(g, (max(16, int(g.shape[1] * 64 / g.shape[0])), 64), interpolation=cv2.INTER_CUBIC)
    _, b = cv2.threshold(g, 0, 1, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    if b.mean() > 0.5:                                     # chữ là phần THIỂU SỐ (biển nền sáng chữ tối và ngược lại)
        b = 1 - b
    w = b.shape[1]
    prof = np.convolve(b[:, int(w * 0.08):int(w * 0.92)].mean(1), np.ones(3) / 3, mode="same")
    mid = float(prof[int(64 * 0.35):int(64 * 0.65)].min())
    text = float(np.sort(prof[int(64 * 0.1):int(64 * 0.9)])[-16:].mean())
    return mid / max(1e-3, text)


def line_layout(crop: np.ndarray, aspect_max: float = 2.0, decisive: bool = False) -> str:
    """'one' | 'two' | 'both' (chưa chắc → đọc theo CẢ 2 cách, kiểm tra định dạng biển VN chọn cách hợp lệ).

    Lỗi thật 26/11: chỉ dựa tỉ lệ w/h < 2.0 thì biển 1 DÒNG cắt rộng (vd 105x61) bị cắt đôi → đọc sai. Giờ: tỉ lệ rõ
    (< 0.6·aspect_max hoặc ≥ 1.4·aspect_max) quyết luôn; vùng giữa dùng two_line_score. decisive=True (gán nhãn train)
    luôn trả 'one'/'two'."""
    h, w = crop.shape[:2]
    if h <= 0:
        return "one"
    a = w / h
    if a < 0.6 * aspect_max:
        return "two"
    if a >= 1.4 * aspect_max:
        return "one"
    s = two_line_score(crop)
    if decisive:
        return "two" if s < 0.35 else "one"
    if s > 0.5:
        return "one"
    # w/h ≥ aspect_max: trước đây luôn đọc 1 dòng và đúng (đo iHanoi 26/11) → không bao giờ BỎ cách 1 dòng; biển nhỏ ở
    # đây điểm khe kém tin cậy (mờ), cắt đôi dứt khoát làm mất 4/15 lần đọc đúng → chỉ THÊM cách 2 dòng.
    return "two" if (s < 0.2 and a < aspect_max) else "both"


def find_line_gap(img: np.ndarray) -> int | None:
    """Hàng có ÍT MỰC nhất (khe giữa 2 dòng chữ) trong khoảng 30–70% chiều cao; None nếu không thấy khe rõ ràng."""
    g = cv2.cvtColor(_bgr(img), cv2.COLOR_BGR2GRAY)
    h = g.shape[0]
    if h < 16:
        return None
    ink = (255.0 - g.astype(np.float32)).mean(axis=1).reshape(-1, 1)
    prof = cv2.GaussianBlur(ink, (1, 0), sigmaX=1, sigmaY=max(1.0, h / 40)).ravel()
    lo, hi = int(h * 0.30), int(h * 0.70)
    seg = prof[lo:hi]
    if seg.size == 0 or float(prof.max() - seg.min()) < 8.0:      # gần như phẳng → không có khe đáng tin
        return None
    return lo + int(np.argmin(seg))


def split_two_lines(img: np.ndarray, overlap: float = TWO_LINE_OVERLAP) -> tuple[np.ndarray, np.ndarray]:
    """Cắt biển vuông thành (dòng trên, dòng dưới).

    Cắt tại KHE thật giữa 2 dòng (projection ít mực nhất, chồng lấn 4%); không thấy khe → cắt giữa, chồng lấn `overlap`
    (8%, Mục 5.4). Đo trên biển giả 2 dòng (2 bộ × 120 biển): khe ≥ giữa ở mọi cỡ, tổng +2/+3 (vd 32px 50/50 vs 47/50).
    """
    h = img.shape[0]
    cut = find_line_gap(img)
    if cut is None:
        mid, ov = h // 2, max(1, int(round(h * overlap)))
        return img[:min(h, mid + ov)], img[max(0, mid - ov):]
    ov = max(1, int(round(h * 0.04)))
    return img[:min(h, cut + ov)], img[max(0, cut - ov):]
