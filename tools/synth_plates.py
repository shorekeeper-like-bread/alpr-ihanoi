"""synth_plates.py — Sinh biển số VN GIẢ (trong RAM) để đánh giá/kiểm thử OCR khi chưa có dữ liệu thật có nhãn.

Không phải ảnh thật: font Hershey của OpenCV khác font biển thật, nên con số đo trên dữ liệu giả chỉ để so sánh
TƯƠNG ĐỐI giữa các biến thể/độ phân giải và để phát hiện lỗi pipeline — không thay được đánh giá trên ảnh thật.

Hai loại biển (theo cấu trúc của plate_format.TEMPLATES):
- ô tô 1 dòng "51F-123.45" / "51F-1234" (tỉ lệ ~4.7:1), nền trắng hoặc vàng (xe kinh doanh)
- xe máy 2 dòng "59-X1" / "123.45" (tỉ lệ ~1.36:1)
`degrade()` giả lập camera giao thông ở xa: xoay, méo phối cảnh, thu nhỏ về chiều cao đích, mờ, JPEG, nhiễu.
"""
from __future__ import annotations

import random

import cv2
import numpy as np

LETTERS = "ABCDEFGHKLMNPSTUVXYZ"          # chữ dùng trên biển dân sự (không I J O Q R W)
FONT = cv2.FONT_HERSHEY_DUPLEX


def random_plate(rng: random.Random, two_line: bool | None = None) -> tuple[str, list[str], bool]:
    """→ (nhãn chuẩn hoá, các dòng hiển thị, two_line)."""
    if two_line is None:
        two_line = rng.random() < 0.5
    prov = f"{rng.randint(11, 99)}"
    if two_line:
        series = rng.choice(LETTERS) + str(rng.randint(1, 9))
        tail = f"{rng.randint(0, 99999):05d}" if rng.random() < 0.7 else f"{rng.randint(0, 9999):04d}"
        top = f"{prov}-{series}"
        bottom = f"{tail[:3]}.{tail[3:]}" if len(tail) == 5 else tail
        return prov + series + tail, [top, bottom], True
    series = rng.choice(LETTERS) + (rng.choice(LETTERS) if rng.random() < 0.1 else "")
    tail = f"{rng.randint(0, 99999):05d}" if rng.random() < 0.8 else f"{rng.randint(0, 9999):04d}"
    shown = f"{prov}{series}-{tail[:3]}.{tail[3:]}" if len(tail) == 5 else f"{prov}{series}-{tail}"
    return prov + series + tail, [shown], False


def _put_fit(img: np.ndarray, text: str, box: tuple[int, int, int, int], thick: int) -> None:
    """Vẽ chữ kéo giãn vừa khít box (x, y, w, h) — biển thật dùng font hẹp, cao."""
    x, y, w, h = box
    (tw, th), base = cv2.getTextSize(text, FONT, 4.0, thick)
    tile = np.zeros((th + base + 2 * thick, tw + 2 * thick), np.uint8)
    cv2.putText(tile, text, (thick, th + thick), FONT, 4.0, 255, thick, cv2.LINE_AA)
    ys, xs = np.nonzero(tile)
    tile = tile[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    tile = cv2.resize(tile, (w, h), interpolation=cv2.INTER_AREA)
    region = img[y:y + h, x:x + w]
    region[tile > 127] = (20, 20, 20)


def render(lines: list[str], two_line: bool, yellow: bool = False) -> np.ndarray:
    """Biển sắc nét độ phân giải cao (BGR)."""
    bg = (60, 200, 245) if yellow else (245, 245, 245)
    if two_line:
        W, H = 380, 280
        img = np.full((H, W, 3), bg, np.uint8)
        cv2.rectangle(img, (6, 6), (W - 7, H - 7), (20, 20, 20), 8)
        _put_fit(img, lines[0], (40, 28, W - 80, 100), 12)
        _put_fit(img, lines[1], (28, 152, W - 56, 100), 12)
    else:
        W, H = 940, 200
        img = np.full((H, W, 3), bg, np.uint8)
        cv2.rectangle(img, (6, 6), (W - 7, H - 7), (20, 20, 20), 8)
        _put_fit(img, lines[0], (40, 36, W - 80, 128), 13)
    return img


def degrade(img: np.ndarray, target_h: int, rng: random.Random, severity: float = 1.0) -> np.ndarray:
    """Giả lập camera xa. severity ∈ [0, 1.5]: 0 = chỉ thu nhỏ."""
    h, w = img.shape[:2]
    # méo phối cảnh nhẹ + xoay (camera nhìn chéo từ trên cao)
    j = 0.06 * severity
    src = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    dst = src + np.float32([[rng.uniform(-j, j) * w, rng.uniform(-j, j) * h] for _ in range(4)])
    m = cv2.getPerspectiveTransform(src, dst)
    pad = int(0.08 * max(w, h))
    big = cv2.copyMakeBorder(img, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=(90, 90, 90))
    m2 = np.array([[1, 0, pad], [0, 1, pad], [0, 0, 1]], np.float32) @ m
    out = cv2.warpPerspective(img, m2, (w + 2 * pad, h + 2 * pad), dst=big, borderMode=cv2.BORDER_TRANSPARENT)
    ang = rng.uniform(-8, 8) * severity
    rm = cv2.getRotationMatrix2D((out.shape[1] / 2, out.shape[0] / 2), ang, 1.0)
    out = cv2.warpAffine(out, rm, (out.shape[1], out.shape[0]), borderMode=cv2.BORDER_REPLICATE)
    # cắt sát lại quanh biển như detector làm (lề ~4%)
    c = int(pad * 0.6)
    out = out[c:out.shape[0] - c, c:out.shape[1] - c]
    scale = target_h / out.shape[0]
    out = cv2.resize(out, (max(8, int(round(out.shape[1] * scale))), target_h), interpolation=cv2.INTER_AREA)
    if severity > 0:
        s = rng.uniform(0.3, 0.9) * severity
        out = cv2.GaussianBlur(out, (0, 0), s)
        q = int(rng.uniform(25, 70) - 10 * (severity - 1))
        ok, buf = cv2.imencode(".jpg", out, [cv2.IMWRITE_JPEG_QUALITY, max(10, q)])
        out = cv2.imdecode(buf, cv2.IMREAD_COLOR)
        noise = np.random.default_rng(rng.randint(0, 2**31)).normal(0, 3 * severity, out.shape)
        out = np.clip(out.astype(np.float32) + noise, 0, 255).astype(np.uint8)
    return out


def make_dataset(n: int, heights=(14, 18, 24, 32, 40), seed: int = 0, severity: float = 1.0):
    """→ list[(ảnh BGR, nhãn, two_line, target_h)]. Chiều cao chia đều theo `heights`."""
    rng = random.Random(seed)
    out = []
    for i in range(n):
        label, lines, two = random_plate(rng)
        th = heights[i % len(heights)]
        img = degrade(render(lines, two, yellow=rng.random() < 0.15), th, rng, severity)
        out.append((img, label, two, th))
    return out
