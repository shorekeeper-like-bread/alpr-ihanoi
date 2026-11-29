"""modules/fusion.py + OcrWorker trộn khung: ảnh trộn gần ảnh sạch hơn từng khung, loại khung lạ, bộ đệm tự xoá."""
import queue
import threading

import cv2
import numpy as np

from modules.config import FusionConfig
from modules.detector import PlateCrop
from modules.enhancer import Enhancer
from modules.fusion import FrameHistory, fuse
from modules.ocr_engine import OcrWorker, PlateReader
from modules.sources.base import Frame
from tools.synth_plates import render


_BIG = render(["51F", "123.45"], False)
_H = 24


def _shot(dx=0.0, dy=0.0, h=_H):
    """Chụp như camera: dịch biển (đơn vị pixel ẢNH NHỎ) ở độ phân giải cao rồi thu nhỏ (ảnh vốn đã hơi mờ)."""
    k = _BIG.shape[0] / h
    m = np.float32([[1, 0, dx * k], [0, 1, dy * k]])
    big = cv2.warpAffine(_BIG, m, (_BIG.shape[1], _BIG.shape[0]), borderMode=cv2.BORDER_REPLICATE)
    return cv2.resize(big, (round(_BIG.shape[1] / k), h), interpolation=cv2.INTER_AREA)


def _clean():
    return _shot()


def _noisy_copies(clean, n, seed=0):
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        dx, dy = rng.uniform(-1.5, 1.5, 2)
        im = _shot(dx, dy)
        im = np.clip(im.astype(np.float32) + rng.normal(0, 28, im.shape), 0, 255).astype(np.uint8)
        ok, buf = cv2.imencode(".jpg", im, [cv2.IMWRITE_JPEG_QUALITY, 40])
        out.append(cv2.imdecode(buf, cv2.IMREAD_COLOR))
    return out


def _err(a, b):
    """Sai khác trung bình SAU khi căn a vào b (bỏ qua lệch vị trí, chỉ đo nhiễu/mờ)."""
    from modules.fusion import _gray32, align_to
    b = cv2.resize(b, (a.shape[1], a.shape[0])) if a.shape != b.shape else b
    al, _ = align_to(_gray32(b), a)
    a = al if al is not None else a
    return float(np.mean(np.abs(a.astype(np.float32) - b.astype(np.float32))))


def test_fused_is_closer_to_truth_than_single_frames():
    rng = np.random.default_rng(0)
    frames, truth = [], []
    for _ in range(6):
        dx, dy = rng.uniform(-1.5, 1.5, 2)
        t = _shot(dx, dy)
        im = np.clip(t.astype(np.float32) + rng.normal(0, 28, t.shape), 0, 255).astype(np.uint8)
        frames.append(im)
        truth.append(t)
    fr = fuse(frames, min_frames=3, sharpen=0)
    assert fr is not None and fr.used >= 4
    assert fr.image.shape == frames[fr.ref_index].shape          # cùng cỡ → cổng chiều cao không bị lách
    inner = (slice(3, -3), slice(3, -3))                         # bỏ viền (nội dung trôi vào/ra khi dịch)
    mae = lambda a, b: float(np.mean(np.abs(a.astype(np.float32) - b.astype(np.float32))[inner]))  # noqa: E731
    single = np.mean([mae(f, t) for f, t in zip(frames, truth)])
    assert mae(fr.image, truth[fr.ref_index]) < 0.85 * single


def test_fuse_rejects_unrelated_crop_and_needs_min_frames():
    clean = _clean()
    frames = _noisy_copies(clean, 3, seed=1)
    other = np.random.default_rng(5).integers(0, 255, frames[0].shape, dtype=np.uint8)
    fr = fuse(frames[:2] + [other], min_frames=3, sharpen=0)
    assert fr is None                                            # khung lạ bị loại → chỉ còn 2 < 3
    assert fuse(frames[:2], min_frames=3) is None


def test_history_expires_and_caps():
    t = [0.0]
    h = FrameHistory(max_frames=3, max_age_s=2.0, max_tracks=2, clock=lambda: t[0])
    img = np.zeros((10, 40, 3), np.uint8)
    for _ in range(5):
        n = len(h.add(("c", 1), img))
    assert n == 3
    t[0] = 5.0
    assert len(h.add(("c", 1), img)) == 1                       # quá max_age_s → bắt đầu lại
    h.add(("c", 2), img)
    h.add(("c", 3), img)
    assert len(h) == 2


def _hf_noise(im):
    g = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY).astype(np.float32)
    return float(np.std(g - cv2.GaussianBlur(g, (0, 0), 1.0)))


class _Backend:
    """Đọc ra biển hợp lệ chỉ khi ảnh ít nhiễu cao tần — giả lập OCR không đọc nổi khung nhiễu, đọc được ảnh trộn."""
    name = "fake"

    def __init__(self, thr=31.0):
        self.thr = thr

    def recognize(self, imgs):
        return [("51F-123.45", 0.9) if _hf_noise(im) < self.thr else ("??", 0.2) for im in imgs]


def test_ocr_worker_emits_fused_read_when_single_frames_fail():
    clean = _clean()
    frames = _noisy_copies(clean, 5, seed=3)
    rd = PlateReader(_Backend(), Enhancer(1, ("raw",)), 12, 2.0)
    cq, rq = queue.Queue(maxsize=64), queue.Queue(maxsize=64)
    for i, im in enumerate(frames):
        fr = Frame("cam", im, float(i), full_window=im)
        cq.put(PlateCrop("cam", 7, im, (0, 0, 10, 10), (0, 0, 20, 20), "car", 0.9, float(i), True, fr))
    cq.put(None)
    cfg = FusionConfig(enabled=True, min_frames=3, sharpen=0)
    w = OcrWorker(rd, cq, rq, threading.Event(), batch_size=1, wait_s=0.0, fusion=cfg)
    w.run()
    items = [rq.get_nowait() for _ in range(rq.qsize())]
    assert items[-1] is None
    reads = items[:-1]
    assert reads and all(r.text == "51F12345" for r in reads)
    assert w.stats["fused_valid"] == len(reads) and w.stats["fused_tried"] >= len(reads)
    # evidence vẫn là crop gốc của khung, không phải ảnh trộn
    assert all(any(r.crop is f for f in frames) for r in reads)


def test_ocr_worker_without_fusion_unchanged():
    clean = _clean()
    frames = _noisy_copies(clean, 4, seed=3)
    rd = PlateReader(_Backend(), Enhancer(1, ("raw",)), 12, 2.0)
    cq, rq = queue.Queue(maxsize=64), queue.Queue(maxsize=64)
    for i, im in enumerate(frames):
        cq.put(PlateCrop("cam", 7, im, (0, 0, 10, 10), (0, 0, 20, 20), "car", 0.9, float(i), True,
                         Frame("cam", im, float(i), full_window=im)))
    cq.put(None)
    w = OcrWorker(rd, cq, rq, threading.Event(), batch_size=1, wait_s=0.0)
    w.run()
    assert w.history is None and w.stats["fused_tried"] == 0
