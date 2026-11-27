"""P4 — enhancer + PlateReader + OcrWorker (backend giả, nhanh) + 1 test tích hợp RapidOCR thật trên biển giả."""
import queue
import random
import threading

import cv2
import numpy as np
import pytest

from modules.detector import PlateCrop
from modules.enhancer import Enhancer, deskew, is_two_line, skew_angle, split_two_lines
from modules.ocr_engine import OcrWorker, PlateReader
from modules.sources.base import Frame
from tools.synth_plates import degrade, make_dataset, random_plate, render


# ---------------------------------------------------------------- enhancer
def test_variants_are_bgr_upscaled():
    crop = np.random.default_rng(0).integers(0, 255, (20, 80, 3), dtype=np.uint8)
    out = Enhancer(3, ("raw", "clahe", "sharp", "bin")).variants_of(crop)
    assert set(out) == {"raw", "clahe", "sharp", "bin"}
    for v in out.values():
        assert v.ndim == 3 and v.shape[2] == 3 and v.dtype == np.uint8
        assert v.shape[0] >= 55 and v.shape[1] >= 230          # ×3 (deskew có thể nới khung một chút)


def test_enhancer_rejects_unknown_variant():
    with pytest.raises(ValueError):
        Enhancer(3, ("raw", "magic"))


def test_deskew_straightens_rotated_plate():
    img = render(["51F-123.45"], False)
    m = cv2.getRotationMatrix2D((img.shape[1] / 2, img.shape[0] / 2), 10, 1.0)
    rot = cv2.warpAffine(img, m, (img.shape[1], img.shape[0]), borderValue=(90, 90, 90))
    assert 6 <= abs(skew_angle(rot)) <= 14
    fixed, ang = deskew(rot)
    assert ang != 0 and abs(skew_angle(fixed)) < 3
    # góc nhỏ (< 3°) → không xoay (tránh làm mờ vô ích)
    m2 = cv2.getRotationMatrix2D((img.shape[1] / 2, img.shape[0] / 2), 1.5, 1.0)
    small = cv2.warpAffine(img, m2, (img.shape[1], img.shape[0]), borderValue=(90, 90, 90))
    assert deskew(small)[1] == 0.0


def test_two_line_split_falls_back_to_middle_without_gap():
    img = np.full((100, 10, 3), 128, np.uint8)                   # ảnh phẳng: không có khe → cắt giữa
    top, bot = split_two_lines(img)
    assert top.shape[0] == 58 and bot.shape[0] == 58             # 50 ± 8% chồng lấn (Mục 5.4)
    assert is_two_line(np.zeros((140, 190, 3))) and not is_two_line(np.zeros((110, 520, 3)))


def test_two_line_split_cuts_at_real_gap():
    from modules.enhancer import find_line_gap
    img = render(["59-X1", "123.45"], True)                       # 280 px: dòng trên ~28-128, dòng dưới ~152-252
    shifted = np.vstack([np.full((40, img.shape[1], 3), 245, np.uint8), img])   # khe không còn ở chính giữa
    gap = find_line_gap(shifted)
    assert gap is not None and 40 + 128 <= gap <= 40 + 152      # nằm trong khe thật, không cắt ngang chữ
    top, bot = split_two_lines(shifted)
    assert top.shape[0] < shifted.shape[0] * 0.7 and bot.shape[0] < shifted.shape[0] * 0.7


# ---------------------------------------------------------------- PlateReader với backend giả
class FakeBackend:
    name = "fake"

    def __init__(self, answers):
        self.answers = answers       # list (text, conf) theo đúng thứ tự ảnh được gửi
        self.calls = []

    def recognize(self, imgs):
        self.calls.append(len(imgs))
        return [self.answers[i % len(self.answers)] for i in range(len(imgs))]


def test_reader_single_line_picks_valid_highest_conf_and_batches_once():
    be = FakeBackend([("51F-123.45", 0.80), ("5IF-I23.45", 0.95), ("HELLO", 0.99)])
    rd = PlateReader(be, Enhancer(3, ("raw", "clahe", "sharp")), 12, 2.0)
    crop = np.full((20, 100, 3), 200, np.uint8)
    r = rd.read_many([crop, crop])
    assert be.calls == [6]                       # 2 crop × 3 biến thể trong 1 lần gọi
    assert r[0].valid and r[0].text == "51F12345"
    assert r[0].variant == "clahe" and r[0].corrections == 2    # 5IF-I23.45 sửa 2 ký tự, conf cao hơn


def test_reader_two_line_uses_bottom_line_constraint():
    be = FakeBackend([("59-XI", 0.9), ("123.45", 0.9)])
    rd = PlateReader(be, Enhancer(3, ("raw",)), 12, 2.0)
    r = rd.read_many([np.full((40, 52, 3), 200, np.uint8)])[0]
    assert r.two_line and r.text == "59X112345" and r.valid


def test_reader_skips_two_line_plate_below_min_height():
    """Biển 2 dòng thấp hơn min_two_line_h_px → không OCR (đếm too_small); biển 1 dòng cùng chiều cao vẫn đọc."""
    be = FakeBackend([("59-XI", 0.9), ("123.45", 0.9)])
    rd = PlateReader(be, Enhancer(3, ("raw",)), 12, 2.0, min_two_line_h_px=32)
    assert rd.read_many([np.full((24, 32, 3), 200, np.uint8)]) == [None] and rd.stats.too_small == 1
    r = rd.read_many([np.full((40, 52, 3), 200, np.uint8)])[0]
    assert r.two_line and r.valid                                   # ≥ 32 px → đọc bình thường
    be1 = FakeBackend([("51F-123.45", 0.9)])
    r1 = PlateReader(be1, Enhancer(3, ("raw",)), 12, 2.0, min_two_line_h_px=32).read_many(
        [np.full((24, 110, 3), 200, np.uint8)])[0]
    assert r1 is not None and not r1.two_line and r1.valid          # 1 dòng 24 px vẫn đọc


def test_reader_rejects_small_and_reports_invalid():
    be = FakeBackend([("GARBAGE", 0.99)])
    rd = PlateReader(be, Enhancer(3, ("raw",)), 12, 2.0)
    out = rd.read_many([np.zeros((8, 40, 3), np.uint8), np.full((20, 100, 3), 200, np.uint8)])
    assert out[0] is None and out[1] is not None and not out[1].valid
    assert rd.stats.too_small == 1 and rd.stats.invalid == 1 and be.calls == [1]


def test_reader_vote_mode():
    be = FakeBackend([("51F-123.45", 0.6), ("51F-123.45", 0.6), ("51F-128.45", 0.9)])
    crop = np.full((20, 100, 3), 200, np.uint8)
    assert PlateReader(be, Enhancer(3, ("raw", "clahe", "sharp")), select="vote").read_many([crop])[0].text \
        == "51F12345"                            # 2 biến thể đồng ý thắng 1 biến thể tự tin hơn
    assert PlateReader(be, Enhancer(3, ("raw", "clahe", "sharp")), select="max_conf").read_many([crop])[0].text \
        == "51F12845"


# ---------------------------------------------------------------- OcrWorker
def _crop_item(i):
    img = np.full((20, 100, 3), 200, np.uint8)
    fr = Frame("cam", img, float(i), full_window=img)
    return PlateCrop("cam", i, img, (0, 0, 100, 20), (0, 0, 200, 100), "car", 0.9, float(i), True, fr)


def test_ocr_worker_batches_drops_invalid_and_forwards_sentinel():
    be = FakeBackend([("51F-123.45", 0.9), ("??", 0.9)])
    rd = PlateReader(be, Enhancer(3, ("raw",)), 12, 2.0)
    cq, rq = queue.Queue(maxsize=64), queue.Queue(maxsize=64)
    for i in range(5):
        cq.put(_crop_item(i))
    cq.put(None)
    w = OcrWorker(rd, cq, rq, threading.Event(), batch_size=16)
    w.run()
    items = [rq.get_nowait() for _ in range(rq.qsize())]
    assert items[-1] is None
    reads = items[:-1]
    assert be.calls == [5]                                   # 5 crop gom 1 batch
    assert [r.track_id for r in reads] == [0, 2, 4]          # crop 1,3 đọc ra "??" → huỷ
    assert all(r.text == "51F12345" and r.frame is not None for r in reads)
    assert w.stats["dropped_invalid"] == 2 and w.stats["reads_out"] == 3


def test_ocr_worker_survives_backend_error():
    class Boom:
        name = "boom"

        def recognize(self, imgs):
            raise RuntimeError("GPU lỗi")
    cq, rq = queue.Queue(), queue.Queue()
    cq.put(_crop_item(0)); cq.put(None)
    w = OcrWorker(PlateReader(Boom(), Enhancer(3, ("raw",))), cq, rq, threading.Event())
    w.run()
    assert w.stats["errors"] == 1 and rq.get_nowait() is None


# ---------------------------------------------------------------- synth + tích hợp thật
def test_synth_labels_are_valid_plates():
    from modules.plate_format import normalize
    rng = random.Random(0)
    for _ in range(200):
        lab, lines, two = random_plate(rng)
        assert normalize(lab).valid and normalize(lab).text == lab
        assert normalize(lines if two else lines[0]).text == lab
    img = degrade(render(*random_plate(rng)[1:]), 20, rng)
    assert img.shape[0] == 20


def test_rapidocr_reads_clean_synthetic_plates():
    pytest.importorskip("rapidocr")
    from modules.ocr_engine import RapidOcrBackend
    rd = PlateReader(RapidOcrBackend(16), Enhancer(3, ("raw", "clahe", "sharp")), 12, 2.0)
    data = make_dataset(10, heights=(60,), seed=5, severity=0.0)
    reads = rd.read_many([d[0] for d in data])
    ok = sum(r is not None and r.text == d[1] for d, r in zip(data, reads))
    assert ok >= 9, f"chỉ đọc đúng {ok}/10 biển giả sắc nét"
