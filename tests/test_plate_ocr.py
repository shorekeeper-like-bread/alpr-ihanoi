"""Bộ đọc biển CRNN (modules/plate_crnn.py), backend consensus, đo OCR (tools/eval_ocr.py), train (tools/train_plate_ocr.py)."""
from __future__ import annotations

import pickle
import random

import cv2
import numpy as np
import pytest

from modules import plate_crnn as C
from modules.ocr_engine import ConsensusOcrBackend, create_backend
from modules.phone_rotator import png_complete


def test_preprocess_shape_range_and_padding():
    img = np.full((20, 40, 3), 255, np.uint8)
    x = C.preprocess(img)
    assert x.shape == (1, 32, 160) and x.dtype == np.float32
    assert x.min() >= -1 and x.max() <= 1
    wide = C.preprocess(np.zeros((10, 400), np.uint8))            # quá rộng → co vừa 160
    assert wide.shape == (1, 32, 160)


def test_encode_and_greedy_decode_collapses_repeats_and_blanks():
    assert C.encode("30F1") == [4, 1, 16, 2]
    T, K = 6, len(C.CHARS) + 1
    probs = np.full((T, K), 0.01, np.float32)
    seq = [4, 4, 0, 4, 16, 0]                                      # "3","3"(lặp) blank "3" "F" blank → "33F"
    for t, k in enumerate(seq):
        probs[t, k] = 0.9
    text, conf = C.greedy_decode(probs)
    assert text == "33F" and 0.7 < conf < 0.75                    # 0.9^3
    assert C.greedy_decode(np.eye(K, dtype=np.float32)[[0, 0]]) == ("", 0.0)


def test_model_forward_shape():
    torch = pytest.importorskip("torch")
    m = C.build_model().eval()
    with torch.no_grad():
        y = m(torch.zeros(2, 1, 32, 160))
    assert tuple(y.shape) == (2, 40, len(C.CHARS) + 1)


class Fixed:
    def __init__(self, outs):
        self.outs = outs

    def recognize(self, imgs):
        return self.outs[: len(imgs)]


def test_consensus_needs_both_readers_to_agree():
    a = Fixed([("51F-678.90", 0.9), ("51G1", 0.8), ("", 0.0)])
    b = Fixed([("51F67890", 0.7), ("51C1", 0.95), ("", 0.5)])
    out = ConsensusOcrBackend(a, b).recognize([None, None, None])
    assert out == [("51F67890", 0.7), ("", 0.0), ("", 0.0)]


def test_create_backend_crnn_missing_model_is_clear(tmp_path):
    from types import SimpleNamespace
    with pytest.raises(RuntimeError, match="train_plate_ocr"):
        create_backend(SimpleNamespace(backend="crnn", crnn_model="none.onnx", batch_size=8), tmp_path)


def test_png_complete():
    ok, buf = cv2.imencode(".png", np.zeros((4, 4, 3), np.uint8))
    b = buf.tobytes()
    assert png_complete(b) and png_complete(b + b"\r\n")
    assert not png_complete(b[:-20]) and not png_complete(b"") and not png_complete(None)


def test_eval_ocr_helpers():
    from tools import eval_ocr as E
    assert E.norm("51F-678.90") == "51F67890"
    small = E.shrink(np.zeros((80, 160, 3), np.uint8), 20, random.Random(0))
    assert small.shape[:2] == (20, 40)
    assert E.gated(10, False, 12, 32) and E.gated(20, True, 12, 32) and not E.gated(20, False, 12, 32)
    rows = [{"h": 40, "two_line": False, "valid": True, "correct": True},
            {"h": 20, "two_line": True, "valid": True, "correct": False},     # sai nhưng bị cổng chặn
            {"h": 20, "two_line": True, "valid": True, "correct": True},      # đúng nhưng bị cổng chặn
            {"h": 40, "two_line": False, "valid": False, "correct": False}]
    s = E.summarize(rows, 12, 32)
    assert s["precision_valid"] == round(2 / 3, 3) and s["gated_precision"] == 1.0
    assert s["wrong_blocked_by_gate"] == 1 and s["right_lost_to_gate"] == 1


def test_train_plate_ocr_items_split_two_lines(tmp_path):
    from tools import train_plate_ocr as T
    d = tmp_path / "img"
    d.mkdir()
    cv2.imwrite(str(d / "sq.jpg"), np.full((60, 80, 3), 200, np.uint8))      # w/h 1.33 → 2 dòng
    cv2.imwrite(str(d / "long.jpg"), np.full((20, 100, 3), 200, np.uint8))   # 1 dòng
    cv2.imwrite(str(d / "bad.jpg"), np.full((60, 80, 3), 200, np.uint8))     # 2 dòng nhưng nhãn 1 phần → bỏ
    (tmp_path / "l.csv").write_text("Name,Label,Type\nsq.jpg,29B1 123.45,0\nlong.jpg,51F-678.90,0\nbad.jpg,51F67890,0\n",
                                    encoding="utf-8")
    items = T.line_items(tmp_path / "l.csv", d, want_val=None)
    texts = sorted((it[1], it[2], it[3]) for it in items)
    assert texts == [(False, 0, "51F67890"), (True, 0, "29B1"), (True, 1, "12345")]
    ds = T.LineDataset(items, T.Enhancer(3, ("raw", "clahe", "sharp")), train=True)
    _ = ds.enh                                                                # đã tạo CLAHE
    ds2 = pickle.loads(pickle.dumps(ds))                                      # worker Windows (spawn) phải pickle được
    x, y, n = ds2[0]
    assert tuple(x.shape) == (1, 32, 160) and n == len(y)


def test_is_val_name_is_stable_and_about_15_percent():
    from tools import train_plate_ocr as T
    names = [f"car_{i}.jpg" for i in range(4000)]
    frac = sum(T.is_val_name(n) for n in names) / len(names)
    assert 0.12 < frac < 0.18 and T.is_val_name("car_1.jpg") == T.is_val_name("car_1.jpg")


def _plate(lines, w, h):
    img = np.full((h, w, 3), 235, np.uint8)
    n = len(lines)
    for i, t in enumerate(lines):
        y = int(h * (i + 0.75) / n)
        cv2.putText(img, t, (int(w * 0.06), y), cv2.FONT_HERSHEY_SIMPLEX, 0.9 * h / (40 * n) * 1.4, (20, 20, 20), 2)
    return img


def test_line_layout_uses_gap_not_only_aspect():
    """Lỗi thật 26/11: biển 1 dòng cắt rộng (w/h 1.7) bị coi là 2 dòng → cắt đôi → đọc sai."""
    from modules.enhancer import line_layout, two_line_score
    one_loose = _plate(["30A-24680"], 170, 100)                 # 1 dòng, khung rộng: w/h 1.7
    two = _plate(["29B1", "12345"], 140, 100)                   # 2 dòng: w/h 1.4
    assert two_line_score(two) < 0.2 < 0.5 < two_line_score(one_loose)
    assert line_layout(one_loose) == "one" and line_layout(two) == "two"
    assert line_layout(_plate(["30A-24680"], 400, 80)) == "one"            # tỉ lệ 5 → quyết luôn
    assert line_layout(np.full((100, 100, 3), 200, np.uint8), decisive=True) in ("one", "two")


def test_synth_items_render_and_labels():
    from tools import train_plate_ocr as T
    items = T.synth_items(6, seed=1)
    assert items and all(it[0].startswith("synth:") and it[3] for it in items)
    two = [it for it in items if it[1]]
    assert all(it[2] in (0, 1) for it in two)
    ds = T.LineDataset(items, T.Enhancer(3, ("raw",)), train=True)
    x, y, n = ds[0]
    assert tuple(x.shape) == (1, 32, 160) and n == len(y) == len(items[0][3])


def test_eval_ocr_pr_at_threshold():
    from tools import eval_ocr as E
    rows = [{"valid": True, "correct": True, "conf": 0.95}, {"valid": True, "correct": False, "conf": 0.6},
            {"valid": False, "correct": False, "conf": 0.99}, {"valid": True, "correct": True, "conf": 0.75}]
    assert E.pr_at(rows, 0.0) == {"kept": 3, "correct": 2, "P": 0.667, "R": 0.5}
    assert E.pr_at(rows, 0.7) == {"kept": 2, "correct": 2, "P": 1.0, "R": 0.5}
    assert E.pr_at(rows, 0.99)["P"] is None
