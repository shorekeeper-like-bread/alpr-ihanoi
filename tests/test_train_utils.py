"""P7 — tiện ích gán nhãn giả / train: WBF, chia ô, làm xấu ảnh, nhãn YOLO."""
import numpy as np

from modules.train_utils import (degrade, match_counts, read_yolo, tile_box_ok, tile_grid, weighted_boxes_fusion,
                                 yolo_line)


def test_wbf_consensus_and_class_vote():
    dets = [(100, 100, 200, 160, 0.8, 2, 0), (102, 98, 202, 162, 0.6, 7, 1), (101, 100, 199, 158, 0.7, 2, 2),
            (500, 500, 520, 540, 0.9, 3, 0)]                  # box chỉ 1/3 lượt thấy
    out = weighted_boxes_fusion(dets, 3)
    a = next(o for o in out if o[0] < 300)
    b = next(o for o in out if o[0] > 300)
    assert a[5] == 2 and a[6] == 3 and abs(a[4] - (0.8 + 0.6 + 0.7) / 3) < 1e-6
    assert abs(b[4] - 0.3) < 1e-6 and b[6] == 1
    assert 100 <= a[0] <= 102


def test_wbf_same_pass_counts_once():
    dets = [(0, 0, 10, 10, 0.9, 2, 0), (0, 0, 10, 10.5, 0.8, 2, 0)]
    out = weighted_boxes_fusion(dets, 2)
    assert len(out) == 1 and abs(out[0][4] - 0.45) < 1e-6


def test_tiles_cover_image_with_overlap():
    t = tile_grid(1080, 704, 2, 2, 0.2)
    assert len(t) == 4 and t[0][:2] == (0, 0) and t[-1][2:] == (1080, 704)
    assert t[0][2] > t[1][0]                                   # chồng lấn
    tile = t[0]
    assert tile_box_ok((10, 10, 50, 50), tile, 1080, 704)
    assert not tile_box_ok((10, 10, tile[2] - 1, 50), tile, 1080, 704)   # bị mép ô cắt
    assert tile_box_ok((0, 0, 30, 30), tile, 1080, 704)        # mép ảnh thì được


def test_degrade_keeps_shape_and_changes_pixels():
    img = np.random.default_rng(1).integers(0, 255, (120, 200, 3), dtype=np.uint8)
    out = degrade(img, np.random.default_rng(2), 1.0)
    assert out.shape == img.shape and out.dtype == np.uint8
    outs = [degrade(img, np.random.default_rng(k), 1.0) for k in range(10)]
    assert any(not np.array_equal(o, img) for o in outs)


def test_yolo_roundtrip(tmp_path):
    line = yolo_line(3, (100, 50, 300, 150), 1000, 500)
    (tmp_path / "a.txt").write_text(line, encoding="utf-8")
    [(c, b)] = read_yolo(tmp_path / "a.txt", 1000, 500)
    assert c == 3 and np.allclose(b, (100, 50, 300, 150))
    assert read_yolo(tmp_path / "none.txt", 10, 10) == []


def test_match_counts():
    gt = [(0, 0, 10, 10), (50, 50, 60, 60)]
    pred = [(0, 0, 10, 10, 0.9), (100, 100, 110, 110, 0.8)]
    assert match_counts(pred, gt) == (1, 1, 1)
