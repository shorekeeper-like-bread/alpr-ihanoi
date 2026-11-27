"""tools/build_plate_dataset.py: đọc nhãn YOLO/đa giác, giải nén an toàn, bản 'camera xa', giữ split của nguồn."""
from __future__ import annotations

import zipfile
from pathlib import Path

import cv2
import numpy as np
import pytest

from tools import build_plate_dataset as B


def test_parse_label_box_polygon_and_bad():
    assert B.parse_label("0 0.5 0.5 0.2 0.1\n") == [(0.5, 0.5, 0.2, 0.1)]
    (cx, cy, w, h), = B.parse_label("1 0.1 0.2 0.3 0.2 0.3 0.4 0.1 0.4")     # đa giác 4 góc → box bao, lớp → bỏ
    assert (round(cx, 6), round(cy, 6), round(w, 6), round(h, 6)) == (0.2, 0.3, 0.2, 0.2)
    assert B.parse_label("") == []
    assert B.parse_label("0 0.5 0.5 0.2") is None                             # thiếu cột
    assert B.parse_label("0 1.5 0.5 0.2 0.1") is None                         # ngoài 0..1
    assert B.parse_label("0 a b c d") is None


def test_label_path_for_nearest_images_dir():
    p = Path("root/images_set/images/train/x.jpg")
    assert B.label_path_for(p) == Path("root/images_set/labels/train/x.txt")
    assert B.label_path_for(Path("root/pics/x.jpg")) is None


def test_safe_extract_blocks_path_traversal(tmp_path):
    z = tmp_path / "a.zip"
    with zipfile.ZipFile(z, "w") as f:
        f.writestr("ok/images/a.jpg", b"1")
        f.writestr("../evil.txt", b"x")
        f.writestr("/abs.txt", b"x")
    n = B.safe_extract(z, tmp_path / "out")
    assert n == 1 and (tmp_path / "out/ok/images/a.jpg").is_file()
    assert not (tmp_path / "evil.txt").exists()


def test_lowres_keeps_size_and_skips_small_plates():
    rng = np.random.default_rng(0)
    img = np.random.default_rng(1).integers(0, 255, (300, 480, 3), np.uint8)
    out = B.lowres(img, plate_h_px=60, rng=rng, target=(15, 15))
    assert out.shape == img.shape and not np.array_equal(out, img)
    assert B.lowres(img, plate_h_px=12, rng=rng, target=(15, 15)) is None   # biển đã nhỏ sẵn


def _img(path: Path, h=200, w=320):
    path.parent.mkdir(parents=True, exist_ok=True)
    im = np.full((h, w, 3), 120, np.uint8)
    cv2.rectangle(im, (140, 120), (200, 150), (255, 255, 255), -1)
    cv2.imwrite(str(path), im)


def test_build_keeps_source_split_and_adds_lowres(tmp_path):
    src = tmp_path / "src"
    for split, n in (("train", 3), ("valid", 1)):
        for i in range(n):
            _img(src / "images" / split / f"{i}.jpg")
            (src / "labels" / split).mkdir(parents=True, exist_ok=True)
            (src / "labels" / split / f"{i}.txt").write_text("2 0.53 0.6 0.19 0.30\n", encoding="utf-8")   # biển 60px → luôn có bản xa
    _img(src / "images" / "train" / "nolabel.jpg")
    out = tmp_path / "out"
    st = B.build([src], out)
    s = next(iter(st["sources"].values()))
    assert s["used"] == 4 and s["no_label"] == 1 and s["val"] == 1 and s["lowres"] == 4
    assert st["counts"] == {"train": 6, "val": 1, "val_lr": 1}
    lab = (out / "labels" / "s0_000000.txt").read_text(encoding="utf-8")
    assert lab.startswith("0 ")                                              # mọi lớp → 0
    assert (out / "data_plate.yaml").is_file() and (out / "stats.json").is_file()


def test_main_refuses_debug_crops(tmp_path, monkeypatch):
    monkeypatch.setattr("sys.argv", ["x", "build", "--src", str(tmp_path), "--out", str(tmp_path / "debug_crops" / "p")])
    assert B.main() == 2
