"""P7 — tools/train_yolo.py: tách train/val theo camera, tô xám vùng không chắc khi nạp ảnh (không cần GPU)."""
import importlib.util
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("train_yolo", ROOT / "tools" / "train_yolo.py")
ty = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ty)


def test_camera_of_names():
    assert ty.camera_of("cam_c161_14_20261126_023701_123") == "cam_c161_14"
    assert ty.camera_of("hqv_nvh_20261126_023701_123_v3") == "hqv_nvh"
    assert ty.camera_of("lạ") == "lạ"


def test_split_by_camera_no_leak():
    imgs = [Path(f"{c}_20261126_0237{i:02d}_000.jpg") for c in ("a", "b", "c_d", "e", "f", "g") for i in range(4)]
    tr, va = ty.split_by_camera(imgs, 0.2)
    assert va and tr and len(tr) + len(va) == len(imgs)
    assert not ({ty.camera_of(p.stem) for p in tr} & {ty.camera_of(p.stem) for p in va})


def test_load_image_paints_ignore_regions(tmp_path):
    (tmp_path / "images").mkdir()
    (tmp_path / "ignore").mkdir()
    f = tmp_path / "images" / "x_20261126_000000_000.jpg"
    cv2.imwrite(str(f), np.full((100, 200, 3), 255, np.uint8))
    (tmp_path / "ignore" / (f.stem + ".txt")).write_text("0 0.25 0.5 0.1 0.2", encoding="utf-8")
    orig = ty._orig_load_image
    try:
        ty._orig_load_image = lambda self, i, rect_mode=True: (cv2.imread(self.im_files[i]), (100, 200), (100, 200))
        ds = SimpleNamespace(im_files=[str(f)], augment=False)
        im, _, _ = ty._load_image(ds, 0)
    finally:
        ty._orig_load_image = orig
    assert abs(int(im[50, 50, 0]) - 114) <= 2          # tâm vùng ignore → xám 114
    assert int(im[5, 190, 0]) > 240                   # ngoài vùng → giữ nguyên


def test_split_val_gets_enough_objects():
    imgs = [Path(f"{c}_20261126_0237{i:02d}_000.jpg") for c in ("a", "b", "c", "d", "e") for i in range(4)]
    counts = {p.stem: (5 if p.stem.startswith("e") else 0) for p in imgs}
    counts.update({p.stem: 1 for p in imgs if p.stem.startswith("a")})
    tr, va = ty.split_by_camera(imgs, 0.15, counts=counts)
    n_va = sum(counts[p.stem] for p in va)
    assert n_va > 0 and {ty.camera_of(p.stem) for p in va}.isdisjoint({ty.camera_of(p.stem) for p in tr})
    assert sum(counts[p.stem] for p in tr) > 0
