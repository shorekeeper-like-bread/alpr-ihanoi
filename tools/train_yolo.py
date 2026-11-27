"""train_yolo.py — Fine-tune YOLO trên khung hình camera THẬT đã gán nhãn giả (P7).

    # tầng xe (khung hình 1080x704, nhãn từ tools/pseudo_label.py)
    .venv\\Scripts\\python.exe tools\\train_yolo.py --task vehicle --epochs 40
    # tầng biển (crop xe)
    .venv\\Scripts\\python.exe tools\\train_yolo.py --task plate --epochs 60

- Tách train/val THEO CAMERA (val = camera không có trong train) → đo được khả năng tổng quát sang camera mới.
- Vùng "không chắc" (debug_crops/.../ignore/*.txt) được tô xám lúc nạp ảnh → model không bị phạt oan.
- Làm xấu ảnh ngẫu nhiên (mờ, nhoè, nén JPEG, tối, nhiễu — modules/train_utils.degrade) để giống luồng camera qua điện
  thoại; thêm augment chuẩn của ultralytics (mosaic, HSV, lật, tỉ lệ).
- plots=False: KHÔNG ghi ảnh lô train/val ra runs/ (ảnh đó chứa biển số — dữ liệu cá nhân).
- Không tự thay model đang chạy: best.pt được chép thành data/models/<tên>_candidate.pt; dùng tools/compare_models.py
  để so với model cũ trên camera chưa thấy, tốt hơn thì mới đổi config (detector.vehicle_model / plate_model).
"""
from __future__ import annotations

import argparse
import os
import random
import re
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from modules.train_utils import degrade  # noqa: E402

# ---------------------------------------------------------------- vá dataset của ultralytics (chạy cả trong worker con
# của DataLoader: Windows spawn import lại file này ở mức module → phần vá phải nằm NGOÀI if __name__ == "__main__")
from modules import yolo_env  # noqa: E402,F401  (tắt auto-install + telemetry)
from ultralytics.data import base as _ul_base  # noqa: E402

_DEGRADE = float(os.environ.get("ALPR_TRAIN_DEGRADE", "0"))
_rng = np.random.default_rng()
_orig_load_image = _ul_base.BaseDataset.load_image


def _ignore_path(im_file: str) -> Path:
    p = Path(im_file)
    return p.parent.parent / "ignore" / (p.stem + ".txt")


def _load_image(self, i, rect_mode=True):
    im, hw0, hw = _orig_load_image(self, i, rect_mode)
    ip = _ignore_path(self.im_files[i])
    if ip.is_file():
        h, w = im.shape[:2]
        im = im.copy()
        for line in ip.read_text(encoding="utf-8").splitlines():
            parts = line.split()
            if len(parts) != 5:
                continue
            cx, cy, bw, bh = (float(v) for v in parts[1:])
            x1, y1 = int((cx - bw / 2) * w), int((cy - bh / 2) * h)
            x2, y2 = int(np.ceil((cx + bw / 2) * w)), int(np.ceil((cy + bh / 2) * h))
            im[max(0, y1):max(0, y2), max(0, x1):max(0, x2)] = 114        # xám = màu độn letterbox của YOLO
    if self.augment and _DEGRADE > 0:
        im = degrade(im, _rng, _DEGRADE)
    return im, hw0, hw


_ul_base.BaseDataset.load_image = _load_image


_NAME_RE = re.compile(r"^(.*)_\d{8}_\d{6}_\d{3}(?:_v\d+)?$")


def camera_of(stem: str) -> str:
    """Tên ảnh: <camera_id>_<YYYYmmdd>_<HHMMSS>_<ms>[_v<j>] (main.py --collect-train / pseudo_label) → camera_id."""
    m = _NAME_RE.match(stem)
    return m.group(1) if m else stem


def split_by_camera(images: list[Path], val_frac: float, seed: int = 0,
                    counts: dict[str, int] | None = None) -> tuple[list[Path], list[Path]]:
    """Val = các camera KHÔNG có trong train. counts (stem → số vật): thêm camera vào val tới khi val có ≥ val_frac số
    VẬT (không chỉ số ảnh) — ban đêm nhiều camera gần như không có xe, val toàn ảnh rỗng thì vô nghĩa."""
    cams = sorted({camera_of(p.stem) for p in images})
    rnd = random.Random(seed)
    rnd.shuffle(cams)
    if len(cams) <= 1:                # chỉ 1 camera → tách theo thời gian (phần cuối)
        k = int(len(images) * (1 - val_frac))
        return images[:k], images[k:]
    if counts is None:
        n_val = max(1, int(round(len(cams) * val_frac)))
        val_cams = set(cams[:n_val])
    else:
        per_cam: dict[str, int] = {}
        for p in images:
            per_cam[camera_of(p.stem)] = per_cam.get(camera_of(p.stem), 0) + counts.get(p.stem, 0)
        total = sum(per_cam.values())
        val_cams, got = set(), 0
        for c in cams:
            if got >= val_frac * total and val_cams:
                break
            if len(val_cams) >= len(cams) - 1:
                break
            if per_cam[c] or not total:
                val_cams.add(c)
                got += per_cam[c]
    train = [p for p in images if camera_of(p.stem) not in val_cams]
    val = [p for p in images if camera_of(p.stem) in val_cams]
    return train, val


def main() -> int:
    from modules.logging_setup import ensure_utf8_stdio
    ensure_utf8_stdio()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--task", choices=["vehicle", "plate"], required=True)
    ap.add_argument("--data-dir", help="thư mục có images/ labels/ ignore/ (mặc định debug_crops/train hoặc train_plates)")
    ap.add_argument("--base", help="model gốc .pt (mặc định data/models/yolo11n.pt hoặc plate_det.pt)")
    ap.add_argument("--name", help="tên bản train (mặc định vehicle_vn / plate_vn)")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--imgsz", type=int, help="mặc định 1088 (xe) / 640 (biển)")
    ap.add_argument("--batch", type=int, help="mặc định 8 (xe) / 32 (biển)")
    ap.add_argument("--freeze", type=int, default=10, help="đóng băng N lớp đầu backbone (ít dữ liệu, nhãn giả)")
    ap.add_argument("--lr0", type=float, default=0.002)
    ap.add_argument("--degrade", type=float, default=0.8, help="cường độ làm xấu ảnh 0..1")
    ap.add_argument("--val-frac", type=float, default=0.15)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--min-images", type=int, default=50)
    ap.add_argument("--resume", action="store_true", help="train tiếp runs/train_yolo/<name>/weights/last.pt (bị dừng giữa chừng)")
    ap.add_argument("--keep-split", action="store_true",
                    help="dùng train.txt / val.txt có sẵn trong --data-dir (vd tools/build_plate_dataset.py) thay vì tách theo camera")
    a = ap.parse_args()

    veh = a.task == "vehicle"
    # tuyệt đối: yaml ghi path + train/val tương đối thì ultralytics ghép 2 lần ("datasets_ext/datasets_ext", 26/11)
    data_dir = Path(a.data_dir or ROOT / ("debug_crops/train" if veh else "debug_crops/train_plates")).resolve()
    base = Path(a.base or ROOT / ("data/models/yolo11n.pt" if veh else "data/models/plate_det.pt"))
    name = a.name or ("vehicle_vn" if veh else "plate_vn")
    imgsz = a.imgsz or (1088 if veh else 640)
    batch = a.batch or (8 if veh else 32)
    images = sorted(p for p in (data_dir / "images").glob("*.jpg") if (data_dir / "labels" / (p.stem + ".txt")).exists())
    if len(images) < a.min_images:
        print(f"Quá ít ảnh có nhãn ({len(images)} < {a.min_images}) trong {data_dir} — thu thêm "
              "(main.py --collect-train) rồi chạy tools/pseudo_label.py", file=sys.stderr)
        return 2
    counts = {p.stem: len([x for x in (data_dir / "labels" / (p.stem + ".txt")).read_text(encoding="utf-8")
                           .splitlines() if x.strip()]) for p in images}
    if a.keep_split:
        known = {p.stem for p in images}
        lists = {k: [Path(x) for x in (data_dir / f"{k}.txt").read_text(encoding="utf-8").splitlines()
                     if x.strip() and Path(x).stem in known] for k in ("train", "val")}
        train, val = lists["train"], lists["val"]
    else:
        train, val = split_by_camera(images, a.val_frac, counts=counts)
    n_tr, n_va = sum(counts[p.stem] for p in train), sum(counts[p.stem] for p in val)
    print(f"[{a.task}] ảnh: {len(images)} · train {len(train)} ảnh / {n_tr} vật · val {len(val)} ảnh / {n_va} vật · "
          f"camera train {len({camera_of(p.stem) for p in train})} / val {len({camera_of(p.stem) for p in val})}")

    from modules.yolo_env import YOLO
    model = YOLO(str(base))
    names = dict(model.names)
    if not a.keep_split:
        (data_dir / "train.txt").write_text("\n".join(str(p) for p in train), encoding="utf-8")
        (data_dir / "val.txt").write_text("\n".join(str(p) for p in val), encoding="utf-8")
    yaml_path = data_dir / f"data_{a.task}.yaml"
    import yaml
    yaml_path.write_text(yaml.safe_dump({"path": str(data_dir), "train": str(data_dir / "train.txt"),
                                         "val": str(data_dir / "val.txt"), "names": names}, allow_unicode=True),
                         encoding="utf-8")

    # Chặn mọi lượt tải ngầm của ultralytics lúc train: AMP check (tải model mẫu) và font Arial cho biểu đồ (plots=False
    # nên không cần). RTX 5050 chạy FP16 tốt (đã kiểm ở P0).
    import ultralytics.data.utils as _du
    import ultralytics.engine.trainer as _tr
    _tr.check_amp = lambda *_a, **_k: True
    _du.check_font = lambda *_a, **_k: None
    os.environ["ALPR_TRAIN_DEGRADE"] = str(a.degrade)
    global _DEGRADE
    _DEGRADE = a.degrade

    import torch
    project = ROOT / "runs" / "train_yolo"
    last = project / name / "weights" / "last.pt"
    if a.resume:
        if not last.is_file():
            print(f"Không có {last} để train tiếp", file=sys.stderr)
            return 2
        # train tiếp đúng các tham số đã lưu trong last.pt (epochs, lr...); vá dataset/degrade ở trên vẫn có hiệu lực
        print(f"Train tiếp từ {last}", flush=True)
        res = YOLO(str(last)).train(resume=True)
    else:
        res = None
    if res is None:
        res = model.train(data=str(yaml_path), epochs=a.epochs, imgsz=imgsz, batch=batch, workers=a.workers,
                          device=0 if torch.cuda.is_available() else "cpu", freeze=a.freeze, lr0=a.lr0, lrf=0.1,
                          cos_lr=True, warmup_epochs=1, optimizer="AdamW", mosaic=1.0,
                          close_mosaic=max(1, a.epochs // 5), hsv_h=0.015, hsv_s=0.5, hsv_v=0.5, degrees=0.0,
                          translate=0.1, scale=0.5, fliplr=0.5, mixup=0.0, plots=False, project=str(project), name=name,
                          exist_ok=True, patience=15, seed=0, deterministic=False, verbose=False)
    best = project / name / "weights" / "best.pt"
    if not best.is_file():
        print("Không thấy best.pt", file=sys.stderr)
        return 1
    dst = ROOT / "data" / "models" / f"{name}_candidate.pt"
    shutil.copy2(best, dst)
    m = getattr(res, "results_dict", {}) or {}
    print(f"Xong · best → {dst.relative_to(ROOT)} · val mAP50 {m.get('metrics/mAP50(B)', float('nan')):.3f} "
          f"mAP50-95 {m.get('metrics/mAP50-95(B)', float('nan')):.3f} · P {m.get('metrics/precision(B)', float('nan')):.3f} "
          f"R {m.get('metrics/recall(B)', float('nan')):.3f}")
    print("So với model cũ: tools/compare_models.py")
    return 0


if __name__ == "__main__":
    sys.exit(main())
