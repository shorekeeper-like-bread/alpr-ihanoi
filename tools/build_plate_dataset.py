"""build_plate_dataset.py — Gộp dataset biển số NGOÀI (YOLO, vd Kaggle) thành tập train cho tầng BIỂN của hệ thống.

Vì sao: model biển hiện tại (plate_det.pt) train trên ảnh chụp GẦN; trên camera iHanoi biển chỉ cao 10–22 px trong khung
1080x704, tầng biển nhận crop XE được letterbox phóng lên 640 → biển to ra nhưng nhoè, mất nét, khối nén JPEG.
Công cụ này thêm cho mỗi ảnh một bản "camera xa" (_lr): thu nhỏ ảnh sao cho biển cao 10–28 px, nén JPEG như luồng
video, rồi phóng lại kích thước cũ (nhãn chuẩn hoá giữ nguyên) — đúng cách ảnh biển iHanoi đi vào model.

    # 1) giải nén an toàn (chặn đường dẫn thoát ra ngoài thư mục đích)
    .venv\\Scripts\\python.exe -I tools\\build_plate_dataset.py extract ..\\datasets_ext\\kaggle\\X\\archive.zip ..\\datasets_ext\\kaggle\\X\\data
    # 2) gộp + tạo bản camera xa → images/ labels/ train.txt val.txt val_lr.txt data_plate.yaml stats.json
    .venv\\Scripts\\python.exe -I tools\\build_plate_dataset.py build --src ..\\datasets_ext\\kaggle\\A\\data ..\\datasets_ext\\kaggle\\B\\data --out ..\\datasets_ext\\plate_train

- Nhãn YOLO 5 cột (box) hoặc đa giác (class x1 y1 x2 y2 ...) → box bao; MỌI lớp → 0 (license_plate).
- Tách train/val theo split SẴN CÓ của nguồn (thư mục val/valid/test → val) để không rò rỉ ảnh gần trùng.
- Ảnh > max_side bị thu nhỏ (tầng biển chạy 640). Ảnh lỗi / không có nhãn / nhãn hỏng → bỏ, có đếm.
- KHÔNG đặt đầu ra trong debug_crops/ (janitor xoá khi > 500MB/24h). Ảnh có biển thật: chỉ để trên máy này.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

IMG_EXT = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
VAL_DIRS = {"val", "valid", "validation", "test"}


def safe_extract(zip_path: str | Path, dest: str | Path) -> int:
    """Giải nén từng file, bỏ mục nào có đường dẫn tuyệt đối / '..' / symlink → không ghi ra ngoài dest."""
    dest = Path(dest).resolve()
    dest.mkdir(parents=True, exist_ok=True)
    n = 0
    with zipfile.ZipFile(zip_path) as z:
        for info in z.infolist():
            name = info.filename.replace("\\", "/")
            if info.is_dir() or not name or name.startswith("/") or ".." in Path(name).parts:
                continue
            if (info.external_attr >> 16) & 0o170000 == 0o120000:        # symlink
                continue
            target = (dest / name).resolve()
            if dest not in target.parents:
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            with z.open(info) as src, open(target, "wb") as out:
                while chunk := src.read(1 << 20):
                    out.write(chunk)
            n += 1
    return n


def label_path_for(img: Path) -> Path | None:
    """…/images/…/x.jpg → …/labels/…/x.txt (thư mục 'images' GẦN NHẤT phía trên ảnh)."""
    parts = list(img.parts)
    for i in range(len(parts) - 2, -1, -1):
        if parts[i].lower() == "images":
            return Path(*parts[:i], "labels", *parts[i + 1:-1], img.stem + ".txt")
    return None


def parse_label(text: str) -> list[tuple[float, float, float, float]] | None:
    """→ [(cx, cy, w, h)] chuẩn hoá 0..1 (mọi lớp). None = nhãn hỏng. Đa giác → box bao."""
    boxes = []
    for line in text.splitlines():
        v = line.split()
        if not v:
            continue
        try:
            nums = [float(x) for x in v[1:]]
        except ValueError:
            return None
        if len(nums) == 4:
            cx, cy, w, h = nums
        elif len(nums) >= 6 and len(nums) % 2 == 0:
            xs, ys = nums[0::2], nums[1::2]
            x1, x2, y1, y2 = min(xs), max(xs), min(ys), max(ys)
            cx, cy, w, h = (x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1
        else:
            return None
        if not (0 <= cx <= 1 and 0 <= cy <= 1 and 0 < w <= 1 and 0 < h <= 1):
            return None
        boxes.append((cx, cy, w, h))
    return boxes


def lowres(img: np.ndarray, plate_h_px: float, rng: np.random.Generator,
           target=(10.0, 28.0)) -> np.ndarray | None:
    """Bản 'camera xa': thu nhỏ để biển cao ~target px, nén JPEG, phóng lại kích thước cũ. None nếu biển đã nhỏ sẵn."""
    t = rng.uniform(*target)
    s = t / max(1.0, plate_h_px)
    if s >= 0.85:
        return None
    h, w = img.shape[:2]
    small = cv2.resize(img, (max(8, round(w * s)), max(8, round(h * s))), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, int(rng.integers(25, 65))])
    if ok:
        small = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR if rng.random() < 0.5 else cv2.INTER_CUBIC)


def yolo_text(boxes) -> str:
    return "".join(f"0 {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}\n" for cx, cy, w, h in boxes)


def build(srcs: list[Path], out: Path, max_side: int = 1280, seed: int = 0, val_frac: float = 0.1) -> dict:
    rng = np.random.default_rng(seed)
    rnd = random.Random(seed)
    (out / "images").mkdir(parents=True, exist_ok=True)
    (out / "labels").mkdir(parents=True, exist_ok=True)
    lists = {"train": [], "val": [], "val_lr": []}
    stats = {"sources": {}, "plate_h_px": [], "plate_h_lr_px": []}
    for si, src in enumerate(srcs):
        st = {"images": 0, "used": 0, "no_label": 0, "bad_label": 0, "unreadable": 0, "boxes": 0, "lowres": 0, "val": 0}
        imgs = sorted(p for p in src.rglob("*") if p.suffix.lower() in IMG_EXT)
        has_split = any(set(q.lower() for q in p.parts) & VAL_DIRS for p in imgs)
        tag = f"s{si}"
        for k, p in enumerate(imgs):
            st["images"] += 1
            lp = label_path_for(p)
            if lp is None or not lp.is_file():
                st["no_label"] += 1
                continue
            boxes = parse_label(lp.read_text(encoding="utf-8", errors="replace"))
            if boxes is None:
                st["bad_label"] += 1
                continue
            if not boxes:                                   # ảnh âm tính có chủ đích: giữ, không tạo bản xa
                pass
            img = cv2.imdecode(np.fromfile(str(p), np.uint8), cv2.IMREAD_COLOR)
            if img is None or min(img.shape[:2]) < 16:
                st["unreadable"] += 1
                continue
            h, w = img.shape[:2]
            if max(h, w) > max_side:
                f = max_side / max(h, w)
                img = cv2.resize(img, (round(w * f), round(h * f)), interpolation=cv2.INTER_AREA)
                h, w = img.shape[:2]
            is_val = (bool(set(q.lower() for q in p.parts) & VAL_DIRS) if has_split else rnd.random() < val_frac)
            split = "val" if is_val else "train"
            stem = f"{tag}_{k:06d}"
            cv2.imwrite(str(out / "images" / f"{stem}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 92])
            (out / "labels" / f"{stem}.txt").write_text(yolo_text(boxes), encoding="utf-8")
            lists[split].append(str(out / "images" / f"{stem}.jpg"))
            st["used"] += 1
            st["boxes"] += len(boxes)
            st["val"] += int(is_val)
            if boxes:
                ph = float(np.median([b[3] * h for b in boxes]))
                stats["plate_h_px"].append(ph)
                lr = lowres(img, ph, rng)
                if lr is not None:
                    cv2.imwrite(str(out / "images" / f"{stem}_lr.jpg"), lr, [cv2.IMWRITE_JPEG_QUALITY, 92])
                    (out / "labels" / f"{stem}_lr.txt").write_text(yolo_text(boxes), encoding="utf-8")
                    lists["val_lr" if is_val else "train"].append(str(out / "images" / f"{stem}_lr.jpg"))
                    st["lowres"] += 1
        stats["sources"][str(src)] = st
        print(f"{src}: {st}", flush=True)
    for k, v in lists.items():
        (out / f"{k}.txt").write_text("\n".join(v), encoding="utf-8")
    ph = np.array(stats.pop("plate_h_px") or [0.0])
    stats.pop("plate_h_lr_px")
    stats["plate_h_px_p10_p50_p90"] = [round(float(np.percentile(ph, q)), 1) for q in (10, 50, 90)]
    stats["counts"] = {k: len(v) for k, v in lists.items()}
    import yaml
    (out / "data_plate.yaml").write_text(yaml.safe_dump(
        {"path": str(out), "train": str(out / "train.txt"), "val": str(out / "val.txt"),
         "names": {0: "license_plate"}}, allow_unicode=True), encoding="utf-8")
    (out / "stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=1), encoding="utf-8")
    return stats


def main() -> int:
    from modules.logging_setup import ensure_utf8_stdio
    ensure_utf8_stdio()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("extract")
    e.add_argument("zip")
    e.add_argument("dest")
    b = sub.add_parser("build")
    b.add_argument("--src", nargs="+", required=True)
    b.add_argument("--out", required=True)
    b.add_argument("--max-side", type=int, default=1280)
    b.add_argument("--val-frac", type=float, default=0.1, help="nguồn KHÔNG có sẵn split: tỉ lệ ảnh val ngẫu nhiên")
    a = ap.parse_args()
    if a.cmd == "extract":
        print(f"Giải nén {safe_extract(a.zip, a.dest)} file → {a.dest}")
        return 0
    out = Path(a.out).resolve()
    if "debug_crops" in out.parts:
        print("Không đặt dataset trong debug_crops/ (janitor tự xoá)", file=sys.stderr)
        return 2
    st = build([Path(s) for s in a.src], out, a.max_side, val_frac=a.val_frac)
    print(json.dumps({k: v for k, v in st.items() if k != "sources"}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
