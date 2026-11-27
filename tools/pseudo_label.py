"""pseudo_label.py — Gán nhãn GIẢ cho khung hình camera thật (P7) bằng "thầy" mạnh hơn pipeline chạy thật.

Không có nhãn người gán → dùng chính model hiện có nhưng chạy KỸ HƠN nhiều lần (chậm, chỉ làm offline):
  Xe (YOLO11 COCO, lớp car/motorcycle/bus/truck), mỗi model thầy 3 lượt:
    1. ảnh gốc @1088 + TTA (lật + đa tỉ lệ của ultralytics)
    2. ảnh gốc phóng @1600
    3. chia 2×2 ô chồng lấn 20%, mỗi ô @1088 (≈ phóng 1.7×) — bắt xe máy nhỏ ở xa (kiểu SAHI)
  → gộp bằng Weighted Boxes Fusion; điểm = trung bình qua các lượt (đồng thuận).
  Điểm ≥ --keep → nhãn; --ignore ≤ điểm < --keep → vùng "không chắc" (ghi vào ignore/, lúc train tô xám để model
  không bị phạt oan nếu đó thật là xe).
  Biển (plate_det, 1 lớp) trên crop từng xe (nới 10% như pipeline), 3 lượt: gốc, CLAHE, TTA → gộp tương tự.

Đầu vào: debug_crops/train/images/*.jpg (main.py --collect-train). Đầu ra (cùng chỗ, janitor tự xoá sau 24h/500MB):
  debug_crops/train/labels/*.txt, debug_crops/train/ignore/*.txt
  debug_crops/train_plates/{images,labels,ignore}/  (crop xe + nhãn biển)
Ảnh đã có nhãn thì bỏ qua (chạy lại khi có thêm ảnh) — --force để gán lại hết.

    .venv\\Scripts\\python.exe tools\\pseudo_label.py
    .venv\\Scripts\\python.exe tools\\pseudo_label.py --preview 12 --preview-dir <thư mục tạm>   # vẽ nhãn để kiểm tra mắt
"""
from __future__ import annotations

import argparse
import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from modules.detector import (CLASS_NAMES, PERSON, PLATE_ASPECT, VEHICLE_CLASSES, VEHICLE_PAD, expand_box,  # noqa: E402
                              merge_riders, plate_fits_vehicle)
from modules.logging_setup import ensure_utf8_stdio  # noqa: E402
from modules.train_utils import tile_box_ok, tile_grid, weighted_boxes_fusion, yolo_line  # noqa: E402

VEH = list(VEHICLE_CLASSES) + [PERSON]     # person → gộp với xe máy / thành 'rider' (như pipeline)
COCO_NAMES = {PERSON: "person", **VEHICLE_CLASSES}
MIN_VEH_PX = 6
MIN_CROP_FOR_PLATE = 32          # xe thấp hơn → biển chắc chắn < 6px, không gán nhãn biển


def boxes_of(res, ox=0, oy=0, pass_id=0, keep=None):
    out = []
    if res.boxes is None or not len(res.boxes):
        return out
    for b, s, c in zip(res.boxes.xyxy.cpu().numpy(), res.boxes.conf.cpu().numpy(), res.boxes.cls.cpu().numpy()):
        box = (float(b[0]) + ox, float(b[1]) + oy, float(b[2]) + ox, float(b[3]) + oy)
        if keep is not None and not keep(box):
            continue
        out.append((*box, float(s), int(c), pass_id))
    return out


def vehicle_passes(model, img, device, conf=0.1) -> tuple[list, int]:
    h, w = img.shape[:2]
    kw = dict(classes=VEH, conf=conf, device=device, verbose=False)
    dets = boxes_of(model.predict(img, imgsz=1088, augment=True, **kw)[0], pass_id=0)
    dets += boxes_of(model.predict(img, imgsz=1600, **kw)[0], pass_id=1)
    tiles = tile_grid(w, h, 2, 2, 0.2)
    crops = [img[y1:y2, x1:x2] for x1, y1, x2, y2 in tiles]
    for t, r in zip(tiles, model.predict(crops, imgsz=1088, **kw)):
        dets += boxes_of(r, t[0], t[1], pass_id=2, keep=lambda b, t=t: tile_box_ok(b, t, w, h))
    return dets, 3


def clahe(img):
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    lab[..., 0] = cv2.createCLAHE(2.5, (4, 4)).apply(lab[..., 0])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)


def plate_passes(model, crop, device, conf=0.1) -> tuple[list, int]:
    kw = dict(conf=conf, device=device, verbose=False, imgsz=640)
    dets = boxes_of(model.predict(crop, **kw)[0], pass_id=0)
    dets += boxes_of(model.predict(clahe(crop), **kw)[0], pass_id=1)
    dets += boxes_of(model.predict(crop, augment=True, **kw)[0], pass_id=2)
    return dets, 3


def plate_ok(b) -> bool:
    bw, bh = b[2] - b[0], b[3] - b[1]
    return bh >= 6 and bw > 0 and PLATE_ASPECT[0] <= bw / bh <= PLATE_ASPECT[1]


def main() -> int:
    ensure_utf8_stdio()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--images", default=str(ROOT / "debug_crops/train/images"))
    ap.add_argument("--plates-out", default=str(ROOT / "debug_crops/train_plates"))
    ap.add_argument("--teacher", default="data/models/yolo11n.pt", help="model xe thầy (.pt), nhiều model: phẩy")
    ap.add_argument("--plate-teacher", default="data/models/plate_det.pt")
    ap.add_argument("--keep", type=float, default=0.22, help="điểm gộp tối thiểu để thành nhãn xe (0.22: kiểm mắt 26/11)")
    ap.add_argument("--ignore", type=float, default=0.12, help="điểm gộp từ mức này tới --keep → vùng không chắc")
    ap.add_argument("--plate-keep", type=float, default=0.30)
    ap.add_argument("--plate-ignore", type=float, default=0.10)
    ap.add_argument("--neg-ratio", type=float, default=0.25, help="tỉ lệ crop xe KHÔNG biển giữ làm ảnh nền")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--preview", type=int, default=0)
    ap.add_argument("--preview-dir")
    a = ap.parse_args()

    from modules.yolo_env import YOLO
    import torch
    device = 0 if torch.cuda.is_available() else "cpu"
    teachers = [YOLO(str(ROOT / t.strip())) for t in a.teacher.split(",") if t.strip()]
    plate_t = YOLO(str(ROOT / a.plate_teacher)) if a.plate_teacher else None

    img_dir = Path(a.images)
    lab_dir, ign_dir = img_dir.parent / "labels", img_dir.parent / "ignore"
    pdir = Path(a.plates_out)
    for d in (lab_dir, ign_dir, pdir / "images", pdir / "labels", pdir / "ignore"):
        d.mkdir(parents=True, exist_ok=True)
    files = sorted(img_dir.glob("*.jpg"))
    todo = [f for f in files if a.force or not (lab_dir / (f.stem + ".txt")).exists()]
    if a.limit:
        todo = todo[:a.limit]
    print(f"Ảnh: {len(files)} · cần gán: {len(todo)} · thầy xe: {a.teacher} · thầy biển: {a.plate_teacher}")
    rng = random.Random(0)
    st = {"veh": 0, "veh_ignore": 0, "plates": 0, "plate_ignore": 0, "plate_crops": 0, "neg_crops": 0,
          "cls": {}}
    previews = []
    t0 = time.perf_counter()
    for k, f in enumerate(todo):
        img = cv2.imread(str(f))
        if img is None:
            continue
        h, w = img.shape[:2]
        dets, n = [], 0
        for i, m in enumerate(teachers):
            d, np_ = vehicle_passes(m, img, device)
            dets += [(*x[:6], x[6] + n) for x in d]
            n += np_
        fused = [b for b in weighted_boxes_fusion(dets, n, 0.55) if b[4] >= a.ignore]
        # Nhãn TRAIN giữ ngữ nghĩa COCO (person / motorcycle / car / bus / truck — CHƯA gộp người lái): pipeline gộp người
        # lái + xe máy lúc chạy (detector.merge_riders). Train trên box đã gộp + kéo dài rồi pipeline gộp/kéo thêm lần nữa
        # → box méo, recall tụt 0.51 → 0.42 (đo 26/11 06:30).
        keep = [b for b in fused if b[4] >= a.keep and b[2] - b[0] >= MIN_VEH_PX and b[3] - b[1] >= MIN_VEH_PX]
        unsure = [b for b in fused if b[4] < a.keep]
        (lab_dir / (f.stem + ".txt")).write_text("\n".join(yolo_line(b[5], b[:4], w, h) for b in keep),
                                                 encoding="utf-8")
        (ign_dir / (f.stem + ".txt")).write_text("\n".join(yolo_line(0, b[:4], w, h) for b in unsure),
                                                 encoding="utf-8")
        st["veh"] += len(keep)
        st["veh_ignore"] += len(unsure)
        for b in keep:
            st["cls"][COCO_NAMES[b[5]]] = st["cls"].get(COCO_NAMES[b[5]], 0) + 1
        # crop xe cho tầng biển: box SAU khi gộp người lái — đúng như pipeline cắt crop lúc chạy
        merged = merge_riders(np.array([b[:6] for b in keep], np.float32).reshape(-1, 6), w, h)
        merged = [tuple(float(v) for v in r[:5]) + (int(r[5]),) for r in merged]
        plates_drawn = []
        if plate_t is not None:
            for j, b in enumerate(merged):
                x1, y1, x2, y2 = expand_box(tuple(int(round(v)) for v in b[:4]), VEHICLE_PAD, w, h)
                if y2 - y1 < MIN_CROP_FOR_PLATE or x2 - x1 < 16:
                    continue
                crop = img[y1:y2, x1:x2]
                pd, pn = plate_passes(plate_t, crop, device)
                pf = weighted_boxes_fusion(pd, pn, 0.5)
                vb = (b[0] - x1, b[1] - y1, b[2] - x1, b[3] - y1)        # box xe trong toạ độ crop
                good = lambda p: plate_ok(p) and plate_fits_vehicle(p, vb)  # noqa: E731
                pk = [p for p in pf if p[4] >= a.plate_keep and good(p)]
                pu = [p for p in pf if a.plate_ignore <= p[4] < a.plate_keep or (p[4] >= a.plate_keep and not good(p))]
                ch, cw = crop.shape[:2]
                if not pk:
                    if pu or rng.random() >= a.neg_ratio:
                        continue                         # không chắc / bỏ bớt ảnh nền
                    st["neg_crops"] += 1
                name = f"{f.stem}_v{j}"
                cv2.imwrite(str(pdir / "images" / f"{name}.jpg"), crop, [cv2.IMWRITE_JPEG_QUALITY, 95])
                (pdir / "labels" / f"{name}.txt").write_text("\n".join(yolo_line(0, p[:4], cw, ch) for p in pk),
                                                             encoding="utf-8")
                (pdir / "ignore" / f"{name}.txt").write_text("\n".join(yolo_line(0, p[:4], cw, ch) for p in pu),
                                                             encoding="utf-8")
                st["plate_crops"] += 1
                st["plates"] += len(pk)
                st["plate_ignore"] += len(pu)
                plates_drawn += [(p[0] + x1, p[1] + y1, p[2] + x1, p[3] + y1, p[4]) for p in pk]
        if a.preview and len(previews) < a.preview and merged:
            previews.append((f, merged, unsure, plates_drawn))
        if (k + 1) % 50 == 0:
            el = time.perf_counter() - t0
            print(f"  {k + 1}/{len(todo)} · {el / (k + 1) * 1000:.0f} ms/ảnh · xe {st['veh']} · biển {st['plates']}")
    el = time.perf_counter() - t0
    print(f"Xong {len(todo)} ảnh trong {el:.0f}s · nhãn xe {st['veh']} (không chắc {st['veh_ignore']}) · lớp {st['cls']}")
    print(f"Biển: {st['plate_crops']} crop xe ({st['neg_crops']} ảnh nền) · nhãn biển {st['plates']} "
          f"(không chắc {st['plate_ignore']})")
    if a.preview and a.preview_dir:
        out = Path(a.preview_dir)
        out.mkdir(parents=True, exist_ok=True)
        for f, keep, unsure, plates in previews:
            im = cv2.imread(str(f))
            for b in unsure:
                cv2.rectangle(im, (int(b[0]), int(b[1])), (int(b[2]), int(b[3])), (0, 200, 255), 1)
            for b in keep:
                cv2.rectangle(im, (int(b[0]), int(b[1])), (int(b[2]), int(b[3])), (0, 255, 0), 2)
                cv2.putText(im, f"{CLASS_NAMES[b[5]][:4]} {b[4]:.2f}", (int(b[0]), int(b[1]) - 3),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 0), 1, cv2.LINE_AA)
            for p in plates:
                cv2.rectangle(im, (int(p[0]), int(p[1])), (int(p[2]), int(p[3])), (255, 0, 255), 2)
            cv2.imwrite(str(out / f"pl_{f.stem}.jpg"), im, [cv2.IMWRITE_JPEG_QUALITY, 85])
        print(f"Ảnh kiểm tra: {out} ({len(previews)} ảnh — chứa biển số, xoá sau khi xem)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
