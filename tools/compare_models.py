"""compare_models.py — So model xe/biển cũ với bản fine-tune (P7) trên khung hình camera THẬT, đúng đường chạy của
pipeline (modules/detector.Detector: imgsz, gộp người lái, tracker, ngưỡng conf, lọc biển).

    .venv\\Scripts\\python.exe tools\\compare_models.py --vehicle data/models/vehicle_vn_candidate.pt
    .venv\\Scripts\\python.exe tools\\compare_models.py --plate data/models/plate_vn_candidate.pt --list debug_crops/train/val.txt

Ảnh: mặc định debug_crops/train/val.txt (camera KHÔNG có trong tập train). Nhãn tham chiếu = nhãn giả của "thầy"
(tools/pseudo_label.py, chạy đa tỉ lệ + chia ô + TTA) → recall/precision ở đây là "so với thầy", không phải sự thật
tuyệt đối; --viz-dir để vẽ box 2 model cạnh nhau và kiểm bằng mắt.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from modules.logging_setup import ensure_utf8_stdio  # noqa: E402
from modules.detector import PERSON, merge_riders  # noqa: E402
from modules.train_utils import match_counts, read_yolo  # noqa: E402


def run(det, images: list[Path]):
    from modules.sources.base import Frame
    out, ms = {}, []
    t_base = time.time()
    for i, p in enumerate(images):
        img = cv2.imread(str(p))
        if img is None:
            continue
        cam = p.stem.rsplit("_", 3)[0]
        t0 = time.perf_counter()
        # Ảnh train cách nhau ~6s (không liên tục) → mỗi ảnh 1 phiên tracker riêng (session mới = reset tracker; ByteTrack
        # kích hoạt track ngay ở frame đầu) → đo đúng khả năng PHÁT HIỆN, không bị track "chưa xác nhận" che mất.
        r = det.process(Frame(cam, img, t_base + i * 0.3, session=i + 1))
        ms.append((time.perf_counter() - t0) * 1000)
        out[p] = r
    return out, ms


def summarize(name, res, images, lab_dir: Path, riders: bool = True):
    tp = fp = fn = 0
    nv = npl = 0
    cls = {}
    heights = []
    for p in images:
        r = res.get(p)
        if r is None:
            continue
        img_h, img_w = 704, 1080
        im = cv2.imread(str(p), cv2.IMREAD_REDUCED_COLOR_8)
        if im is not None:
            img_h, img_w = im.shape[0] * 8, im.shape[1] * 8
        # nhãn thầy theo ngữ nghĩa COCO (person/xe chưa gộp) → gộp người lái y như pipeline rồi mới so
        raw = read_yolo(lab_dir / (p.stem + ".txt"), img_w, img_h)
        arr = np.array([[*b, 1.0, c] for c, b in raw], np.float32).reshape(-1, 6)
        gt = [tuple(r[:4]) for r in merge_riders(arr, img_w, img_h)] if riders else [tuple(r[:4]) for r in arr
                                                                                       if int(r[5]) != PERSON]
        pred = [(*v.box, v.conf) for v in r.vehicles]
        a, b, c = match_counts(pred, gt, 0.5)
        tp, fp, fn = tp + a, fp + b, fn + c
        nv += len(r.vehicles)
        for v in r.vehicles:
            cls[v.cls_name] = cls.get(v.cls_name, 0) + 1
            for pl in v.plates:
                npl += 1
                heights.append(pl.box[3] - pl.box[1])
    rec = tp / max(1, tp + fn)
    prec = tp / max(1, tp + fp)
    hs = f"{int(np.median(heights))}px" if heights else "-"
    print(f"  {name:10s} xe {nv:5d} {cls} · so với thầy: recall {rec:.3f} precision {prec:.3f} (TP {tp} FP {fp} FN {fn})"
          f" · biển {npl} (cao p50 {hs})")
    return dict(vehicles=nv, plates=npl, recall=rec, precision=prec, tp=tp, fp=fp, fn=fn)


def main() -> int:
    ensure_utf8_stdio()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--vehicle", help="model xe mới (.pt/.onnx)")
    ap.add_argument("--plate", help="model biển mới (.pt/.onnx)")
    ap.add_argument("--list", default=str(ROOT / "debug_crops/train/val.txt"), help="file danh sách ảnh hoặc thư mục")
    ap.add_argument("--labels", help="thư mục nhãn thầy (mặc định <ảnh>/../labels)")
    ap.add_argument("--config", default=str(ROOT / "config.yaml"))
    ap.add_argument("--vehicle-conf", type=float, help="ngưỡng xe cho bản mới (mặc định như config)")
    ap.add_argument("--riders", type=int, choices=[0, 1], help="bật/tắt gộp người lái cho bản mới (mặc định như config)")
    ap.add_argument("--tiles", type=int, help="detector.vehicle_tiles cho bản mới (0 = tắt, 2 = chia 2x2)")
    ap.add_argument("--viz-dir")
    ap.add_argument("--viz", type=int, default=8)
    a = ap.parse_args()
    from modules.config import load_config
    from modules.detector import Detector
    cfg = load_config(a.config)
    src = Path(a.list)
    images = sorted(src.glob("*.jpg")) if src.is_dir() else [Path(x) for x in src.read_text(encoding="utf-8").split()]
    images = [p for p in images if p.is_file()]
    if not images:
        print("Không có ảnh", file=sys.stderr)
        return 2
    lab_dir = Path(a.labels) if a.labels else images[0].parent.parent / "labels"
    images = [p for p in images if (lab_dir / (p.stem + ".txt")).is_file()]     # chỉ ảnh đã gán nhãn
    print(f"{len(images)} ảnh có nhãn · nhãn thầy: {lab_dir}")
    variants = [("cũ", cfg.detector)]
    upd = {}
    if a.vehicle:
        upd["vehicle_model"] = a.vehicle
    if a.plate:
        upd["plate_model"] = a.plate
    if a.vehicle_conf:
        upd["vehicle_conf"] = a.vehicle_conf
    if a.riders is not None:
        upd["riders"] = bool(a.riders)
    if a.tiles is not None:
        upd["vehicle_tiles"] = a.tiles
    if upd:
        variants.append(("mới", cfg.detector.model_copy(update=upd)))
    results = {}
    for name, dcfg in variants:
        det = Detector(dcfg, cfg.gpu, ROOT)
        det.warmup()
        res, ms = run(det, images)
        print(f"[{name}] xe={det.vehicle_path.name} biển={det.plate_path.name if det.plate_path else '-'} · "
              f"{np.median(ms):.1f} ms/khung p50")
        results[name] = (res, summarize(name, res, images, lab_dir, dcfg.riders))
    if a.viz_dir and len(results) == 2:
        out = Path(a.viz_dir)
        out.mkdir(parents=True, exist_ok=True)
        ranked = sorted(images, key=lambda p: -abs(len(results["mới"][0][p].vehicles) - len(results["cũ"][0][p].vehicles)))
        for p in ranked[:a.viz]:
            ims = []
            for name in ("cũ", "mới"):
                im = cv2.imread(str(p))
                for v in results[name][0][p].vehicles:
                    x1, y1, x2, y2 = v.box
                    cv2.rectangle(im, (x1, y1), (x2, y2), (0, 255, 0), 2)
                    cv2.putText(im, f"{v.cls_name[:4]} {v.conf:.2f}", (x1, y1 - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                                (0, 255, 0), 1, cv2.LINE_AA)
                    for pl in v.plates:
                        cv2.rectangle(im, pl.box[:2], pl.box[2:], (255, 0, 255), 2)
                cv2.putText(im, name, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 255), 2)
                ims.append(im)
            cv2.imwrite(str(out / f"cmp_{p.stem}.jpg"), np.hstack(ims), [cv2.IMWRITE_JPEG_QUALITY, 80])
        print(f"Ảnh so sánh: {out} (chứa biển số — xoá sau khi xem)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
