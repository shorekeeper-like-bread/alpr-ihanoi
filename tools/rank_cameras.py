"""rank_cameras.py — Xếp hạng camera iHanoi theo KHẢ NĂNG ĐỌC BIỂN, từ khung hình thật đã thu (main.py --collect-train).

Đo 26/11: luồng video trong app iHanoi chỉ chi tiết cỡ ≤1080 px và nén mạnh → đa số camera biển chỉ cao 10–15 px
(OCR không đọc được). Biển đọc được chỉ có ở camera đặt GẦN/THẤP (xe to trong khung). Công cụ này đo cho từng camera:
  - số xe / khung, chiều cao box ô tô p90 (px) — tỉ lệ thuận với cỡ biển, đo được cả ban đêm
  - số biển model phát hiện, chiều cao biển lớn nhất, số lần OCR ra chuỗi ĐÚNG định dạng biển VN (chỉ đếm, không lưu chuỗi)
rồi chấm điểm và ghi data/camera_quality.json. phone_rotation.priority_file trỏ tới file này → vòng xoay ghé camera
điểm cao nhiều lần hơn trong mỗi vòng (vẫn đi đủ mọi camera).

    .venv\\Scripts\\python.exe tools\\rank_cameras.py                # toàn bộ debug_crops/train/images
    .venv\\Scripts\\python.exe tools\\rank_cameras.py --top 30
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from modules.logging_setup import ensure_utf8_stdio  # noqa: E402

NAME_RE = re.compile(r"^(.*)_(\d{8})_(\d{6})_\d{3}$")
# ước lượng chiều cao biển 1 dòng ô tô ≈ 7% chiều cao box ô tô (biển 11 cm / xe ~1.5 m kể cả phối cảnh nhìn từ trên)
PLATE_FRAC_OF_CAR = 0.07


def score_camera(s: dict) -> float:
    """Điểm 0..100: ưu tiên OCR hợp lệ thật > biển to đã phát hiện > ước lượng từ cỡ ô tô; nhân mật độ xe."""
    est = max(s.get("plate_h_max", 0), PLATE_FRAC_OF_CAR * s.get("car_h_p90", 0))
    size = min(1.0, max(0.0, (est - 10) / 14))          # 10px → 0, ≥24px → 1 (OCR biển 1 dòng ≥ 18–24px mới tốt)
    traffic = min(1.0, s.get("vehicles_per_frame", 0) / 4)
    ocr = min(1.0, s.get("ocr_valid", 0) / 3)
    return round(100 * (0.5 * size + 0.2 * traffic + 0.3 * ocr), 1)


def main() -> int:
    ensure_utf8_stdio()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--images", default=str(ROOT / "debug_crops/train/images"))
    ap.add_argument("--out", default=str(ROOT / "data/camera_quality.json"))
    ap.add_argument("--config", default=str(ROOT / "config.yaml"))
    ap.add_argument("--top", type=int, default=20)
    a = ap.parse_args()
    from modules.config import load_config
    from modules.detector import Detector
    from modules.enhancer import Enhancer
    from modules.ocr_engine import PlateReader, create_backend
    from modules.sources.base import Frame
    cfg = load_config(a.config)
    det = Detector(cfg.detector, cfg.gpu, ROOT)
    det.warmup()
    e = cfg.enhancer
    reader = PlateReader(create_backend(cfg.ocr), Enhancer(e.upscale, e.variants, e.superres.enabled,
                                                           ROOT / e.superres.model),
                         cfg.detector.min_plate_h_px, cfg.ocr.two_line_aspect_max,
                         min_two_line_h_px=cfg.ocr.min_two_line_h_px)
    files = sorted(Path(a.images).glob("*.jpg"))
    per: dict[str, dict] = {}
    t0 = time.perf_counter()
    for i, f in enumerate(files):
        m = NAME_RE.match(f.stem)
        if not m:
            continue
        cam = m.group(1)
        img = cv2.imread(str(f))
        if img is None:
            continue
        s = per.setdefault(cam, {"frames": 0, "day_frames": 0, "vehicles": 0, "car_h": [], "plate_det": 0,
                                 "plate_h": [], "ocr_valid": 0, "ocr_tried": 0})
        s["frames"] += 1
        day = 6 <= int(m.group(3)[:2]) < 18 and float(img.mean()) > 60
        s["day_frames"] += int(day)
        r = det.process(Frame(cam, img, time.time() + i, session=i + 1))
        s["vehicles"] += len(r.vehicles)
        crops = []
        for v in r.vehicles:
            if v.cls_name in ("car", "bus", "truck"):
                s["car_h"].append(v.box[3] - v.box[1])
            for p in v.plates:
                s["plate_det"] += 1
                s["plate_h"].append(p.box[3] - p.box[1])
                crops.append(p.crop)
        if crops:
            reads = reader.read_many(crops)
            s["ocr_tried"] += len(crops)
            s["ocr_valid"] += sum(1 for rd in reads if rd is not None and rd.valid)
        if (i + 1) % 200 == 0:
            print(f"  {i + 1}/{len(files)} · {(time.perf_counter() - t0) / (i + 1) * 1000:.0f} ms/khung")
    out = {}
    for cam, s in per.items():
        q = {"frames": s["frames"], "day_frames": s["day_frames"],
             "vehicles_per_frame": round(s["vehicles"] / max(1, s["frames"]), 2),
             "car_h_p90": int(np.percentile(s["car_h"], 90)) if s["car_h"] else 0,
             "plate_det": s["plate_det"], "plate_h_max": int(max(s["plate_h"])) if s["plate_h"] else 0,
             "ocr_tried": s["ocr_tried"], "ocr_valid": s["ocr_valid"]}
        q["score"] = score_camera(q)
        out[cam] = q
    ranked = sorted(out.items(), key=lambda kv: -kv[1]["score"])
    Path(a.out).write_text(json.dumps({"updated": time.strftime("%Y-%m-%d %H:%M"), "cameras": dict(ranked)},
                                      ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"{len(out)} camera · {len(files)} khung → {a.out}")
    print(f"{'camera':14s} {'điểm':>5s} {'khung':>5s} {'xe/k':>5s} {'ôtô p90':>7s} {'biển':>4s} {'biển max':>8s} {'OCR ok':>6s}")
    for cam, q in ranked[:a.top]:
        print(f"{cam:14s} {q['score']:5.1f} {q['frames']:5d} {q['vehicles_per_frame']:5.1f} {q['car_h_p90']:7d} "
              f"{q['plate_det']:4d} {q['plate_h_max']:8d} {q['ocr_valid']:6d}")
    tot = sum(q["ocr_valid"] for q in out.values())
    print(f"Tổng: biển phát hiện {sum(q['plate_det'] for q in out.values())} · OCR hợp lệ {tot}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
