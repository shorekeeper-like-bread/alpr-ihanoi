"""eval_ocr.py — Đo độ chính xác ĐỌC BIỂN (đúng PlateReader của hệ thống: Enhancer + OCR + chuẩn hoá định dạng VN)
trên bộ crop biển CÓ NHÃN CHỮ (vd Kaggle topkek69/vietnamese-license-plate-ocr: Name,Label,Type).

Trả lời: (1) OCR hiện tại đọc đúng bao nhiêu khi biển to / nhỏ cỡ camera iHanoi (thu nhỏ về --sizes px + nén JPEG);
(2) cổng an toàn (detector.min_plate_h_px, ocr.min_two_line_h_px) chặn được bao nhiêu lần đọc SAI và bỏ lỡ bao nhiêu lần
đọc ĐÚNG. Điều quan trọng cho báo động: trong các lần đọc "hợp lệ" (đúng định dạng biển) có bao nhiêu % là đúng thật.

    .venv\\Scripts\\python.exe -I tools\\eval_ocr.py --csv ..\\datasets_ext\\kaggle\\topkek69_vn_plate_ocr\\data\\labels\\crop_labels.csv --images ..\\datasets_ext\\kaggle\\topkek69_vn_plate_ocr\\data\\cropped --per-type 300

Chỉ in số đếm — KHÔNG in chuỗi biển nào.
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import re
import sys
import time
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import cv2  # noqa: E402
import numpy as np  # noqa: E402


def norm(s: str) -> str:
    return re.sub(r"[^0-9A-Z]", "", (s or "").upper())


def shrink(img: np.ndarray, h: int, rng: random.Random) -> np.ndarray:
    """Thu crop về cao h px (giữ tỉ lệ) + nén JPEG như luồng video camera."""
    H, W = img.shape[:2]
    if h >= H:
        return img
    w = max(4, round(W * h / H))
    small = cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, rng.randint(35, 70)])
    return cv2.imdecode(buf, cv2.IMREAD_COLOR) if ok else small


def gated(h: int, two_line: bool, min_h: int, min_h2: int) -> bool:
    """Cổng của PlateReader: quá thấp → không đọc (biển 2 dòng cần cao hơn)."""
    return h < min_h or (two_line and h < min_h2)


def summarize(rows: list[dict], min_h: int, min_h2: int) -> dict:
    n = len(rows)
    valid = [r for r in rows if r["valid"]]
    ok_valid = sum(r["correct"] for r in valid)
    g_valid = [r for r in valid if not gated(r["h"], r["two_line"], min_h, min_h2)]
    ok_g = sum(r["correct"] for r in g_valid)
    return {"n": n,
            "valid": len(valid), "valid_correct": ok_valid,
            "precision_valid": round(ok_valid / len(valid), 3) if valid else None,
            "recall": round(ok_valid / n, 3) if n else None,
            "gated_valid": len(g_valid), "gated_correct": ok_g,
            "gated_precision": round(ok_g / len(g_valid), 3) if g_valid else None,
            "gated_recall": round(ok_g / n, 3) if n else None,
            "wrong_blocked_by_gate": len(valid) - ok_valid - (len(g_valid) - ok_g),
            "right_lost_to_gate": ok_valid - ok_g}


def main() -> int:
    from modules.logging_setup import ensure_utf8_stdio
    ensure_utf8_stdio()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--csv", required=True)
    ap.add_argument("--images", required=True)
    ap.add_argument("--per-type", type=int, default=300, help="số crop ngẫu nhiên mỗi Type (0 = tất cả)")
    ap.add_argument("--sizes", default="0,28,20,14", help="chiều cao mô phỏng (px); 0 = kích thước gốc")
    ap.add_argument("--config", default=str(ROOT / "config.yaml"))
    ap.add_argument("--backend", choices=["rapidocr", "crnn", "consensus"], help="đổi ocr.backend (mặc định như config)")
    ap.add_argument("--crnn-model", help="đổi ocr.crnn_model (vd data/models/plate_ocr_crnn_v2.onnx)")
    ap.add_argument("--names", help="chỉ chấm các ảnh có tên trong file này (vd data/models/plate_ocr_crnn.val_names.txt)")
    ap.add_argument("--out", help="ghi kết quả JSON")
    a = ap.parse_args()

    from modules.config import load_config
    from modules.enhancer import Enhancer, line_layout
    from modules.ocr_engine import PlateReader, create_backend
    cfg = load_config(a.config)
    if a.backend:
        cfg.ocr = cfg.ocr.model_copy(update={"backend": a.backend})
    if a.crnn_model:
        cfg.ocr = cfg.ocr.model_copy(update={"crnn_model": a.crnn_model})
    e = cfg.enhancer
    # đọc KHÔNG cổng để đo cả phần bị cổng chặn; cổng áp lại khi tổng hợp (summarize)
    reader = PlateReader(create_backend(cfg.ocr), Enhancer(e.upscale, e.variants, e.superres.enabled,
                                                           ROOT / e.superres.model), 0, cfg.ocr.two_line_aspect_max,
                         min_two_line_h_px=0)
    min_h, min_h2 = cfg.detector.min_plate_h_px, cfg.ocr.min_two_line_h_px
    rng = random.Random(0)
    rows = list(csv.DictReader(open(a.csv, encoding="utf-8")))
    if a.names:
        keep = set(Path(a.names).read_text(encoding="utf-8").split())
        rows = [r for r in rows if r["Name"] in keep]
    print(f"OCR backend: {cfg.ocr.backend} · {len(rows)} crop có nhãn", flush=True)
    by_type: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        by_type[r.get("Type", "0")].append(r)
    sample = []
    for t, rs in sorted(by_type.items()):
        rng.shuffle(rs)
        sample += rs[: a.per_type] if a.per_type else rs
    sizes = [int(s) for s in a.sizes.split(",")]
    res: dict[str, list[dict]] = defaultdict(list)
    t0 = time.perf_counter()
    bs = cfg.ocr.batch_size
    for size in sizes:
        crops, meta = [], []
        for r in sample:
            img = cv2.imdecode(np.fromfile(str(Path(a.images) / r["Name"]), np.uint8), cv2.IMREAD_COLOR)
            if img is None:
                continue
            c = shrink(img, size, rng) if size else img
            crops.append(c)
            meta.append((r, c.shape[0], line_layout(c, cfg.ocr.two_line_aspect_max) == "two"))
        for i in range(0, len(crops), bs):
            reads = reader.read_many(crops[i:i + bs])
            for (r, h, two), rd in zip(meta[i:i + bs], reads):
                two = rd.two_line if rd is not None else two      # cách đọc (1/2 dòng) bộ đọc thực sự chọn
                row = {"type": r.get("Type", "0"), "h": h, "two_line": two,
                       "valid": bool(rd is not None and rd.valid),
                       "correct": bool(rd is not None and rd.valid and norm(rd.text) == norm(r["Label"])),
                       "conf": float(rd.conf) if rd is not None else 0.0}
                res[f"{size or 'goc'}|{row['type']}"].append(row)
                res[f"{size or 'goc'}|all"].append(row)
                res[f"{size or 'goc'}|{'2dong' if two else '1dong'}"].append(row)
        print(f"  cỡ {size or 'gốc'}: {len(crops)} crop · {time.perf_counter() - t0:.0f}s", flush=True)
    out = {k: summarize(v, min_h, min_h2) for k, v in sorted(res.items())}
    print(f"Cổng hiện tại: min_plate_h_px={min_h}, min_two_line_h_px={min_h2}")
    print(f"{'cỡ|nhóm':14s} {'n':>5s} {'hợp lệ':>6s} {'đúng':>5s} {'P(hl)':>6s} {'R':>6s} │ {'cổng: hl':>8s} {'đúng':>5s} "
          f"{'P':>6s} {'R':>6s} {'sai bị chặn':>11s} {'đúng mất':>8s}")
    for k, s in out.items():
        f = lambda v: "-" if v is None else f"{v:.3f}"  # noqa: E731
        print(f"{k:14s} {s['n']:5d} {s['valid']:6d} {s['valid_correct']:5d} {f(s['precision_valid']):>6s} "
              f"{f(s['recall']):>6s} │ {s['gated_valid']:8d} {s['gated_correct']:5d} {f(s['gated_precision']):>6s} "
              f"{f(s['gated_recall']):>6s} {s['wrong_blocked_by_gate']:11d} {s['right_lost_to_gate']:8d}")
    print("Theo ngưỡng độ tin cậy (lần đọc hợp lệ có conf ≥ t; P = đúng/hợp lệ, R = đúng/tổng):")
    curves = {}
    for k in sorted(res):
        if not k.endswith("|all"):
            continue
        rows = res[k]
        cells = []
        for t in CONF_STEPS:
            pc = pr_at(rows, t)
            curves.setdefault(k, {})[str(t)] = pc
            cells.append(f"t{t:.2f}: P {pc['P'] if pc['P'] is not None else '-':>5} R {pc['R']:.3f}")
        print(f"  {k:10s} " + " · ".join(cells))
    if a.out:
        Path(a.out).write_text(json.dumps({"summary": out, "conf_curves": curves}, ensure_ascii=False, indent=1),
                               encoding="utf-8")
    return 0


CONF_STEPS = (0.0, 0.5, 0.7, 0.8, 0.9, 0.95)


def pr_at(rows: list[dict], t: float) -> dict:
    """Độ đúng / độ phủ khi chỉ nhận lần đọc hợp lệ có conf ≥ t."""
    kept = [r for r in rows if r["valid"] and r.get("conf", 1.0) >= t]
    ok = sum(r["correct"] for r in kept)
    return {"kept": len(kept), "correct": ok, "P": round(ok / len(kept), 3) if kept else None,
            "R": round(ok / len(rows), 3) if rows else 0.0}


if __name__ == "__main__":
    sys.exit(main())
