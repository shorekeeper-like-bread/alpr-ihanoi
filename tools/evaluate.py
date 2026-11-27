"""evaluate.py — DoD P4: độ chính xác OCR biển số (exact-match + char accuracy) THEO TỪNG BIẾN THỂ (Mục 9).

Nguồn dữ liệu:
  --labels data/samples/labels.csv   CSV (filename,plate): ảnh CROP BIỂN thật + biển đúng (có dấu cũng được, sẽ chuẩn hoá).
                                      Đường dẫn ảnh tương đối theo thư mục chứa CSV. (Đây là dữ liệu cá nhân — chỉ dùng
                                      ảnh bạn có quyền dùng, xoá khi xong; xem Mục 12.)
  --synthetic N                      N biển GIẢ sinh trong RAM (tools/synth_plates.py) ở nhiều chiều cao — chỉ để so sánh
                                      tương đối, không thay được ảnh thật.
Mặc định: dùng labels.csv nếu có, không thì --synthetic 300.

Mỗi biến thể (raw/clahe/sharp/bin) chạy RIÊNG, cộng thêm "combined" = các biến thể trong config (đúng cách pipeline
chạy thật: OCR mọi biến thể, giữ kết quả hợp lệ tin cậy nhất). In thêm theo nhóm chiều cao biển (px).
Kết quả lưu logs/evaluate_YYYYmmdd_HHMMSS.json (chỉ số liệu tổng hợp, không có chuỗi biển).

    .venv\\Scripts\\python.exe tools\\evaluate.py
    .venv\\Scripts\\python.exe tools\\evaluate.py --synthetic 500 --severity 1.2
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from modules.config import load_config  # noqa: E402
from modules.logging_setup import ensure_utf8_stdio  # noqa: E402
from modules.plate_format import clean  # noqa: E402


def char_acc(pred: str, gt: str) -> float:
    from rapidfuzz.distance import Levenshtein
    if not gt:
        return 0.0
    return max(0.0, 1.0 - Levenshtein.distance(pred or "", gt) / len(gt))


def h_bucket(h: int) -> str:
    for lo, hi in ((0, 12), (12, 16), (16, 20), (20, 28), (28, 40), (40, 10**6)):
        if lo <= h < hi:
            return f"{lo}-{hi - 1}px" if hi < 10**6 else f"≥{lo}px"
    return "?"


def load_labels(path: Path):
    from modules.sources.replay_source import imread_unicode
    out = []
    with open(path, encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            img = imread_unicode(path.parent / row["filename"])
            if img is None:
                print(f"  bỏ qua (không đọc được ảnh): {row['filename']}", file=sys.stderr)
                continue
            out.append((img, clean(row["plate"]), None, img.shape[0]))
    return out


def evaluate(reader, data, batch: int = 32) -> dict:
    tot = defaultdict(float)
    by_h = defaultdict(lambda: defaultdict(float))
    t0 = time.perf_counter()
    for i in range(0, len(data), batch):
        chunk = data[i:i + batch]
        reads = reader.read_many([d[0] for d in chunk])
        for (img, gt, two, h), r in zip(chunk, reads):
            pred = r.text if (r is not None and r.valid) else ""
            em = float(pred == gt)
            ca = char_acc(pred, gt)
            for d in (tot, by_h[h_bucket(h)]):
                d["n"] += 1
                d["exact"] += em
                d["char"] += ca
                d["valid"] += float(bool(pred))
                d["skipped_small"] += float(r is None)
    ms = (time.perf_counter() - t0) * 1000 / max(1, len(data))

    def fin(d):
        n = max(1.0, d["n"])
        return {"n": int(d["n"]), "exact": round(d["exact"] / n, 4), "char": round(d["char"] / n, 4),
                "valid_rate": round(d["valid"] / n, 4), "skipped_small": int(d["skipped_small"])}
    return {"overall": fin(tot), "by_height": {k: fin(v) for k, v in sorted(by_h.items())}, "ms_per_crop": round(ms, 2),
            "variant_wins": dict(reader.stats.variant_wins)}


def main() -> int:
    ensure_utf8_stdio()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--labels", default=str(ROOT / "data" / "samples" / "labels.csv"))
    ap.add_argument("--synthetic", type=int, default=0)
    ap.add_argument("--severity", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--variants", default="raw,clahe,sharp,bin", help="các biến thể đo riêng lẻ")
    ap.add_argument("--config", default=str(ROOT / "config.yaml"))
    a = ap.parse_args()
    cfg = load_config(a.config)

    lab = Path(a.labels)
    if a.synthetic == 0 and lab.is_file():
        data, src = load_labels(lab), f"labels.csv thật ({lab})"
    else:
        from tools.synth_plates import make_dataset
        n = a.synthetic or 300
        data, src = make_dataset(n, seed=a.seed, severity=a.severity), f"{n} biển GIẢ (severity {a.severity})"
    if not data:
        print("Không có dữ liệu để đánh giá", file=sys.stderr)
        return 2

    from modules.enhancer import Enhancer
    from modules.ocr_engine import PlateReader, create_backend
    backend = create_backend(cfg.ocr)
    e = cfg.enhancer
    runs = [(v, (v,)) for v in a.variants.split(",") if v]
    runs.append(("combined(" + "+".join(e.variants) + ")", tuple(e.variants)))
    results = {}
    print(f"Dữ liệu: {src} · {len(data)} biển · backend {backend.name} · upscale ×{e.upscale}")
    for name, vs in runs:
        rd = PlateReader(backend, Enhancer(e.upscale, vs, e.superres.enabled, ROOT / e.superres.model),
                         cfg.detector.min_plate_h_px, cfg.ocr.two_line_aspect_max)
        results[name] = evaluate(rd, data)

    heights = sorted({k for r in results.values() for k in r["by_height"]})
    hdr = f"{'biến thể':<26}{'exact':>8}{'char':>8}{'hợp lệ':>8}{'ms/biển':>9}   " + "  ".join(f"{h:>9}" for h in heights)
    print("\n" + hdr + "\n" + "-" * len(hdr))
    for name, r in results.items():
        o = r["overall"]
        cells = "  ".join(f"{r['by_height'].get(h, {}).get('exact', float('nan')):>9.2%}" for h in heights)
        print(f"{name:<26}{o['exact']:>8.2%}{o['char']:>8.2%}{o['valid_rate']:>8.2%}{r['ms_per_crop']:>9.1f}   {cells}")
    comb = [r for k, r in results.items() if k.startswith("combined")][0]
    print(f"\n(cột theo chiều cao = exact-match) · biến thể thắng trong combined: {comb['variant_wins']}")
    print(f"Crop cao < {cfg.detector.min_plate_h_px}px bị bỏ (không đoán): {comb['overall']['skipped_small']}")
    out = ROOT / "logs" / f"evaluate_{time.strftime('%Y%m%d_%H%M%S')}.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps({"source": src, "results": results}, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"Đã lưu {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
