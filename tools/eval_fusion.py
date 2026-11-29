"""eval_fusion.py — Trộn nhiều khung (modules/fusion.py) có giúp ĐỌC BIỂN không? Đo trên crop biển CÓ NHÃN CHỮ.

Mỗi biển → giả lập 1 "track" N khung như camera iHanoi: dịch lệch dưới 1,5 px + co giãn ±3% (xe chạy, khung
nhận diện rung), thu nhỏ về --sizes px, nhiễu + nén JPEG 35–70. So 3 cách, đúng như hệ thống chạy (PlateReader +
cổng chiều cao của config + bỏ phiếu vote() của aggregator):
  single : chỉ 1 khung (khung đầu)
  vote   : N khung đọc riêng rồi bỏ phiếu (hệ thống hiện tại)
  fail   : vote + ảnh trộn từ khung thứ min_frames trở đi khi khung đó đọc không ra (ocr.fusion.when=fail)
  always : vote + ảnh trộn ở mọi khung từ min_frames (when=always)
Chấm theo track: kết quả bầu ĐÚNG / SAI / không ra. Chỉ in số đếm — KHÔNG in chuỗi biển.

    .venv\\Scripts\\python.exe -I tools\\eval_fusion.py --csv ..\\datasets_ext\\kaggle\\topkek69_vn_plate_ocr\\data\\labels\\crop_labels.csv --images ..\\datasets_ext\\kaggle\\topkek69_vn_plate_ocr\\data\\cropped --names data\\models\\plate_ocr_crnn_v2.val_names.txt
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

METHODS = ("single", "vote", "fail", "always")


def norm(s: str) -> str:
    return re.sub(r"[^0-9A-Z]", "", (s or "").upper())


def make_track(img: np.ndarray, h: int, n: int, rng: random.Random, noise: float) -> list[np.ndarray]:
    """N khung của cùng 1 biển, cao h px."""
    H, W = img.shape[:2]
    k = H / h
    out = []
    for _ in range(n):
        s = 1 + rng.uniform(-0.03, 0.03)
        dx, dy = rng.uniform(-1.5, 1.5) * k, rng.uniform(-1.5, 1.5) * k
        m = cv2.getRotationMatrix2D((W / 2, H / 2), rng.uniform(-1.0, 1.0), s)
        m[:, 2] += (dx, dy)
        big = cv2.warpAffine(img, m, (W, H), borderMode=cv2.BORDER_REPLICATE)
        w = max(4, round(W / k))
        small = cv2.resize(big, (w, h), interpolation=cv2.INTER_AREA)
        if noise > 0:
            small = np.clip(small.astype(np.float32) + np.random.default_rng(rng.randrange(1 << 30))
                            .normal(0, noise, small.shape), 0, 255).astype(np.uint8)
        ok, buf = cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, rng.randint(35, 70)])
        out.append(cv2.imdecode(buf, cv2.IMREAD_COLOR) if ok else small)
    return out


def main() -> int:
    from modules.logging_setup import ensure_utf8_stdio
    ensure_utf8_stdio()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--csv", required=True)
    ap.add_argument("--images", required=True)
    ap.add_argument("--names", help="chỉ dùng ảnh có tên trong file này (bộ giữ riêng, OCR chưa thấy khi train)")
    ap.add_argument("--limit", type=int, default=400, help="số biển (0 = tất cả)")
    ap.add_argument("--sizes", default="28,20,16")
    ap.add_argument("--frames", type=int, default=5)
    ap.add_argument("--noise", type=float, default=8.0, help="nhiễu Gauss σ thêm trước khi nén JPEG")
    ap.add_argument("--config", default=str(ROOT / "config.yaml"))
    ap.add_argument("--out", help="ghi kết quả JSON")
    a = ap.parse_args()

    from modules.config import load_config
    from modules.enhancer import Enhancer
    from modules.fusion import fuse
    from modules.ocr_engine import PlateReader, create_backend
    from modules.watchdog import vote
    cfg = load_config(a.config)
    e, f = cfg.enhancer, cfg.ocr.fusion
    reader = PlateReader(create_backend(cfg.ocr, ROOT), Enhancer(e.upscale, e.variants, e.superres.enabled,
                                                                 ROOT / e.superres.model),
                         cfg.detector.min_plate_h_px, cfg.ocr.two_line_aspect_max,
                         min_two_line_h_px=cfg.ocr.min_two_line_h_px)
    rows = list(csv.DictReader(open(a.csv, encoding="utf-8")))
    if a.names:
        keep = set(Path(a.names).read_text(encoding="utf-8").split())
        rows = [r for r in rows if r["Name"] in keep]
    rng = random.Random(0)
    rng.shuffle(rows)
    if a.limit:
        rows = rows[: a.limit]
    print(f"OCR {cfg.ocr.backend} · {len(rows)} biển · {a.frames} khung/track · min_frames {f.min_frames}", flush=True)
    res: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    t0 = time.perf_counter()
    for size in [int(s) for s in a.sizes.split(",")]:
        for r in rows:
            img = cv2.imdecode(np.fromfile(str(Path(a.images) / r["Name"]), np.uint8), cv2.IMREAD_COLOR)
            if img is None:
                continue
            frames = make_track(img, size, a.frames, rng, a.noise)
            singles = reader.read_many(frames)
            fused_imgs, fused_at = [], []
            for i in range(f.min_frames - 1, len(frames)):
                fr = fuse(frames[: i + 1][-f.max_frames:], f.min_frames, f.min_corr, f.sharpen)
                if fr is not None:
                    fused_imgs.append(fr.image)
                    fused_at.append(i)
            fused = dict(zip(fused_at, reader.read_many(fused_imgs))) if fused_imgs else {}
            ok = lambda rd: rd is not None and rd.valid  # noqa: E731
            sv = [(rd.text, rd.conf) for rd in singles if ok(rd)]
            per = {"single": [(singles[0].text, singles[0].conf)] if ok(singles[0]) else [], "vote": sv,
                   "fail": sv + [(fused[i].text, fused[i].conf) for i in fused
                                 if ok(fused[i]) and not ok(singles[i])],
                   "always": sv + [(fused[i].text, fused[i].conf) for i in fused if ok(fused[i])]}
            label = norm(r["Label"])
            for m in METHODS:
                v = vote(per[m])
                k = "none" if v is None else ("right" if norm(v[0]) == label else "wrong")
                res[f"{size}|{m}"][k] += 1
            res[f"{size}|fused_ok"]["tried"] += len(fused)
            res[f"{size}|fused_ok"]["valid"] += sum(ok(x) for x in fused.values())
        print(f"  cỡ {size}px xong · {time.perf_counter() - t0:.0f}s", flush=True)
    print(f"{'cỡ|cách':12s} {'đúng':>5s} {'sai':>5s} {'không ra':>8s} {'đúng/tổng':>9s} {'đúng/có kết quả':>15s}")
    out = {}
    for k in sorted(res):
        d = res[k]
        if k.endswith("fused_ok"):
            print(f"{k:12s} ảnh trộn đọc hợp lệ {d['valid']}/{d['tried']}")
            out[k] = dict(d)
            continue
        n = d["right"] + d["wrong"] + d["none"]
        got = d["right"] + d["wrong"]
        print(f"{k:12s} {d['right']:5d} {d['wrong']:5d} {d['none']:8d} {d['right'] / n:9.3f} "
              f"{(d['right'] / got if got else 0):15.3f}")
        out[k] = dict(d)
    if a.out:
        Path(a.out).write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
