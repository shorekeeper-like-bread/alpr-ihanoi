"""train_plate_ocr.py — Train bộ đọc dòng chữ biển số VN (CRNN + CTC, modules/plate_crnn.py) rồi xuất ONNX.

Dữ liệu: bảng Name,Label[,Type] + thư mục ảnh crop biển (vd Kaggle topkek69: cropped/ = ảnh thật, generated/ = ảnh
tổng hợp). Nhãn "51F 12345": biển 2 dòng (w/h < two_line_aspect_max) → cắt đôi đúng như PlateReader (split_two_lines),
dòng trên = phần trước dấu cách, dòng dưới = phần sau; biển 1 dòng → cả chuỗi.
Tăng cường lúc train = đúng đường đi của ảnh thật trong hệ thống: thu nhỏ về 10–44 px + nén JPEG (luồng camera) →
Enhancer (deskew, phóng x3, raw/clahe/sharp ngẫu nhiên) → cắt dòng → lệch khung, xoay nhẹ, sáng/tối, mờ.
Val = 15% ảnh THẬT (cố định theo tên file, ghi ra val_names.txt) — không bao giờ train.

    .venv\\Scripts\\python.exe tools\\train_plate_ocr.py --real-csv ..\\datasets_ext\\kaggle\\topkek69_vn_plate_ocr\\data\\labels\\crop_labels.csv --real-dir ..\\datasets_ext\\kaggle\\topkek69_vn_plate_ocr\\data\\cropped --gen-csv ..\\datasets_ext\\kaggle\\topkek69_vn_plate_ocr\\data\\labels\\gen_labels.csv --gen-dir ..\\datasets_ext\\kaggle\\topkek69_vn_plate_ocr\\data\\generated

Ra: data/models/plate_ocr_crnn.onnx (+ .pt, .SOURCE.txt, val_names.txt). Không in chuỗi biển nào.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import math
import random
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from modules.enhancer import Enhancer, line_layout, split_two_lines  # noqa: E402
from modules.plate_crnn import CHARS, encode, greedy_decode, preprocess  # noqa: E402

TWO_LINE_ASPECT = 2.0


def norm(s: str) -> str:
    return re.sub(r"[^0-9A-Z]", "", (s or "").upper())


def is_val_name(name: str, frac: float = 0.15) -> bool:
    return int(hashlib.md5(name.encode("utf-8")).hexdigest()[:8], 16) / 0xFFFFFFFF < frac


def read_img(p: Path) -> np.ndarray | None:
    return cv2.imdecode(np.fromfile(str(p), np.uint8), cv2.IMREAD_COLOR)


def line_items(csv_path: Path, img_dir: Path, want_val: bool | None) -> list[tuple[str, bool, int, str]]:
    """→ [(đường dẫn ảnh, 2 dòng?, chỉ số dòng, chữ của dòng)]. want_val: True = chỉ val, False = bỏ val, None = tất cả."""
    out = []
    for r in csv.DictReader(open(csv_path, encoding="utf-8")):
        name, label = r["Name"], r["Label"]
        if want_val is not None and is_val_name(name) != want_val:
            continue
        p = img_dir / name
        img = read_img(p)
        if img is None or min(img.shape[:2]) < 6:
            continue
        two = line_layout(img, TWO_LINE_ASPECT, decisive=True) == "two"   # tỉ lệ + khe giữa 2 dòng (không chỉ w/h)
        parts = [norm(x) for x in label.split() if norm(x)]
        if two:
            if len(parts) != 2:
                continue
            out += [(str(p), True, 0, parts[0]), (str(p), True, 1, parts[1])]
        elif norm(label):
            out.append((str(p), False, 0, norm(label)))
    return out


def synth_items(n: int, seed: int = 10_000_000) -> list[tuple[str, bool, int, str]]:
    """n biển GIẢ (tools/synth_plates: chuỗi ngẫu nhiên đúng cấu trúc biển VN) → mục dòng "synth:<số>". Ảnh vẽ lại lúc
    nạp, mỗi epoch làm xấu khác nhau — chống HỌC THUỘC (v1: loss train 0.05 nhưng val dòng đúng chỉ 0.53)."""
    from tools.synth_plates import random_plate
    out = []
    for i in range(n):
        _, lines, two = random_plate(random.Random(seed + i))
        if two:
            out += [(f"synth:{seed + i}", True, 0, norm(lines[0])), (f"synth:{seed + i}", True, 1, norm(lines[1]))]
        else:
            out.append((f"synth:{seed + i}", False, 0, norm(lines[0])))
    return out


def render_synth(key: str, rng: random.Random) -> np.ndarray:
    from tools.synth_plates import degrade, random_plate, render
    prng = random.Random(int(key.split(":", 1)[1]))
    _, lines, two = random_plate(prng)
    img = render(lines, two, yellow=prng.random() < 0.15)
    return degrade(img, rng.randint(16 if two else 12, 64), rng, severity=rng.uniform(0.2, 1.2))


def shrink(img: np.ndarray, h: int, rng: random.Random) -> np.ndarray:
    H, W = img.shape[:2]
    if h >= H:
        return img
    small = cv2.resize(img, (max(4, round(W * h / H)), h), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, rng.randint(25, 75)])
    return cv2.imdecode(buf, cv2.IMREAD_COLOR) if ok else small


def jitter(img: np.ndarray, rng: random.Random) -> np.ndarray:
    h, w = img.shape[:2]
    if rng.random() < 0.6:                                     # lệch khung cắt (detector không khít)
        dx1, dx2 = (int(w * rng.uniform(-0.04, 0.06)) for _ in range(2))
        dy1, dy2 = (int(h * rng.uniform(-0.06, 0.10)) for _ in range(2))
        img = cv2.copyMakeBorder(img, max(0, -dy1), max(0, -dy2), max(0, -dx1), max(0, -dx2), cv2.BORDER_REPLICATE)
        H2, W2 = img.shape[:2]
        img = img[max(0, dy1):H2 - max(0, dy2), max(0, dx1):W2 - max(0, dx2)]
    if rng.random() < 0.4:                                     # xoay nhẹ
        h, w = img.shape[:2]
        M = cv2.getRotationMatrix2D((w / 2, h / 2), rng.uniform(-3, 3), 1.0)
        img = cv2.warpAffine(img, M, (w, h), borderMode=cv2.BORDER_REPLICATE)
    if rng.random() < 0.5:                                     # sáng / tương phản
        a, b = rng.uniform(0.6, 1.4), rng.uniform(-40, 40)
        img = np.clip(img.astype(np.float32) * a + b, 0, 255).astype(np.uint8)
    if rng.random() < 0.2:
        img = cv2.GaussianBlur(img, (3, 3), 0)
    return img


class LineDataset:
    def __init__(self, items, enhancer: Enhancer, train: bool, shrink_h: int = 0, seed: int = 0):
        self.items, self.train, self.shrink_h = items, train, shrink_h
        self._enh_args = (enhancer.upscale, enhancer.variants)
        self._enh: Enhancer | None = None          # cv2.CLAHE không pickle được → mỗi worker (spawn) tự tạo
        self.seed = seed
        self.epoch = 0

    @property
    def enh(self) -> Enhancer:
        if self._enh is None:
            self._enh = Enhancer(*self._enh_args)
        return self._enh

    def __getstate__(self):
        d = dict(self.__dict__)
        d["_enh"] = None
        return d

    def __len__(self):
        return len(self.items)

    def line_image(self, path: str, two: bool, li: int, rng: random.Random) -> np.ndarray:
        if path.startswith("synth:"):
            img = render_synth(path, rng)                       # đã thu nhỏ + làm xấu trong render_synth
        else:
            img = read_img(Path(path))
            if self.train and rng.random() < 0.75:
                img = shrink(img, rng.randint(10 if not two else 16, 48), rng)
            elif self.shrink_h:
                img = shrink(img, self.shrink_h, rng)
        vars_ = self.enh.variants_of(img)
        v = vars_[rng.choice(sorted(vars_))] if self.train else vars_.get("raw", next(iter(vars_.values())))
        if two:
            v = split_two_lines(v)[li]
        return jitter(v, rng) if self.train else v

    def __getitem__(self, i):
        import torch
        path, two, li, text = self.items[i]
        rng = random.Random((self.seed, self.epoch, i).__hash__()) if self.train else random.Random(i)
        x = preprocess(self.line_image(path, two, li, rng))
        return torch.from_numpy(x), torch.tensor(encode(text), dtype=torch.long), len(text)


def collate(batch):
    import torch
    xs, ys, ls = zip(*batch)
    return torch.stack(xs), torch.cat(ys), torch.tensor(ls, dtype=torch.long)


def evaluate(model, loader, device) -> tuple[float, float]:
    """(độ chính xác dòng, tỉ lệ ký tự sai) — giải mã tham lam."""
    import torch
    model.eval()
    ok = n = 0
    errs = chars = 0
    with torch.no_grad():
        for x, y, ls in loader:
            probs = model(x.to(device)).softmax(-1).cpu().numpy()
            pos = 0
            for p, L in zip(probs, ls.tolist()):
                gt = "".join(CHARS[k - 1] for k in y[pos:pos + L].tolist())
                pos += L
                pred, _ = greedy_decode(p)
                ok += pred == gt
                n += 1
                import difflib
                sm = difflib.SequenceMatcher(None, gt, pred)
                errs += max(len(gt), len(pred)) - sum(b.size for b in sm.get_matching_blocks())
                chars += max(1, len(gt))
    model.train()
    return ok / max(1, n), errs / max(1, chars)


def main() -> int:
    from modules.logging_setup import ensure_utf8_stdio
    ensure_utf8_stdio()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--real-csv", required=True)
    ap.add_argument("--real-dir", required=True)
    ap.add_argument("--gen-csv")
    ap.add_argument("--gen-dir")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--synth", type=int, default=0, help="thêm N biển GIẢ chuỗi ngẫu nhiên (vẽ lại mỗi epoch)")
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--out", default=str(ROOT / "data/models/plate_ocr_crnn"))
    ap.add_argument("--config", default=str(ROOT / "config.yaml"))
    a = ap.parse_args()

    import torch
    from torch.utils.data import DataLoader

    from modules.config import load_config
    from modules.plate_crnn import build_model
    cfg = load_config(a.config)
    e = cfg.enhancer
    enh = Enhancer(e.upscale, e.variants, False, None)
    t0 = time.time()
    train_items = line_items(Path(a.real_csv), Path(a.real_dir), want_val=False)
    if a.gen_csv:
        train_items += line_items(Path(a.gen_csv), Path(a.gen_dir), want_val=None)
    if a.synth:
        train_items += synth_items(a.synth)
    val_items = line_items(Path(a.real_csv), Path(a.real_dir), want_val=True)
    val_names = sorted({Path(p).name for p, *_ in val_items})
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    (out.parent / (out.name + ".val_names.txt")).write_text("\n".join(val_names), encoding="utf-8")
    print(f"dòng train {len(train_items)} · val {len(val_items)} ({len(val_names)} biển thật) · nạp {time.time() - t0:.0f}s",
          flush=True)

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = build_model().to(dev)
    print(f"tham số {sum(p.numel() for p in model.parameters()) / 1e6:.2f}M · {dev}", flush=True)
    ds = LineDataset(train_items, enh, train=True)
    dl = DataLoader(ds, a.batch, shuffle=True, num_workers=a.workers, collate_fn=collate, drop_last=True,
                    persistent_workers=a.workers > 0)
    vl = DataLoader(LineDataset(val_items, enh, train=False), 256, num_workers=a.workers, collate_fn=collate)
    vl20 = DataLoader(LineDataset(val_items, enh, train=False, shrink_h=20), 256, num_workers=a.workers,
                      collate_fn=collate)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.weight_decay)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=a.epochs * len(dl), pct_start=0.1)
    ctc = torch.nn.CTCLoss(blank=0, zero_infinity=True)
    scaler = torch.amp.GradScaler(enabled=dev == "cuda")
    best = -1.0
    for ep in range(a.epochs):
        ds.epoch = ep                    # (worker bền: epoch cũ trong worker — tăng cường vẫn ngẫu nhiên theo chỉ số)
        tl, nb, t1 = 0.0, 0, time.time()
        for x, y, ls in dl:
            x = x.to(dev, non_blocking=True)
            with torch.autocast(dev, enabled=dev == "cuda"):
                logits = model(x)
            lp = logits.float().log_softmax(-1).permute(1, 0, 2)          # (T, B, C)
            il = torch.full((x.shape[0],), lp.shape[0], dtype=torch.long)
            loss = ctc(lp, y, il, ls)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            if math.isfinite(loss.item()):
                tl += loss.item()
                nb += 1
        acc, cer = evaluate(model, vl, dev)
        acc20, cer20 = evaluate(model, vl20, dev)
        score = acc + acc20
        mark = ""
        if score > best:
            best = score
            torch.save(model.state_dict(), str(out) + ".pt")
            mark = " *"
        print(f"epoch {ep + 1:2d}/{a.epochs} · loss {tl / max(1, nb):.3f} · val dòng đúng {acc:.3f} (CER {cer:.3f}) · "
              f"cao 20px {acc20:.3f} (CER {cer20:.3f}) · {time.time() - t1:.0f}s{mark}", flush=True)

    model.load_state_dict(torch.load(str(out) + ".pt", map_location=dev))
    model.eval().cpu()
    dummy = torch.zeros(1, 1, 32, 160)
    torch.onnx.export(model, dummy, str(out) + ".onnx", input_names=["x"], output_names=["logits"],
                      dynamic_axes={"x": {0: "b"}, "logits": {0: "b"}}, opset_version=17, dynamo=False)
    acc, cer = evaluate(model, vl, "cpu")
    (out.parent / (out.name + ".SOURCE.txt")).write_text(
        f"{out.name}.onnx — bộ đọc dòng chữ biển VN tự train (CRNN+CTC, modules/plate_crnn.py), tools/train_plate_ocr.py "
        f"{time.strftime('%Y-%m-%d %H:%M')}.\nDữ liệu: Kaggle topkek69/vietnamese-license-plate-ocr (Apache 2.0) — "
        f"{a.real_csv} (thật, trừ 15% val) + {a.gen_csv or '-'} (tổng hợp). {len(train_items)} dòng train.\n"
        f"Val {len(val_items)} dòng / {len(val_names)} biển thật (danh sách: {out.name}.val_names.txt): dòng đúng "
        f"{acc:.3f}, CER {cer:.3f}.\n", encoding="utf-8")
    print(f"Xong · {out}.onnx · val dòng đúng {acc:.3f} (CER {cer:.3f})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
