"""train_utils.py — hàm dùng chung cho P7 (gán nhãn giả + fine-tune YOLO trên khung hình camera thật).

- weighted_boxes_fusion: gộp box của nhiều lượt dự đoán (đa tỉ lệ / chia ô / TTA) thành nhãn giả. Điểm gộp = tổng điểm
  chia cho SỐ LƯỢT → box chỉ 1 lượt thấy bị phạt (đồng thuận giữa các lượt = nhãn đáng tin hơn).
- tile_grid / tile_box_ok: chia ảnh thành ô chồng lấn để phóng to vật nhỏ (xe máy ở xa) kiểu SAHI; box chạm mép ô (bị
  cắt) thì bỏ, trừ khi mép đó cũng là mép ảnh.
- degrade: làm xấu ảnh giống luồng camera qua điện thoại (mờ, nhoè chuyển động, nén JPEG, thu nhỏ rồi phóng lại, tối, nhiễu)
  để model học trên điều kiện thật.
- yolo_line / read_yolo: đọc/ghi nhãn định dạng YOLO (class cx cy w h, chuẩn hoá 0..1).
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np


def iou(a, b) -> float:
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    if inter <= 0:
        return 0.0
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def weighted_boxes_fusion(dets: list[tuple], n_passes: int, iou_thr: float = 0.55,
                          class_agnostic: bool = True) -> list[tuple]:
    """dets: [(x1, y1, x2, y2, score, cls, pass_id)]. Trả [(x1, y1, x2, y2, score, cls, n_support)].

    score = tổng điểm (mỗi lượt lấy box điểm cao nhất của cụm) / n_passes. cls = lớp có tổng điểm lớn nhất trong cụm.
    class_agnostic=True: car/truck/bus hay bị lẫn giữa các lượt → gom chung rồi bỏ phiếu lớp.
    """
    order = sorted(dets, key=lambda d: -d[4])
    clusters: list[dict] = []
    for d in order:
        best, best_iou = None, iou_thr
        for c in clusters:
            if not class_agnostic and c["cls_main"] != d[5]:
                continue
            v = iou(c["box"], d[:4])
            if v > best_iou:
                best, best_iou = c, v
        if best is None:
            clusters.append({"members": [d], "box": np.array(d[:4], float), "cls_main": d[5]})
            continue
        best["members"].append(d)
        m = np.array([x[:4] for x in best["members"]], float)
        w = np.array([x[4] for x in best["members"]], float)
        best["box"] = (m * w[:, None]).sum(0) / w.sum()
    out = []
    for c in clusters:
        per_pass: dict[int, float] = {}
        cls_score: dict[int, float] = {}
        for x in c["members"]:
            per_pass[x[6]] = max(per_pass.get(x[6], 0.0), x[4])
            cls_score[x[5]] = cls_score.get(x[5], 0.0) + x[4]
        score = sum(per_pass.values()) / max(1, n_passes)
        cls = max(cls_score, key=cls_score.get)
        b = c["box"]
        out.append((float(b[0]), float(b[1]), float(b[2]), float(b[3]), float(score), int(cls), len(per_pass)))
    out.sort(key=lambda r: -r[4])
    return out


def tile_grid(w: int, h: int, nx: int = 2, ny: int = 2, overlap: float = 0.2) -> list[tuple[int, int, int, int]]:
    """Ô chồng lấn phủ kín ảnh: [(x1, y1, x2, y2)]. Mỗi ô rộng w/(nx - overlap*(nx-1))."""
    tw = int(round(w / (nx - overlap * (nx - 1))))
    th = int(round(h / (ny - overlap * (ny - 1))))
    xs = [0] if nx == 1 else [int(round(i * (w - tw) / (nx - 1))) for i in range(nx)]
    ys = [0] if ny == 1 else [int(round(j * (h - th) / (ny - 1))) for j in range(ny)]
    return [(x, y, min(w, x + tw), min(h, y + th)) for y in ys for x in xs]


def tile_box_ok(box, tile, w: int, h: int, margin: int = 4) -> bool:
    """Box (toạ độ ảnh gốc) trong ô `tile`: bỏ nếu chạm mép TRONG của ô (vật bị cắt ngang) — mép trùng mép ảnh thì được."""
    x1, y1, x2, y2 = box
    tx1, ty1, tx2, ty2 = tile
    if tx1 > 0 and x1 <= tx1 + margin:
        return False
    if ty1 > 0 and y1 <= ty1 + margin:
        return False
    if tx2 < w and x2 >= tx2 - margin:
        return False
    if ty2 < h and y2 >= ty2 - margin:
        return False
    return True


def degrade(img: np.ndarray, rng: np.random.Generator, strength: float = 1.0) -> np.ndarray:
    """Làm xấu ảnh ngẫu nhiên (giống luồng camera giao thông xem qua app điện thoại). Giữ nguyên kích thước → nhãn
    không đổi. strength 0..1 nhân xác suất mỗi phép."""
    out = img
    h, w = out.shape[:2]
    p = lambda base: rng.random() < base * strength  # noqa: E731
    if p(0.4):                                            # thu nhỏ rồi phóng lại (mất chi tiết như video độ phân giải thấp)
        f = rng.uniform(0.35, 0.8)
        small = cv2.resize(out, (max(8, int(w * f)), max(8, int(h * f))), interpolation=cv2.INTER_AREA)
        out = cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)
    if p(0.3):                                            # mờ quang học
        k = int(rng.choice([3, 5]))
        out = cv2.GaussianBlur(out, (k, k), 0)
    if p(0.25):                                           # nhoè chuyển động ngang/chéo (xe chạy, màn trập dài ban đêm)
        k = int(rng.integers(3, 9))
        ker = np.zeros((k, k), np.float32)
        if rng.random() < 0.5:
            ker[k // 2, :] = 1.0
        else:
            np.fill_diagonal(ker, 1.0)
        out = cv2.filter2D(out, -1, ker / ker.sum())
    if p(0.35):                                           # tối / chói (ban đêm, ngược sáng)
        g = rng.uniform(0.5, 2.2)
        lut = (np.clip(((np.arange(256) / 255.0) ** g) * 255.0, 0, 255)).astype(np.uint8)
        out = cv2.LUT(out, lut)
    if p(0.3):                                            # nhiễu cảm biến
        n = rng.normal(0, rng.uniform(3, 12), out.shape).astype(np.float32)
        out = np.clip(out.astype(np.float32) + n, 0, 255).astype(np.uint8)
    if p(0.5):                                            # nén JPEG (luồng video + ảnh chụp màn hình)
        q = int(rng.integers(20, 70))
        ok, buf = cv2.imencode(".jpg", out, [cv2.IMWRITE_JPEG_QUALITY, q])
        if ok:
            out = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    return out


def yolo_line(cls: int, box, w: int, h: int) -> str:
    x1, y1, x2, y2 = (float(v) for v in box)
    x1, x2 = max(0.0, x1), min(float(w), x2)
    y1, y2 = max(0.0, y1), min(float(h), y2)
    return f"{cls} {(x1 + x2) / 2 / w:.6f} {(y1 + y2) / 2 / h:.6f} {(x2 - x1) / w:.6f} {(y2 - y1) / h:.6f}"


def read_yolo(path: str | Path, w: int, h: int) -> list[tuple[int, tuple[float, float, float, float]]]:
    """Đọc nhãn YOLO → [(cls, (x1, y1, x2, y2) pixel)]. File không có → []."""
    p = Path(path)
    if not p.is_file():
        return []
    out = []
    for line in p.read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if len(parts) != 5:
            continue
        c, cx, cy, bw, bh = int(parts[0]), *(float(v) for v in parts[1:])
        out.append((c, ((cx - bw / 2) * w, (cy - bh / 2) * h, (cx + bw / 2) * w, (cy + bh / 2) * h)))
    return out


def match_counts(pred: list, gt: list, iou_thr: float = 0.5) -> tuple[int, int, int]:
    """Ghép tham lam pred↔gt theo IoU (bỏ qua lớp). pred/gt: [(x1,y1,x2,y2,...)] → (TP, FP, FN)."""
    used = set()
    tp = 0
    for p in sorted(pred, key=lambda r: -(r[4] if len(r) > 4 else 0)):
        best, bi = iou_thr, None
        for i, g in enumerate(gt):
            if i in used:
                continue
            v = iou(p[:4], g[:4])
            if v >= best:
                best, bi = v, i
        if bi is not None:
            used.add(bi)
            tp += 1
    return tp, len(pred) - tp, len(gt) - tp
