"""detector.py — Thread T1: YOLO 2 tầng (xe → biển trên crop xe) + ByteTrack (Mục 5.2).

- Tầng 1: YOLO11n COCO, chỉ lớp xe {2 car, 3 motorcycle, 5 bus, 7 truck}.
  Tracking: mỗi camera một instance YOLO riêng (tracker gắn với predictor → ID không lẫn giữa camera).
  Tracker nhận conf thấp (0.1, mặc định của ultralytics cho ByteTrack ghép track tầng 2); kết quả TRẢ RA mới lọc
  theo detector.vehicle_conf.
- Tầng 2: detector biển chạy trên crop từng xe (nới 10% mỗi cạnh) → biển nhỏ "to ra" trong input.
  Chưa có model biển VN (plate_det.*) → bỏ tầng 2, log WARNING 1 lần (Mục 5.2).
  Lọc biển: chiều cao < min_plate_h_px hoặc w/h ngoài [0.8, 6.0] → bỏ.
- Backend ưu tiên: .engine (TensorRT) → .onnx → .pt (PyTorch FP16). Ghi log backend đang dùng.
- Khoảng cách giữa 2 frame của 1 camera > 2s (web refresh chậm / change detection bỏ nhiều frame) → ID ByteTrack
  không còn tin cậy → Detections.tracking_reliable=False để T3 dùng fallback gán track theo chuỗi biển (P5).
- C6: không log biển số; frame không có xe/biển không đi tiếp (T1 chỉ chuyển crop biển sang T2).
"""
from __future__ import annotations

import logging
import queue
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np

from modules.capture import put_drop_oldest
from modules.sources.base import Frame

log = logging.getLogger(__name__)

VEHICLE_CLASSES = {2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}
# Người lái xe máy: ban đêm YOLO COCO thường chỉ thấy NGƯỜI (person 0.67) mà không thấy xe máy (đo 53 khung iHanoi thật
# 26/11: xe máy gần camera bị bỏ sót hoàn toàn). detector.riders=true → lấy cả lớp person rồi gộp người với xe máy
# chồng lên nhau thành 1 xe máy; người đứng riêng → box "rider" kéo dài xuống phủ phần xe (biển sau nằm dưới yên).
PERSON = 0
CLASS_NAMES = {**VEHICLE_CLASSES, PERSON: "rider"}
CAR_LIKE = (2, 5, 7)
RIDER_EXTEND = 0.35          # kéo box người xuống thêm 35% chiều cao (phần xe máy dưới người lái)
PLATE_MAX_FRAC = (0.7, 0.5)  # biển không thể rộng > 70% / cao > 50% box xe (vd "biển" = cả thùng xe tải)
# Dải trên cùng khung hình là nơi camera in NGÀY GIỜ ("2026-11-26 06:20:58") — OCR đọc chuỗi này ra "biển hợp lệ"
# (thấy thật 26/11). Xe ở dải này luôn ở xa, biển không đọc được → bỏ box biển có tâm trong dải để không báo nhầm.
PLATE_TOP_BAND = 0.08
TRACKER_CONF = 0.1          # conf đưa vào tracker (ByteTrack cần box thấp cho bước ghép thứ 2)
TRACK_GAP_UNRELIABLE_S = 2.0
PLATE_ASPECT = (0.8, 6.0)
VEHICLE_PAD = 0.10
PLATE_BUCKETS = (1, 4, 8, 16)   # batch size cố định cho model biển (độn ảnh đen) — xem _predict_plates_bucketed


@dataclass
class PlateDet:
    box: tuple[int, int, int, int]      # x1, y1, x2, y2 theo toạ độ ảnh camera (ROI)
    conf: float
    crop: np.ndarray                    # bản copy crop biển (BGR) — đưa sang T2


@dataclass
class VehicleDet:
    track_id: int | None
    cls: int
    cls_name: str
    conf: float
    box: tuple[int, int, int, int]
    plates: list[PlateDet] = field(default_factory=list)


@dataclass
class Detections:
    camera_id: str
    timestamp: float
    vehicles: list[VehicleDet]
    det_ms: float
    plate_ms: float
    gap_s: float | None
    tracking_reliable: bool


@dataclass
class PlateCrop:
    """Item đưa vào crop_q cho T2 (OCR). frame giữ tham chiếu để T3 làm evidence nếu khớp (P5)."""
    camera_id: str
    track_id: int | None
    crop: np.ndarray
    plate_box: tuple[int, int, int, int]
    vehicle_box: tuple[int, int, int, int]
    vehicle_cls: str
    det_conf: float
    timestamp: float
    tracking_reliable: bool
    frame: Frame


def resolve_model(path: str | Path) -> tuple[Path | None, str]:
    """Chọn file model theo thứ tự .engine → .onnx → .pt (cùng tên gốc). Trả (path, backend) hoặc (None, '')."""
    p = Path(path)
    stem = p.with_suffix("")
    for ext, backend in ((".engine", "tensorrt"), (".onnx", "onnx"), (".pt", "pytorch")):
        cand = stem.with_suffix(ext)
        if cand.is_file():
            return cand, backend
    return None, ""


def warmup_image() -> np.ndarray:
    """Ảnh có xe (bus.jpg đi kèm ultralytics) + 1 biển giả vẽ lên đầu xe, để warm-up chạy đủ đường hậu xử lý."""
    import cv2
    img = None
    try:
        from ultralytics.utils import ASSETS
        img = cv2.imread(str(ASSETS / "bus.jpg"))
    except Exception:  # noqa: BLE001
        pass
    if img is None:
        img = np.full((1080, 810, 3), 110, np.uint8)
        cv2.rectangle(img, (40, 230), (780, 740), (40, 40, 160), -1)
    x, y, w, h = 320, 650, 170, 36
    cv2.rectangle(img, (x, y), (x + w, y + h), (240, 240, 240), -1)
    cv2.rectangle(img, (x, y), (x + w, y + h), (20, 20, 20), 2)
    cv2.putText(img, "51F-123.45", (x + 8, y + 27), cv2.FONT_HERSHEY_DUPLEX, 0.8, (20, 20, 20), 2, cv2.LINE_AA)
    return img


def expand_box(box, pad: float, w: int, h: int) -> tuple[int, int, int, int]:
    x1, y1, x2, y2 = box
    dx, dy = (x2 - x1) * pad, (y2 - y1) * pad
    return (max(0, int(x1 - dx)), max(0, int(y1 - dy)), min(w, int(np.ceil(x2 + dx))), min(h, int(np.ceil(y2 + dy))))


def merge_riders(dets: np.ndarray, w: int, h: int) -> np.ndarray:
    """dets: (N, 6) [x1, y1, x2, y2, conf, cls] gồm cả person. Trả (M, 6) chỉ còn xe (+ rider):
    - người có tâm nằm trong ô tô/bus/tải → bỏ (người trong xe / đứng sát xe)
    - người chồng lên xe máy (≥30% diện tích người nằm trong xe máy đã nới lên trên 60%) → hợp nhất thành 1 xe máy
      (box bao cả người + xe, conf = max)
    - người còn lại → "rider" (lớp 0): box nới ngang 10%, kéo xuống RIDER_EXTEND."""
    if dets is None or not len(dets):
        return np.zeros((0, 6), np.float32)
    d = np.asarray(dets, np.float32)
    cls = d[:, 5].astype(int)
    persons = [i for i in range(len(d)) if cls[i] == PERSON]
    if not persons:
        return d
    cars = [d[i] for i in range(len(d)) if cls[i] in CAR_LIKE]
    motos = {i: d[i].copy() for i in range(len(d)) if cls[i] == 3}
    out = [d[i] for i in range(len(d)) if cls[i] != PERSON and cls[i] != 3]
    riders = []
    for i in persons:
        x1, y1, x2, y2, c, _ = d[i]
        cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
        if any(b[0] <= cx <= b[2] and b[1] <= cy <= b[3] for b in cars):
            continue
        parea = max(1e-6, (x2 - x1) * (y2 - y1))
        best, best_f = None, 0.3
        for j, m in motos.items():
            mh = m[3] - m[1]
            ix = max(0.0, min(x2, m[2]) - max(x1, m[0]))
            iy = max(0.0, min(y2, m[3]) - max(y1, m[1] - 0.6 * mh))
            f = ix * iy / parea
            if f >= best_f:
                best, best_f = j, f
        if best is not None:
            m = motos[best]
            motos[best] = np.array([min(m[0], x1), min(m[1], y1), max(m[2], x2), max(m[3], y2), max(m[4], c), 3],
                                   np.float32)
        else:
            bw, bh = x2 - x1, y2 - y1
            riders.append(np.array([max(0.0, x1 - 0.1 * bw), y1, min(float(w), x2 + 0.1 * bw),
                                    min(float(h), y2 + RIDER_EXTEND * bh), c, PERSON], np.float32))
    out += list(motos.values()) + riders
    return np.stack(out).astype(np.float32) if out else np.zeros((0, 6), np.float32)


def nms_agnostic(d: np.ndarray, iou_thr: float = 0.5) -> np.ndarray:
    """NMS bỏ qua lớp trên (N, 6) [x1, y1, x2, y2, conf, cls] — giữ box conf cao nhất trong mỗi cụm chồng lấn."""
    if d is None or not len(d):
        return np.zeros((0, 6), np.float32)
    d = d[np.argsort(-d[:, 4])]
    keep = []
    x1, y1, x2, y2 = d[:, 0], d[:, 1], d[:, 2], d[:, 3]
    area = np.maximum(0, x2 - x1) * np.maximum(0, y2 - y1)
    alive = np.ones(len(d), bool)
    for i in range(len(d)):
        if not alive[i]:
            continue
        keep.append(i)
        ix1, iy1 = np.maximum(x1[i], x1), np.maximum(y1[i], y1)
        ix2, iy2 = np.minimum(x2[i], x2), np.minimum(y2[i], y2)
        inter = np.maximum(0, ix2 - ix1) * np.maximum(0, iy2 - iy1)
        iou = inter / np.maximum(1e-6, area[i] + area - inter)
        # box nằm gọn trong box khác (≥ 80% diện tích) cũng là trùng — ô cắt ngang xe cho box "nửa xe"
        ioa = inter / np.maximum(1e-6, area)
        alive &= ~((iou > iou_thr) | (ioa > 0.8))
        alive[i] = False
    return d[keep].astype(np.float32)


def combine_tiles(full: np.ndarray, tile_dets: list[np.ndarray], tiles: list[tuple], w: int, h: int,
                  iou_thr: float = 0.5) -> np.ndarray:
    """Gộp box khung đầy đủ + box từng ô (đã đổi về toạ độ khung, bỏ box bị mép ô cắt) → NMS bỏ qua lớp."""
    from modules.train_utils import tile_box_ok
    parts = [np.asarray(full, np.float32).reshape(-1, 6)]
    for t, d in zip(tiles, tile_dets):
        d = np.asarray(d, np.float32).reshape(-1, 6).copy()
        d[:, [0, 2]] += t[0]
        d[:, [1, 3]] += t[1]
        ok = [tile_box_ok(tuple(r[:4]), t, w, h) for r in d]
        parts.append(d[np.array(ok, bool)] if len(d) else d)
    return nms_agnostic(np.concatenate(parts), iou_thr)


def plate_fits_vehicle(plate_box, vehicle_box, frac=PLATE_MAX_FRAC) -> bool:
    pw, ph = plate_box[2] - plate_box[0], plate_box[3] - plate_box[1]
    vw, vh = vehicle_box[2] - vehicle_box[0], vehicle_box[3] - vehicle_box[1]
    return pw <= frac[0] * vw and ph <= frac[1] * vh


def plate_box_ok(box, min_h: int, aspect=PLATE_ASPECT) -> bool:
    x1, y1, x2, y2 = box
    bw, bh = x2 - x1, y2 - y1
    if bh < min_h or bw <= 0:
        return False
    return aspect[0] <= bw / bh <= aspect[1]


class Detector:
    def __init__(self, det_cfg, gpu_cfg, root: str | Path = "."):
        from modules.yolo_env import YOLO  # tắt auto-install + telemetry trước khi dùng
        self._YOLO = YOLO
        self.cfg, self.gpu = det_cfg, gpu_cfg
        root = Path(root)
        vp, self.vehicle_backend = resolve_model(root / det_cfg.vehicle_model)
        if vp is None:
            raise FileNotFoundError(f"Không có model xe {det_cfg.vehicle_model} (.engine/.onnx/.pt) — "
                                    "tải yolo11n.pt hoặc chạy tools/export_engines.py")
        self.vehicle_path = vp
        pp, self.plate_backend = resolve_model(root / det_cfg.plate_model)
        self.plate_path = pp
        if pp is None:
            log.warning("CHƯA có model biển số (%s .engine/.onnx/.pt) — chỉ phát hiện xe, KHÔNG có crop biển "
                        "(cần train plate_det trên dataset biển VN, xem PROGRESS.md)", det_cfg.plate_model)
        self.device = f"cuda:{gpu_cfg.device}" if self._cuda() else "cpu"
        self.half = bool(gpu_cfg.half) and self.device != "cpu" and self.vehicle_backend == "pytorch"
        log.info("Detector: xe=%s (%s, imgsz %s) · biển=%s (imgsz %s) · device=%s · half=%s", vp.name,
                 self.vehicle_backend, det_cfg.vehicle_shape, pp.name if pp else "—", det_cfg.imgsz, self.device,
                 self.half)
        # MỘT model xe dùng chung mọi camera + BYTETracker RIÊNG mỗi camera. (Trước đây: 1 instance YOLO/camera để có
        # tracker riêng → instance mới chưa warm-up → frame đầu mỗi camera chậm ~2.7s; đo 2026-11-26.)
        self._vehicle_model = self._YOLO(str(vp), task="detect")
        self._trackers: dict[str, object] = {}
        self._tracker_cfg = None
        self._plate_model = self._YOLO(str(pp), task="detect") if pp else None
        self._last_ts: dict[str, float] = {}
        self._session: dict[str, int] = {}
        # thống kê tầng biển (chỉ số đếm + chiều cao, không giữ ảnh/chuỗi biển — C6)
        self.plate_stats = {"raw": 0, "too_small": 0, "bad_aspect": 0, "kept": 0, "small_heights": []}

    @staticmethod
    def _cuda() -> bool:
        try:
            import torch
            return torch.cuda.is_available()
        except Exception:  # noqa: BLE001
            return False

    def _tracker(self, camera_id: str):
        t = self._trackers.get(camera_id)
        if t is None:
            from ultralytics.trackers.byte_tracker import BYTETracker
            if self._tracker_cfg is None:
                from ultralytics.utils import YAML, IterableSimpleNamespace
                from ultralytics.utils.checks import check_yaml
                self._tracker_cfg = IterableSimpleNamespace(**YAML.load(check_yaml("bytetrack.yaml")))
            t = self._trackers[camera_id] = BYTETracker(self._tracker_cfg)
        return t

    def _common(self, imgsz=None) -> dict:
        # ultralytics 8.4: `half` đã deprecated → `quantize=16` (FP16) cho .pt; None = để runtime tự quyết.
        # rect=False: letterbox CỐ ĐỊNH đúng imgsz. Mặc định predict dùng rect=True (hình chữ nhật nhỏ nhất)
        # → mỗi tỉ lệ ảnh/crop là 1 shape mới → torch/cuDNN tốn ~1.7–2s cho MỖI shape mới (đo 2026-11-26).
        return dict(device=self.device, quantize=16 if self.half else None, imgsz=imgsz or self.cfg.imgsz,
                    verbose=False, rect=False)

    def _vehicle_kw(self) -> dict:
        """Tham số predict tầng XE: cỡ input riêng (detector.vehicle_imgsz) — tầng biển vẫn dùng imgsz."""
        classes = list(VEHICLE_CLASSES) + ([PERSON] if self.cfg.riders else [])
        return dict(classes=classes, conf=TRACKER_CONF, **self._common(self.cfg.vehicle_shape))

    def _predict_vehicles(self, img: np.ndarray) -> np.ndarray:
        """(N, 6) box xe (+ người) của 1 khung. detector.vehicle_tiles=N: thêm lượt chia N×N ô chồng lấn 20%, mỗi ô
        chạy ở CÙNG cỡ input (≈ phóng ô lên) → xe máy nhỏ ở xa to ra cho model thấy (kiểu SAHI), rồi gộp NMS."""
        res = self._vehicle_model.predict(img, **self._vehicle_kw())[0]
        full = res.boxes.data.cpu().numpy()[:, :6] if res.boxes is not None else np.zeros((0, 6), np.float32)
        n = self.cfg.vehicle_tiles
        if n <= 1:
            return full
        from modules.train_utils import tile_grid
        h, w = img.shape[:2]
        tiles = tile_grid(w, h, n, n, 0.2)
        crops = [img[y1:y2, x1:x2] for x1, y1, x2, y2 in tiles]
        tres = self._vehicle_model.predict(crops, **self._vehicle_kw())
        tdets = [r.boxes.data.cpu().numpy()[:, :6] if r.boxes is not None else np.zeros((0, 6)) for r in tres]
        return combine_tiles(full, tdets, tiles, w, h)

    def _vehicle_boxes(self, dets: np.ndarray, w: int, h: int):
        """Box xe → Boxes đưa vào tracker (đã gộp người lái + xe máy nếu detector.riders)."""
        from ultralytics.engine.results import Boxes
        d = merge_riders(dets, w, h) if self.cfg.riders else np.asarray(dets, np.float32).reshape(-1, 6)
        return Boxes(d, (h, w))

    def warmup(self, camera_ids: list[str] | None = None, n: int = 3) -> None:
        """Mục 5.2: warm-up bằng ảnh đen (không dùng tracker để không tạo track giả)."""
        # Ảnh warm-up PHẢI sinh ra box: ảnh đen không có box → đường hậu xử lý (NMS, ghép box) chưa chạy lần nào →
        # frame thật đầu tiên vẫn chậm ~2.7s (đo 2026-11-26). Dùng ảnh mẫu bus.jpg của ultralytics + vẽ 1 biển giả.
        img = warmup_image()
        res, dets = None, np.zeros((0, 6))
        for _ in range(n):
            dets = self._predict_vehicles(img)          # gồm cả lượt chia ô nếu bật (mỗi batch size = 1 shape mới)
            res = True
        if self._plate_model is not None:
            crop = img
            if res is not None and len(dets):
                x1, y1, x2, y2 = (int(v) for v in dets[0][:4])
                crop = img[max(0, y1):y2, max(0, x1):x2]
            for b in PLATE_BUCKETS:                  # warm-up đủ mọi batch size sẽ dùng (mỗi shape mới ~2s)
                for _ in range(2):
                    self._plate_model.predict([crop] * b, conf=self.cfg.plate_conf, **self._common())

    def reset_camera(self, camera_id: str) -> None:
        """Bỏ tracker của camera (vd PTZ đổi góc quay)."""
        self._trackers.pop(camera_id, None)
        self._last_ts.pop(camera_id, None)

    def process(self, frame: Frame) -> Detections:
        img = frame.image
        h, w = img.shape[:2]
        if self._session.get(frame.camera_id, frame.session) != frame.session:
            self.reset_camera(frame.camera_id)     # lượt xem mới (xoay vòng camera / PTZ) → track cũ vô nghĩa
        self._session[frame.camera_id] = frame.session
        prev = self._last_ts.get(frame.camera_id)
        gap = None if prev is None else frame.timestamp - prev
        self._last_ts[frame.camera_id] = frame.timestamp
        reliable = gap is None or gap <= TRACK_GAP_UNRELIABLE_S

        t0 = time.perf_counter()
        dets = self._predict_vehicles(img)
        # Tracker riêng camera này. conf thấp (0.1) vào tracker để ByteTrack ghép tầng 2; lọc vehicle_conf khi trả ra.
        tracks = self._tracker(frame.camera_id).update(self._vehicle_boxes(dets, w, h), img)
        det_ms = (time.perf_counter() - t0) * 1000
        vehicles: list[VehicleDet] = []
        if len(tracks):
            # mỗi hàng: x1, y1, x2, y2, track_id, score, cls, idx
            xyxy, ids, confs, clss = tracks[:, :4], tracks[:, 4].astype(int), tracks[:, 5], tracks[:, 6].astype(int)
            for box, c, k, tid in zip(xyxy, confs, clss, ids):
                if c < self.cfg.vehicle_conf:
                    continue
                x1, y1, x2, y2 = (int(round(v)) for v in box)
                vehicles.append(VehicleDet(None if tid is None else int(tid), int(k),
                                           CLASS_NAMES.get(int(k), str(k)), float(c), (x1, y1, x2, y2)))

        t1 = time.perf_counter()
        if self._plate_model is not None and vehicles:
            self._detect_plates(img, vehicles, w, h)
        plate_ms = (time.perf_counter() - t1) * 1000
        return Detections(frame.camera_id, frame.timestamp, vehicles, det_ms, plate_ms, gap, reliable)

    def _predict_plates_bucketed(self, crops: list[np.ndarray]) -> list:
        """Chạy model biển theo lô có KÍCH THƯỚC CỐ ĐỊNH (PLATE_BUCKETS), độn ảnh đen cho đủ: mỗi batch size mới cũng
        là 1 shape mới tốn ~2s (đo 2026-11-26) → chỉ dùng 4 shape, đã warm-up lúc khởi động."""
        out = []
        biggest = PLATE_BUCKETS[-1]
        for s in range(0, len(crops), biggest):
            chunk = crops[s:s + biggest]
            n = next(b for b in PLATE_BUCKETS if b >= len(chunk))
            pad = [np.zeros((32, 32, 3), np.uint8)] * (n - len(chunk))
            res = self._plate_model.predict(list(chunk) + pad, conf=self.cfg.plate_conf, **self._common())
            out.extend(res[:len(chunk)])
        return out

    def _detect_plates(self, img: np.ndarray, vehicles: list[VehicleDet], w: int, h: int) -> None:
        crops, origins = [], []
        for v in vehicles:
            x1, y1, x2, y2 = expand_box(v.box, VEHICLE_PAD, w, h)
            if x2 - x1 < 8 or y2 - y1 < 8:
                crops.append(None); origins.append(None)
                continue
            crops.append(img[y1:y2, x1:x2]); origins.append((x1, y1))
        valid = [i for i, c in enumerate(crops) if c is not None]
        if not valid:
            return
        results = self._predict_plates_bucketed([crops[i] for i in valid])
        for i, r in zip(valid, results):
            if r.boxes is None or not len(r.boxes):
                continue
            ox, oy = origins[i]
            for box, c in zip(r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy()):
                bx = (int(box[0]) + ox, int(box[1]) + oy, int(np.ceil(box[2])) + ox, int(np.ceil(box[3])) + oy)
                ps = self.plate_stats
                ps["raw"] += 1
                if bx[3] - bx[1] < self.cfg.min_plate_h_px:
                    ps["too_small"] += 1
                    ps["small_heights"].append(bx[3] - bx[1])
                    del ps["small_heights"][:-500]
                    continue
                if not plate_box_ok(bx, self.cfg.min_plate_h_px) or not plate_fits_vehicle(bx, vehicles[i].box):
                    ps["bad_aspect"] += 1
                    continue
                if (bx[1] + bx[3]) / 2 < PLATE_TOP_BAND * h:      # vùng chữ ngày giờ của camera
                    ps["bad_aspect"] += 1
                    continue
                ps["kept"] += 1
                x1, y1, x2, y2 = bx
                vehicles[i].plates.append(PlateDet(bx, float(c), img[y1:y2, x1:x2].copy()))


class DetectorWorker:
    """Vòng lặp T1: frame_q → Detector → crop_q (chỉ crop biển). Sentinel None → chuyển None sang crop_q rồi dừng.

    on_detections(frame, detections): callback tuỳ chọn (live view / metrics). Không được giữ frame lâu.
    """

    def __init__(self, detector: Detector, frame_q: "queue.Queue", crop_q: "queue.Queue",
                 stop_event: threading.Event, on_detections: Callable | None = None):
        self.detector, self.frame_q, self.crop_q = detector, frame_q, crop_q
        self.stop_event, self.on_detections = stop_event, on_detections
        self.stats = {"frames": 0, "frames_no_vehicle": 0, "vehicles": 0, "plates": 0, "errors": 0,
                      "crops_dropped": 0, "det_ms": [], "plate_ms": []}
        self.ready = threading.Event()

    def run(self) -> None:
        # Warm-up NGAY TRONG thread T1: PyTorch giữ cache execution plan của cuDNN v9 theo TỪNG THREAD (thread_local) —
        # warm-up ở thread chính không giúp gì, frame đầu ở T1 vẫn chậm ~2s (đo 2026-11-26). Thread bị supervisor
        # khởi động lại cũng tự warm-up lại.
        try:
            t0 = time.perf_counter()
            self.detector.warmup()
            log.info("T1 warm-up xong (%.1fs)", time.perf_counter() - t0)
        except Exception:  # noqa: BLE001
            log.exception("T1 warm-up lỗi — vẫn chạy tiếp")
        self.ready.set()
        try:
            while not self.stop_event.is_set():
                try:
                    fr = self.frame_q.get(timeout=0.5)
                except queue.Empty:
                    continue
                if fr is None:
                    break
                try:
                    det = self.detector.process(fr)
                except Exception:  # noqa: BLE001 — 1 frame lỗi không được làm chết T1
                    self.stats["errors"] += 1
                    log.exception("Lỗi detector trên camera %s", fr.camera_id)
                    continue
                s = self.stats
                s["frames"] += 1
                s["det_ms"].append(det.det_ms)
                s["plate_ms"].append(det.plate_ms)
                del s["det_ms"][:-1000], s["plate_ms"][:-1000]
                if self.on_detections is not None:
                    self.on_detections(fr, det)
                if not det.vehicles:
                    s["frames_no_vehicle"] += 1
                    del fr                     # Mục 4.2: không xe → huỷ ngay
                    continue
                s["vehicles"] += len(det.vehicles)
                for v in det.vehicles:
                    for p in v.plates:
                        s["plates"] += 1
                        s["crops_dropped"] += put_drop_oldest(self.crop_q, PlateCrop(
                            fr.camera_id, v.track_id, p.crop, p.box, v.box, v.cls_name, p.conf,
                            fr.timestamp, det.tracking_reliable, fr))
        except BaseException:
            raise                      # crash: KHÔNG gửi sentinel — supervisor sẽ khởi động lại thread
        else:                          # thoát bình thường (sentinel / stop / hết dữ liệu) → báo thread sau
            put_drop_oldest(self.crop_q, None)
