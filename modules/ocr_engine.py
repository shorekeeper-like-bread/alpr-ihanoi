"""ocr_engine.py — Thread T2: đọc chữ trên crop biển (Mục 5.4).

- Backend chỉ dùng RECOGNITION (không detect text trên crop biển): `ocr.backend: rapidocr` (Plan B, mặc định trên máy
  này vì Smart App Control chặn DLL Paddle) hoặc `paddle` (Plan A — báo lỗi rõ nếu không import được).
  Interface chung: OcrBackend.recognize(list[BGR]) -> list[(text, conf)].
- PlateReader: mỗi crop → Enhancer (deskew, upscale, nhiều biến thể) → biển 2 dòng (w/h < two_line_aspect_max) thì
  cắt đôi, OCR từng nửa → normalize([trên, dưới]); biển 1 dòng → normalize(text). TẤT CẢ ảnh của mọi crop × biến thể
  đi trong 1 lần gọi backend (batch). Chọn kết quả hợp lệ format có confidence cao nhất (Mục 5.3 bước 4).
- Crop cao < min_plate_h_px → bỏ, không đoán (Mục 5.3 "giới hạn trung thực").
- OcrWorker (T2): crop_q → gom tối đa batch_size crop hoặc chờ tối đa 50ms → read_q. Kết quả sai format bị huỷ.
- C6: KHÔNG log chuỗi biển đọc được ở bất kỳ đâu (chỉ log số đếm).
"""
from __future__ import annotations

import logging
import queue
import threading
import time
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

import numpy as np

from modules.capture import put_drop_oldest
from modules.enhancer import Enhancer, is_two_line, line_layout, split_two_lines  # noqa: F401 (is_two_line: tương thích)
from modules.plate_format import normalize

log = logging.getLogger(__name__)
BATCH_WAIT_S = 0.05
OCR_BUCKETS = (4, 8, 16, 32, 48)   # cỡ lô cố định cho rapidocr (xem RapidOcrBackend)


class OcrBackend(Protocol):
    name: str

    def recognize(self, imgs: list[np.ndarray]) -> list[tuple[str, float]]: ...


class RapidOcrBackend:
    """RapidOCR (model PaddleOCR PP-OCRv6 dạng ONNX) trên onnxruntime-gpu, chỉ recognition, batch."""
    name = "rapidocr"

    def __init__(self, batch_size: int = 16, use_cuda: bool = True):
        from modules.gpu_env import prepare_gpu
        prepare_gpu()                           # torch trước, rồi preload DLL ORT (xem gpu_env.py)
        from rapidocr import RapidOCR
        self.buckets = OCR_BUCKETS
        self.eng = RapidOCR(params={
            "EngineConfig.onnxruntime.use_cuda": bool(use_cuda), "Global.log_level": "error",
            "Global.use_det": False, "Global.use_cls": False, "Global.use_rec": True,
            "Rec.rec_batch_num": int(self.buckets[-1])})      # 1 lần gọi = 1 lô (không bị rapidocr chia nhỏ)
        # Mỗi KÍCH THƯỚC LÔ mới tốn ~1.8–2s (ORT/cuDNN khởi tạo theo shape; đo 2026-11-26) → chỉ dùng vài cỡ lô cố
        # định (độn ảnh xám) và warm-up hết chúng lúc khởi động thay vì trả giá ở cảnh báo đầu tiên. Chiều rộng tensor
        # luôn 320 (rapidocr: max_wh_ratio khởi điểm 320/48; crop biển ≤ 6:1 sau lọc aspect).
        for b in self.buckets:
            for _ in range(2):
                self._raw([np.full((48, 60 + 20 * (i % 8), 3), 200, np.uint8) for i in range(b)])
        self.providers = self.eng.text_rec.session.session.get_providers()
        self.device = "cuda" if "CUDAExecutionProvider" in self.providers else "cpu"
        (log.info if self.device == "cuda" else log.warning)("OCR backend rapidocr · providers %s", self.providers)

    def _raw(self, imgs: list[np.ndarray]) -> list[tuple[str, float]]:
        r = self.eng.recognize_txt(list(imgs))
        txts, scores = list(r.txts or []), list(r.scores or [])
        if len(txts) != len(imgs):        # phòng thủ: không bao giờ lệch chỉ số crop ↔ kết quả
            raise RuntimeError(f"rapidocr trả {len(txts)} kết quả cho {len(imgs)} ảnh")
        return [(str(t), float(s)) for t, s in zip(txts, scores)]

    def recognize(self, imgs: list[np.ndarray]) -> list[tuple[str, float]]:
        out: list[tuple[str, float]] = []
        big = self.buckets[-1]
        for s in range(0, len(imgs), big):
            chunk = list(imgs[s:s + big])
            n = next(b for b in self.buckets if b >= len(chunk))
            pad = [np.full((48, 48, 3), 127, np.uint8)] * (n - len(chunk))   # xám = giá trị độn của chính rapidocr
            out.extend(self._raw(chunk + pad)[:len(chunk)])
        return out


class PaddleOcrBackend:
    """Plan A — PaddleOCR 3.x TextRecognition. Trên máy này bị Smart App Control chặn DLL (xem PROGRESS.md)."""
    name = "paddle"

    def __init__(self, batch_size: int = 16):
        import os
        os.environ.setdefault("FLAGS_allocator_strategy", "auto_growth")   # trước khi import paddle
        try:
            from paddleocr import TextRecognition
        except Exception as e:  # noqa: BLE001
            raise RuntimeError(f"Không dùng được PaddleOCR ({e}). Đặt ocr.backend: rapidocr") from None
        self.model = TextRecognition()
        self.batch_size = batch_size

    def recognize(self, imgs: list[np.ndarray]) -> list[tuple[str, float]]:
        if not imgs:
            return []
        out = []
        for r in self.model.predict(list(imgs), batch_size=self.batch_size):
            res = r.json.get("res", r.json) if hasattr(r, "json") else r
            out.append((str(res.get("rec_text", "")), float(res.get("rec_score", 0.0))))
        return out


class CrnnOcrBackend:
    """Bộ đọc dòng chữ biển VN tự train (modules/plate_crnn.py, tools/train_plate_ocr.py) — chỉ 36 ký tự biển."""
    name = "crnn"

    def __init__(self, model_path, use_cuda: bool = True, min_conf: float = 0.0):
        from modules.plate_crnn import CrnnRecognizer
        p = Path(model_path)
        if not p.is_file():
            raise RuntimeError(f"Không thấy model OCR biển {p} (tools/train_plate_ocr.py) — đặt ocr.backend: rapidocr")
        self.rec = CrnnRecognizer(p, use_cuda)
        self.min_conf = float(min_conf)
        self.providers = self.rec.providers
        log.info("OCR backend crnn (%s, conf ≥ %.2f) · providers %s", p.name, self.min_conf, self.providers)

    def recognize(self, imgs: list[np.ndarray]) -> list[tuple[str, float]]:
        out = self.rec.recognize(list(imgs)) if imgs else []
        return [(t, c) if c >= self.min_conf else ("", c) for t, c in out]


def _alnum(s: str) -> str:
    return "".join(c for c in s.upper() if c.isalnum())


class ConsensusOcrBackend:
    """Hai bộ đọc KHÁC NHAU (rapidocr chữ chung + CRNN biển VN) phải ra CÙNG một dòng chữ mới nhận; lệch nhau → dòng
    rỗng (biển đó coi như không đọc được). Ưu tiên KHÔNG báo nhầm xe người khác hơn là đọc được nhiều."""
    name = "consensus"

    def __init__(self, first: OcrBackend, second: OcrBackend):
        self.a, self.b = first, second

    def recognize(self, imgs: list[np.ndarray]) -> list[tuple[str, float]]:
        if not imgs:
            return []
        ra, rb = self.a.recognize(imgs), self.b.recognize(imgs)
        out = []
        for (ta, ca), (tb, cb) in zip(ra, rb):
            same = _alnum(ta) == _alnum(tb) and _alnum(tb) != ""
            out.append((_alnum(tb), min(ca, cb)) if same else ("", 0.0))
        return out


def create_backend(ocr_cfg, root: str | Path | None = None) -> OcrBackend:
    root = Path(root) if root is not None else Path(__file__).resolve().parents[1]
    crnn_path = Path(getattr(ocr_cfg, "crnn_model", "data/models/plate_ocr_crnn.onnx"))
    if not crnn_path.is_absolute():
        crnn_path = root / crnn_path
    if ocr_cfg.backend == "rapidocr":
        return RapidOcrBackend(ocr_cfg.batch_size)
    min_conf = float(getattr(ocr_cfg, "crnn_min_conf", 0.0))
    if ocr_cfg.backend == "crnn":
        return CrnnOcrBackend(crnn_path, min_conf=min_conf)
    if ocr_cfg.backend == "consensus":
        return ConsensusOcrBackend(RapidOcrBackend(ocr_cfg.batch_size), CrnnOcrBackend(crnn_path, min_conf=min_conf))
    return PaddleOcrBackend(ocr_cfg.batch_size)


@dataclass
class PlateRead:
    text: str                 # chuỗi đã normalize, vd "51F12345"
    conf: float               # confidence OCR (trung bình 2 dòng nếu biển vuông)
    corrections: int          # số ký tự normalize đã sửa
    valid: bool
    variant: str
    two_line: bool
    candidates: int = 0


@dataclass
class ReaderStats:
    crops: int = 0
    too_small: int = 0
    valid: int = 0
    invalid: int = 0
    two_line: int = 0
    variant_wins: Counter = field(default_factory=Counter)
    ms: list = field(default_factory=list)


class PlateReader:
    def __init__(self, backend: OcrBackend, enhancer: Enhancer, min_plate_h_px: int = 12,
                 two_line_aspect_max: float = 2.0, select: str = "max_conf", min_two_line_h_px: int = 0):
        """select: "max_conf" = đúng chữ Mục 5.3 (hợp lệ + conf cao nhất); "vote" = các biến thể bỏ phiếu theo chuỗi
        (tổng conf), hoà thì conf cao nhất — xem PROGRESS.md (số đo evaluate.py quyết định mặc định)."""
        if select not in ("vote", "max_conf"):
            raise ValueError(f"select không hợp lệ: {select}")
        self.backend, self.enhancer = backend, enhancer
        self.min_h, self.aspect_max = min_plate_h_px, two_line_aspect_max
        self.min_h2 = min_two_line_h_px          # biển 2 dòng thấp hơn → không đọc (ký tự quá nhỏ, chỉ ra chuỗi sai)
        self.select = select
        self.stats = ReaderStats()

    def _choose(self, cands: list[PlateRead]) -> PlateRead | None:
        if not cands:
            return None
        by_conf = max(cands, key=lambda c: (c.valid, c.conf, -c.corrections))
        if self.select == "max_conf" or not by_conf.valid:
            return by_conf
        votes: dict[str, float] = {}
        for c in cands:
            if c.valid:
                votes[c.text] = votes.get(c.text, 0.0) + c.conf
        win = max(votes, key=lambda t: (votes[t], max(c.conf for c in cands if c.valid and c.text == t)))
        return max((c for c in cands if c.valid and c.text == win), key=lambda c: c.conf)

    def read_many(self, crops: list[np.ndarray]) -> list[PlateRead | None]:
        """Đọc nhiều crop trong 1 lần gọi backend. None = crop quá nhỏ / không có kết quả nào."""
        t0 = time.perf_counter()
        imgs: list[np.ndarray] = []
        plan: list[list[tuple[str, bool, list[int]]] | None] = []   # mỗi crop: [(variant, two_line, [idx ảnh])]
        for crop in crops:
            self.stats.crops += 1
            if crop is None or crop.size == 0 or crop.shape[0] < self.min_h:
                self.stats.too_small += 1
                plan.append(None)
                continue
            # 1 dòng / 2 dòng / chưa chắc → đọc theo cả 2 cách (định dạng biển VN chọn) — xem enhancer.line_layout
            layout = line_layout(crop, self.aspect_max)
            modes = [layout == "two"] if layout != "both" else [False, True]
            modes = [m for m in modes if not (m and crop.shape[0] < self.min_h2)]
            if not modes:
                self.stats.too_small += 1
                plan.append(None)
                continue
            entries = []
            for vname, vimg in self.enhancer.variants_of(crop).items():
                for two in modes:
                    if two:
                        top, bot = split_two_lines(vimg)
                        entries.append((vname, True, [len(imgs), len(imgs) + 1]))
                        imgs += [top, bot]
                    else:
                        entries.append((vname, False, [len(imgs)]))
                        imgs.append(vimg)
            plan.append(entries)

        results = self.backend.recognize(imgs) if imgs else []
        out: list[PlateRead | None] = []
        for entries in plan:
            if entries is None:
                out.append(None)
                continue
            cands: list[PlateRead] = []
            for vname, two, idx in entries:
                parts = [results[i] for i in idx]
                raw = [t for t, _ in parts] if two else parts[0][0]
                conf = float(np.mean([c for _, c in parts]))
                pr = normalize(raw)
                cands.append(PlateRead(pr.text, conf, pr.corrections, pr.valid, vname, two, len(entries)))
            best = self._choose(cands)
            out.append(best)
            if best is not None:
                if best.two_line:
                    self.stats.two_line += 1
                if best.valid:
                    self.stats.valid += 1
                    self.stats.variant_wins[best.variant] += 1
                else:
                    self.stats.invalid += 1
        if crops:
            self.stats.ms.append((time.perf_counter() - t0) * 1000 / len(crops))
            del self.stats.ms[:-1000]
        return out


@dataclass
class PlateReadItem:
    """Item đưa vào read_q cho T3 (aggregator)."""
    camera_id: str
    track_id: int | None
    text: str
    conf: float
    corrections: int
    crop: np.ndarray
    plate_box: tuple
    vehicle_box: tuple
    vehicle_cls: str
    timestamp: float
    tracking_reliable: bool
    frame: object          # modules.sources.base.Frame (giữ full_window cho evidence)


class OcrWorker:
    """T2: crop_q → PlateReader (batch ≤ batch_size hoặc chờ ≤ 50ms) → read_q. Sentinel None đi tiếp sang T3."""

    def __init__(self, reader: PlateReader, crop_q: "queue.Queue", read_q: "queue.Queue",
                 stop_event: threading.Event, batch_size: int = 16, wait_s: float = BATCH_WAIT_S, fusion=None):
        """fusion: OcrConfig.fusion (enabled/when/min_frames/...) — trộn nhiều khung cùng track rồi đọc lại."""
        self.reader, self.crop_q, self.read_q = reader, crop_q, read_q
        self.stop_event, self.batch_size, self.wait_s = stop_event, batch_size, wait_s
        self.fusion = fusion if fusion is not None and fusion.enabled else None
        self.history = None
        if self.fusion is not None:
            from modules.fusion import FrameHistory
            self.history = FrameHistory(self.fusion.max_frames, self.fusion.max_age_s)
        self.stats = {"batches": 0, "reads_out": 0, "dropped_invalid": 0, "errors": 0, "reads_dropped_queue": 0,
                      "fused_tried": 0, "fused_valid": 0}

    def _fused_reads(self, batch: list, reads: list) -> list:
        """Với crop (track tin cậy) cần trộn → đọc ảnh trộn từ các khung gần nhất. Trả list cùng độ dài batch."""
        from modules.fusion import fuse
        f = self.fusion
        out: list = [None] * len(batch)
        todo, imgs = [], []
        for i, (c, r) in enumerate(zip(batch, reads)):
            if c.track_id is None or not c.tracking_reliable or c.crop is None or c.crop.size == 0:
                continue
            hist = self.history.add((c.camera_id, int(c.track_id)), c.crop)
            if len(hist) < f.min_frames or (f.when == "fail" and r is not None and r.valid):
                continue
            fr = fuse(hist, f.min_frames, f.min_corr, f.sharpen)
            if fr is None:
                continue
            todo.append(i)
            imgs.append(fr.image)
        if imgs:
            self.stats["fused_tried"] += len(imgs)
            for i, rd in zip(todo, self.reader.read_many(imgs)):
                out[i] = rd
        return out

    def _emit(self, c, r) -> None:
        self.stats["reads_out"] += 1
        self.stats["reads_dropped_queue"] += put_drop_oldest(self.read_q, PlateReadItem(
            c.camera_id, c.track_id, r.text, r.conf, r.corrections, c.crop, c.plate_box, c.vehicle_box,
            c.vehicle_cls, c.timestamp, c.tracking_reliable, c.frame))

    def _process(self, batch: list) -> None:
        try:
            reads = self.reader.read_many([c.crop for c in batch])
        except Exception:  # noqa: BLE001 — 1 batch lỗi không được làm chết T2
            self.stats["errors"] += 1
            log.exception("Lỗi OCR batch (%d crop)", len(batch))
            return
        self.stats["batches"] += 1
        fused: list = [None] * len(batch)
        if self.history is not None:
            try:
                fused = self._fused_reads(batch, reads)
            except Exception:  # noqa: BLE001 — lỗi trộn ảnh không được làm mất lần đọc thường
                self.stats["errors"] += 1
                log.exception("Lỗi trộn khung")
        for c, r, fr in zip(batch, reads, fused):
            if r is not None and r.valid:
                self._emit(c, r)
            if fr is not None and fr.valid:
                self.stats["fused_valid"] += 1
                self._emit(c, fr)          # evidence vẫn là crop GỐC của khung này, chỉ chữ lấy từ ảnh trộn
            if (r is None or not r.valid) and (fr is None or not fr.valid):
                self.stats["dropped_invalid"] += 1      # huỷ crop (Mục 4.2), không log chuỗi

    def run(self) -> None:
        done = False
        try:
            while not done and not self.stop_event.is_set():
                try:
                    first = self.crop_q.get(timeout=0.5)
                except queue.Empty:
                    continue
                if first is None:
                    break
                batch = [first]
                deadline = time.monotonic() + self.wait_s
                while len(batch) < self.batch_size:
                    left = deadline - time.monotonic()
                    if left <= 0:
                        break
                    try:
                        item = self.crop_q.get(timeout=left)
                    except queue.Empty:
                        break
                    if item is None:
                        done = True
                        break
                    batch.append(item)
                self._process(batch)
        except BaseException:
            raise                      # crash: KHÔNG gửi sentinel — supervisor sẽ khởi động lại thread
        else:                          # thoát bình thường (sentinel / stop / hết dữ liệu) → báo thread sau
            put_drop_oldest(self.read_q, None)
