"""P3 — phần thuần của detector (không cần GPU) + DetectorWorker với detector giả."""
import queue
import threading
from pathlib import Path

import numpy as np

from modules.detector import (Detections, DetectorWorker, PlateCrop, PlateDet, VehicleDet, expand_box,
                              combine_tiles, merge_riders, nms_agnostic, plate_box_ok, plate_fits_vehicle,
                              resolve_model)
from modules.sources.base import Frame


def test_resolve_model_priority(tmp_path):
    assert resolve_model(tmp_path / "m.engine") == (None, "")
    (tmp_path / "m.pt").write_bytes(b"x")
    assert resolve_model(tmp_path / "m.engine") == (tmp_path / "m.pt", "pytorch")
    (tmp_path / "m.onnx").write_bytes(b"x")
    assert resolve_model(tmp_path / "m.pt") == (tmp_path / "m.onnx", "onnx")
    (tmp_path / "m.engine").write_bytes(b"x")
    assert resolve_model(tmp_path / "m.onnx") == (tmp_path / "m.engine", "tensorrt")


def test_expand_box_pads_10pct_and_clips():
    assert expand_box((100, 100, 200, 150), 0.10, 1000, 1000) == (90, 95, 210, 155)
    assert expand_box((0, 0, 50, 50), 0.10, 52, 52) == (0, 0, 52, 52)


def test_plate_box_filter():
    assert plate_box_ok((0, 0, 60, 15), 12)            # biển 1 dòng 4:1
    assert plate_box_ok((0, 0, 30, 25), 12)            # biển vuông 1.2:1
    assert not plate_box_ok((0, 0, 60, 10), 12)        # cao < 12px → bỏ (Mục 5.3: không đoán)
    assert not plate_box_ok((0, 0, 100, 14), 12)       # w/h 7.1 > 6 → bỏ
    assert not plate_box_ok((0, 0, 10, 20), 12)        # w/h 0.5 < 0.8 → bỏ


def test_plate_must_be_small_relative_to_vehicle():
    assert plate_fits_vehicle((10, 50, 40, 60), (0, 0, 100, 80))
    assert not plate_fits_vehicle((5, 5, 95, 70), (0, 0, 100, 80))      # "biển" = cả thùng xe tải → bỏ


def test_merge_riders_person_on_motorcycle_becomes_one_bike():
    d = np.array([[100, 100, 140, 180, 0.67, 0],      # người lái
                  [95, 150, 145, 210, 0.30, 3]],      # xe máy dưới người
                 np.float32)
    out = merge_riders(d, 1080, 704)
    assert len(out) == 1 and int(out[0, 5]) == 3
    assert tuple(out[0, :4]) == (95, 100, 145, 210) and out[0, 4] == np.float32(0.67)


def test_merge_riders_lone_person_extended_down_and_person_in_car_dropped():
    d = np.array([[100, 100, 140, 180, 0.6, 0],       # người lái, YOLO không thấy xe (ban đêm)
                  [400, 300, 600, 420, 0.9, 2],       # ô tô
                  [480, 320, 520, 380, 0.5, 0]],      # người trong ô tô → bỏ
                 np.float32)
    out = merge_riders(d, 1080, 704)
    cls = sorted(int(c) for c in out[:, 5])
    assert cls == [0, 2]
    r = out[out[:, 5] == 0][0]
    assert r[1] == 100 and r[3] == np.float32(180 + 0.35 * 80) and r[0] == 96 and r[2] == 144


def test_merge_riders_no_person_passthrough_and_empty():
    d = np.array([[0, 0, 10, 10, 0.5, 2]], np.float32)
    assert np.array_equal(merge_riders(d, 100, 100), d)
    assert merge_riders(np.zeros((0, 6), np.float32), 100, 100).shape == (0, 6)


class FakeDetector:
    def __init__(self, plan):
        self.plan = plan          # list kết quả cho từng frame
        self.i = 0

    def process(self, fr):
        r = self.plan[self.i]
        self.i += 1
        if isinstance(r, Exception):
            raise r
        return Detections(fr.camera_id, fr.timestamp, r, 5.0, 1.0, None, True)


def _frame(i):
    img = np.full((90, 160, 3), i, np.uint8)
    return Frame("cam", img, float(i), full_window=img)


def test_detector_worker_routes_only_plate_crops_and_survives_errors():
    plate = PlateDet((10, 10, 40, 22), 0.9, np.zeros((12, 30, 3), np.uint8))
    plan = [
        [],                                                                  # không xe → huỷ
        [VehicleDet(7, 2, "car", 0.8, (0, 0, 80, 60), [plate])],             # 1 biển → crop_q
        RuntimeError("lỗi GPU tạm thời"),                                    # không được chết
        [VehicleDet(8, 3, "motorcycle", 0.7, (0, 0, 40, 60), [])],           # có xe, không biển
    ]
    fq, cq = queue.Queue(maxsize=8), queue.Queue(maxsize=8)
    for i in range(4):
        fq.put(_frame(i))
    fq.put(None)
    seen = []
    w = DetectorWorker(FakeDetector(plan), fq, cq, threading.Event(), on_detections=lambda f, d: seen.append(d))
    w.run()
    items = [cq.get_nowait() for _ in range(cq.qsize())]
    assert items[-1] is None                      # sentinel đi tiếp sang T2
    crops = items[:-1]
    assert len(crops) == 1 and isinstance(crops[0], PlateCrop)
    c = crops[0]
    assert c.track_id == 7 and c.vehicle_cls == "car" and c.plate_box == (10, 10, 40, 22)
    assert c.frame.full_window is not None        # giữ ảnh cả cửa sổ cho evidence (P5)
    s = w.stats
    assert s["frames"] == 3 and s["errors"] == 1 and s["frames_no_vehicle"] == 1
    assert s["vehicles"] == 2 and s["plates"] == 1 and len(seen) == 3


def test_detector_worker_stops_on_event():
    fq, cq = queue.Queue(maxsize=2), queue.Queue(maxsize=2)
    stop = threading.Event()
    w = DetectorWorker(FakeDetector([]), fq, cq, stop)
    t = threading.Thread(target=w.run)
    t.start()
    stop.set()
    t.join(3)
    assert not t.is_alive() and cq.get_nowait() is None


def test_nms_agnostic_keeps_best_and_drops_contained():
    d = np.array([[0, 0, 100, 100, 0.9, 2], [2, 2, 101, 99, 0.6, 7],      # trùng (khác lớp) → bỏ
                  [10, 10, 50, 60, 0.5, 2],                                # nằm gọn trong box lớn → bỏ
                  [300, 300, 340, 380, 0.4, 0]], np.float32)
    out = nms_agnostic(d)
    assert len(out) == 2 and out[0, 4] == np.float32(0.9) and out[1, 5] == 0


def test_combine_tiles_maps_coords_and_drops_cut_boxes():
    tiles = [(0, 0, 648, 422), (432, 0, 1080, 422)]
    full = np.zeros((0, 6), np.float32)
    t0 = np.array([[100, 100, 130, 160, 0.7, 3],                         # xe máy nhỏ, giữa ô 0
                   [600, 100, 648, 160, 0.6, 2]], np.float32)            # chạm mép trong của ô 0 → bỏ
    t1 = np.array([[10, 10, 40, 60, 0.5, 0]], np.float32)               # người, ô 1 → +432
    out = combine_tiles(full, [t0, t1], tiles, 1080, 704)
    xs = sorted(out[:, 0].tolist())
    assert xs == [100.0, 442.0]


def test_plate_in_top_timestamp_band_is_dropped():
    """Box biển có tâm trong dải 8% trên cùng (chữ ngày giờ của camera) bị bỏ; biển ở dưới giữ lại."""
    from types import SimpleNamespace

    import torch

    from modules.detector import Detector
    d = Detector.__new__(Detector)
    d.cfg = SimpleNamespace(min_plate_h_px=12)
    d.plate_stats = {"raw": 0, "too_small": 0, "bad_aspect": 0, "kept": 0, "small_heights": []}

    class FakeBoxes(SimpleNamespace):
        def __len__(self):
            return len(self.xyxy)

    def fake(boxes):
        return SimpleNamespace(boxes=FakeBoxes(xyxy=torch.tensor(boxes, dtype=torch.float32),
                                               conf=torch.tensor([0.9] * len(boxes))))
    # crop xe 1 nằm sát trên cùng (biển ở y≈20 < 0.08*704), xe 2 ở giữa khung
    d._predict_plates_bucketed = lambda crops: [fake([[10, 5, 70, 20]]), fake([[10, 40, 70, 55]])]
    img = np.zeros((704, 1080, 3), np.uint8)
    v1 = VehicleDet(1, 2, "car", 0.9, (500, 10, 700, 120))
    v2 = VehicleDet(2, 2, "car", 0.9, (300, 300, 500, 420))
    d._detect_plates(img, [v1, v2], 1080, 704)
    assert v1.plates == [] and len(v2.plates) == 1
