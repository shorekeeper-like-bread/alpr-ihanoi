"""Cửa sổ xem khung YOLO (main.py --view) — vẽ, chỉ giữ khung mới nhất, q đóng cửa sổ mà hệ thống vẫn chạy."""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np

import main
from modules import viewer as V


def _det(n_plates: int = 1):
    plates = [SimpleNamespace(box=(300, 200, 340, 215))] * n_plates
    v = SimpleNamespace(cls_name="car", track_id=3, conf=0.81, box=(250, 150, 380, 250), plates=plates)
    return SimpleNamespace(vehicles=[v], det_ms=12.0, tracking_reliable=True, gap_s=0.0)


def _frame(cam="cam_a", val=0):
    return SimpleNamespace(image=np.full((300, 400, 3), val, np.uint8), camera_id=cam)


def test_draw_draws_boxes_without_touching_input():
    img = np.zeros((300, 400, 3), np.uint8)
    out = V.draw(img, _det(), "onnx", True, 9.5, "Cầu Giấy", ["them dong"])
    assert out.shape == img.shape and out.any()
    assert not img.any()                                  # ảnh gốc không bị vẽ đè
    assert tuple(out[207, 300]) == V.PLATE_COLOR            # cạnh trái khung biển màu đỏ


def test_fit_scale():
    assert V.fit_scale(1080, 704, 2560, 1440) == 1.0
    assert abs(V.fit_scale(1080, 704, 1366, 768) - min(0.6 * 1366 / 1080, 0.8 * 768 / 704)) < 1e-9
    assert V.fit_scale(0, 0, 100, 100) == 1.0


class FakeCv:
    def __init__(self, keys=()):
        self.keys = list(keys)
        self.shown, self.created, self.destroyed, self.props = [], 0, 0, []

    def install(self, mp):
        mp.setattr(V.cv2, "namedWindow", lambda *a, **k: setattr(self, "created", self.created + 1))
        mp.setattr(V.cv2, "moveWindow", lambda *a, **k: None)
        mp.setattr(V.cv2, "imshow", lambda title, img: self.shown.append(img))
        mp.setattr(V.cv2, "waitKey", lambda ms: self.keys.pop(0) if self.keys else -1)
        mp.setattr(V.cv2, "getWindowProperty", lambda *a: 1.0)
        mp.setattr(V.cv2, "setWindowProperty", lambda *a: self.props.append(a[1:]))
        mp.setattr(V.cv2, "destroyWindow", lambda *a: setattr(self, "destroyed", self.destroyed + 1))
        mp.setattr(V, "screen_size", lambda: (2560, 1440))


def test_viewer_shows_only_latest_frame(monkeypatch):
    cv = FakeCv()
    cv.install(monkeypatch)
    vw = V.FrameViewer({"cam_a": "Ngã tư A"}, "onnx", True)
    vw.pump(1)                                            # chưa có khung → không mở cửa sổ
    assert cv.created == 0 and not cv.shown
    vw.on_detections(_frame(val=10), _det())
    vw.on_detections(_frame(val=200), _det(0))            # khung sau thay khung trước
    vw.pump(1)
    assert cv.created == 1 and len(cv.shown) == 1
    if hasattr(V.cv2, "WND_PROP_TOPMOST"):              # mở lần đầu → đẩy lên trên rồi thả (không giữ topmost)
        assert [v for _, v in cv.props] == [1, 0]
    assert cv.shown[0][280, 50, 0] == 200                # đúng khung MỚI NHẤT
    vw.pump(1)                                            # không có khung mới → không vẽ lại
    assert len(cv.shown) == 1 and vw.shown == 1


def test_viewer_q_closes_window_only(monkeypatch):
    cv = FakeCv(keys=[ord("q")])
    cv.install(monkeypatch)
    vw = V.FrameViewer()
    vw.on_detections(_frame(), _det())
    vw.pump(1)
    assert vw.closed and cv.destroyed == 1
    vw.on_detections(_frame(), _det())                    # đã đóng → bỏ qua, không giữ khung
    assert vw._latest is None


def test_viewer_disables_itself_without_gui(monkeypatch):
    cv = FakeCv()
    cv.install(monkeypatch)

    def boom(*a, **k):
        raise V.cv2.error("no GUI")
    monkeypatch.setattr(V.cv2, "namedWindow", boom)
    vw = V.FrameViewer()
    vw.on_detections(_frame(), _det())
    vw.pump(1)
    assert vw.closed


def test_fan_out():
    calls = []
    assert main.Pipeline._fan_out([]) is None
    one = lambda f, d: calls.append(("a", f))  # noqa: E731
    assert main.Pipeline._fan_out([one]) is one
    both = main.Pipeline._fan_out([one, lambda f, d: calls.append(("b", f))])
    both(1, 2)
    assert calls == [("a", 1), ("b", 1)]


def test_camera_meta_reuses_rotator_cameras(monkeypatch):
    import modules.phone_rotator as pr
    monkeypatch.setattr(pr, "rotation_cameras", lambda *a, **k: (_ for _ in ()).throw(AssertionError("đọc lại")))
    cam = SimpleNamespace(id="cam_x", name="X", location="L", lat=None, lon=None)
    cfg = SimpleNamespace(source=SimpleNamespace(cameras=[], type="phone"), phone_rotation=None)
    meta = main.camera_meta(cfg, ".", SimpleNamespace(rotator=SimpleNamespace(cameras=[cam])))
    assert meta == {"cam_x": {"name": "X", "location": "L", "lat": None, "lon": None}}
