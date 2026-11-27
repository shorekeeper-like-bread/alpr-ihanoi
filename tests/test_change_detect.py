"""P2 — change detection, queue drop-oldest, ReplaySource, CaptureWorker, select_roi (phần ghi config).

DoD P2 (Mục 9): 2 frame giống nhau → bỏ; khác nhau → qua; mask timestamp hoạt động.
"""
import queue
import threading
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
import yaml

from modules.capture import (CD_H, CD_W, CaptureWorker, ChangeDetector, WindowInfo, build_keep_mask,
                             choose_window, clip_roi, put_drop_oldest)
from modules.config import ConfigError, parse_config
from modules.sources.base import Frame
from modules.sources.replay_source import ReplaySource, imread_unicode

ROOT = Path(__file__).resolve().parents[1]
TS_MASK = (0, 0, 220, 30)  # giống config.yaml mẫu: che timestamp góc trên trái


# ---------------------------------------------------------------- ảnh giả lập camera
def scene(seed: int = 0, car_x: int = 100, stamp: str = "2026-11-25 20:00:00",
          w: int = 640, h: int = 360) -> np.ndarray:
    """Ảnh 'camera giao thông' giả: nền đường có nhiễu cố định + 1 xe + dòng timestamp góc trái."""
    rng = np.random.default_rng(seed)
    img = (rng.integers(60, 120, size=(h, w, 1)) * np.ones((1, 1, 3))).astype(np.uint8)
    cv2.rectangle(img, (0, h // 2 - 40), (w, h // 2 + 40), (90, 90, 90), -1)          # mặt đường
    cv2.rectangle(img, (car_x, h // 2 - 30), (car_x + 160, h // 2 + 30), (20, 20, 200), -1)  # xe
    cv2.putText(img, stamp, (4, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)
    return img


@pytest.fixture()
def det():
    return ChangeDetector(threshold=2.0, force_every_s=10.0, ignore_masks={"cam01": [TS_MASK]})


# ================================================================ DoD: giống / khác / mask
def test_first_frame_always_passes(det):
    ok, reason, _ = det.check("cam01", scene(), now=0.0)
    assert ok and reason == "first"


def test_identical_frames_dropped(det):
    img = scene()
    assert det.check("cam01", img, 0.0)[0]
    ok, reason, score = det.check("cam01", img.copy(), 0.1)
    assert not ok and reason == "unchanged" and score == 0.0


def test_different_frames_pass(det):
    """Web refresh: ảnh mới chụp lúc khác → nhiễu/ánh sáng khác toàn khung + xe dịch chỗ."""
    assert det.check("cam01", scene(seed=0, car_x=100), 0.0)[0]
    ok, reason, score = det.check("cam01", scene(seed=1, car_x=400), 0.1)
    assert ok and reason == "changed" and score >= 2.0


def test_timestamp_change_ignored_with_mask(det):
    assert det.check("cam01", scene(stamp="2026-11-25 20:00:00"), 0.0)[0]
    ok, reason, _ = det.check("cam01", scene(stamp="2026-11-25 20:00:07"), 1.0)
    assert not ok and reason == "unchanged"


def test_timestamp_change_without_mask_would_trigger():
    """Đối chứng: cùng thay đổi timestamp nhưng KHÔNG che → bị coi là đổi (đây là lý do cần mask)."""
    # Chữ nhỏ bị mờ đi khi thu về 160x90 nên điểm thấp (~0.09) — đối chứng dùng ngưỡng nhạy 0.05
    d = ChangeDetector(threshold=0.05, force_every_s=10.0)
    d.check("cam01", scene(stamp="2026-11-25 20:00:00"), 0.0)
    ok, _, score = d.check("cam01", scene(stamp="2026-11-25 20:59:59"), 1.0)
    assert ok and score > 0.05
    # và cùng ngưỡng đó, có mask thì không đổi (điểm đúng bằng 0)
    d2 = ChangeDetector(threshold=0.05, force_every_s=10.0, ignore_masks={"cam01": [TS_MASK]})
    d2.check("cam01", scene(stamp="2026-11-25 20:00:00"), 0.0)
    assert d2.check("cam01", scene(stamp="2026-11-25 20:59:59"), 1.0)[0] is False


def test_change_outside_mask_still_detected(det):
    """Che timestamp không được làm mất thay đổi ở phần còn lại của ảnh."""
    det.check("cam01", scene(seed=0, car_x=100, stamp="A"), 0.0)
    ok, _, _ = det.check("cam01", scene(seed=1, car_x=400, stamp="B"), 1.0)
    assert ok


# ================================================================ các nhánh khác
def test_small_noise_below_threshold_dropped(det):
    img = scene()
    det.check("cam01", img, 0.0)
    rng = np.random.default_rng(1)
    noisy = np.clip(img.astype(np.int16) + rng.integers(-1, 2, img.shape), 0, 255).astype(np.uint8)
    ok, _, score = det.check("cam01", noisy, 0.5)
    assert not ok and score < 2.0


def test_force_every_s(det):
    img = scene()
    det.check("cam01", img, 0.0)
    assert not det.check("cam01", img, 9.9)[0]
    ok, reason, _ = det.check("cam01", img, 10.0)
    assert ok and reason == "forced"
    assert not det.check("cam01", img, 10.1)[0]       # đếm lại từ lần force
    assert det.check("cam01", img, 20.0)[1] == "forced"


def test_compares_against_last_passed_frame_so_slow_drift_accumulates():
    """Thay đổi nhỏ từng nhịp (dưới ngưỡng) nhưng tích luỹ → cuối cùng phải được cho qua."""
    d = ChangeDetector(threshold=2.0, force_every_s=1e9)
    base = np.full((90, 160, 3), 100, np.uint8)
    d.check("c", base, 0.0)
    passed = []
    for i in range(1, 6):                            # mỗi nhịp sáng thêm 1 mức
        ok, _, _ = d.check("c", np.full((90, 160, 3), 100 + i, np.uint8), float(i))
        passed.append(ok)
    assert passed == [False, True, False, True, False]  # 2 mức tích luỹ ≥ ngưỡng 2.0 → qua, rồi reset


def test_cameras_are_independent(det):
    img = scene()
    det.check("cam01", img, 0.0)
    ok, reason, _ = det.check("cam02", img, 0.0)
    assert ok and reason == "first"


def test_roi_resize_resets(det):
    det.check("cam01", scene(w=640, h=360), 0.0)
    ok, reason, _ = det.check("cam01", scene(w=800, h=450), 0.1)
    assert ok and reason == "resized"


def test_gray_and_bgra_inputs():
    d = ChangeDetector()
    g = cv2.cvtColor(scene(), cv2.COLOR_BGR2GRAY)
    assert d.check("g", g, 0)[0] and not d.check("g", g, 0.1)[0]
    bgra = cv2.cvtColor(scene(), cv2.COLOR_BGR2BGRA)
    assert d.check("a", bgra, 0)[0] and not d.check("a", bgra, 0.1)[0]


def test_fully_masked_roi_only_forced():
    d = ChangeDetector(force_every_s=5, ignore_masks={"c": [(0, 0, 640, 360)]})
    d.check("c", scene(car_x=0), 0.0)
    assert not d.check("c", scene(car_x=400), 1.0)[0]
    assert d.check("c", scene(car_x=400), 5.0)[1] == "forced"


def test_build_keep_mask_scales_and_rounds_outward():
    keep = build_keep_mask((360, 640), [TS_MASK])
    assert keep.shape == (CD_H, CD_W)
    # 220x30 trên 640x360 → 55x7.5 trên 160x90 → che 55 cột, 8 hàng (làm tròn ra ngoài)
    assert (keep[:8, :55] == 0).all()
    assert (keep[8:, :] == 255).all() and (keep[:, 55:] == 255).all()
    # mask vượt khỏi ảnh bị cắt, không lỗi
    k2 = build_keep_mask((100, 100), [(90, 90, 50, 50)])
    assert k2[-1, -1] == 0 and k2[0, 0] == 255


def test_clip_roi():
    assert clip_roi((10, 10, 50, 50), (100, 100, 3)) == (10, 10, 50, 50)
    assert clip_roi((80, 80, 50, 50), (100, 100, 3)) == (80, 80, 20, 20)
    assert clip_roi((200, 0, 10, 10), (100, 100, 3)) is None


# ================================================================ chọn cửa sổ
def _w(hwnd, area_w, active=False, minimized=False):
    return WindowInfo(hwnd, f"w{hwnd}", 0, 0, area_w, 100, minimized, active)


def test_choose_window_prefers_active_then_largest():
    assert choose_window([]) is None
    assert choose_window([_w(1, 500), _w(2, 900)]).hwnd == 2
    assert choose_window([_w(1, 500, active=True), _w(2, 900)]).hwnd == 1
    assert choose_window([_w(1, 500), _w(2, 900, active=True, minimized=True)]).hwnd == 1
    only_min = choose_window([_w(3, 900, minimized=True)])
    assert only_min.hwnd == 3 and only_min.minimized


# ================================================================ queue drop-oldest
def test_put_drop_oldest_keeps_newest():
    q = queue.Queue(maxsize=4)
    dropped = sum(put_drop_oldest(q, i) for i in range(10))
    assert dropped == 6
    assert [q.get_nowait() for _ in range(4)] == [6, 7, 8, 9]


def test_put_drop_oldest_never_swallows_sentinel():
    q = queue.Queue(maxsize=2)
    q.put(None); q.put("x")
    put_drop_oldest(q, "new")
    items = [q.get_nowait() for _ in range(q.qsize())]
    assert None in items


# ================================================================ ReplaySource
class FakeClock:
    def __init__(self, t=0.0):
        self.t = t

    def __call__(self):
        return self.t

    def sleep(self, dt):
        self.t += dt


def _write_imgs(d: Path, n: int, prefix="ảnh_") -> list[np.ndarray]:
    imgs = []
    for i in range(n):
        img = scene(seed=i, car_x=60 + 120 * i)          # mỗi lần web refresh là 1 ảnh chụp mới
        ok, buf = cv2.imencode(".png", img)
        assert ok
        buf.tofile(str(d / f"{prefix}{i:02d}.png"))   # tên file tiếng Việt
        imgs.append(img)
    (d / "labels.csv").write_text("filename,plate\n", encoding="utf-8")  # không phải ảnh → bỏ qua
    return imgs


def test_imread_unicode_path(tmp_path):
    d = tmp_path / "thư mục camera"
    d.mkdir()
    _write_imgs(d, 1)
    img = imread_unicode(next(d.glob("*.png")))
    assert img is not None and img.shape == (360, 640, 3)
    assert imread_unicode(d / "không_có.png") is None


def test_replay_holds_image_for_refresh_period(tmp_path):
    imgs = _write_imgs(tmp_path, 3)
    clk = FakeClock()
    src = ReplaySource(tmp_path, refresh_s=3.0, clock=clk)
    assert src.n_items == 3
    f0 = src.read()
    assert len(f0) == 1 and f0[0].camera_id == "replay"
    assert np.array_equal(f0[0].image, imgs[0])
    assert f0[0].full_window is f0[0].image
    clk.t = 2.9
    assert src.read()[0].image is f0[0].image          # web chưa refresh → cùng object
    clk.t = 3.0
    assert np.array_equal(src.read()[0].image, imgs[1])
    clk.t = 6.5
    assert np.array_equal(src.read()[0].image, imgs[2])
    clk.t = 9.0
    assert src.read() == [] and src.exhausted
    src.close()


def test_replay_images_are_readonly(tmp_path):
    _write_imgs(tmp_path, 1)
    fr = ReplaySource(tmp_path, clock=FakeClock()).read()[0]
    with pytest.raises(ValueError):
        fr.image[0, 0, 0] = 1


def test_replay_loop(tmp_path):
    _write_imgs(tmp_path, 2)
    clk = FakeClock()
    src = ReplaySource(tmp_path, refresh_s=1.0, loop=True, clock=clk)
    a = src.read()[0].image
    clk.t = 2.0
    assert np.array_equal(src.read()[0].image, a) and not src.exhausted


def test_replay_single_camera_id_and_crop_rois(tmp_path):
    _write_imgs(tmp_path, 1)
    cam = SimpleNamespace(id="cam07", roi=(100, 100, 200, 120))
    fr = ReplaySource(tmp_path, cameras=[cam], clock=FakeClock()).read()
    assert fr[0].camera_id == "cam07" and fr[0].image.shape == (360, 640, 3)

    cams = [SimpleNamespace(id="a", roi=(0, 0, 320, 180)),
            SimpleNamespace(id="b", roi=(320, 180, 400, 400)),     # vượt khỏi ảnh → bị cắt
            SimpleNamespace(id="c", roi=(700, 0, 10, 10))]         # nằm ngoài → bỏ
    frs = ReplaySource(tmp_path, cameras=cams, crop_rois=True, clock=FakeClock()).read()
    assert [f.camera_id for f in frs] == ["a", "b"]
    assert frs[0].image.shape == (180, 320, 3) and frs[1].image.shape == (180, 320, 3)
    assert frs[0].full_window is frs[1].full_window                  # dùng chung ảnh cả cửa sổ
    assert np.shares_memory(frs[0].image, frs[0].full_window)        # crop là view, không copy


def test_replay_crop_rois_requires_cameras(tmp_path):
    _write_imgs(tmp_path, 1)
    with pytest.raises(ValueError):
        ReplaySource(tmp_path, crop_rois=True)


def test_replay_missing_path(tmp_path):
    with pytest.raises(FileNotFoundError):
        ReplaySource(tmp_path / "nope")


def test_replay_empty_dir_is_exhausted(tmp_path):
    src = ReplaySource(tmp_path)
    assert src.exhausted and src.read() == []


def test_replay_video(tmp_path):
    p = tmp_path / "clip.avi"
    vw = cv2.VideoWriter(str(p), cv2.VideoWriter_fourcc(*"MJPG"), 10.0, (320, 180))
    if not vw.isOpened():
        pytest.skip("OpenCV không có codec MJPG")
    for i in range(50):                                    # 5 giây video ở 10 fps
        vw.write(cv2.resize(scene(car_x=10 * i), (320, 180)))
    vw.release()
    clk = FakeClock()
    src = ReplaySource(p, refresh_s=2.0, clock=clk)
    a = src.read()[0].image
    clk.t = 1.0
    assert src.read()[0].image is a
    clk.t = 2.0
    b = src.read()[0].image
    assert b is not a and b.shape == (180, 320, 3)
    clk.t = 4.0
    assert src.read()                                      # frame 40 vẫn còn
    clk.t = 6.0
    assert src.read() == [] and src.exhausted              # frame 60 > 50
    src.close()


# ================================================================ CaptureWorker (T0)
def test_capture_worker_replay_end_to_end(tmp_path):
    """Web refresh 3s, chụp 10fps trong 3 ảnh → đúng 3 frame vào queue, phần còn lại bị bỏ, có sentinel."""
    _write_imgs(tmp_path, 3)
    clk = FakeClock()
    src = ReplaySource(tmp_path, refresh_s=3.0, clock=clk)
    q = queue.Queue(maxsize=4)
    w = CaptureWorker(src, q, threading.Event(), capture_fps=10,
                      detector=ChangeDetector(force_every_s=100), clock=clk, sleep=clk.sleep)
    w.run()
    items = [q.get_nowait() for _ in range(q.qsize())]
    assert items[-1] is None                               # sentinel tắt máy
    frames = items[:-1]
    assert len(frames) == 3 and all(isinstance(f, Frame) for f in frames)
    s = w.stats
    # ~90 nhịp trong 9s ở 10fps (±1 do sai số cộng dồn số thực của đồng hồ giả)
    assert s.frames_passed == 3 and 89 <= s.frames_seen <= 91
    assert s.frames_skipped_unchanged == s.frames_seen - 3
    assert s.pass_reasons == {"first": 1, "changed": 2}
    assert 89 <= s.ticks <= 92                             # ~9s ở 10fps


def test_capture_worker_drops_oldest_when_consumer_slow():
    class Burst:  # mỗi lần đọc ra ảnh mới hoàn toàn
        exhausted = False

        def __init__(self):
            self.i = 0

        def read(self):
            self.i += 1
            return [Frame("c", np.full((90, 160, 3), (self.i * 37) % 256, np.uint8), 0.0)]

    q = queue.Queue(maxsize=4)
    clk = FakeClock()
    w = CaptureWorker(Burst(), q, threading.Event(), capture_fps=10, clock=clk, sleep=clk.sleep)
    for _ in range(10):
        w.step()
    assert q.qsize() == 4 and w.stats.frames_dropped_queue == 6
    assert int(q.queue[-1].image[0, 0, 0]) == (10 * 37) % 256   # giữ frame mới nhất


def test_capture_worker_survives_read_errors_and_stops_on_event():
    class Flaky:
        exhausted = False

        def __init__(self):
            self.n = 0

        def read(self):
            self.n += 1
            if self.n % 2:
                raise RuntimeError("lỗi chụp tạm thời")
            return []

    stop = threading.Event()
    clk = FakeClock()

    def sleep(dt):
        clk.sleep(dt)
        if clk.t >= 1.0:
            stop.set()

    q = queue.Queue(maxsize=4)
    w = CaptureWorker(Flaky(), q, stop, capture_fps=10, clock=clk, sleep=sleep)
    w.run()
    assert w.stats.read_errors >= 4 and w.stats.empty_reads >= 4
    assert q.get_nowait() is None


def test_capture_worker_real_thread_stops_fast():
    """Chạy thread thật: stop_event phải làm T0 thoát ngay cả khi đang chờ nhịp kế tiếp."""
    import time

    class Idle:
        exhausted = False

        def read(self):
            return []

    stop = threading.Event()
    w = CaptureWorker(Idle(), queue.Queue(maxsize=4), stop, capture_fps=0.5)  # nhịp 2s
    t = threading.Thread(target=w.run)
    t.start()
    time.sleep(0.1)
    t0 = time.perf_counter()
    stop.set()
    t.join(timeout=5)
    assert not t.is_alive() and time.perf_counter() - t0 < 0.5


# ================================================================ select_roi: ghi config
def test_select_roi_apply_cameras_preserves_comments_and_validates():
    from tools.select_roi import apply_cameras_to_config, scale_rect
    text = (ROOT / "tests" / "fixtures" / "config_sample.yaml").read_text(encoding="utf-8")
    cams = [{"id": "cam01", "name": "Cầu Sài Gòn", "roi": [10, 20, 300, 200],
             "ignore_masks": [[0, 0, 100, 20]], "location": "Q. Bình Thạnh", "lat": 10.8, "lon": 106.7},
            {"id": "cam02", "name": "", "roi": [400, 20, 300, 200], "ignore_masks": [], "location": ""}]
    out = apply_cameras_to_config(text, cams, (1280, 720))
    assert "# mss | replay | playwright" in out              # comment được giữ
    cfg = parse_config(yaml.safe_load(out))
    assert [c.id for c in cfg.source.cameras] == ["cam01", "cam02"]
    assert cfg.source.cameras[0].ignore_masks == [(0, 0, 100, 20)]
    assert cfg.source.cameras[1].lat is None
    assert cfg.source.window_size == (1280, 720)
    assert cfg.detector.imgsz == 640                          # phần khác không đổi

    # append: giữ camera cũ; id trùng → lỗi
    out2 = apply_cameras_to_config(out, [{"id": "cam03", "roi": [1, 1, 5, 5]}], None, append=True)
    assert [c.id for c in parse_config(yaml.safe_load(out2)).source.cameras] == ["cam01", "cam02", "cam03"]
    with pytest.raises(ConfigError):
        apply_cameras_to_config(out, [{"id": "cam01", "roi": [1, 1, 5, 5]}], None, append=True)
    # ROI không hợp lệ → ConfigError, không trả nội dung
    with pytest.raises(ConfigError):
        apply_cameras_to_config(text, [{"id": "x", "roi": [0, 0, 0, 5]}], None)

    assert scale_rect((50, 25, 100, 50), 0.5) == [100, 50, 200, 100]


def test_known_limit_small_vehicle_below_default_threshold():
    """GIỚI HẠN ĐÃ ĐO (P2): với ngưỡng mặc định 2.0 của Mục 5.1.4, 1 xe máy ~40x25px xuất hiện đơn lẻ
    trong ROI 640x360 (cảnh khác giữ nguyên) chỉ đạt ~0.35 → bị bỏ. Lưới an toàn: force_every_s.
    Nếu đổi thuật toán/ngưỡng (xem PROGRESS.md) thì cập nhật test này."""
    base = scene(car_x=-1000)
    moto = base.copy()
    cv2.rectangle(moto, (300, 150), (340, 175), (15, 15, 15), -1)
    d = ChangeDetector(threshold=2.0)
    d.check("c", base, 0.0)
    assert d.score("c", moto) < 2.0
    assert d.score("c", base) == 0.0       # ảnh y hệt (web chưa refresh) luôn đúng bằng 0
