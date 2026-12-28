"""P6 — Supervisor (A6: thread crash tự khởi động lại, quá 3 lần/phút thì dừng hệ thống) và thoát sạch (A7)."""
import os
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

from main import Supervisor

ROOT = Path(__file__).resolve().parents[1]


class Clock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t


def wait_state(sup, name, states, timeout=5):
    t0 = time.monotonic()
    while sup.state.get(name) not in states and time.monotonic() - t0 < timeout:
        time.sleep(0.01)
    return sup.state.get(name)


def test_supervisor_restarts_crashed_thread_and_recovers():
    stop = threading.Event()
    calls = {"n": 0}
    finished = threading.Event()

    def flaky():
        calls["n"] += 1
        if calls["n"] <= 2:
            raise RuntimeError("lỗi giả lập")
        finished.set()                       # lần 3 chạy bình thường rồi thoát

    sup = Supervisor(stop, max_per_min=3, clock=Clock())
    sup.add("T9", flaky)
    sup.start_all()
    for _ in range(2):
        assert wait_state(sup, "T9", {"crashed"}) == "crashed"
        assert sup.check()                   # khởi động lại
    assert finished.wait(5) and wait_state(sup, "T9", {"done"}) == "done"
    assert sup.restarts_total == 2 and sup.fatal is None and not stop.is_set()


def test_supervisor_fatal_after_too_many_crashes_per_minute():
    stop = threading.Event()
    clk = Clock()
    sup = Supervisor(stop, max_per_min=3, clock=clk)
    sup.add("T9", lambda: (_ for _ in ()).throw(RuntimeError("luôn lỗi")))
    sup.start_all()
    for _ in range(3):
        wait_state(sup, "T9", {"crashed"})
        assert sup.check()
        clk.t += 1
    wait_state(sup, "T9", {"crashed"})
    assert sup.check() is False and stop.is_set() and "T9" in sup.fatal


def test_supervisor_window_resets_after_a_minute():
    stop = threading.Event()
    clk = Clock()
    sup = Supervisor(stop, max_per_min=3, clock=clk)
    sup.add("T9", lambda: (_ for _ in ()).throw(RuntimeError("lỗi")))
    sup.start_all()
    for _ in range(6):                       # 6 lần crash nhưng cách nhau 30s → không quá 3 lần / 60s
        wait_state(sup, "T9", {"crashed"})
        assert sup.check()
        clk.t += 30
    assert sup.fatal is None
    stop.set()


@pytest.mark.skipif(sys.platform != "win32" or not (ROOT / "data/models/plate_det.pt").is_file(),
                    reason="cần Windows (CTRL_BREAK_EVENT) + model")
def test_main_graceful_shutdown_within_5s(tmp_path):
    """A7: chạy main.py thật (replay lặp vô hạn), gửi Ctrl+Break → thoát mã 0 trong ≤ 5s, không treo thread."""
    import cv2
    import yaml
    from ultralytics.utils import ASSETS
    rep = tmp_path / "rep"
    rep.mkdir()
    img = cv2.imread(str(ASSETS / "bus.jpg"))
    for i in range(3):
        cv2.imwrite(str(rep / f"{i}.jpg"), cv2.GaussianBlur(img, (0, 0), 0.5 + i))
    raw = yaml.safe_load((ROOT / "tests/fixtures/config_sample.yaml").read_text(encoding="utf-8"))
    raw["source"].update({"type": "replay", "replay_loop": True, "cameras": [{"id": "c", "roi": [0, 0, 810, 1080]}]})
    raw["detector"]["vehicle_model"] = str(ROOT / "data/models/yolo11n.pt")
    raw["detector"]["plate_model"] = str(ROOT / "data/models/plate_det.pt")
    raw["watchlist"]["path"] = str(tmp_path / "wl.txt")
    (tmp_path / "wl.txt").write_text("30A99999\n", encoding="utf-8")
    cfgp = tmp_path / "cfg.yaml"
    cfgp.write_text(yaml.safe_dump(raw, allow_unicode=True), encoding="utf-8")
    env = dict(os.environ, PYTHONIOENCODING="utf-8", ALPR_ROOT=str(tmp_path))  # không ghi, không dọn thư mục thật
    old = tmp_path / "evidences" / "2026-01-01" / "evidence_old.jpg"
    old.parent.mkdir(parents=True)
    old.write_bytes(b"x")
    os.utime(old, (0, 0))
    env.pop("ALPR_DISCORD_WEBHOOK", None)
    p = subprocess.Popen([sys.executable, str(ROOT / "main.py"), "--config", str(cfgp), "--replay", str(rep),
                          "--replay-refresh", "0.5", "--no-sound", "--no-popup", "--metrics-every", "5"],
                         cwd=str(ROOT), env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                         creationflags=subprocess.CREATE_NEW_PROCESS_GROUP)
    out = []
    t0 = time.monotonic()
    ready = False
    while time.monotonic() - t0 < 180:
        line = p.stdout.readline().decode("utf-8", "replace")
        if not line:
            break
        out.append(line)
        if "T1 warm-up xong" in line:
            ready = True
            break
    assert ready, "".join(out[-30:])
    time.sleep(4)                            # đang chạy thật: chụp/detect/OCR
    t1 = time.monotonic()
    p.send_signal(signal.CTRL_BREAK_EVENT)
    try:
        rest, _ = p.communicate(timeout=15)
    except subprocess.TimeoutExpired:
        p.kill()
        pytest.fail("main.py không thoát trong 15s sau Ctrl+Break")
    dt = time.monotonic() - t1
    text = "".join(out) + rest.decode("utf-8", "replace")
    assert p.returncode == 0, text[-2000:]
    assert dt <= 5.0 + 1.0, f"thoát mất {dt:.1f}s"          # +1s: khởi động/huỷ interpreter
    assert "Đã dừng trong" in text and "CRASH" not in text
    assert not old.exists() and (tmp_path / "logs" / "app.log").is_file()   # janitor + log làm việc trong ALPR_ROOT


def test_health_check_warns_after_15_minutes_without_camera(caplog, monkeypatch):
    from types import SimpleNamespace
    import main as M
    rot = SimpleNamespace(stats=SimpleNamespace(opened=3, last_error="màn other"))
    p = SimpleNamespace(source=SimpleNamespace(rotator=rot))
    t = {"now": 1000.0}
    monkeypatch.setattr(M.time, "monotonic", lambda: t["now"])
    with caplog.at_level("ERROR"):
        M.Pipeline.health_check(p)               # mốc
        t["now"] += 600
        M.Pipeline.health_check(p)
        assert "KHÔNG MỞ ĐƯỢC CAMERA" not in caplog.text
        t["now"] += 301
        M.Pipeline.health_check(p)
        assert "15 PHÚT KHÔNG MỞ ĐƯỢC CAMERA" in caplog.text
        caplog.clear()
        rot.stats.opened = 4                     # mở lại được → reset
        t["now"] += 10
        M.Pipeline.health_check(p)
        t["now"] += 600
        M.Pipeline.health_check(p)
        assert "KHÔNG MỞ ĐƯỢC CAMERA" not in caplog.text


def test_save_train_frame_rate_limited_per_camera(tmp_path, monkeypatch):
    """--collect-train: lưu frame vào debug_crops/train/images tối đa 1 frame / train_frames_every_s / camera."""
    from types import SimpleNamespace

    import numpy as np

    import main as m
    from modules.sources.base import Frame
    p = SimpleNamespace(root=tmp_path, cfg=SimpleNamespace(debug=SimpleNamespace(train_frames_every_s=6.0)),
                        _train_last={}, train_frames_saved=0)
    now = [1000.0]
    monkeypatch.setattr(m.time, "time", lambda: now[0])
    img = np.full((40, 60, 3), 100, np.uint8)
    for t, cam in ((1000.0, "a"), (1003.0, "a"), (1003.5, "b"), (1006.5, "a")):
        now[0] = t
        m.Pipeline._save_train_frame(p, Frame(cam, img, t), None)
    files = sorted(x.name for x in (tmp_path / "debug_crops" / "train" / "images").glob("*.jpg"))
    assert p.train_frames_saved == 3 and len(files) == 3
    assert sum(f.startswith("a_") for f in files) == 2 and sum(f.startswith("b_") for f in files) == 1
    import re
    assert all(re.match(r"^[ab]_\d{8}_\d{6}_\d{3}\.jpg$", f) for f in files)   # đúng mẫu tên train_yolo.camera_of



def test_battery_warning_when_low_and_dropping(caplog):
    from types import SimpleNamespace

    import main as m
    levels = iter([40, 30, 28, 14])
    dev = SimpleNamespace(battery=lambda: (next(levels), True))
    rot = SimpleNamespace(dev=dev)
    p = SimpleNamespace()
    with caplog.at_level("WARNING"):
        m.Pipeline._battery_check(p, rot, 0.0)          # 40%: im lặng
        m.Pipeline._battery_check(p, rot, 100.0)        # < 10 phút: không đọc lại
        m.Pipeline._battery_check(p, rot, 700.0)        # 30% và giảm → cảnh báo
        n1 = caplog.text.count("Pin điện thoại")
        m.Pipeline._battery_check(p, rot, 1400.0)       # 28% giảm → cảnh báo
        m.Pipeline._battery_check(p, rot, 2100.0)       # 14% → cảnh báo
    assert n1 == 1 and caplog.text.count("Pin điện thoại") == 3
