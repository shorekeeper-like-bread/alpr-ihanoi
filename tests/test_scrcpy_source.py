"""modules/sources/scrcpy_source.py: tham số server, cắt vùng video, bỏ khung khi tạm dừng (không cần điện thoại)."""
import time

import numpy as np

from modules.sources import scrcpy_source as S


def test_server_args_raw_stream_and_crop():
    a = S.server_args("5.0.1", "0abc1234", (1080, 1160, 0, 0), 30, 16_000_000)
    assert a[0] == "CLASSPATH=" + S.REMOTE_JAR and "5.0.1" in a and "scid=0abc1234" in a
    for k in ("tunnel_forward=true", "raw_stream=true", "audio=false", "control=false", "crop=1080:1160:0:0",
              "max_fps=30", "video_bit_rate=16000000"):
        assert k in a
    assert not any(x.startswith("crop=") for x in S.server_args("5.0.1", "1", None, 30, 8_000_000))


def _src(monkeypatch, width=1080):
    s = S.ScrcpyStreamSource("adb.exe", (1080, 704, 0, 224), rows=1161)
    monkeypatch.setattr(s, "_screen_width", lambda: width)
    monkeypatch.setattr(s, "start", lambda: None)            # không chạy luồng đọc thật
    return s


def test_stream_crop_even_rows(monkeypatch):
    assert _src(monkeypatch)._stream_crop() == (1080, 1160, 0, 0)
    assert _src(monkeypatch, 1081)._stream_crop() == (1080, 1160, 0, 0)


def test_read_crops_video_and_delivers_once(monkeypatch):
    s = _src(monkeypatch)
    full = np.zeros((1160, 1080, 3), np.uint8)
    s._latest = (time.perf_counter(), time.time(), full)
    fr = s.read()
    assert len(fr) == 1 and fr[0].image.shape == (704, 1080, 3) and fr[0].full_window.shape == (1160, 1080, 3)
    assert s.read() == []                                     # cùng khung → không giao lại


def test_pause_drops_latest(monkeypatch):
    s = _src(monkeypatch)
    s._latest = (time.perf_counter(), time.time(), np.zeros((1160, 1080, 3), np.uint8))
    s.set_active(False)
    assert s.read() == [] and s._latest is None
    s.set_active(True)
    assert s.read() == []


def test_scrcpy_version_parse(monkeypatch):
    class R:
        stdout = "scrcpy 5.0.1 <https://github.com/Genymobile/scrcpy>\n"
    monkeypatch.setattr(S.subprocess, "run", lambda *a, **k: R())
    assert S.scrcpy_version("scrcpy.exe") == "5.0.1"
