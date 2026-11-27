"""P5 — aggregator: finalize, fast-path ALERT, xoá buffer khi NONE, SUSPECT cần ≥2 lần, cooldown, giới hạn track,
fallback gán track khi ID không tin cậy, watchlist hot-reload + chuẩn hoá."""
import os
import time

import numpy as np
import pytest

from modules.aggregator import Aggregator, WatchlistManager
from modules.ocr_engine import PlateReadItem
from modules.sources.base import Frame


class Clock:
    def __init__(self, t=1000.0):
        self.t = t

    def __call__(self):
        return self.t


def item(text, conf=0.9, track=1, cam="cam", ts=None, clk=None, reliable=True):
    img = np.zeros((90, 160, 3), np.uint8)
    full = np.zeros((200, 300, 3), np.uint8)
    t = ts if ts is not None else (clk.t if clk else time.time())
    fr = Frame(cam, img, t, full_window=full)
    return PlateReadItem(cam, track, text, conf, 0, img[:20, :60].copy(), (10, 10, 70, 30), (0, 0, 160, 90), "car",
                         t, reliable, fr)


@pytest.fixture()
def wl(tmp_path):
    p = tmp_path / "wl.txt"
    p.write_text("51F-123.45  # xe tôi\n30A99999\n", encoding="utf-8")
    return WatchlistManager(p, 85, reload_every_s=0, clock=Clock())


def make(wl, **kw):
    clk = kw.pop("clk", Clock())
    events = []
    agg = Aggregator(wl, events.append, clock=clk, **kw)
    return agg, events, clk


def test_fast_path_alert_immediately_and_only_once(wl):
    agg, ev, clk = make(wl)
    agg.add(item("51F12345", clk=clk))
    assert len(ev) == 1 and ev[0].level == "ALERT" and ev[0].plate_watch == "51F12345"
    assert ev[0].raw_jpeg and ev[0].frame_jpeg and ev[0].crop_jpeg       # evidence giữ JPEG trong RAM
    agg.add(item("51F12345", clk=clk))
    clk.t += 10
    agg.tick()                                   # finalize: vote ra cùng biển → không báo lại
    assert len(ev) == 1 and not agg.buffers


def test_finalize_by_timeout_votes_multiple_reads(wl):
    agg, ev, clk = make(wl, track_timeout_s=4)
    for t in ("51F12B45", "51F12845", "61F12345"):        # không lần nào khớp chính xác
        agg.add(item(t, 0.5, clk=clk))
    agg.add(item("51F12345", 0.4, clk=clk))                 # khớp → fast path
    assert len(ev) == 1


def test_vote_recovers_plate_no_single_read_got_right(wl):
    """Mục 5.6: không lần đọc nào đúng (mỗi lần sai 1 ký tự ở VỊ TRÍ KHÁC NHAU) → vote theo ký tự ra đúng biển."""
    agg, ev, clk = make(wl, track_timeout_s=4)
    for t in ("51F12395", "51F17345", "51F12346"):
        agg.add(item(t, 0.8, clk=clk))
    assert ev == []                                     # không lần nào khớp chính xác → chưa có fast path
    clk.t += 5
    agg.tick()
    assert len(ev) == 1 and ev[0].level == "ALERT" and ev[0].plate_read == "51F12345" and ev[0].n_reads == 3
    assert not agg.buffers                              # buffer luôn bị xoá sau finalize


def test_none_deletes_buffer_and_does_not_alert(wl):
    agg, ev, clk = make(wl, track_timeout_s=4)
    agg.add(item("43C55555", clk=clk))
    assert len(agg.buffers) == 1
    clk.t += 5
    agg.tick()
    assert ev == [] and agg.buffers == {} and agg.stats["none"] == 1


def test_finalize_when_max_reads(wl):
    agg, ev, clk = make(wl, max_reads_per_track=3)
    for _ in range(3):
        agg.add(item("43C55555", clk=clk))
    assert agg.buffers == {} and agg.stats["tracks_finalized"] == 1


def test_suspect_needs_two_hits_within_10_minutes(wl):
    agg, ev, clk = make(wl, track_timeout_s=4, suspect_min_hits=2, cooldown_s=300)
    agg.add(item("51F12346", track=1, clk=clk))             # sai 1 ký tự → SUSPECT
    clk.t += 5; agg.tick()
    assert ev == [] and agg.stats["suspect_pending"] == 1
    agg.add(item("51F12346", track=2, clk=clk))             # lần thứ 2 (track khác) trong 10 phút
    clk.t += 5; agg.tick()
    assert len(ev) == 1 and ev[0].level == "SUSPECT" and ev[0].plate_watch == "51F12345"
    # quá 10 phút giữa 2 lần → không báo
    agg3, ev3, clk3 = make(wl, track_timeout_s=4, suspect_min_hits=2)
    agg3.add(item("51F12346", track=1, clk=clk3)); clk3.t += 5; agg3.tick()
    clk3.t += 700
    agg3.add(item("51F12346", track=2, clk=clk3)); clk3.t += 5; agg3.tick()
    assert ev3 == []


def test_cooldown_per_plate_and_camera(wl):
    agg, ev, clk = make(wl, cooldown_s=300)
    agg.add(item("51F12345", track=1, cam="a", clk=clk))
    agg.add(item("51F12345", track=2, cam="a", clk=clk))     # cùng xe/camera, track mới → chặn bởi cooldown
    agg.add(item("51F12345", track=3, cam="b", clk=clk))     # camera khác → báo
    assert [e.camera_id for e in ev] == ["a", "b"] and agg.stats["cooldown_suppressed"] == 1
    clk.t += 301
    agg.add(item("51F12345", track=4, cam="a", clk=clk))
    assert len(ev) == 3


def test_max_active_tracks_forces_oldest_finalize(wl):
    agg, ev, clk = make(wl, max_active_tracks=3, track_timeout_s=100)
    for i in range(5):
        clk.t += 1
        agg.add(item("43C55555", track=i, clk=clk))
    assert len(agg.buffers) == 3 and agg.stats["forced_finalize"] == 2
    assert ("cam", 0) not in agg.buffers and ("cam", 4) in agg.buffers


def test_fallback_groups_similar_text_when_tracking_unreliable(wl):
    agg, ev, clk = make(wl, track_timeout_s=15)
    agg.add(item("43C55555", track=None, clk=clk, reliable=False))
    clk.t += 3
    agg.add(item("43C55556", track=7, clk=clk, reliable=False))     # ID không tin → gộp theo chuỗi tương tự
    clk.t += 3
    agg.add(item("29A11111", track=None, clk=clk, reliable=False))  # chuỗi khác → track mới
    assert len(agg.buffers) == 2
    assert sorted(len(b.reads) for b in agg.buffers.values()) == [1, 2]


def test_watchlist_normalizes_and_warns_by_line(tmp_path, caplog):
    p = tmp_path / "wl.txt"
    p.write_text("# xe mất\n51O-123.45\n\nABC\n30A-999.99 # ok\n", encoding="utf-8")
    with caplog.at_level("WARNING"):
        m = WatchlistManager(p, 85, reload_every_s=0, clock=Clock())
    assert m.watchlist.plates == ["30A99999", "51D12345", "ABC"]
    assert m.match("51D12345").level == "ALERT"          # đọc từ camera luôn ra D → giờ khớp chính xác được
    msgs = " ".join(r.getMessage() for r in caplog.records)
    assert "dòng 2" in msgs and "dòng 4" in msgs
    assert "51O" not in msgs and "ABC" not in msgs        # không in biển ra log


def test_watchlist_hot_reload_on_mtime(tmp_path):
    p = tmp_path / "wl.txt"
    p.write_text("51F12345\n", encoding="utf-8")
    clk = Clock()
    m = WatchlistManager(p, 85, reload_every_s=30, clock=clk)
    assert m.match("30A99999").level == "NONE"
    p.write_text("51F12345\n30A99999\n", encoding="utf-8")
    os.utime(p, (time.time() + 5, time.time() + 5))
    clk.t += 10
    assert m.reload() is False                  # chưa tới 30s
    clk.t += 25
    assert m.reload() is True and m.match("30A99999").level == "ALERT"
    p.unlink()
    clk.t += 31
    assert m.reload() is False and m.match("30A99999").level == "ALERT"   # file mất → giữ danh sách cũ
