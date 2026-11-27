"""Test bộ xoay vòng camera iHanoi — dùng các dòng OCR THẬT quan sát được ngày 2026-11-25 (model làm rơi chữ có dấu)."""
import threading

import numpy as np
import pytest

from modules.config import ConfigError, parse_config
from modules.phone_rotator import (APP_PACKAGE, OcrLine, PhoneCameraRotator, RotatingSource, RotCam,
                                   adb_text_arg, classify, exit_toast, find_code, fold)
from modules.sources.base import Frame


def L(text, cy, cx=540):
    return OcrLine(text, cx, cy, 0.9)


# Màn hình thật (rút gọn) — cy theo màn 2340 px
HOME = [L("23:49↓", 40, 173), L("Thành ph Hà Ni ", 128, 230), L("16℃", 180), L("Úng dng", 600)]
HOME_EXIT_TOAST = HOME + [L("Nhn BACK ln na đ thoát", 2000)]
NOTIF = [L("23:46↓", 40, 173), L("Thông báo", 150), L("Tt cà", 296), L("Bn chưa có thông báo nào", 737)]
LIST = [L("23:49↓2", 40, 173), L("Camera giao thông", 150), L("Phường Ba Đình", 470),
        L("Chu Văn An - Lê Hồng Phong -", 586), L("C069.10-PTZ", 646)]
SEARCH = [L("23:49↓2", 40, 173), L("nguyen van huyen", 150), L("Hoàng Quc Vit - Nguyn Văn", 306),
          L("Huyên - C161.14-PTZ", 366, 300), L("Nguyn Văn Huyên - Nguyn", 556),
          L("Khánh Toàn - C078.14-PTZ", 616, 330)]
DETAIL = [L("23:50↓<2", 40, 173), L("Chi tit camera", 150), L("LIVE", 874, 92),
          L("Hoàng Quc Vit - Nguyn Văn Huyên -", 986), L("C161.14-PTZ", 1046, 150)]
NOT_FOUND = [L("23:20", 40, 173), L("Duong Dinh Nghe", 150), L("Không tìm thy đa đim phù hp vi", 606)]
ANR = [L("05:41", 40, 173), L("iHanoi không phn hi", 1795), L("Đóng ng dng", 1975), L("Đi", 2110)]   # thật 26/11
PERM = [L("05:48", 40, 173), L("Cho phép iHanoi gi thông báo cho", 1725), L("bn?", 1785), L("Cho phép", 1932),
        L("Không cho phép", 2075)]


@pytest.mark.parametrize("lines,kind", [
    (HOME, "home"), (HOME_EXIT_TOAST, "home"), (NOTIF, "other"), (LIST, "list"),
    (SEARCH, "search"), (DETAIL, "detail"), (NOT_FOUND, "search"), (ANR, "anr"), (DETAIL + ANR, "anr"), (PERM, "perm"),
])
def test_classify_real_ocr(lines, kind):
    assert classify(lines) == kind


def test_exit_toast():
    assert exit_toast(HOME_EXIT_TOAST) and not exit_toast(HOME)


def test_find_code_tolerates_ocr_punctuation():
    assert find_code(SEARCH, "C078.14").cy == 616
    assert find_code([L("C161,14-PTZ", 400)], "C161.14") is not None
    assert find_code(SEARCH, "C999.99") is None


def test_fold_and_adb_text():
    assert fold("Hoàng Quốc Việt Đông") == "hoang quoc viet dong"
    assert adb_text_arg("Nguyễn Văn Huyên") == "nguyen%svan%shuyen"
    assert adb_text_arg("a;rm -rf /") == "arm%s-rf%s"      # không cho ký tự lạ lọt vào lệnh shell


class FakePhone:
    """Mô phỏng iHanoi: home → (search 'camera') → list → (search đường) → results → (tap mã) → detail."""

    def __init__(self, start="home"):
        self.screen = start
        self.typed = ""
        self.fg = APP_PACKAGE
        self.taps, self.backs = [], 0

    # Device API
    def screencap(self):
        return np.zeros((2340, 1080, 3), np.uint8)

    def screen_width(self):
        return 1080

    def foreground_package(self):
        return self.fg

    def launch_app(self, pkg):
        if self.screen != "anr":                 # app treo: mở lại không ăn thua, phải force-stop
            self.fg, self.screen = pkg, "home"

    def force_stop(self, pkg):
        self.force_stops = getattr(self, "force_stops", 0) + 1
        self.fg, self.screen = "launcher", "home"

    def focused_package(self):
        return None if self.screen == "splash" else self.fg

    def text(self, s):
        self.typed = s
        if self.screen == "home_search" and s.lower() == "camera":
            self.screen = "home_search_results"

    def key(self, code):
        if self.screen == "splash":
            raise AssertionError("gửi phím lúc app chưa có cửa sổ focus → ANR")
        if code == 4:
            self.backs += 1
            self.screen = {"detail": "results", "results": "list", "list": "home", "home_search": "home",
                           "home_search_results": "home", "other": "home"}.get(self.screen, "home")
            if self.screen == "home" and self.backs > 50:
                self.fg = "launcher"
        elif code == 66 and self.screen == "list_search":
            self.screen = "results"

    def tap(self, x, y):
        self.taps.append((x, y))
        if self.screen == "perm":
            assert y == 2075, "chỉ được bấm 'Không cho phép'"
            self.fg, self.screen, self.denied = APP_PACKAGE, "home", True
            return
        if self.screen == "home" and (x, y) == (756, 150):
            self.screen = "home_search"
        elif self.screen == "home_search_results" and y > 300:
            self.screen = "list"
        elif self.screen == "list" and (x, y) == (892, 150):
            self.screen = "list_search"
        elif self.screen == "results":
            self.screen = "detail" if y == 366 else "detail_other"


class FakeReader:
    def __init__(self, phone):
        self.p = phone

    def read(self, img):
        s = self.p.screen
        return {"home": HOME, "list": LIST, "results": SEARCH, "detail": DETAIL, "other": NOTIF, "anr": ANR, "perm": PERM,
                "home_search_results": [L("camera", 150), L("Camera", 424, 164), L("giao thông", 470, 164)],
                "detail_other": [L("Chi tit camera", 150), L("C078.14-PTZ", 1046)]}.get(s, [])


class Clock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t

    def sleep(self, dt):
        self.t += dt


CAM = RotCam("hqv_nvh", "C161.14", "Nguyen Van Huyen")


def make(start="home", cams=(CAM,), **kw):
    ph = FakePhone(start)
    clk = Clock()
    rot = PhoneCameraRotator(ph, FakeReader(ph), list(cams), clock=clk, sleep=clk.sleep, **kw)
    return ph, clk, rot


@pytest.mark.parametrize("start", ["home", "other", "detail", "list"])
def test_open_camera_from_any_screen(start):
    ph, _, rot = make(start)
    assert rot.open_camera(CAM), rot.stats.last_error
    assert ph.screen == "detail" and ph.typed == "Nguyen Van Huyen"


def test_open_camera_taps_row_with_code_not_first_row():
    ph, _, rot = make("list")
    cam2 = RotCam("nvh_nkt", "C078.14", "Nguyen Van Huyen")
    assert rot.open_camera(cam2)
    assert ph.taps[-1][1] == 616            # dòng của C078.14, không phải dòng đầu (366)


def test_open_camera_fails_when_code_missing():
    _, _, rot = make("list")
    assert not rot.open_camera(RotCam("x", "C999.99", "Nguyen Van Huyen"))
    assert "C999.99" in rot.stats.last_error


def test_relaunch_when_app_not_foreground():
    ph, _, rot = make("home")
    ph.fg = "launcher"
    assert rot.open_camera(CAM) and ph.fg == APP_PACKAGE


def test_current_only_after_settle_and_session_increments():
    ph, clk, rot = make("list", settle_s=4)
    assert rot.current() is None
    rot._set(CAM)
    assert rot.current() is None            # đang settle (video đang tải)
    clk.t += 4
    cam, s1 = rot.current()
    assert cam.id == "hqv_nvh"
    rot._set(None)
    rot._set(CAM)
    clk.t += 4
    assert rot.current()[1] == s1 + 1


def test_run_cycles_cameras_and_stops():
    cam2 = RotCam("nvh_nkt", "C078.14", "Nguyen Van Huyen")
    ph, clk, rot = make("home", cams=(CAM, cam2), dwell_s=30)
    stop = threading.Event()
    seen = []
    orig = rot._set

    def spy(c):
        orig(c)
        if c is not None:
            seen.append(c.id)
            if len(seen) >= 4:
                stop.set()
    rot._set = spy
    rot.run(stop)
    assert seen == ["hqv_nvh", "nvh_nkt", "hqv_nvh", "nvh_nkt"]
    assert rot.stats.opened == 4 and rot.stats.open_failures == 0 and rot.current() is None


class InnerSource:
    def __init__(self):
        self.n = 0

    def read(self):
        self.n += 1
        img = np.zeros((10, 10, 3), np.uint8)
        return [Frame("roi", img, 1.0, full_window=img)]

    def close(self):
        pass


def test_rotating_source_labels_frames_and_hides_transitions():
    ph, clk, rot = make("list", settle_s=0)
    src = RotatingSource(InnerSource(), rot, own_thread=False)
    assert src.read() == []                 # chưa xem camera nào
    rot._set(CAM)
    fr = src.read()
    assert len(fr) == 1 and fr[0].camera_id == "hqv_nvh" and fr[0].session == rot.session
    rot._set(None)
    assert src.read() == []                 # đang chuyển camera → không frame


def _base_cfg():
    return {"source": {"type": "phone", "window_title": "ALPR iHanoi",
                       "cameras": [{"id": "roi", "roi": [2, 45, 1080, 704]}]},
            "phone_rotation": {"cameras": [{"id": "a", "code": "C161.14", "search": "Nguyen Van Huyen"}]}}


def test_config_phone_rotation_validation():
    cfg = parse_config(_base_cfg())
    assert cfg.phone_rotation.dwell_s == 80 and cfg.phone_rotation.cameras[0].code == "C161.14"
    bad = _base_cfg()
    bad["phone_rotation"]["dwell_s"] = 95
    with pytest.raises(ConfigError, match="dwell_s"):
        parse_config(bad)
    bad = _base_cfg()
    bad["phone_rotation"]["cameras"][0]["code"] = "161.14"
    with pytest.raises(ConfigError, match="code"):
        parse_config(bad)
    bad = _base_cfg()
    bad["phone_rotation"]["cameras"] = []
    with pytest.raises(ConfigError, match="phone_rotation.cameras"):
        parse_config(bad)
    bad = _base_cfg()
    bad["phone_rotation"]["cameras"].append({"id": "b", "code": "C161.14", "search": "x y"})
    with pytest.raises(ConfigError, match="trùng"):
        parse_config(bad)


def test_catalog_loading_dedup_and_ward_filter(tmp_path):
    import json
    from types import SimpleNamespace
    from modules.phone_rotator import load_catalog, rotation_cameras
    cat = tmp_path / "cat.json"
    cat.write_text(json.dumps({"cameras": [
        {"id": "cam_c161_14", "code": "C161.14", "search": "C161.14", "ward": "Phưng Nghĩa Đô"},
        {"id": "cam_c069_10", "code": "C069.10", "search": "C069.10", "ward": "Phung Ba Đình"},
        {"id": "bad", "code": "161.14", "ward": "x"},                     # mã sai định dạng → bỏ
    ]}, ensure_ascii=False), encoding="utf-8")
    assert [c.code for c in load_catalog(cat)] == ["C161.14", "C069.10"]
    assert [c.code for c in load_catalog(cat, ["ba dinh"])] == ["C069.10"]   # OCR mất dấu vẫn khớp
    manual = SimpleNamespace(id="hqv", code="C161.14", search="Nguyen Van Huyen", name="", location="",
                             lat=None, lon=None)
    pr = SimpleNamespace(cameras=[manual], catalog=str(cat), catalog_wards=[])
    cams = rotation_cameras(pr)
    assert [c.code for c in cams] == ["C161.14", "C069.10"] and cams[0].id == "hqv"   # khai báo tay ưu tiên
    pr_empty = SimpleNamespace(cameras=[], catalog=str(cat), catalog_wards=["khong co phuong nay"])
    with pytest.raises(ValueError):
        rotation_cameras(pr_empty)


def test_scan_collapsed_header_detection():
    import importlib.util, sys
    from pathlib import Path
    spec = importlib.util.spec_from_file_location("scan", Path(__file__).parents[1] / "tools" / "scan_ihanoi_catalog.py")
    scan = importlib.util.module_from_spec(spec); spec.loader.exec_module(scan)
    # màn thật 23:59: các phường thu gọn cách nhau ~145px
    collapsed = [L("Camera giao thông", 150), L("Tt cà", 318), L("Phưng Láng", 452, 214),
                 L("Phưng Lĩnh Nam", 596, 270), L("Phưng Long Biên", 742, 278)]
    h = scan.collapsed_header(collapsed, 2340, set())
    assert h is not None and h.cy == 452
    assert scan.collapsed_header(collapsed, 2340, {"phung lang"}).cy == 596      # Láng đã mở → không chạm lại
    # phường đang mở (có camera bên dưới) → không chạm
    opened = [L("Phường Ba Đình", 472, 250), L("Chu Văn An - Lê Hồng Phong -", 586), L("C069.10-PTZ", 646)]
    assert scan.collapsed_header(opened, 2340, set()) is None
    # dòng địa chỉ có dấu phẩy không bị coi là tiêu đề phường
    assert not scan.is_header(L("Phưng Ba Đình, Thành ph Hà Ni", 900), 2340)


def test_find_code_ignores_search_box_containing_code():
    # tìm theo mã: ô tìm kiếm (cy 150) chứa "c053.07" → phải chạm dòng kết quả, không phải ô tìm kiếm
    lines = [L("c053.07", 150), L("X", 150, 954), L("CATP_Phan Đình Phùng-Ca Bc - C053.07-OD", 366)]
    assert find_code(lines, "C053.07").cy == 366
    assert find_code([L("c053.07", 150)], "C053.07") is None


def test_find_code_tolerates_ocr_digit_letter_confusion():
    lines = [L("c069.10", 150), L("Chu Văn An - Lê Hồng Phong -", 306), L("CO69.1O-PTZ", 366, 150),
             L("CATP_Hùng Vương - C063,07-OD", 500)]
    assert find_code(lines, "C069.10").cy == 366          # "CO69.1O" (chữ O) vẫn khớp, bỏ qua ô tìm kiếm
    assert find_code(lines, "C063.07").cy == 500          # dấu phẩy thay dấu chấm
    assert find_code(lines, "C069.11") is None            # không nới lỏng thành khớp nhầm mã khác
    assert find_code([L("C 161 . 14-PTZ", 400)], "C161.14") is not None


def test_keep_awake_missing_scrcpy_is_harmless(tmp_path):
    from modules.phone_rotator import PhoneKeepAwake
    ka = PhoneKeepAwake(tmp_path / "adb.exe")
    assert ka.start() is False
    ka.stop()


@pytest.mark.skipif(__import__("sys").platform != "win32", reason="Windows")
def test_keep_awake_restarts_when_scrcpy_exits(tmp_path):
    import shutil
    import time as _t
    from modules.phone_rotator import PhoneKeepAwake
    shutil.copy(r"C:\Windows\System32\where.exe", tmp_path / "scrcpy.exe")   # exe thoát ngay (giả lập scrcpy chết)
    ka = PhoneKeepAwake(tmp_path / "adb.exe")
    assert ka.start()
    t0 = _t.monotonic()
    while ka.restarts < 1 and _t.monotonic() - t0 < 10:
        _t.sleep(0.1)
    ka.stop()
    assert ka.restarts >= 1


def test_anr_dialog_force_stops_and_reopens_app():
    ph, _, rot = make("anr")
    assert rot.open_camera(CAM), rot.stats.last_error
    assert ph.force_stops == 1 and rot.stats.app_restarts == 1 and ph.screen == "detail"


def test_restart_app_after_repeated_open_failures():
    bad = RotCam("x", "C999.99", "Nguyen Van Huyen")          # mã không có → mở thất bại mãi
    ph, clk, rot = make("list", cams=(bad,) * 5, restart_after_fails=4)
    stop = threading.Event()
    orig = rot.open_camera

    def spy(c):
        if rot.stats.open_failures >= 8:
            stop.set()
        return orig(c)
    rot.open_camera = spy
    rot.run(stop)
    assert rot.stats.app_restarts == 2 and getattr(ph, "force_stops", 0) == 2


def test_permission_dialog_is_denied_not_granted():
    ph, _, rot = make("perm")
    ph.fg = "com.google.android.permissioncontroller"           # hộp thoại hệ thống đang ở trên cùng
    assert rot.open_camera(CAM), rot.stats.last_error
    assert ph.denied and ph.screen == "detail"


def test_no_input_while_app_has_no_focused_window():
    ph, clk, rot = make("splash")
    orig = ph.screencap

    def cap():
        if clk.t >= 4:                         # sau ~4s app hiện trang chủ
            ph.screen = "home" if ph.screen == "splash" else ph.screen
        return orig()
    ph.screencap = cap
    assert rot.open_camera(CAM), rot.stats.last_error


def test_prioritize_repeats_good_cameras_and_keeps_all(tmp_path):
    import json
    from modules.phone_rotator import load_scores, prioritize
    cams = [RotCam(f"cam{i}", f"C{i:03d}.01", "x") for i in range(9)]
    f = tmp_path / "q.json"
    f.write_text(json.dumps({"cameras": {"cam2": {"score": 70}, "cam7": {"score": 55}, "cam4": {"score": 10}}}),
                 encoding="utf-8")
    sc = load_scores(f)
    out = prioritize(cams, sc, 50, 3)
    ids = [c.id for c in out]
    assert set(ids) == {c.id for c in cams}                       # không bỏ camera nào
    assert ids.count("cam2") == 3 and ids.count("cam7") == 3 and ids.count("cam4") == 1
    assert all(a != b for a, b in zip(ids, ids[1:]))              # không ghé 1 camera 2 lần liền
    assert prioritize(cams, {}, 50, 3) == cams and load_scores(tmp_path / "none.json") == {}


def test_locked_phone_reports_and_waits_without_input():
    ph, clk, rot = make("home")
    ph.locked, ph.wakes = True, 0
    ph.is_locked = lambda: ph.locked
    ph.wake = lambda: setattr(ph, "wakes", ph.wakes + 1)
    assert not rot.open_camera(CAM)
    assert "khoá" in rot.stats.last_error and ph.wakes == 1 and ph.taps == [] and ph.backs == 0
    ph.locked = False                                   # người dùng mở khoá → chạy tiếp bình thường
    assert rot.open_camera(CAM), rot.stats.last_error


def _run_two_opens(rot):
    stop = threading.Event()
    opened = []
    orig = rot._set

    def spy(c):
        orig(c)
        if c is not None:
            opened.append(c.id)
            if len(opened) >= 3:
                stop.set()
    rot._set = spy
    rot.run(stop)
    return opened


def test_frozen_video_skips_camera_early():
    """Chạy thật 26/11 17:07: video trong app đứng hình ~45s/80s → bỏ sang camera kế sau freeze_skip_s."""
    ph, clk, rot = make("home", dwell_s=80, settle_s=4, freeze_skip_s=20)
    _run_two_opens(rot)                                   # không có khung mới nào → đứng hình
    assert rot.stats.frozen_skips == 2
    assert 23 <= rot.stats.per_camera_s["hqv_nvh"] / 2 <= 25    # settle 4s + 20s, không phải 80s


def test_moving_video_keeps_full_dwell():
    ph, clk, rot = make("home", dwell_s=80, settle_s=4, freeze_skip_s=20)
    base = clk.sleep

    def sleep_with_motion(dt):
        base(dt)
        rot.note_motion(rot.session)                      # video chạy: luôn có khung mới
    rot.sleep = sleep_with_motion
    _run_two_opens(rot)
    assert rot.stats.frozen_skips == 0
    assert rot.stats.per_camera_s["hqv_nvh"] == pytest.approx(160)


def test_freeze_skip_off_by_default():
    ph, clk, rot = make("home", dwell_s=30)
    _run_two_opens(rot)
    assert rot.stats.frozen_skips == 0 and rot.stats.per_camera_s["hqv_nvh"] == pytest.approx(60)


class SeqSource(InnerSource):
    def __init__(self, values):
        super().__init__()
        self.values = list(values)

    def read(self):
        v = self.values.pop(0)
        img = np.full((90, 160, 3), v, np.uint8)
        return [Frame("roi", img, 1.0, full_window=img)]


def test_rotating_source_reports_motion_only_when_frame_changes():
    ph, clk, rot = make("list", settle_s=0)
    src = RotatingSource(SeqSource([10, 10, 10, 60, 60]), rot, own_thread=False, motion_diff=0.3)
    rot._set(CAM)
    src.read()                                            # khung đầu của phiên = có chuyển động
    assert rot.frozen_for() == 0
    clk.t += 5
    src.read(); src.read()                                # y hệt khung trước → vẫn đứng hình
    assert rot.frozen_for() == pytest.approx(5)
    src.read()                                            # khác hẳn → hết đứng hình
    assert rot.frozen_for() == 0
    rot._set(None)
    assert rot.frozen_for() == 0                          # không xem camera nào


class SlowResultsReader(FakeReader):
    """Kết quả tìm kiếm chỉ hiện ở lần chụp thứ `after` (mạng chậm)."""

    def __init__(self, phone, after):
        super().__init__(phone)
        self.after, self.seen = after, 0

    def read(self, img):
        if self.p.screen == "results":
            self.seen += 1
            if self.seen < self.after:
                return [L("Tìm kiếm", 150)]
        return super().read(img)


@pytest.mark.parametrize("after,ok", [(3, True), (4, False)])
def test_open_camera_waits_for_slow_search_results(after, ok):
    ph = FakePhone("list")
    clk = Clock()
    rot = PhoneCameraRotator(ph, SlowResultsReader(ph, after), [CAM], clock=clk, sleep=clk.sleep)
    assert rot.open_camera(CAM) is ok
    if not ok:
        assert "C161.14" in rot.stats.last_error
