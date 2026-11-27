"""Test phần thuần của tools/phone_mirror.py: quy đổi vùng chọn → crop pixel gốc, dựng lệnh scrcpy."""
from pathlib import Path

from tools.phone_mirror import WINDOW_TITLE, build_cmd, crop_from_selection

DEV = (1080, 2340)      # Galaxy A34 dọc
CLIENT = (578, 1252)    # cửa sổ scrcpy đã thu nhỏ (đo thật 2026-11-25)


def test_crop_scales_up_to_device_pixels():
    W, H, X, Y = crop_from_selection((0, 300, 578, 325), CLIENT, DEV)
    assert W == 1080                                 # rộng đúng bằng màn điện thoại
    assert abs(Y - 300 * DEV[1] / CLIENT[1]) <= 2    # ~561
    assert H >= 325 * DEV[1] / CLIENT[1]             # mở rộng ra ngoài, không mất mép
    assert W % 8 == 0 and H % 8 == 0 and X % 2 == 0 and Y % 2 == 0


def test_crop_stays_inside_screen():
    W, H, X, Y = crop_from_selection((570, 1240, 50, 50), CLIENT, DEV)   # sát góc dưới phải, vượt mép
    assert 0 <= X and X + W <= DEV[0] and 0 <= Y and Y + H <= DEV[1]
    W, H, X, Y = crop_from_selection((0, 0, 578, 1252), CLIENT, DEV)     # cả màn hình
    assert (W, H, X, Y) == (1080, 2336, 0, 0) or (W, H) == DEV


def test_crop_never_shrinks_selection():
    for sel in [(13, 401, 211, 97), (100, 100, 7, 9), (1, 1, 576, 300)]:
        W, H, X, Y = crop_from_selection(sel, CLIENT, DEV)
        sx, sy = DEV[0] / CLIENT[0], DEV[1] / CLIENT[1]
        assert X <= sel[0] * sx + 1e-6 and Y <= sel[1] * sy + 1e-6
        assert X + W >= min(DEV[0], (sel[0] + sel[2]) * sx) - 1e-6
        assert Y + H >= min(DEV[1], (sel[1] + sel[3]) * sy) - 1e-6


def test_build_cmd_flags():
    d = Path("C:/x")
    cmd = build_cmd(d, None, screen_off=True, max_fps=15, bitrate="16M", control=True, crop=[1080, 608, 0, 560])
    assert f"--window-title={WINDOW_TITLE}" in cmd and "--always-on-top" in cmd
    assert "--crop=1080:608:0:560" in cmd and "--turn-screen-off" in cmd and "--max-size=0" in cmd
    assert "--mouse=disabled" not in cmd and not any(c.startswith("--serial") for c in cmd)
    cmd2 = build_cmd(d, "ABC", screen_off=False, max_fps=15, bitrate="16M", control=False)
    assert "--mouse=disabled" in cmd2 and "--keyboard=disabled" in cmd2 and "--no-control" not in cmd2
    assert "--serial=ABC" in cmd2 and not any(c.startswith("--crop") for c in cmd2)
