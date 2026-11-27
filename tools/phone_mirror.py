"""phone_mirror.py — Chiếu màn hình điện thoại Android (app iHanoi) lên PC bằng scrcpy để MssSource chụp.

Camera giao thông Hà Nội hiện chỉ xem được trong app iHanoi trên điện thoại (không có trang web), nên
"cửa sổ trình duyệt" của Mục 5.1 được thay bằng cửa sổ scrcpy có tiêu đề cố định WINDOW_TITLE.
Kiến trúc pipeline không đổi. Chỉ chiếu đúng những gì app hiển thị khi xem bình thường — không tạo thêm request.

Chuẩn bị 1 lần trên điện thoại: bật Tuỳ chọn nhà phát triển → Gỡ lỗi USB; cắm cáp, chọn "Luôn cho phép".

    .venv\\Scripts\\python.exe tools\\phone_mirror.py check              # kiểm tra adb thấy điện thoại
    .venv\\Scripts\\python.exe tools\\phone_mirror.py run                # mở cửa sổ chiếu (Ctrl+C hoặc đóng cửa sổ để dừng)
    .venv\\Scripts\\python.exe tools\\phone_mirror.py run --screen-off   # tắt màn hình điện thoại khi chiếu (tiết kiệm pin)

    .venv\\Scripts\\python.exe tools\\phone_mirror.py fit                # sau khi xoay ngang: cửa sổ về 1:1 pixel

Màn PC 2560x1440 không chứa nổi màn dọc 2340 px → scrcpy thu nhỏ (~55%, mất pixel cho OCR). Xem camera NGANG
toàn màn hình (2340x1080) rồi chạy `fit` để giữ đủ pixel gốc.
Lưu ý: xoay điện thoại / đổi chế độ toàn màn hình làm cửa sổ đổi kích thước → chạy `fit` rồi tools/select_roi.py.
"""
from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import time
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WINDOW_TITLE = "ALPR iHanoi"
DEFAULT_SCRCPY_DIR = ROOT.parent / "tools_ext" / "scrcpy"


def find_scrcpy_dir() -> Path | None:
    env = os.environ.get("ALPR_SCRCPY_DIR")
    for d in ([Path(env)] if env else []) + [DEFAULT_SCRCPY_DIR]:
        if (d / "scrcpy.exe").is_file() and (d / "adb.exe").is_file():
            return d
    exe = shutil.which("scrcpy")
    if exe and (Path(exe).parent / "adb.exe").is_file():
        return Path(exe).parent
    return None


def adb_env() -> dict:
    """Môi trường cho adb/scrcpy. ADB_LIBUSB=1: trên máy này (Samsung, driver WinUSB chung của Windows)
    backend mặc định của adb không thấy điện thoại, backend libusb thì thấy (đã kiểm chứng 2026-11-25).
    Đặt ALPR_ADB_LIBUSB=0 để quay về backend mặc định."""
    env = dict(os.environ)
    env.setdefault("ADB_LIBUSB", os.environ.get("ALPR_ADB_LIBUSB", "1"))
    return env


def _ensure_server(d: Path) -> None:
    """adb server đang chạy với backend khác (vd do công cụ khác khởi động) sẽ không thấy máy → khởi động lại
    nếu server hiện tại không liệt kê thiết bị nào."""
    adb = str(d / "adb.exe")
    out = subprocess.run([adb, "devices"], capture_output=True, text=True, timeout=30, env=adb_env()).stdout
    if len(out.strip().splitlines()) <= 1:
        subprocess.run([adb, "kill-server"], capture_output=True, timeout=30, env=adb_env())
        subprocess.run([adb, "start-server"], capture_output=True, timeout=30, env=adb_env())
        import time
        time.sleep(2)


def adb_devices(d: Path) -> list[tuple[str, str]]:
    """[(serial, state)] — state: device | unauthorized | offline."""
    _ensure_server(d)
    out = subprocess.run([str(d / "adb.exe"), "devices"], capture_output=True, text=True, timeout=30,
                         env=adb_env()).stdout
    rows = []
    for line in out.splitlines()[1:]:
        parts = line.split()
        if len(parts) >= 2:
            rows.append((parts[0], parts[1]))
    return rows


def device_display(d: Path) -> tuple[int, int, int]:
    """(width, height, rotation) của màn điện thoại theo hướng HIỆN TẠI (rotation 0/1/2/3 = 0/90/180/270°)."""
    adb = str(d / "adb.exe")
    sz = subprocess.run([adb, "shell", "wm", "size"], capture_output=True, text=True, timeout=30, env=adb_env()).stdout
    # "Physical size: 1080x2340" (+ "Override size: ..." nếu có) → lấy dòng cuối
    w, h = map(int, sz.strip().splitlines()[-1].split(":")[-1].strip().split("x"))
    disp = subprocess.run([adb, "shell", "dumpsys", "display"], capture_output=True, text=True, timeout=30,
                          env=adb_env()).stdout
    import re
    m = re.search(r"mCurrentOrientation=(\d)", disp)
    rot = int(m.group(1)) if m else 0
    return (h, w, rot) if rot in (1, 3) else (w, h, rot)


def fit_window_1to1(d: Path, use_crop: bool = True) -> int:
    """Đặt vùng hình của cửa sổ scrcpy = đúng độ phân giải điện thoại (1 pixel điện thoại = 1 pixel màn hình),
    nếu vừa màn hình PC. Gọi lại mỗi khi xoay điện thoại."""
    import ctypes
    from ctypes import wintypes
    sys.path.insert(0, str(ROOT))
    from modules.capture import find_windows, set_dpi_awareness, user32
    set_dpi_awareness()
    ws = find_windows(WINDOW_TITLE)
    if not ws:
        print(f"Không thấy cửa sổ '{WINDOW_TITLE}' — chạy 'phone_mirror.py run' trước", file=sys.stderr)
        return 1
    win = ws[0]
    if win.minimized:
        from modules.capture import restore_window
        restore_window(win.hwnd)
        win = find_windows(WINDOW_TITLE)[0]
    dw, dh, rot = device_display(d)
    crop = load_crop() if use_crop else None
    if crop:                       # đang chiếu vùng crop → 1:1 nghĩa là vùng hình = kích thước crop
        dw, dh = crop[0], crop[1]
    u = user32()
    rc = wintypes.RECT()
    u.GetClientRect(win.hwnd, ctypes.byref(rc))
    cw, ch = rc.right - rc.left, rc.bottom - rc.top
    # phần khung (viền + thanh tiêu đề) = kích thước cửa sổ thật (GetWindowRect) - vùng client
    wr = wintypes.RECT()
    u.GetWindowRect(win.hwnd, ctypes.byref(wr))
    fw, fh = (wr.right - wr.left) - cw, (wr.bottom - wr.top) - ch
    sw, sh = ctypes.windll.user32.GetSystemMetrics(0), ctypes.windll.user32.GetSystemMetrics(1)
    print(f"Điện thoại {dw}x{dh} (rotation {rot}) · vùng hình hiện tại {cw}x{ch} · màn PC {sw}x{sh}")
    if dw + fw > sw or dh + fh > sh:
        print("Không vừa màn hình PC ở tỉ lệ 1:1 — xoay ngang điện thoại, hoặc dùng --crop (chỉ chiếu vùng camera)")
        return 1
    x = max(0, (sw - dw - fw) // 2)
    y = max(0, min(wr.top, sh - dh - fh))
    SWP_NOZORDER, SWP_NOACTIVATE = 0x4, 0x10
    u.SetWindowPos(win.hwnd, None, x, y, dw + fw, dh + fh, SWP_NOZORDER | SWP_NOACTIVATE)
    import time
    time.sleep(0.5)
    u.GetClientRect(win.hwnd, ctypes.byref(rc))
    ok = (rc.right, rc.bottom) == (dw, dh)
    print(f"Vùng hình sau khi chỉnh: {rc.right}x{rc.bottom} → {'1:1 OK' if ok else 'CHƯA 1:1'}")
    return 0 if ok else 1


CROP_FILE = ROOT / "phone_mirror.json"   # vùng crop đã chọn (toạ độ pixel gốc của điện thoại)


def _client_capture(hwnd: int):
    """Chụp vùng hình (client area) của cửa sổ scrcpy → (ảnh BGR, (w, h)). Chỉ trong RAM."""
    import ctypes
    from ctypes import wintypes

    import cv2
    import mss
    import numpy as np
    from modules.capture import user32
    u = user32()
    pt = wintypes.POINT(0, 0)
    u.ClientToScreen(hwnd, ctypes.byref(pt))
    rc = wintypes.RECT()
    u.GetClientRect(hwnd, ctypes.byref(rc))
    w, h = rc.right - rc.left, rc.bottom - rc.top
    with mss.MSS() as s:
        img = cv2.cvtColor(np.asarray(s.grab({"left": pt.x, "top": pt.y, "width": w, "height": h})),
                           cv2.COLOR_BGRA2BGR)
    return img, (w, h)


def crop_from_selection(sel: tuple[int, int, int, int], client: tuple[int, int],
                        device: tuple[int, int], align: int = 8) -> tuple[int, int, int, int]:
    """Quy đổi vùng chọn trên cửa sổ (đã thu nhỏ) → crop W,H,X,Y theo pixel gốc của điện thoại.

    Mở rộng ra ngoài (floor đầu, ceil cuối) để không mất mép ảnh camera, rồi căn W/H theo bội số `align`
    (bộ mã hoá video của điện thoại thường cần kích thước chẵn/bội 8) và giữ trong màn hình.
    """
    import math
    x, y, w, h = sel
    cw, ch = client
    dw, dh = device
    sx, sy = dw / cw, dh / ch
    x0, y0 = max(0, math.floor(x * sx)), max(0, math.floor(y * sy))
    x1, y1 = min(dw, math.ceil((x + w) * sx)), min(dh, math.ceil((y + h) * sy))
    W = math.ceil((x1 - x0) / align) * align
    H = math.ceil((y1 - y0) / align) * align
    W, H = min(W, dw), min(H, dh)
    x0, y0 = min(x0, dw - W), min(y0, dh - H)
    x0, y0 = x0 - x0 % 2, y0 - y0 % 2
    return W, H, x0, y0


def pick_crop(d: Path) -> int:
    """Người dùng kéo chuột quanh khung ảnh camera trên cửa sổ chiếu → lưu crop vào phone_mirror.json."""
    import json
    import time

    import cv2
    sys.path.insert(0, str(ROOT))
    from modules.capture import find_windows, set_dpi_awareness
    set_dpi_awareness()
    ws = find_windows(WINDOW_TITLE)
    if not ws:
        print(f"Không thấy cửa sổ '{WINDOW_TITLE}' — chạy 'phone_mirror.py run --no-crop' trước", file=sys.stderr)
        return 1
    dw, dh, rot = device_display(d)
    img, (cw, ch) = _client_capture(ws[0].hwnd)
    if abs(cw / ch - dw / dh) > 0.02:
        print(f"Cửa sổ đang chiếu một vùng crop ({cw}x{ch}) chứ không phải cả màn hình điện thoại ({dw}x{dh}). "
              "Chạy lại 'phone_mirror.py run --no-crop' rồi chọn lại.", file=sys.stderr)
        return 1
    print("Kéo chuột quanh KHUNG ẢNH CAMERA (chỉ phần ảnh, không lấy nút/chữ của app), Enter để xác nhận, "
          "c để huỷ.")
    sel = cv2.selectROI("Chon khung anh camera (Enter: xac nhan, c: huy)", img, showCrosshair=True)
    cv2.destroyAllWindows()
    if sel[2] <= 0 or sel[3] <= 0:
        print("Đã huỷ — không thay đổi gì.")
        return 1
    W, H, X, Y = crop_from_selection(tuple(int(v) for v in sel), (cw, ch), (dw, dh))
    data = {"crop": [W, H, X, Y], "device_size": [dw, dh], "rotation": rot,
            "selected_on_window": [int(v) for v in sel], "window_client": [cw, ch],
            "created": time.strftime("%Y-%m-%d %H:%M:%S")}
    CROP_FILE.write_text(json.dumps(data, indent=1), encoding="utf-8")
    print(f"Crop theo pixel gốc điện thoại: {W}x{H} tại ({X},{Y}) → đã lưu {CROP_FILE.name}. "
          f"Đóng cửa sổ chiếu rồi chạy lại 'phone_mirror.py run'.")
    return 0


def load_crop() -> list[int] | None:
    import json
    try:
        c = json.loads(CROP_FILE.read_text(encoding="utf-8"))["crop"]
        return [int(v) for v in c] if len(c) == 4 else None
    except (OSError, ValueError, KeyError, TypeError):
        return None


def awake_cmd(d: Path, serial: str | None) -> list[str]:
    """scrcpy KHÔNG cửa sổ, KHÔNG video: chỉ giữ điện thoại thức + màn hình sáng khi đang cắm (tự khôi phục cài đặt
    khi thoát). --stay-awake cần control → bật control nhưng tắt chuột/bàn phím."""
    cmd = [str(d / "scrcpy.exe"), "--no-window", "--no-video", "--no-audio", "--stay-awake",
           "--screen-off-timeout=86400", "--mouse=disabled", "--keyboard=disabled"]
    if serial:
        cmd.append(f"--serial={serial}")
    return cmd


def build_cmd(d: Path, serial: str | None, screen_off: bool, max_fps: int, bitrate: str,
              control: bool, crop: list[int] | None = None) -> list[str]:
    cmd = [str(d / "scrcpy.exe"),
           f"--window-title={WINDOW_TITLE}",
           "--always-on-top",           # mss chỉ chụp được phần đang hiển thị trên màn hình
           "--stay-awake",              # điện thoại không ngủ khi đang cắm
           "--disable-screensaver",     # PC không bật screensaver
           "--no-audio",
           f"--max-fps={max_fps}",
           f"--video-bit-rate={bitrate}",  # bitrate cao → ít vỡ nén hơn, tốt cho OCR
           "--max-size=0"]              # giữ độ phân giải gốc của điện thoại
    if screen_off:
        cmd.append("--turn-screen-off")
    if not control:
        # Chỉ xem: KHÔNG dùng --no-control vì scrcpy cấm --stay-awake khi tắt control
        # ("Cannot request to stay awake if control is disabled"). Thay vào đó tắt riêng chuột + bàn phím:
        # click vô tình trên cửa sổ chiếu không còn lọt vào app, mà điện thoại vẫn được giữ thức.
        cmd += ["--mouse=disabled", "--keyboard=disabled"]
    if crop:
        w, h, x, y = crop
        cmd.append(f"--crop={w}:{h}:{x}:{y}")  # chỉ chiếu khung ảnh camera, pixel gốc
    if serial:
        cmd.append(f"--serial={serial}")
    return cmd


def main() -> int:
    for s in (sys.stdout, sys.stderr):
        try:
            s.reconfigure(encoding="utf-8", errors="replace")
        except Exception:  # noqa: BLE001
            pass
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("action", choices=["check", "run", "fit", "pick-crop", "awake"],
                    help="check: kiểm tra kết nối · run: mở cửa sổ chiếu · fit: chỉnh cửa sổ về 1:1 pixel · "
                         "pick-crop: chọn khung ảnh camera để chỉ chiếu vùng đó ở pixel gốc · awake: KHÔNG cửa sổ, "
                         "chỉ giữ điện thoại thức (dùng với phone_rotation.capture: adb)")
    ap.add_argument("--no-crop", action="store_true", help="chiếu cả màn hình, bỏ qua phone_mirror.json")
    ap.add_argument("--serial", help="chọn điện thoại khi cắm nhiều máy")
    ap.add_argument("--screen-off", action="store_true")
    ap.add_argument("--max-fps", type=int, default=15)
    ap.add_argument("--bitrate", default="16M")
    ap.add_argument("--control", action="store_true",
                    help="cho phép chuột/bàn phím PC điều khiển điện thoại. MẶC ĐỊNH TẮT: một cú click vô tình vào "
                         "cửa sổ chiếu từng làm app iHanoi rời màn hình camera (2026-11-25)")
    ap.add_argument("--keep-alive", action="store_true",
                    help="run: scrcpy thoát (rớt USB, điện thoại khởi động lại...) thì tự chờ thiết bị và mở lại, "
                         "rồi chỉnh cửa sổ 1:1 — dùng khi chạy 24/24")
    a = ap.parse_args()

    d = find_scrcpy_dir()
    if d is None:
        print(f"Không tìm thấy scrcpy (cần scrcpy.exe + adb.exe trong {DEFAULT_SCRCPY_DIR} hoặc ALPR_SCRCPY_DIR)",
              file=sys.stderr)
        return 2
    devs = adb_devices(d)
    ready = [s for s, st in devs if st == "device"]
    for s, st in devs:
        hint = {"device": "sẵn sàng", "unauthorized": "CHƯA cho phép — mở khoá điện thoại, chọn 'Luôn cho phép'",
                "offline": "offline — rút cáp cắm lại"}.get(st, st)
        print(f"  {s}: {hint}")
    if not devs:
        print("adb không thấy điện thoại nào. Kiểm tra: cáp USB truyền dữ liệu (không phải cáp chỉ sạc), "
              "đã bật Gỡ lỗi USB, đã chọn chế độ USB 'Truyền tệp' nếu được hỏi.")
    if a.action == "check":
        return 0 if ready else 1
    if a.action == "fit":
        return fit_window_1to1(d, use_crop=not a.no_crop) if ready else 1
    if a.action == "pick-crop":
        return pick_crop(d) if ready else 1
    if not ready and not a.keep_alive:
        return 1
    crop = None if a.no_crop else load_crop()
    if crop:
        print(f"Dùng crop {crop[0]}x{crop[1]} tại ({crop[2]},{crop[3]}) từ {CROP_FILE.name} (bỏ bằng --no-crop)")
    print(f"Mở cửa sổ '{WINDOW_TITLE}'. Trong config.yaml đặt source.window_title: \"{WINDOW_TITLE}\"")
    restarts = 0
    try:
        while True:
            devs = adb_devices(d)
            ready = [s for s, st in devs if st == "device"]
            if not ready:
                if not a.keep_alive:
                    return 1
                print("  chờ điện thoại kết nối lại...", flush=True)
                time.sleep(5)
                continue
            serial = a.serial or (ready[0] if len(ready) > 1 else None)
            if a.action == "awake":
                cmd = awake_cmd(d, serial)
            else:
                cmd = build_cmd(d, serial, a.screen_off, a.max_fps, a.bitrate, control=a.control, crop=crop)
            p = subprocess.Popen(cmd, env=adb_env())
            if a.keep_alive and a.action == "run":
                # cửa sổ mới mở → chỉnh lại 1:1 (scrcpy có thể mở cửa sổ đã thu nhỏ cho vừa màn hình)
                for _ in range(30):
                    time.sleep(1)
                    if p.poll() is not None:
                        break
                    if fit_window_1to1(d, use_crop=not a.no_crop) == 0:
                        break
            rc = p.wait()
            if not a.keep_alive:
                return rc
            restarts += 1
            print(f"  scrcpy thoát (rc={rc}) — khởi động lại lần {restarts} sau 3s", flush=True)
            time.sleep(3)
    except KeyboardInterrupt:
        return 0


if __name__ == "__main__":
    sys.exit(main())
