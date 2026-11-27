"""live_view.py — Xem trực tiếp khung phát hiện xe (và biển số khi đã có model) trên camera thật.

Chụp cửa sổ nguồn (config.yaml: source.window_title + cameras) bằng MssSource, chạy Detector (P3), vẽ khung lên
một cửa sổ XEM RIÊNG đặt cạnh cửa sổ nguồn (không bao giờ đè lên — nếu đè, mss sẽ chụp lại chính khung đã vẽ).
Không lưu ảnh nào xuống đĩa, không log biển số. Nhấn q hoặc Esc để thoát.

    .venv\\Scripts\\python.exe tools\\live_view.py
    .venv\\Scripts\\python.exe tools\\live_view.py --seconds 60 --fps 10
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from modules.capture import find_windows, set_dpi_awareness  # noqa: E402
from modules.config import load_config  # noqa: E402
from modules.logging_setup import ensure_utf8_stdio, setup_logging  # noqa: E402
from modules.sources.mss_source import MssSource  # noqa: E402
from modules.viewer import COLORS, draw, fold_ascii  # noqa: E402,F401  (dùng chung với main.py --view)

VIEW_TITLE = "ALPR live view (q: thoat)"


def place_view(src_win, view_w: int, view_h: int, screen_w: int, screen_h: int):
    """Chọn (x, y, scale) để cửa sổ xem nằm bên trái hoặc phải cửa sổ nguồn, không chồng lấn."""
    margin, chrome_w, chrome_h = 8, 16, 40
    left_space = src_win.left - margin
    right_space = screen_w - (src_win.left + src_win.width) - margin
    side_space = max(left_space, right_space) - chrome_w
    s = min(1.0, side_space / view_w, (screen_h - chrome_h) / view_h) if side_space > 50 else 0.0
    if s <= 0.2:
        return None
    x = 0 if left_space >= right_space else src_win.left + src_win.width + margin
    return x, max(0, src_win.top), s


def main() -> int:
    ensure_utf8_stdio()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seconds", type=float, default=0, help="tự thoát sau N giây (0 = chạy tới khi nhấn q)")
    ap.add_argument("--fps", type=float, default=10)
    ap.add_argument("--config", default=str(ROOT / "config.yaml"))
    a = ap.parse_args()
    setup_logging(ROOT / "logs", console=True)
    set_dpi_awareness()
    cfg = load_config(a.config)
    if not cfg.source.cameras and cfg.source.type != "phone":
        print("config.yaml chưa có camera", file=sys.stderr)
        return 2
    from types import SimpleNamespace
    cam = cfg.source.cameras[0] if cfg.source.cameras else SimpleNamespace(id="phone", name="", roi=(0, 0, 1080, 704))

    from modules.detector import Detector
    det = Detector(cfg.detector, cfg.gpu, ROOT)
    det.warmup()
    if cfg.source.type == "phone":
        from modules.sources import create_source
        src = create_source(cfg.source, cfg, ROOT)      # xoay vòng camera iHanoi (thread riêng)
        names = {c.id: c.name or c.id for c in cfg.phone_rotation.cameras}
        print("Xoay vòng:", ", ".join(f"{c.id}={c.code}" for c in cfg.phone_rotation.cameras))
    else:
        src = MssSource(cfg.source.window_title, [cam], expected_window_size=cfg.source.window_size)
        names = {cam.id: cam.name or cam.id}
    from modules.sources.mss_source import MssSource as _M  # noqa: F401

    import ctypes
    sw, sh = ctypes.windll.user32.GetSystemMetrics(0), ctypes.windll.user32.GetSystemMetrics(1)
    if cfg.source.type == "phone" and cfg.phone_rotation.capture == "adb":
        # lấy hình bằng adb → không có cửa sổ nguồn nào phải tránh: đặt góc trên trái, thu cho vừa màn hình
        vw, vh = (cfg.phone_rotation.video_crop or (1080, 704, 0, 0))[:2]
        pl = (0, 0, min(1.0, 0.6 * sw / vw, 0.8 * sh / vh))
    else:
        ws = find_windows(cfg.source.window_title)
        if not ws:
            print(f"Không thấy cửa sổ '{cfg.source.window_title}'", file=sys.stderr)
            return 2
        if ws[0].minimized:
            from modules.capture import restore_window
            print("Cửa sổ nguồn đang bị thu nhỏ — khôi phục lại (không giành focus). Đừng thu nhỏ nó khi đang chạy.")
            if not restore_window(ws[0].hwnd):
                print("Không khôi phục được cửa sổ nguồn", file=sys.stderr)
                return 2
            ws = find_windows(cfg.source.window_title)
        pl = place_view(ws[0], cam.roi[2], cam.roi[3], sw, sh)
        if pl is None:
            print("Không đủ chỗ trống bên cạnh cửa sổ nguồn để đặt cửa sổ xem mà không đè lên — kéo cửa sổ "
                  "nguồn sang một bên màn hình rồi chạy lại.", file=sys.stderr)
            return 2
    vx, vy, scale = pl
    cv2.namedWindow(VIEW_TITLE, cv2.WINDOW_AUTOSIZE)
    cv2.moveWindow(VIEW_TITLE, vx, vy)
    print(f"Cửa sổ xem đặt tại ({vx},{vy}) tỉ lệ {scale:.2f} — không chồng lên cửa sổ nguồn.")

    t_start = time.monotonic()
    nxt = t_start
    fps_ema = 0.0
    last = time.monotonic()
    n = 0
    per_cam, veh_cam, plate_h = {}, {}, {}
    try:
        while True:
            frames = src.read()
            if frames:
                fr = frames[0]
                d = det.process(fr)
                now = time.monotonic()
                fps_ema = 0.9 * fps_ema + 0.1 * (1.0 / max(1e-3, now - last)) if n else 0.0
                last, n = now, n + 1
                view = draw(fr.image, d, det.vehicle_backend, det.plate_path is not None, fps_ema,
                            names.get(fr.camera_id, fr.camera_id))
                per_cam[fr.camera_id] = per_cam.get(fr.camera_id, 0) + 1
                veh_cam[fr.camera_id] = veh_cam.get(fr.camera_id, 0) + len(d.vehicles)
                for v in d.vehicles:
                    for pl in v.plates:                       # chỉ thống kê kích thước, không giữ ảnh/chuỗi biển
                        plate_h.setdefault(fr.camera_id, []).append(pl.box[3] - pl.box[1])
                if scale < 1.0:
                    view = cv2.resize(view, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
                cv2.imshow(VIEW_TITLE, view)
                del fr, frames                    # không giữ frame (C6)
            k = cv2.waitKey(1) & 0xFF
            if k in (ord("q"), 27) or (n > 0 and cv2.getWindowProperty(VIEW_TITLE, cv2.WND_PROP_VISIBLE) < 1):
                break
            if a.seconds and time.monotonic() - t_start >= a.seconds:
                break
            nxt += 1.0 / a.fps
            time.sleep(max(0.0, nxt - time.monotonic()))
    finally:
        src.close()
        cv2.destroyAllWindows()
    print(f"Đã xử lý {n} frame.")
    for cid in per_cam:
        hs = sorted(plate_h.get(cid, []))
        ph = (f" · {len(hs)} biển (cao p50 {hs[len(hs) // 2]}px, min {hs[0]}, max {hs[-1]})" if hs else " · 0 biển")
        print(f"  {cid}: {per_cam[cid]} frame · trung bình {veh_cam[cid] / per_cam[cid]:.1f} xe/frame{ph}")
    ps = det.plate_stats
    sh = sorted(ps["small_heights"])
    print(f"  Tầng biển: phát hiện {ps['raw']} · giữ {ps['kept']} · loại vì cao < {cfg.detector.min_plate_h_px}px "
          f"{ps['too_small']}" + (f" (p50 {sh[len(sh) // 2]}px)" if sh else "") + f" · loại vì tỉ lệ {ps['bad_aspect']}")
    if hasattr(src, "rotator"):
        st = src.rotator.stats
        print(f"  Xoay vòng: mở {st.opened} lần · lỗi {st.open_failures} · lỗi cuối: {st.last_error or '—'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
