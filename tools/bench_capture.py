"""bench_capture.py — Đo DoD P2: chạy MssSource + CaptureWorker (T0) N giây, kiểm tra nhịp chụp và CPU.

DoD (Mục 9, P2): ổn định ở capture_fps ±10%, CPU < 15%.
  - "fps" = số nhịp chụp/giây của T0 (mỗi nhịp chụp cả cửa sổ 1 lần rồi cắt mọi ROI). Kiểm tra cả tổng thể
    lẫn từng cửa sổ 10 giây (độ ổn định).
  - "CPU" = CPU của process này / tổng số lõi logic (tỉ lệ trên toàn máy, như Task Manager hiển thị).
    In thêm % trên 1 lõi để tham khảo.

Cách dùng:
    .venv\\Scripts\\python.exe tools\\bench_capture.py --fake            # tự mở cửa sổ camera giả
    .venv\\Scripts\\python.exe tools\\bench_capture.py                   # dùng window_title + cameras trong config.yaml
    .venv\\Scripts\\python.exe tools\\bench_capture.py --seconds 60 --fps 10
Không ghi ảnh nào xuống đĩa. Exit 0 nếu đạt DoD.
"""
from __future__ import annotations

import argparse
import os
import queue
import statistics
import subprocess
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import psutil  # noqa: E402

from modules.capture import CaptureWorker, ChangeDetector, find_windows, set_dpi_awareness  # noqa: E402
from modules.config import load_config  # noqa: E402
from modules.logging_setup import ensure_utf8_stdio, setup_logging  # noqa: E402
from modules.sources.mss_source import MssSource  # noqa: E402


def _client_roi(hwnd: int, win) -> tuple[int, int, int, int]:
    """ROI = vùng client (ảnh) của cửa sổ giả, tính theo toạ độ tương đối với khung cửa sổ."""
    import ctypes
    from ctypes import wintypes

    from modules.capture import user32
    pt = wintypes.POINT(0, 0)
    user32().ClientToScreen(hwnd, ctypes.byref(pt))
    rc = wintypes.RECT()
    user32().GetClientRect(hwnd, ctypes.byref(rc))
    return pt.x - win.left, pt.y - win.top, rc.right - rc.left, rc.bottom - rc.top


class TimedSource:
    """Bọc source để đo thời gian mỗi lần read() (chụp + cắt ROI)."""

    def __init__(self, inner):
        self.inner, self.ms, self.tick_times = inner, [], []

    @property
    def exhausted(self):
        return self.inner.exhausted

    def read(self):
        t = time.perf_counter()
        out = self.inner.read()
        self.ms.append((time.perf_counter() - t) * 1000)
        self.tick_times.append(time.monotonic())
        return out

    def close(self):
        self.inner.close()


def main() -> int:
    ensure_utf8_stdio()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seconds", type=float, default=60)
    ap.add_argument("--fps", type=float, help="mặc định source.capture_fps trong config")
    ap.add_argument("--fake", action="store_true", help="mở cửa sổ camera giả (tools/fake_camera_window.py)")
    ap.add_argument("--config", default=str(ROOT / "config.yaml"))
    a = ap.parse_args()
    setup_logging(ROOT / "logs", console=True)
    set_dpi_awareness()
    cfg = load_config(a.config)
    fps = a.fps or cfg.source.capture_fps

    fake_proc = None
    if a.fake:
        fake_proc = subprocess.Popen([sys.executable, str(ROOT / "tools" / "fake_camera_window.py"),
                                      "--seconds", str(a.seconds + 8)])
        title = "ALPR FAKE CAMERA"
        win = None
        for _ in range(100):
            time.sleep(0.1)
            ws = [w for w in find_windows(title) if w.area > 0]
            if ws:
                win = ws[0]
                break
        if win is None:
            print("Không mở được cửa sổ giả", file=sys.stderr)
            fake_proc.kill()
            return 2
        time.sleep(1.0)                                   # chờ cửa sổ vẽ xong, lên topmost
        win = [w for w in find_windows(title)][0]
        roi = _client_roi(win.hwnd, win)
        cameras = [SimpleNamespace(id="fake", roi=roi)]
        masks = {"fake": [(0, 0, 220, 30)]}
        print(f"Cửa sổ giả {win.width}x{win.height}, ROI client {roi}")
    else:
        title = cfg.source.window_title
        cameras = cfg.source.cameras
        masks = {c.id: list(c.ignore_masks) for c in cameras}

    src = TimedSource(MssSource(title, cameras, expected_window_size=None if a.fake else cfg.source.window_size))
    det = ChangeDetector(cfg.source.change_threshold, cfg.source.force_every_s, masks)
    frame_q: queue.Queue = queue.Queue(maxsize=4)
    stop = threading.Event()
    worker = CaptureWorker(src, frame_q, stop, capture_fps=fps, detector=det)

    consumed = [0]

    def consumer():                                       # giả lập T1 lấy frame ra
        while True:
            item = frame_q.get()
            if item is None:
                return
            consumed[0] += 1

    proc = psutil.Process()
    proc.cpu_percent(None)
    t_cons = threading.Thread(target=consumer, name="T1-fake", daemon=True)
    t_cap = threading.Thread(target=worker.run, name="T0-capture", daemon=True)
    t_start = time.monotonic()
    t_cons.start()
    t_cap.start()
    rss0 = proc.memory_info().rss
    time.sleep(a.seconds)
    stop.set()
    t_cap.join(5)
    t_cons.join(5)
    elapsed = time.monotonic() - t_start
    cpu_one_core = proc.cpu_percent(None)
    ncpu = psutil.cpu_count(logical=True) or 1
    cpu_sys = cpu_one_core / ncpu
    rss1 = proc.memory_info().rss
    src.close()
    if fake_proc:
        fake_proc.terminate()

    st = worker.stats
    tt = src.tick_times
    fps_all = (len(tt) - 1) / (tt[-1] - tt[0]) if len(tt) > 1 else 0.0
    windows = []
    w0 = tt[0] if tt else 0
    while tt and w0 + 10 <= tt[-1] + 1e-9:
        n = sum(1 for t in tt if w0 <= t < w0 + 10)
        windows.append(n / 10)
        w0 += 10
    ms = sorted(src.ms)
    p = lambda q: ms[min(len(ms) - 1, int(q * len(ms)))] if ms else 0.0  # noqa: E731

    lo, hi = fps * 0.9, fps * 1.1
    fps_ok = lo <= fps_all <= hi and all(lo <= w <= hi for w in windows)
    cpu_ok = cpu_sys < 15.0
    print("\n================ KẾT QUẢ bench_capture ================")
    print(f"Thời gian chạy       : {elapsed:.1f}s · mục tiêu {fps:g} fps (±10% → {lo:.1f}–{hi:.1f})")
    print(f"Nhịp chụp thực tế    : {fps_all:.2f} fps · theo từng 10s: {[round(w, 1) for w in windows]}")
    print(f"Thời gian read()     : p50 {p(.5):.1f} ms · p95 {p(.95):.1f} ms · max {ms[-1] if ms else 0:.1f} ms")
    print(f"CPU process          : {cpu_sys:.1f}% toàn máy ({ncpu} lõi logic) · {cpu_one_core:.1f}% trên 1 lõi")
    print(f"RAM process          : {rss0 / 2**20:.0f} → {rss1 / 2**20:.0f} MiB")
    print(f"Frame                : thấy {st.frames_seen} · qua {st.frames_passed} {st.pass_reasons} · "
          f"bỏ do không đổi {st.frames_skipped_unchanged} · bỏ do queue đầy {st.frames_dropped_queue} · "
          f"nhịp rỗng {st.empty_reads} · lỗi {st.read_errors} · T1 giả nhận {consumed[0]}")
    if st.frames_seen:
        print(f"Tỉ lệ frame bị bỏ vì không đổi: {100 * st.frames_skipped_unchanged / st.frames_seen:.1f}%")
    print(f"DoD nhịp chụp ±10%   : {'PASS' if fps_ok else 'FAIL'}")
    print(f"DoD CPU < 15%        : {'PASS' if cpu_ok else 'FAIL'}")
    return 0 if fps_ok and cpu_ok and st.frames_seen > 0 else 1


if __name__ == "__main__":
    sys.exit(main())
