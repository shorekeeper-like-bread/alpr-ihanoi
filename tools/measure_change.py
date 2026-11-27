"""measure_change.py — Đo hành vi thay đổi ảnh của trang camera THẬT để chốt `source.change_threshold`.

Chạy MssSource trên cửa sổ + cameras trong config.yaml trong N phút, chỉ ghi SỐ LIỆU (không lưu ảnh nào):
  - Điểm giữa 2 nhịp liên tiếp (mean absdiff 160x90 có mask, đúng công thức của ChangeDetector) → phân bố,
    tỉ lệ nhịp ảnh y hệt (= 0), độ nhiễu nền.
  - "Sự kiện refresh" = nhịp có điểm > noise_floor (web vừa đổi ảnh) → khoảng cách giữa các lần refresh,
    phân bố điểm của sự kiện refresh (nhỏ nhất, p5, p50...).
  - Mô phỏng song song nhiều ngưỡng (global mean, đúng thiết kế Mục 5.1.4) và thước đo cục bộ
    (max của mean theo ô lưới 8x6) → mỗi phương án cho qua bao nhiêu frame, bỏ sót bao nhiêu sự kiện refresh.
Báo cáo in ra màn hình và lưu JSON vào logs/measure_change_YYYYmmdd_HHMMSS.json (chỉ có số, không có ảnh/biển số).

    .venv\\Scripts\\python.exe tools\\measure_change.py --minutes 10
    .venv\\Scripts\\python.exe tools\\measure_change.py --minutes 2 --fake     # thử công cụ với cửa sổ giả
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from modules.capture import CD_H, CD_W, ChangeDetector, _to_gray, build_keep_mask, find_windows, set_dpi_awareness  # noqa: E402
from modules.config import load_config  # noqa: E402
from modules.logging_setup import ensure_utf8_stdio, setup_logging  # noqa: E402
from modules.sources.mss_source import MssSource  # noqa: E402

GLOBAL_THRESHOLDS = [0.2, 0.3, 0.5, 0.8, 1.0, 1.5, 2.0, 3.0]
LOCAL_THRESHOLDS = [2.0, 3.0, 5.0, 8.0]
GRID = (8, 6)  # ô lưới cho thước đo cục bộ: 160x90 → ô 20x15


def local_score(diff: np.ndarray, keep: np.ndarray, grid=GRID) -> float:
    """Max theo ô lưới của mean(absdiff) trên pixel không bị che (thước đo cục bộ — phương án b)."""
    gx, gy = grid
    h, w = diff.shape
    best = 0.0
    for j in range(gy):
        for i in range(gx):
            ys, ye = j * h // gy, (j + 1) * h // gy
            xs, xe = i * w // gx, (i + 1) * w // gx
            k = keep[ys:ye, xs:xe]
            if k.any():
                best = max(best, float(cv2.mean(diff[ys:ye, xs:xe], mask=k)[0]))
    return best


class LocalDetector:
    """Như ChangeDetector nhưng dùng local_score (so với frame đã cho qua gần nhất) — chỉ để mô phỏng."""

    def __init__(self, threshold, force_every_s, masks):
        self.t, self.force, self.masks, self.st = threshold, force_every_s, masks, {}

    def check(self, cam, img, now):
        small = cv2.resize(_to_gray(img), (CD_W, CD_H), interpolation=cv2.INTER_AREA)
        s = self.st.get(cam)
        if s is None or s["shape"] != img.shape[:2]:
            self.st[cam] = {"ref": small, "keep": build_keep_mask(img.shape, self.masks.get(cam, [])),
                            "shape": img.shape[:2], "last": now}
            return True
        sc = local_score(cv2.absdiff(s["ref"], small), s["keep"])
        if sc >= self.t or now - s["last"] >= self.force:
            s["ref"], s["last"] = small, now
            return True
        return False


def pct(a, q, nd=3):
    return round(float(np.percentile(a, q)), nd) if len(a) else None


def main() -> int:
    ensure_utf8_stdio()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--minutes", type=float, default=10)
    ap.add_argument("--fps", type=float)
    ap.add_argument("--noise-floor", type=float, default=0.05,
                    help="điểm > mức này giữa 2 nhịp liên tiếp được coi là web vừa đổi ảnh")
    ap.add_argument("--fake", action="store_true", help="thử công cụ với tools/fake_camera_window.py")
    ap.add_argument("--config", default=str(ROOT / "config.yaml"))
    a = ap.parse_args()
    setup_logging(ROOT / "logs", console=True)
    set_dpi_awareness()
    cfg = load_config(a.config)
    fps = a.fps or cfg.source.capture_fps
    seconds = a.minutes * 60
    force = cfg.source.force_every_s

    fake = None
    if a.fake:
        from bench_capture import _client_roi
        fake = subprocess.Popen([sys.executable, str(ROOT / "tools" / "fake_camera_window.py"),
                                 "--seconds", str(seconds + 8)])
        title = "ALPR FAKE CAMERA"
        for _ in range(100):
            time.sleep(0.1)
            if find_windows(title):
                break
        time.sleep(1.0)
        w = find_windows(title)[0]
        cameras = [SimpleNamespace(id="fake", roi=_client_roi(w.hwnd, w))]
        masks = {"fake": [(0, 0, 220, 30)]}
    elif cfg.source.type == "phone":
        # điện thoại: đo camera ĐANG MỞ trong iHanoi (không xoay vòng), đúng nguồn hình khi chạy thật (adb/cửa sổ)
        from modules.phone_rotator import make_phone_capture
        title = "điện thoại (" + cfg.phone_rotation.capture + ")"
        cameras = [SimpleNamespace(id="phone")]
        masks = {"phone": list(cfg.source.cameras[0].ignore_masks) if cfg.source.cameras else []}
    else:
        title = cfg.source.window_title
        cameras = list(cfg.source.cameras)
        masks = {c.id: list(c.ignore_masks) for c in cameras}
        if not cameras:
            print("config.yaml chưa có camera — chạy tools/select_roi.py trước", file=sys.stderr)
            return 2

    if cfg.source.type == "phone" and not a.fake:
        src = make_phone_capture(cfg, ROOT, camera_id="phone")
        if seconds > 85:
            print("CẢNH BÁO: app iHanoi tự thoát màn camera sau ~90s — đo > 85s sẽ lẫn màn danh sách", file=sys.stderr)
    else:
        src = MssSource(title, cameras, expected_window_size=None if a.fake else cfg.source.window_size)
    gdet = {t: ChangeDetector(t, force, masks) for t in GLOBAL_THRESHOLDS}
    ldet = {t: LocalDetector(t, force, masks) for t in LOCAL_THRESHOLDS}
    prev: dict[str, np.ndarray] = {}
    keeps: dict[str, np.ndarray] = {}
    tick_scores = defaultdict(list)        # điểm global giữa 2 nhịp liên tiếp
    tick_local = defaultdict(list)
    events = defaultdict(list)             # (t, global, local) của sự kiện refresh
    g_pass = defaultdict(lambda: defaultdict(int))
    l_pass = defaultdict(lambda: defaultdict(int))
    g_miss = defaultdict(lambda: defaultdict(int))   # sự kiện refresh mà phương án không cho qua
    l_miss = defaultdict(lambda: defaultdict(int))
    shapes = {}
    empty = 0

    print(f"Đo {a.minutes:g} phút trên '{title}' ({len(cameras)} camera) ở {fps:g} fps — không lưu ảnh nào.")
    t0 = nxt = time.monotonic()
    last_print = t0
    try:
        while (now := time.monotonic()) - t0 < seconds:
            frames = src.read()
            if not frames:
                empty += 1
            for fr in frames:
                cam, img = fr.camera_id, fr.image
                shapes[cam] = img.shape[:2]
                small = cv2.resize(_to_gray(img), (CD_W, CD_H), interpolation=cv2.INTER_AREA)
                if cam not in keeps or keeps[cam].shape != small.shape:
                    keeps[cam] = build_keep_mask(img.shape, masks.get(cam, []))
                is_event, gs, ls = False, None, None
                if cam in prev:
                    d = cv2.absdiff(prev[cam], small)
                    gs = float(cv2.mean(d, mask=keeps[cam])[0])
                    ls = local_score(d, keeps[cam])
                    tick_scores[cam].append(gs)
                    tick_local[cam].append(ls)
                    is_event = gs > a.noise_floor
                    if is_event:
                        events[cam].append((round(now - t0, 2), round(gs, 3), round(ls, 3)))
                prev[cam] = small
                for t, dd in gdet.items():
                    ok = dd.check(cam, img, now)[0]
                    g_pass[cam][t] += ok
                    g_miss[cam][t] += is_event and not ok
                for t, dd in ldet.items():
                    ok = dd.check(cam, img, now)
                    l_pass[cam][t] += ok
                    l_miss[cam][t] += is_event and not ok
            if now - last_print >= 30:
                last_print = now
                ev = {c: len(v) for c, v in events.items()}
                print(f"  {now - t0:5.0f}s · sự kiện refresh đến giờ: {ev}", flush=True)
                for c in (cameras_ids := [cc.id for cc in cameras]):
                    last_ev = events[c][-1][0] if events[c] else 0.0
                    if now - t0 - last_ev >= 60:
                        print(f"  CẢNH BÁO: camera {c} không đổi gì {now - t0 - last_ev:.0f}s — video đứng hình, "
                              "app rời màn hình camera, hoặc cửa sổ bị thu nhỏ/che?", flush=True)
            nxt += 1 / fps
            time.sleep(max(0.0, nxt - time.monotonic()))
    except KeyboardInterrupt:
        print("Dừng sớm (Ctrl+C) — báo cáo phần đã đo")
    finally:
        src.close()
        if fake:
            fake.terminate()

    elapsed = time.monotonic() - t0
    report = {"elapsed_s": round(elapsed, 1), "fps": fps, "noise_floor": a.noise_floor,
              "force_every_s": force, "empty_ticks": empty, "cameras": {}}
    print("\n================ KẾT QUẢ measure_change ================")
    print(f"Thời gian {elapsed:.0f}s · nhịp rỗng (mất/thu nhỏ cửa sổ) {empty}")
    for cam in sorted(tick_scores):
        ts = np.array(tick_scores[cam])
        ev = events[cam]
        evg = np.array([e[1] for e in ev])
        evl = np.array([e[2] for e in ev])
        gaps = np.diff([e[0] for e in ev]) if len(ev) > 1 else np.array([])
        static = ts[ts <= a.noise_floor]
        c = {
            "roi_shape_hw": list(shapes.get(cam, ())),
            "ticks": int(len(ts)),
            "pct_ticks_identical": round(100 * float((ts == 0).mean()), 1) if len(ts) else None,
            "static_noise_p99": pct(static, 99),
            "refresh_events": len(ev),
            "refresh_interval_s": {"p50": pct(gaps, 50), "min": pct(gaps, 0), "max": pct(gaps, 100)},
            "event_global_score": {q: pct(evg, q) for q in (0, 5, 25, 50)},
            "event_local_score": {q: pct(evl, q) for q in (0, 5, 25, 50)},
            "global": {str(t): {"passed": g_pass[cam][t], "missed_events": g_miss[cam][t]} for t in GLOBAL_THRESHOLDS},
            "local": {str(t): {"passed": l_pass[cam][t], "missed_events": l_miss[cam][t]} for t in LOCAL_THRESHOLDS},
        }
        report["cameras"][cam] = c
        print(f"\nCamera {cam} · ROI {c['roi_shape_hw']} (h,w) · {c['ticks']} nhịp · "
              f"{c['pct_ticks_identical']}% nhịp ảnh y hệt · nhiễu nền p99 {c['static_noise_p99']}")
        print(f"  Sự kiện refresh: {len(ev)} · khoảng cách p50 {c['refresh_interval_s']['p50']}s "
              f"(min {c['refresh_interval_s']['min']}, max {c['refresh_interval_s']['max']})")
        f = lambda d: " ".join(f"p{k}={v:.2f}" if v is not None else f"p{k}=-" for k, v in d.items())  # noqa: E731
        print(f"  Điểm global của sự kiện: {f(c['event_global_score'])}")
        print(f"  Điểm local  của sự kiện: {f(c['event_local_score'])}")
        print("  Phương án                cho qua   bỏ sót sự kiện refresh")
        for t in GLOBAL_THRESHOLDS:
            print(f"    global >= {t:<4}          {g_pass[cam][t]:>6}   {g_miss[cam][t]:>6}")
        for t in LOCAL_THRESHOLDS:
            print(f"    local  >= {t:<4}          {l_pass[cam][t]:>6}   {l_miss[cam][t]:>6}")
    out = ROOT / "logs" / f"measure_change_{time.strftime('%Y%m%d_%H%M%S')}.json"
    out.write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"\nĐã lưu số liệu (không có ảnh): {out}")
    return 0


if __name__ == "__main__":
    sys.path.insert(0, str(ROOT / "tools"))
    sys.exit(main())
