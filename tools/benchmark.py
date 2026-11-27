"""benchmark.py — Đo DoD P3: ms/frame (p50/p95) của Detector và VRAM của riêng detector (≤ 2GB).

Nguồn ảnh:
  --live            chụp trực tiếp cửa sổ trong config.yaml (MssSource, chỉ trong RAM — mặc định)
  --replay PATH     thư mục ảnh / video (ReplaySource, mọi ảnh đều được xử lý, không bỏ ảnh trùng)
Mỗi frame đi thẳng vào Detector.process (không qua change detection) để đo tải tối đa.

VRAM: torch.cuda.max_memory_allocated (tensor của PyTorch) và mức dùng GPU toàn máy trước/sau qua NVML
(trên Windows WDDM, NVML thường không báo được VRAM theo từng process → dùng chênh lệch toàn máy, có nhiễu do
app khác). Không lưu ảnh, không log biển số.

    .venv\\Scripts\\python.exe tools\\benchmark.py --seconds 60
    .venv\\Scripts\\python.exe tools\\benchmark.py --replay data\\samples --seconds 30
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from modules.config import load_config  # noqa: E402
from modules.logging_setup import ensure_utf8_stdio, setup_logging  # noqa: E402


def nvml_used_mb() -> float | None:
    try:
        import pynvml
        pynvml.nvmlInit()
        h = pynvml.nvmlDeviceGetHandleByIndex(0)
        return pynvml.nvmlDeviceGetMemoryInfo(h).used / 2**20
    except Exception:  # noqa: BLE001
        return None


def pct(a, q):
    return float(np.percentile(a, q)) if len(a) else float("nan")


def main() -> int:
    ensure_utf8_stdio()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seconds", type=float, default=60)
    ap.add_argument("--replay", help="thư mục ảnh/video thay cho chụp trực tiếp")
    ap.add_argument("--fps", type=float, default=0, help="giới hạn nhịp (0 = nhanh nhất có thể)")
    ap.add_argument("--vram-limit-gb", type=float, default=2.0)
    ap.add_argument("--config", default=str(ROOT / "config.yaml"))
    a = ap.parse_args()
    setup_logging(ROOT / "logs", console=True)
    cfg = load_config(a.config)
    cams = list(cfg.source.cameras)

    used0 = nvml_used_mb()
    import torch
    from modules.detector import Detector
    det = Detector(cfg.detector, cfg.gpu, ROOT)
    det.warmup([c.id for c in cams] or ["replay"])
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    if a.replay:
        from modules.sources.replay_source import ReplaySource
        src = ReplaySource(a.replay, refresh_s=1e-6, cameras=cams if len(cams) == 1 else None, loop=True)
    else:
        from modules.capture import set_dpi_awareness
        from modules.sources.mss_source import MssSource
        set_dpi_awareness()
        src = MssSource(cfg.source.window_title, cams, expected_window_size=cfg.source.window_size)

    det_ms, plate_ms, total_ms, nveh = [], [], [], []
    t_end = time.monotonic() + a.seconds
    nxt = time.monotonic()
    while time.monotonic() < t_end:
        frames = src.read()
        for fr in frames:
            t = time.perf_counter()
            d = det.process(fr)
            total_ms.append((time.perf_counter() - t) * 1000)
            det_ms.append(d.det_ms)
            plate_ms.append(d.plate_ms)
            nveh.append(len(d.vehicles))
        if not frames:
            time.sleep(0.05)
        if a.fps:
            nxt += 1 / a.fps
            time.sleep(max(0.0, nxt - time.monotonic()))
    src.close()

    peak_torch = torch.cuda.max_memory_allocated() / 2**20 if torch.cuda.is_available() else 0.0
    reserved = torch.cuda.memory_reserved() / 2**20 if torch.cuda.is_available() else 0.0
    used1 = nvml_used_mb()
    delta = (used1 - used0) if used0 is not None and used1 is not None else None
    vram_est = max(reserved, delta or 0.0)
    n = len(total_ms)
    print("\n================ KẾT QUẢ benchmark (P3) ================")
    print(f"Nguồn: {'replay ' + a.replay if a.replay else 'trực tiếp ' + repr(cfg.source.window_title)} · "
          f"{n} frame · backend xe {det.vehicle_backend} · biển {det.plate_backend or 'CHƯA CÓ MODEL'} · "
          f"device {det.device} · FP16 {det.half}")
    print(f"Tầng xe (track) : p50 {pct(det_ms, 50):.1f} ms · p95 {pct(det_ms, 95):.1f} ms")
    print(f"Tầng biển       : p50 {pct(plate_ms, 50):.1f} ms · p95 {pct(plate_ms, 95):.1f} ms")
    print(f"Tổng / frame    : p50 {pct(total_ms, 50):.1f} ms · p95 {pct(total_ms, 95):.1f} ms · "
          f"≈ {1000 / pct(total_ms, 50):.0f} frame/s tối đa")
    print(f"Số xe / frame   : trung bình {np.mean(nveh) if nveh else 0:.1f} · max {max(nveh) if nveh else 0}")
    print(f"VRAM            : torch peak {peak_torch:.0f} MiB · torch reserved {reserved:.0f} MiB · "
          f"chênh NVML toàn máy {'%.0f MiB' % delta if delta is not None else 'n/a'}")
    ok = n > 0 and vram_est <= a.vram_limit_gb * 1024
    print(f"DoD VRAM ≤ {a.vram_limit_gb:g} GB : {'PASS' if ok else 'FAIL'} (ước lượng {vram_est:.0f} MiB)")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
