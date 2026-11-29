"""video_sharpness.py — Video camera iHanoi trên điện thoại THẬT SỰ nét cỡ bao nhiêu điểm ảnh?

Trả lời câu hỏi: có nên xoay ngang / bật toàn màn hình video không? Video hiện chiếm 1080×704 ở màn dọc. Nếu luồng gốc
chỉ nét cỡ màn dọc thì phóng to lên toàn màn hình KHÔNG thêm chi tiết (chỉ phóng to điểm ảnh); nếu luồng gốc nét hơn
thì toàn màn hình (~1650×1080) cho biển to hơn ~1,5 lần thật.

Cách đo "độ phân giải hiệu dụng": phổ Fourier của ảnh; f = tần số (tỉ lệ so với Nyquist) chứa 99,5% năng lượng chi tiết.
Ảnh phóng to từ nguồn nhỏ hầu như không có năng lượng ở tần số cao → f thấp. Số tuyệt đối hơi lệch (nén JPEG thêm tần
số cao, cảnh thật ít chi tiết nhỏ) nên dùng để SO SÁNH: đo màn dọc rồi đo toàn màn hình (--full); nếu "rộng hiệu dụng"
ở toàn màn hình lớn hơn rõ (≥ 1,2 lần) thì xoay ngang có thêm chi tiết thật.

    .venv\\Scripts\\python.exe tools\\video_sharpness.py             # chụp điện thoại qua adb, cắt video_crop (màn dọc)
    .venv\\Scripts\\python.exe tools\\video_sharpness.py --full      # cả màn (sau khi bật toàn màn hình video)
    .venv\\Scripts\\python.exe tools\\video_sharpness.py --image a.png --crop 1650,1080,345,0

Chỉ in số đo — KHÔNG lưu ảnh (ảnh camera có biển số thật).
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import cv2  # noqa: E402
import numpy as np  # noqa: E402


def effective_factor(img: np.ndarray, keep: float = 0.995) -> tuple[float, list[tuple[float, float]]]:
    """→ (f, [(f, % năng lượng chi tiết trong bán kính f)]). f = bán kính tần số nhỏ nhất chứa ≥ keep năng lượng."""
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    g = g.astype(np.float32)
    g -= g.mean()
    h, w = g.shape
    win = np.outer(np.hanning(h), np.hanning(w)).astype(np.float32)
    p = np.abs(np.fft.fftshift(np.fft.fft2(g * win))) ** 2
    yy, xx = np.mgrid[:h, :w]
    r = np.maximum(np.abs(yy - h // 2) / (h / 2), np.abs(xx - w // 2) / (w / 2))
    p[h // 2, w // 2] = 0
    tot = float(p.sum()) or 1.0
    curve, best = [], 1.0
    for f in np.arange(0.05, 1.001, 0.05):
        frac = float(p[r <= f].sum()) / tot
        curve.append((round(float(f), 2), round(100 * frac, 2)))
        if frac >= keep and best == 1.0:
            best = round(float(f), 2)
    return best, curve


def grab_adb(adb: str) -> np.ndarray | None:
    try:
        out = subprocess.run([adb, "exec-out", "screencap", "-p"], capture_output=True, timeout=15).stdout
    except (OSError, subprocess.TimeoutExpired) as e:
        print(f"Không chạy được adb: {e}")
        return None
    img = cv2.imdecode(np.frombuffer(out, np.uint8), cv2.IMREAD_COLOR) if out else None
    if img is None:
        print("adb không trả ảnh — điện thoại đã cắm, mở khoá và cho phép gỡ lỗi USB chưa? (`adb devices`)")
    return img


def main() -> int:
    from modules.logging_setup import ensure_utf8_stdio
    ensure_utf8_stdio()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--image", help="đo ảnh có sẵn thay vì chụp điện thoại")
    ap.add_argument("--crop", help="W,H,X,Y vùng video (mặc định phone_rotation.video_crop trong config)")
    ap.add_argument("--full", action="store_true", help="đo cả màn hình (không cắt)")
    ap.add_argument("--keep", type=float, default=0.995, help="tỉ lệ năng lượng chi tiết (0.99–0.999)")
    ap.add_argument("--config", default=str(ROOT / "config.yaml"))
    a = ap.parse_args()

    from modules.config import load_config
    pr = load_config(a.config).phone_rotation
    if a.image:
        img = cv2.imdecode(np.fromfile(a.image, np.uint8), cv2.IMREAD_COLOR)
    else:
        adb = Path(pr.adb_path)
        img = grab_adb(str(adb if adb.is_absolute() else ROOT / adb))
    if img is None:
        return 2
    H, W = img.shape[:2]
    crop = None
    if not a.full:
        if a.crop:
            crop = tuple(int(v) for v in a.crop.split(","))
        elif getattr(pr, "video_crop", None):
            crop = tuple(pr.video_crop)
            if crop[2] + crop[0] > W or crop[3] + crop[1] > H:
                print(f"video_crop {crop} nằm ngoài màn {W}x{H} (đang xoay ngang?) → đo cả màn hình")
                crop = None
    if crop:
        cw, ch, x, y = crop
        img = img[y:y + ch, x:x + cw]
    h, w = img.shape[:2]
    f, curve = effective_factor(img, a.keep)
    print(f"Vùng đo: {w}x{h} (màn {W}x{H})")
    print("Năng lượng trong bán kính f: " + " · ".join(f"{x:.2f}:{p}%" for x, p in curve[1::2]))
    print(f"Độ phân giải hiệu dụng ≈ {round(w * f)}x{round(h * f)} (f={f:.2f}) — ghi lại số RỘNG HIỆU DỤNG này")
    print("So sánh: đo 1 lần ở màn dọc (mặc định) và 1 lần sau khi bật toàn màn hình video (--full). Toàn màn hình có "
          "rộng hiệu dụng lớn hơn ≥ 1,2 lần → xoay ngang đáng làm; xấp xỉ nhau → luồng gốc chỉ nét cỡ màn dọc, giữ nguyên.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
