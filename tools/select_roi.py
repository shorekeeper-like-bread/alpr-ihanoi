"""select_roi.py — Chọn vùng camera (ROI) và vùng che timestamp bằng chuột, ghi vào config.yaml (Mục 5.1.3).

Cách dùng (PowerShell, trong web_alpr_system, trình duyệt đang mở trang camera và KHÔNG bị che):
    .\\.venv\\Scripts\\python.exe tools\\select_roi.py                  # tiêu đề cửa sổ lấy từ config.yaml
    .\\.venv\\Scripts\\python.exe tools\\select_roi.py --title "Camera"  # chỉ định từ khoá tiêu đề
    .\\.venv\\Scripts\\python.exe tools\\select_roi.py --list-windows    # xem tiêu đề các cửa sổ đang mở
    .\\.venv\\Scripts\\python.exe tools\\select_roi.py --image shot.png  # chọn trên ảnh chụp cả cửa sổ có sẵn
    thêm --append để giữ các camera cũ, --dry-run để chỉ in YAML mà không ghi file.

Thao tác:
  Bước 1 — kéo chuột quanh từng ảnh camera, Enter/Space để xác nhận mỗi vùng; xong thì nhấn Esc.
  Bước 2 — với mỗi camera: kéo chuột che vùng chữ/giờ đổi liên tục (timestamp, watermark),
           Enter/Space từng vùng, Esc khi xong (không cần che thì nhấn Esc luôn).
  Bước 3 — nhập id, tên, địa chỉ, lat/lon (Enter để dùng giá trị mặc định/bỏ trống).

Toạ độ được lấy bằng đúng cách MssSource dùng lúc chạy (DPI aware + DWM frame bounds) nên khớp pixel.
Config cũ được sao lưu thành config.yaml.bak-YYYYmmdd_HHMMSS trước khi ghi; comment trong file được giữ nguyên.
Ảnh chụp chỉ nằm trong RAM, không lưu xuống đĩa.
"""
from __future__ import annotations

import argparse
import io
import shutil
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from modules.config import ConfigError, parse_config  # noqa: E402
from modules.logging_setup import ensure_utf8_stdio  # noqa: E402


# ============================================================== phần thuần (test được)
def scale_rect(r, s: float) -> list[int]:
    """Đổi rect (x, y, w, h) trên ảnh hiển thị (đã thu nhỏ theo s) về toạ độ ảnh gốc."""
    x, y, w, h = r
    return [int(round(x / s)), int(round(y / s)), max(1, int(round(w / s))), max(1, int(round(h / s)))]


def apply_cameras_to_config(text: str, cameras: list[dict], window_size: tuple[int, int] | None,
                            append: bool = False) -> str:
    """Trả nội dung config.yaml mới với source.cameras (và source.window_size) đã cập nhật.

    Dùng ruamel.yaml round-trip để giữ nguyên comment. Kết quả được validate bằng parse_config;
    lỗi → ConfigError (không ghi gì).
    """
    from ruamel.yaml import YAML
    from ruamel.yaml.comments import CommentedMap, CommentedSeq

    y = YAML()
    y.preserve_quotes = True
    y.width = 4096
    data = y.load(text) or CommentedMap()
    src = data.setdefault("source", CommentedMap())

    def flow(seq):
        s = CommentedSeq(seq)
        s.fa.set_flow_style()
        return s

    new = CommentedSeq()
    if append and src.get("cameras"):
        new.extend(src["cameras"])
    existing = {c["id"] for c in new}
    for cam in cameras:
        if cam["id"] in existing:
            raise ConfigError(f"camera id '{cam['id']}' đã có trong config")
        m = CommentedMap()
        m["id"] = cam["id"]
        m["name"] = cam.get("name", "")
        m["roi"] = flow(cam["roi"])
        m["ignore_masks"] = flow([flow(mm) for mm in cam.get("ignore_masks", [])])
        m["location"] = cam.get("location", "")
        if cam.get("lat") is not None and cam.get("lon") is not None:
            m["lat"] = cam["lat"]
            m["lon"] = cam["lon"]
        new.append(m)
        existing.add(cam["id"])
    src["cameras"] = new
    if window_size is not None:
        src["window_size"] = flow(list(window_size))

    buf = io.StringIO()
    y.dump(data, buf)
    out = buf.getvalue()

    import yaml as pyyaml
    parse_config(pyyaml.safe_load(out))  # raise ConfigError nếu không hợp lệ
    return out


# ============================================================== phần tương tác
def _ask(prompt: str, default: str = "") -> str:
    s = input(f"{prompt}" + (f" [{default}]" if default else "") + ": ").strip()
    return s or default


def _ask_float(prompt: str, lo: float, hi: float) -> float | None:
    while True:
        s = input(f"{prompt} (Enter để bỏ trống): ").strip().replace(",", ".")
        if not s:
            return None
        try:
            v = float(s)
            if lo <= v <= hi:
                return v
        except ValueError:
            pass
        print(f"  Giá trị phải là số trong [{lo}, {hi}]")


def _fit_scale(w: int, h: int, max_w: int, max_h: int) -> float:
    return min(1.0, max_w / w, max_h / h)


def _select_rects(cv2, title: str, img, max_w: int, max_h: int) -> list[list[int]]:
    s = _fit_scale(img.shape[1], img.shape[0], max_w, max_h)
    disp = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else img.copy()
    rects = cv2.selectROIs(title, disp, showCrosshair=True, fromCenter=False)
    cv2.destroyWindow(title)
    return [scale_rect(r, s) for r in rects if r[2] > 0 and r[3] > 0]


def _screen_size() -> tuple[int, int]:
    if sys.platform == "win32":
        import ctypes
        return ctypes.windll.user32.GetSystemMetrics(0), ctypes.windll.user32.GetSystemMetrics(1)
    return 1600, 900


def main() -> int:
    ensure_utf8_stdio()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=str(ROOT / "config.yaml"))
    ap.add_argument("--title", help="từ khoá tiêu đề cửa sổ (mặc định: source.window_title trong config)")
    ap.add_argument("--image", help="chọn trên ảnh chụp cả cửa sổ có sẵn thay vì chụp màn hình")
    ap.add_argument("--append", action="store_true", help="giữ các camera đã có")
    ap.add_argument("--dry-run", action="store_true", help="chỉ in YAML kết quả, không ghi file")
    ap.add_argument("--list-windows", action="store_true", help="liệt kê tiêu đề các cửa sổ đang hiển thị")
    args = ap.parse_args()

    import cv2
    import yaml

    from modules.capture import find_windows, set_dpi_awareness
    set_dpi_awareness()

    if args.list_windows:
        for w in sorted(find_windows(""), key=lambda w: -w.area):
            if w.title.strip():
                print(f"{w.width:>5}x{w.height:<5} {'(min) ' if w.minimized else ''}{w.title}")
        return 0

    cfg_path = Path(args.config)
    text = cfg_path.read_text(encoding="utf-8")
    raw = yaml.safe_load(text) or {}
    title = args.title or (raw.get("source") or {}).get("window_title") or ""

    window_size = None
    if args.image:
        from modules.sources.replay_source import imread_unicode
        full = imread_unicode(args.image)
        if full is None:
            print(f"Không đọc được ảnh {args.image}", file=sys.stderr)
            return 1
    else:
        if not title:
            print("Thiếu --title và config không có source.window_title", file=sys.stderr)
            return 1
        from modules.sources.mss_source import MssSource
        src = MssSource(title, [], refind_every_s=0)
        got = src.grab_full_window()
        src.close()
        if got is None:
            print(f"Không chụp được cửa sổ có tiêu đề chứa '{title}'. Kiểm tra: trình duyệt đang mở, "
                  f"không bị minimized. Dùng --list-windows để xem tiêu đề.", file=sys.stderr)
            return 1
        full, win = got
        window_size = (win.width, win.height)
        print(f"Cửa sổ: '{win.title}' {win.width}x{win.height} tại ({win.left},{win.top})")
    full = full.copy()  # cv2.selectROIs cần ảnh ghi được

    sw, sh = _screen_size()
    max_w, max_h = int(sw * 0.9), int(sh * 0.85)
    print("Bước 1: kéo chuột quanh từng ảnh camera, Enter/Space để xác nhận mỗi vùng, Esc khi xong.")
    rois = _select_rects(cv2, "Chon camera (Enter: xac nhan, Esc: xong)", full, max_w, max_h)
    if not rois:
        print("Không chọn vùng nào — không thay đổi config.")
        return 1

    start = 1
    if args.append:
        start += len((raw.get("source") or {}).get("cameras") or [])
    cameras = []
    for i, roi in enumerate(rois):
        x, y, w, h = roi
        crop = full[y:y + h, x:x + w]
        print(f"\nCamera #{i + 1} ROI {roi}. Bước 2: che vùng timestamp/watermark (Esc nếu không cần).")
        masks = _select_rects(cv2, f"Che timestamp camera {i + 1} (Esc: xong)", crop, max_w, max_h)
        cam_id = _ask("  id", f"cam{start + i:02d}")
        cam = {"id": cam_id, "roi": roi, "ignore_masks": masks,
               "name": _ask("  Tên (vd: Ngã tư A)"),
               "location": _ask("  Địa chỉ (gửi kèm cảnh báo)")}
        lat = _ask_float("  Vĩ độ lat", -90, 90)
        lon = _ask_float("  Kinh độ lon", -180, 180) if lat is not None else None
        if lat is not None and lon is not None:
            cam["lat"], cam["lon"] = lat, lon
        cameras.append(cam)

    try:
        out = apply_cameras_to_config(text, cameras, window_size, append=args.append)
    except ConfigError as e:
        print(str(e), file=sys.stderr)
        return 2

    if args.dry_run:
        print("\n--- config.yaml mới (dry-run, không ghi) ---\n" + out)
        return 0
    backup = cfg_path.with_name(f"{cfg_path.name}.bak-{time.strftime('%Y%m%d_%H%M%S')}")
    shutil.copy2(cfg_path, backup)
    cfg_path.write_text(out, encoding="utf-8")
    print(f"\nĐã ghi {len(cameras)} camera vào {cfg_path} (bản cũ: {backup.name})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
