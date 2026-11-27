"""scan_ihanoi_catalog.py — Lập danh mục TOÀN BỘ camera trong app iHanoi (mã, tên, địa chỉ, phường).

Cuộn chậm màn "Camera giao thông" từ đầu đến cuối, OCR từng trang (RapidOCR, ảnh chỉ trong RAM), gom các dòng có
mã camera (Cddd.dd). Tên/địa chỉ lấy theo vị trí dòng quanh mã (OCR hay làm rơi chữ có dấu → tên chỉ để tham khảo;
mở camera dùng MÃ, đã kiểm chứng tìm theo mã ra đúng camera).
Kết quả: data/ihanoi_cameras.json (thông tin công khai về vị trí camera, không có dữ liệu cá nhân).

    .venv\\Scripts\\python.exe tools\\scan_ihanoi_catalog.py
    .venv\\Scripts\\python.exe tools\\scan_ihanoi_catalog.py --max-pages 5    # thử nhanh
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from modules.logging_setup import ensure_utf8_stdio  # noqa: E402

CODE_RE = re.compile(r"C\s*(\d{3})\s*[.,]\s*(\d{2})", re.I)


def parse_page(lines, screen_h: int) -> list[dict]:
    """Từ các dòng OCR của 1 trang danh sách → [{code, name, address, ward, cy}] (theo thứ tự trên màn)."""
    from modules.phone_rotator import fold
    lines = sorted((l for l in lines if l.cy > screen_h * 0.09), key=lambda l: l.cy)  # bỏ thanh tiêu đề
    out = []
    ward = None
    for i, l in enumerate(lines):
        f = fold(l.text)
        # tiêu đề nhóm "Phường Ba Đình": ngắn, không dấu phẩy (dòng 2 của địa chỉ thì có dấu phẩy)
        if re.match(r"^\s*(phuong|xa|ph\w*ng)\b", f) and "," not in l.text and len(l.text) < 40 \
                and not CODE_RE.search(l.text):
            ward = l.text.strip()
        m = CODE_RE.search(l.text)
        if not m:
            continue
        code = f"C{m.group(1)}.{m.group(2)}"
        # tên = các dòng ngay phía trên (≤ 2 dòng, cách ≤ 75px) + phần trước mã trên dòng mã
        name_parts = [l.text[:m.start()].strip(" -")]
        j = i - 1
        while j >= 0 and len(name_parts) < 3 and lines[i].cy - lines[j].cy <= 75 * (len(name_parts)) \
                and not CODE_RE.search(lines[j].text):
            name_parts.insert(0, lines[j].text.strip(" -"))
            j -= 1
        suffix = l.text[m.end():].strip(" -")
        name = " - ".join(p for p in name_parts if p)
        if suffix:
            name = f"{name} - {code}-{suffix}" if name else f"{code}-{suffix}"
        addr = ""
        if i + 1 < len(lines) and 20 < lines[i + 1].cy - l.cy <= 90 and not CODE_RE.search(lines[i + 1].text) \
                and lines[i + 1].text.strip(" -").upper() not in ("PTZ", "OD"):
            addr = lines[i + 1].text.strip()
        out.append({"code": code, "name": name, "address": addr, "ward": ward, "cy": l.cy})
    return out


def is_header(l, screen_h: int) -> bool:
    from modules.phone_rotator import fold
    f = fold(l.text)
    return (bool(re.match(r"^\s*(phuong|xa|ph\w*ng)\b", f)) and "," not in l.text and len(l.text) < 40
            and not CODE_RE.search(l.text) and l.cy > screen_h * 0.09)


def collapsed_header(lines, screen_h: int, expanded: set):
    """Tiêu đề phường đang thu gọn và chưa mở lần nào: dòng kế tiếp (theo y) cũng là tiêu đề, cách < 200px.

    Tiêu đề sát đáy màn (không thấy dòng kế tiếp) → chưa kết luận, chờ cuộn. Phường đã mở 1 lần thì không chạm lại
    (chạm lần nữa sẽ THU GỌN nó).
    """
    from modules.phone_rotator import fold
    body = sorted((l for l in lines if l.cy > screen_h * 0.09), key=lambda l: l.cy)
    for i, l in enumerate(body[:-1]):
        if not is_header(l, screen_h) or fold(l.text).strip() in expanded:
            continue
        nxt = body[i + 1]
        if is_header(nxt, screen_h) and nxt.cy - l.cy < 200:
            return l
    return None


def main() -> int:
    ensure_utf8_stdio()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--adb", default=str(ROOT.parent / "tools_ext" / "scrcpy" / "adb.exe"))
    ap.add_argument("--max-pages", type=int, default=400)
    ap.add_argument("--out", default=str(ROOT / "data" / "ihanoi_cameras.json"))
    a = ap.parse_args()

    from modules.phone_rotator import AdbDevice, PhoneCameraRotator, RotCam, ScreenReader
    dev = AdbDevice(a.adb)
    rd = ScreenReader()
    nav = PhoneCameraRotator(dev, rd, [RotCam("_", "C000.00", "_")])
    if not nav.ensure_list():
        print("Không mở được màn danh sách camera:", nav.stats.last_error, file=sys.stderr)
        return 2
    w = dev.screen_width()
    k = w / 1080
    print("Cuộn về đầu danh sách...")
    for _ in range(15):        # vuốt nhanh xuống (fling) để lên đầu danh sách
        dev._run("shell", "input", "swipe", str(int(540 * k)), str(int(700 * k)), str(int(540 * k)),
                 str(int(2100 * k)), "80")
        time.sleep(0.3)
    time.sleep(1.5)

    found: dict[str, dict] = {}
    order: list[str] = []
    stale = 0
    last_ward = None
    expanded: set[str] = set()
    prev_sig = None
    t0 = time.monotonic()
    for page in range(a.max_pages):
        img = dev.screencap()
        if img is None:
            print("screencap lỗi", file=sys.stderr)
            return 2
        h = img.shape[0]
        lines = rd.read(img)
        # Phường đang THU GỌN: dòng ngay sau tiêu đề là tiêu đề phường khác → chạm để mở, đọc lại trang này
        hd = collapsed_header(lines, h, expanded)
        sig = tuple(sorted(l.text for l in lines if l.cy > h * 0.12))
        if hd is None and sig == prev_sig:
            # cuộn mà màn không đổi = đã chạm đáy danh sách → tiêu đề cuối chưa mở (sát đáy, không có dòng kế
            # tiếp để kết luận) chắc chắn đang thu gọn
            hs = [l for l in lines if is_header(l, h)]
            from modules.phone_rotator import fold
            if hs and fold(hs[-1].text).strip() not in expanded:
                hd = hs[-1]
        prev_sig = sig
        if hd is not None:
            from modules.phone_rotator import fold
            expanded.add(fold(hd.text).strip())
            dev.tap(hd.cx, hd.cy)
            time.sleep(1.5)
            stale = 0
            continue
        items = parse_page(lines, h)
        new = 0
        for it in items:
            it["ward"] = it["ward"] or last_ward
            if it["code"] not in found:
                found[it["code"]] = it
                order.append(it["code"])
                new += 1
            elif not found[it["code"]]["address"] and it["address"]:
                found[it["code"]]["address"] = it["address"]
        if items:
            last_ward = items[-1]["ward"] or last_ward
        stale = stale + 1 if new == 0 else 0
        if page % 5 == 0 or new == 0:
            print(f"  trang {page:3d}: +{new} · tổng {len(found)} · {time.monotonic() - t0:.0f}s", flush=True)
        if stale >= 3:
            break
        # cuộn chậm ~ 2/3 màn (không fling) để trang sau chồng một phần trang trước → không sót dòng
        dev._run("shell", "input", "swipe", str(int(540 * k)), str(int(1900 * k)), str(int(540 * k)),
                 str(int(800 * k)), "900")
        time.sleep(1.0)

    cams = []
    for code in order:
        it = found[code]
        cid = "cam_" + code.lower().replace(".", "_")
        cams.append({"id": cid, "code": code, "search": code, "name": it["name"], "location": it["address"],
                     "ward": it["ward"]})
    Path(a.out).write_text(json.dumps({"source": "app iHanoi — Camera giao thông",
                                       "scanned": time.strftime("%Y-%m-%d %H:%M:%S"),
                                       "count": len(cams), "cameras": cams}, ensure_ascii=False, indent=1),
                           encoding="utf-8")
    print(f"\nĐã quét {len(cams)} camera → {a.out} ({time.monotonic() - t0:.0f}s)")
    return 0 if cams else 1


if __name__ == "__main__":
    sys.exit(main())
