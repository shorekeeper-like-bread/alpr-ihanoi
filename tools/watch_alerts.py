"""watch_alerts.py — Chờ CẢNH BÁO MỚI của hệ thống (ALERT / SUSPECT) rồi in ra và THOÁT.

Dùng để chuyển cảnh báo vào cuộc trò chuyện với Claude (thay Discord, theo yêu cầu người dùng 26/11): Claude chạy lệnh
này ở chế độ nền; khi có cảnh báo, lệnh thoát → Claude được đánh thức, gửi ẢNH BẰNG CHỨNG + thông tin vào khung chat,
rồi chạy lại lệnh để chờ cảnh báo tiếp theo.

    .venv\\Scripts\\python.exe tools\\watch_alerts.py                 # chờ mãi tới khi có cảnh báo mới
    .venv\\Scripts\\python.exe tools\\watch_alerts.py --timeout 3600  # tối đa 1 giờ (hết giờ → mã thoát 3)

Nguồn: logs/detections_YYYY-MM.csv (alerter ghi 1 dòng cho mỗi ALERT/SUSPECT — biển KHÔNG khớp watchlist không bao giờ
có ở đây). Chỉ báo các dòng ghi SAU lúc lệnh bắt đầu. Mỗi cảnh báo in 1 dòng "ALERT_JSON {...}".
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def snapshot(log_dir: Path) -> dict[str, int]:
    """Kích thước hiện tại của mọi file detections_*.csv (byte)."""
    return {p.name: p.stat().st_size for p in sorted(log_dir.glob("detections_*.csv"))}


def new_rows(log_dir: Path, seen: dict[str, int]) -> list[dict]:
    """Các dòng CSV ghi thêm SAU mốc `seen` (cập nhật `seen`). File mới (sang tháng mới) đọc từ đầu."""
    out = []
    for p in sorted(log_dir.glob("detections_*.csv")):
        size = p.stat().st_size
        start = seen.get(p.name, 0)
        if size <= start:
            seen[p.name] = size
            continue
        data = p.read_bytes()
        text = data.decode("utf-8-sig", errors="replace")
        header = text.splitlines()[0] if text else ""
        chunk = data[start:size].decode("utf-8-sig", errors="replace")
        if not chunk.endswith("\n"):                  # dòng đang ghi dở → đợi lượt sau
            last_nl = chunk.rfind("\n")
            if last_nl < 0:
                continue
            chunk = chunk[:last_nl + 1]
            size = start + len(chunk.encode("utf-8"))
        body = chunk if start == 0 else header + "\n" + chunk
        out += [dict(r) for r in csv.DictReader(io.StringIO(body))]
        seen[p.name] = size
    return out


def summarize(row: dict) -> dict:
    from modules.notifier_discord import display_plate
    return {"level": row.get("level", ""), "plate_read": display_plate(row.get("plate_read", "")),
            "plate_watch": display_plate(row.get("plate_watch", "")), "score": row.get("score", ""),
            "n_reads": row.get("n_reads", ""), "time": row.get("timestamp_iso", ""),
            "camera_id": row.get("camera_id", ""), "camera_name": row.get("camera_name", ""),
            "location": row.get("location", ""), "evidence_path": row.get("evidence_path", ""),
            "raw_path": row.get("raw_path", "")}


def main() -> int:
    from modules.logging_setup import ensure_utf8_stdio
    ensure_utf8_stdio()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default=str(ROOT), help="thư mục hệ thống (có logs/)")
    ap.add_argument("--timeout", type=float, default=0, help="giây; 0 = chờ mãi")
    ap.add_argument("--poll", type=float, default=2.0)
    ap.add_argument("--grace", type=float, default=3.0, help="chờ thêm để gom các cảnh báo đến cùng lúc")
    a = ap.parse_args()
    log_dir = Path(a.root) / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    seen = snapshot(log_dir)
    print(f"Đang chờ cảnh báo mới trong {log_dir} (từ {time.strftime('%H:%M:%S')})", flush=True)
    t0 = time.monotonic()
    while True:
        rows = new_rows(log_dir, seen)
        if rows:
            time.sleep(a.grace)
            rows += new_rows(log_dir, seen)
            for r in rows:
                print("ALERT_JSON " + json.dumps(summarize(r), ensure_ascii=False), flush=True)
            return 0
        if a.timeout and time.monotonic() - t0 >= a.timeout:
            print("Hết thời gian chờ, chưa có cảnh báo mới", flush=True)
            return 3
        time.sleep(a.poll)


if __name__ == "__main__":
    sys.exit(main())
