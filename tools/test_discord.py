"""test_discord.py — Gửi 1 tin THỬ về Discord để kiểm tra điện thoại có nhận + rung không (Mục 5.11.4 bước 6).

Cần đặt biến môi trường trước (PowerShell, 1 lần, rồi MỞ LẠI terminal):
    setx ALPR_DISCORD_WEBHOOK "https://discord.com/api/webhooks/...."
    setx ALPR_DISCORD_USER_ID "123456789012345678"
Chạy:
    .venv\\Scripts\\python.exe tools\\test_discord.py
Tin thử dùng biển giả 99Z-999.99 + ảnh mẫu sinh tự động (không phải dữ liệu thật). Ảnh tạm được xoá ngay sau khi gửi.
Không in URL webhook ra màn hình.
"""
from __future__ import annotations

import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from modules.config import load_config  # noqa: E402
from modules.logging_setup import ensure_utf8_stdio, setup_logging  # noqa: E402


def sample_images(d: Path) -> tuple[Path, Path]:
    from tools.synth_plates import render
    scene = np.full((704, 1080, 3), 70, np.uint8)
    cv2.rectangle(scene, (0, 300), (1080, 520), (95, 95, 95), -1)
    cv2.rectangle(scene, (380, 260), (700, 520), (40, 40, 170), -1)
    plate = cv2.resize(render(["99Z-999.99"], False), (170, 36))
    scene[440:476, 455:625] = plate
    cv2.putText(scene, "TIN THU - KHONG PHAI CANH BAO THAT", (20, 60), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 255), 2)
    raw = scene.copy()
    cv2.rectangle(scene, (380, 260), (700, 520), (30, 30, 230), 3)
    cv2.rectangle(scene, (455, 440), (625, 476), (30, 30, 230), 3)
    a, r = d / "annotated.jpg", d / "raw.jpg"
    cv2.imwrite(str(a), scene, [cv2.IMWRITE_JPEG_QUALITY, 90])
    cv2.imwrite(str(r), raw, [cv2.IMWRITE_JPEG_QUALITY, 90])
    return a, r


def main() -> int:
    ensure_utf8_stdio()
    setup_logging(ROOT / "logs", console=True)
    cfg = load_config(ROOT / "config.yaml")
    from modules.env_secrets import get_secret
    if not get_secret("ALPR_DISCORD_WEBHOOK"):           # ENV tiến trình hoặc ENV User (setx) — không in giá trị
        print("Chưa có biến môi trường ALPR_DISCORD_WEBHOOK — xem hướng dẫn trong README (mục Discord).",
              file=sys.stderr)
        return 2
    from modules.alerter import sha256_file
    from modules.notifier_discord import AlertMessage, DiscordNotifier
    with tempfile.TemporaryDirectory() as td:
        ann, raw = sample_images(Path(td))
        n = DiscordNotifier(cfg.alert.discord, Path(td) / "outbox")
        msg = AlertMessage("TEST", "99Z99999", "99Z99999", 100.0, "test", "Camera thử", "Địa điểm thử — Hà Nội",
                           21.0285, 105.8542, time.time(), sha256_file(raw), 1, str(ann), str(raw))
        status = n.send(msg)
    print(f"Kết quả gửi: {status}")
    if status == "sent":
        print("Đã gửi. Kiểm tra điện thoại: có thông báo Discord và rung không? Nếu không: kênh → 🔔 → All Messages, "
              "bật thông báo Discord trong cài đặt điện thoại, đặt ALPR_DISCORD_USER_ID để được tag.")
        return 0
    print("Gửi thất bại — xem log ở trên (webhook sai/đã xoá? mất mạng?).", file=sys.stderr)
    return 1


if __name__ == "__main__":
    sys.exit(main())
