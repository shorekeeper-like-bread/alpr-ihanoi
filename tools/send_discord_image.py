"""send_discord_image.py — Gửi 1 hoặc nhiều ẢNH (kèm dòng chữ) về kênh Discord qua webhook.

Webhook CHỈ lấy từ biến môi trường ALPR_DISCORD_WEBHOOK (của tiến trình hoặc biến User của Windows — đặt bằng hộp thoại
"Environment Variables" / setx); không nhận webhook qua tham số, không in URL ra màn hình.

    .venv\\Scripts\\python.exe tools\\send_discord_image.py anh.jpg --text "Ảnh từ hệ thống ALPR"
    .venv\\Scripts\\python.exe tools\\send_discord_image.py evidences\\2026-11-26\\x_annotated.jpg evidences\\...\\x_raw.jpg
    .venv\\Scripts\\python.exe tools\\send_discord_image.py anh.jpg --dry-run      # chỉ kiểm tra, KHÔNG gửi

- Ảnh đầu hiện TO trong embed (xem ngay trên điện thoại), các ảnh sau là file đính kèm. Tối đa 10 ảnh/tin (giới hạn
  Discord). Ảnh lớn hơn alert.discord.max_file_mb được nén BẢN GỬI ĐI (file gốc giữ nguyên).
- Thử lại khi Discord báo 429 (chờ retry_after) / lỗi mạng / 5xx; 4xx khác (webhook sai, đã xoá) → dừng, báo rõ.
- KHÔNG gửi ảnh trong debug_crops/ (khung camera có biển KHÔNG khớp watchlist — dữ liệu cá nhân, Luật 91/2025; quy tắc
  dự án: biển không khớp thì không lưu, không gửi). Cảnh báo xe trong watchlist đã được main.py tự gửi kèm ảnh bằng chứng.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Callable

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

MAX_FILES = 10
IMG_EXT = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def blocked(path: Path) -> str | None:
    """Lý do KHÔNG được gửi file này (None = được gửi)."""
    parts = {p.lower() for p in path.resolve().parts}
    if "debug_crops" in parts:
        return "ảnh trong debug_crops/ có biển xe KHÔNG khớp watchlist (dữ liệu cá nhân) — không gửi"
    if path.suffix.lower() not in IMG_EXT:
        return f"không phải ảnh ({path.suffix})"
    if not path.is_file():
        return "không thấy file"
    return None


def build_request(paths: list[Path], text: str, max_bytes: int) -> tuple[dict, list]:
    """→ (payload_json, files) cho multipart. Ảnh đầu = embed image; ảnh JPEG/PNG khác giữ nguyên định dạng nếu đủ nhỏ."""
    from modules.notifier_discord import CONTENT_MAX, _cut, shrink_jpeg
    files, attachments = [], []
    for i, p in enumerate(paths):
        data = p.read_bytes()
        ext = p.suffix.lower()
        if len(data) > max_bytes or ext not in (".jpg", ".jpeg", ".png"):
            data, name, mime = shrink_jpeg(data, max_bytes), f"anh{i + 1}.jpg", "image/jpeg"
        else:
            name = f"anh{i + 1}{'.png' if ext == '.png' else '.jpg'}"
            mime = "image/png" if ext == ".png" else "image/jpeg"
        files.append((f"files[{i}]", (name, data, mime)))
        attachments.append({"id": i, "filename": name})
    payload = {
        "content": _cut(text, CONTENT_MAX) if text else "",
        "allowed_mentions": {"parse": []},
        "embeds": [{"title": _cut(text or "Ảnh từ hệ thống ALPR", 256), "color": 0x1E88E5,
                    "image": {"url": f"attachment://{attachments[0]['filename']}"}}],
        "attachments": attachments,
    }
    return payload, files


def post(webhook: str, payload: dict, files: list, http, timeout: float = 15.0, retries: int = 4,
         sleep: Callable[[float], None] = time.sleep) -> tuple[str, int | None]:
    """→ ('sent' | 'rejected' | 'failed', HTTP code). Không in URL."""
    url = webhook + ("&" if "?" in webhook else "?") + "wait=true"
    body = json.dumps(payload, ensure_ascii=False)
    backoff, attempt, code = 2.0, 0, None
    while True:
        try:
            r = http.post(url, data={"payload_json": body}, files=files, timeout=timeout)
            code = r.status_code
        except Exception:  # noqa: BLE001 — lỗi mạng / timeout
            r, code = None, None
        if code in (200, 204):
            return "sent", code
        if code == 429:
            try:
                wait = float(r.json().get("retry_after"))
            except Exception:  # noqa: BLE001
                wait = 2.0
            sleep(max(0.0, min(wait, 60.0)))
            continue
        if code is not None and 400 <= code < 500:
            return "rejected", code
        if attempt >= retries:
            return "failed", code
        attempt += 1
        sleep(backoff)
        backoff *= 2


def main() -> int:
    from modules.logging_setup import ensure_utf8_stdio
    ensure_utf8_stdio()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("images", nargs="+", help=f"đường dẫn ảnh (tối đa {MAX_FILES})")
    ap.add_argument("--text", default="Ảnh từ hệ thống ALPR", help="dòng chữ kèm theo")
    ap.add_argument("--dry-run", action="store_true", help="chỉ kiểm tra ảnh + dựng tin, KHÔNG gửi")
    ap.add_argument("--config", default=str(ROOT / "config.yaml"))
    a = ap.parse_args()

    paths = [Path(p) for p in a.images]
    if len(paths) > MAX_FILES:
        print(f"Tối đa {MAX_FILES} ảnh/tin (Discord)", file=sys.stderr)
        return 2
    for p in paths:
        why = blocked(p)
        if why:
            print(f"Bỏ: {p} — {why}", file=sys.stderr)
            return 2
    from modules.config import load_config
    cfg = load_config(a.config)
    max_bytes = int(cfg.alert.discord.max_file_mb * 1024 * 1024)
    payload, files = build_request(paths, a.text, max_bytes)
    sizes = ", ".join(f"{f[1][0]} {len(f[1][1]) / 1024:.0f} KB" for f in files)
    if a.dry_run:
        print(f"[dry-run] sẽ gửi {len(files)} ảnh ({sizes}) — KHÔNG gửi")
        return 0
    from modules.env_secrets import get_secret
    webhook = get_secret("ALPR_DISCORD_WEBHOOK")
    if not webhook:
        print("Chưa có biến môi trường ALPR_DISCORD_WEBHOOK (đặt trong 'Environment Variables' → User variables).",
              file=sys.stderr)
        return 2
    import requests
    t0 = time.perf_counter()
    status, code = post(webhook, payload, files, requests.Session(), timeout=cfg.alert.discord.timeout_s,
                        retries=cfg.alert.discord.max_retries)
    dt = time.perf_counter() - t0
    if status == "sent":
        print(f"Đã gửi {len(files)} ảnh ({sizes}) về Discord trong {dt:.1f}s (HTTP {code})")
        return 0
    print(f"Gửi KHÔNG được: {status} (HTTP {code}) — " +
          ("webhook sai hoặc đã bị xoá" if status == "rejected" else "lỗi mạng / Discord lỗi"), file=sys.stderr)
    return 1


if __name__ == "__main__":
    sys.exit(main())
