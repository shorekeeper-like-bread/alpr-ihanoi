"""notifier_discord.py — Gửi cảnh báo về điện thoại qua Discord Webhook (Mục 5.11). Chạy trong T4.

Bí mật CHỈ từ biến môi trường, không ghi config, không in log:
  ALPR_DISCORD_WEBHOOK (bắt buộc — thiếu thì tắt êm, log WARNING) · ALPR_DISCORD_USER_ID (tuỳ chọn, để tag + push).
Gửi: POST {webhook}?wait=true multipart/form-data: payload_json (content tag <@USER_ID>, allowed_mentions chỉ user đó,
embeds[0] có image attachment://annotated.jpg, attachments khai báo 2 file) + files[0]=annotated.jpg,
files[1]=raw_fullwindow.jpg.
Chống mất tin: 200/204 → sent · 429 → chờ retry_after (JSON, không có thì header Retry-After) rồi gửi lại ·
mạng lỗi/timeout/5xx → thử lại tối đa max_retries, backoff 2→4→8→16s · 4xx khác → không retry, log ERROR (không in
URL), lưu outbox · hết lượt → outbox/<time>_<id>.json → queued_outbox. flush_outbox() gửi lại theo đúng thứ tự thời
gian, xong thì xoá json; ảnh evidence đã bị janitor xoá → bỏ tin + log.
Ảnh > max_file_mb: chỉ nén BẢN GỬI ĐI (JPEG q 85→40, rồi ×0.75 kích thước mỗi vòng); file gốc trên đĩa giữ nguyên.
send() KHÔNG BAO GIỜ raise.
"""
from __future__ import annotations

import json
import logging
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable
from zoneinfo import ZoneInfo

import cv2
import numpy as np

log = logging.getLogger(__name__)

VN_TZ = ZoneInfo("Asia/Ho_Chi_Minh")
COLOR = {"ALERT": 0xE53935, "SUSPECT": 0xFDD835, "TEST": 0x1E88E5}
FIELD_MAX, TITLE_MAX, CONTENT_MAX = 1024, 256, 2000


def display_plate(p: str) -> str:
    """51F12345 → 51F-123.45 · 59X112345 → 59X1-123.45 · 51F1234 → 51F-1234 · 51LD12345 → 51LD-123.45."""
    import re
    p = p or ""
    if not re.fullmatch(r"\d{2}[A-Z][A-Z0-9]?\d{4,5}", p):
        return p
    # Tách đầu/đuôi theo TEMPLATES của plate_format (regex có phần tuỳ chọn sẽ "tham" lấy mất chữ số đuôi):
    # ký tự thứ 4 là chữ → series 2 chữ; là số → chỉ thuộc series khi biển dài 9 (xe máy 59X1-123.45);
    # biển 8 ký tự DDL+5 số (ô tô mới) phổ biến hơn DDLD+4 số nên ưu tiên.
    head_len = 4 if (p[3].isalpha() or len(p) == 9) else 3
    head, tail = p[:head_len], p[head_len:]
    if len(tail) not in (4, 5):
        return p
    return f"{head}-{tail[:3]}.{tail[3:]}" if len(tail) == 5 else f"{head}-{tail}"


def vn_time(ts: float) -> str:
    return datetime.fromtimestamp(ts, VN_TZ).strftime("%H:%M:%S — %d/%m/%Y")


def _cut(s: str, n: int) -> str:
    s = str(s)
    return s if len(s) <= n else s[: n - 1] + "…"


def shrink_jpeg(data: bytes, max_bytes: int) -> bytes:
    """Nén lại bản GỬI ĐI cho ≤ max_bytes: q 85→40, sau đó giảm kích thước ×0.75 mỗi vòng."""
    if len(data) <= max_bytes:
        return data
    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        return data
    while True:
        for q in (85, 75, 65, 55, 45, 40):
            ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, q])
            if ok and len(buf) <= max_bytes:
                return buf.tobytes()
        if min(img.shape[:2]) < 64:
            return buf.tobytes()
        img = cv2.resize(img, None, fx=0.75, fy=0.75, interpolation=cv2.INTER_AREA)


@dataclass
class AlertMessage:
    """Nội dung 1 tin (đủ để lưu outbox dạng JSON và gửi lại)."""
    level: str
    plate_read: str
    plate_watch: str
    score: float
    camera_id: str
    camera_name: str
    location: str
    lat: float | None
    lon: float | None
    timestamp: float              # lúc chụp frame
    sha256_raw: str
    n_reads: int
    annotated_path: str | None    # None = không có ảnh (ổ đĩa đầy) → gửi tin CHỮ
    raw_path: str | None
    created: float = field(default_factory=time.time)
    id: str = field(default_factory=lambda: uuid.uuid4().hex[:8])


class DiscordNotifier:
    def __init__(self, cfg, outbox_dir: str | Path = "outbox", env: dict | None = None,
                 session=None, sleep: Callable[[float], None] = time.sleep):
        from modules.env_secrets import get_secret   # ENV tiến trình → ENV User của Windows (không đọc file)
        self.cfg = cfg
        self.webhook = get_secret("ALPR_DISCORD_WEBHOOK", env)
        self.user_id = get_secret("ALPR_DISCORD_USER_ID", env)
        self.enabled = bool(cfg.enabled) and bool(self.webhook)
        if cfg.enabled and not self.webhook:
            log.warning("Discord TẮT: thiếu biến môi trường ALPR_DISCORD_WEBHOOK (xem README) — hệ thống vẫn chạy")
        if self.user_id and not self.user_id.isdigit():
            log.warning("ALPR_DISCORD_USER_ID không phải số — bỏ tag")
            self.user_id = ""
        self.outbox = Path(outbox_dir)
        self.sleep = sleep
        if session is None:
            import requests
            session = requests.Session()
        self.http = session
        self.stats = {"sent": 0, "queued": 0, "failed_4xx": 0, "rate_limited": 0, "retries": 0, "flushed": 0}

    # ------------------------------------------------------------------ nội dung
    def build_payload(self, m: AlertMessage) -> dict:
        ok_alert = m.level == "ALERT"
        tag = f"<@{self.user_id}> " if self.user_id else ""
        if m.level == "TEST":
            head = "🧪 TIN THỬ — hệ thống ALPR gửi kiểm tra kết nối (không phải cảnh báo thật)"
        else:
            head = "🚨 PHÁT HIỆN XE NGHI BỊ MẤT CẮP" if ok_alert else "⚠️ XE NGHI BỊ MẤT CẮP — CẦN XÁC MINH"
        level_txt = {"ALERT": "ALERT ✅ khớp chính xác", "SUSPECT": "SUSPECT ⚠️ cần xác minh bằng mắt",
                     "TEST": "TEST"}.get(m.level, m.level)
        loc = m.location or "—"
        if m.lat is not None and m.lon is not None:
            loc += f"\nhttps://www.google.com/maps?q={m.lat:.6f},{m.lon:.6f}"
        cam = f"{m.camera_id}" + (f" — {m.camera_name}" if m.camera_name else "")
        fields = [
            ("Biển đọc được", f"{display_plate(m.plate_read)}   (khớp DS: {display_plate(m.plate_watch)} · "
                              f"{m.score:.0f}%)"),
            ("Mức độ", level_txt),
            ("📷 Camera", cam),
            ("📍 Địa điểm", loc),
            ("🕒 Thời gian", f"{vn_time(m.timestamp)} (giờ VN, lúc chụp)"),
            ("🔐 SHA-256 ảnh nguyên bản", m.sha256_raw or "—"),
            ("Số lần đọc", str(m.n_reads)),
        ]
        if not m.annotated_path:
            fields.append(("⚠️ Không có ảnh", "Ổ đĩa máy gần đầy — hệ thống tạm ngừng lưu ảnh bằng chứng. Dọn ổ đĩa."))
        embed = {
            "title": _cut(f"{head}", TITLE_MAX),
            "color": COLOR.get(m.level, 0x9E9E9E),
            "fields": [{"name": _cut(n, TITLE_MAX), "value": _cut(v, FIELD_MAX), "inline": False} for n, v in fields],
            "timestamp": datetime.fromtimestamp(m.timestamp, timezone.utc).isoformat(),
            "footer": {"text": "Chỉ là gợi ý — xác minh bằng mắt rồi báo Công an (113). Không tự tiếp cận xe."},
        }
        attachments = []
        if m.annotated_path:
            embed["image"] = {"url": "attachment://annotated.jpg"}
            attachments.append({"id": 0, "filename": "annotated.jpg", "description": "ảnh đã đánh dấu + crop biển phóng to"})
        if m.annotated_path and m.raw_path and self.cfg.attach_raw_fullwindow:
            attachments.append({"id": 1, "filename": "raw_fullwindow.jpg",
                                "description": "ảnh chụp NGUYÊN BẢN cả cửa sổ, không chỉnh sửa"})
        return {
            "content": _cut(f"{tag}{head}", CONTENT_MAX),
            "allowed_mentions": {"parse": [], "users": [self.user_id] if self.user_id else []},
            "embeds": [embed],
            "attachments": attachments,
        }

    def _files(self, m: AlertMessage) -> list | None:
        max_b = int(self.cfg.max_file_mb * 1024 * 1024)
        out = []
        for idx, (p, name) in enumerate([(m.annotated_path, "annotated.jpg"), (m.raw_path, "raw_fullwindow.jpg")]):
            if not p or (idx == 1 and not self.cfg.attach_raw_fullwindow):
                continue
            try:
                data = Path(p).read_bytes()          # file gốc KHÔNG bị sửa — chỉ nén bản gửi
            except OSError:
                return None
            out.append((f"files[{idx}]", (name, shrink_jpeg(data, max_b), "image/jpeg")))
        return out

    # ------------------------------------------------------------------ gửi
    def _post(self, m: AlertMessage) -> str:
        """→ 'sent' | 'retry_exhausted' | 'rejected' | 'missing_files'."""
        files = self._files(m)
        if files is None:
            return "missing_files"
        payload_obj = self.build_payload(m)
        payload = json.dumps(payload_obj, ensure_ascii=False)
        url = self.webhook + ("&" if "?" in self.webhook else "?") + "wait=true"
        backoff = 2.0
        attempt = 0
        rate_limits = 0
        while True:
            try:
                if files:   # có ảnh → multipart: payload_json + files[n]
                    r = self.http.post(url, data={"payload_json": payload}, files=files, timeout=self.cfg.timeout_s)
                else:       # tin chữ → body JSON (Discord chỉ nhận payload_json trong multipart)
                    r = self.http.post(url, json=payload_obj, timeout=self.cfg.timeout_s)
                code = r.status_code
            except Exception as e:  # noqa: BLE001 — requests.ConnectionError/Timeout...
                code, r = None, None
                err = type(e).__name__
            if code in (200, 204):
                return "sent"
            if code == 429 and rate_limits < 10:
                rate_limits += 1
                self.stats["rate_limited"] += 1
                wait = None
                try:
                    wait = float(r.json().get("retry_after"))
                except Exception:  # noqa: BLE001
                    pass
                if wait is None:
                    try:
                        wait = float(r.headers.get("Retry-After"))
                    except (TypeError, ValueError):
                        wait = 2.0
                log.warning("Discord rate limit — chờ %.1fs rồi gửi lại", wait)
                self.sleep(max(0.0, min(wait, 120.0)))
                continue
            if code is not None and 400 <= code < 500 and code != 429:
                self.stats["failed_4xx"] += 1
                log.error("Discord từ chối tin (HTTP %s) — webhook sai/đã xoá? Lưu outbox, không thử lại", code)
                return "rejected"
            # mạng lỗi / timeout / 5xx / 429 quá nhiều
            if attempt >= self.cfg.max_retries:
                log.warning("Discord gửi thất bại sau %d lần thử (%s)", attempt + 1,
                            f"HTTP {code}" if code else err)
                return "retry_exhausted"
            attempt += 1
            self.stats["retries"] += 1
            self.sleep(backoff)
            backoff *= 2

    def _to_outbox(self, m: AlertMessage, reason: str) -> None:
        try:
            self.outbox.mkdir(parents=True, exist_ok=True)
            name = f"{time.strftime('%Y%m%d_%H%M%S', time.localtime(m.created))}_{int(m.created * 1000) % 1000:03d}_{m.id}.json"
            d = dict(m.__dict__)
            d["reason"] = reason
            (self.outbox / name).write_text(json.dumps(d, ensure_ascii=False, indent=1), encoding="utf-8")
            self.stats["queued"] += 1
        except Exception:  # noqa: BLE001
            log.exception("Không ghi được outbox")

    def send(self, m: AlertMessage) -> str:
        """→ 'sent' | 'queued_outbox' | 'disabled'. Không bao giờ raise."""
        if not self.enabled:
            return "disabled"
        if m.level == "SUSPECT" and not self.cfg.send_suspect:
            return "disabled"
        try:
            res = self._post(m)
        except Exception:  # noqa: BLE001
            log.exception("Lỗi không lường trước khi gửi Discord")
            res = "retry_exhausted"
        if res == "sent":
            self.stats["sent"] += 1
            return "sent"
        if res == "missing_files":                  # ảnh vừa ghi đã mất (bị xoá?) → vẫn báo bằng tin CHỮ
            log.error("Không đọc được ảnh evidence — gửi Discord dạng chữ")
            m.annotated_path = m.raw_path = None
            return self.send(m)
        self._to_outbox(m, res)
        return "queued_outbox"

    def flush_outbox(self) -> int:
        """Gửi lại tin trong outbox theo thứ tự thời gian (tên file). Dừng ở tin đầu tiên chưa gửi được (giữ thứ tự,
        không gửi trùng). Trả số tin đã gửi."""
        if not self.enabled or not self.outbox.is_dir():
            return 0
        sent = 0
        for f in sorted(self.outbox.glob("*.json")):
            try:
                d = json.loads(f.read_text(encoding="utf-8"))
                d.pop("reason", None)
                m = AlertMessage(**d)
            except Exception:  # noqa: BLE001
                log.error("Outbox hỏng (%s) — chuyển sang .bad", f.name)
                f.rename(f.with_suffix(".bad"))
                continue
            if m.annotated_path and not Path(m.annotated_path).is_file():
                log.warning("Outbox %s: ảnh evidence đã bị xoá (janitor) — bỏ tin", f.name)
                f.unlink(missing_ok=True)
                continue
            try:
                res = self._post(m)
            except Exception:  # noqa: BLE001
                res = "retry_exhausted"
            if res == "sent":
                f.unlink(missing_ok=True)
                sent += 1
                self.stats["flushed"] += 1
                continue
            if res == "missing_files":
                f.unlink(missing_ok=True)
                continue
            break                                     # vẫn mất mạng → giữ nguyên thứ tự, thử lại lần sau
        if sent:
            log.info("Đã gửi lại %d tin từ outbox", sent)
        return sent

    def outbox_refs(self) -> set[str]:
        """Đường dẫn ảnh đang được outbox tham chiếu (janitor không được xoá)."""
        refs = set()
        if not self.outbox.is_dir():
            return refs
        for f in self.outbox.glob("*.json"):
            try:
                d = json.loads(f.read_text(encoding="utf-8"))
                refs |= {str(Path(p).resolve()) for p in (d.get("annotated_path"), d.get("raw_path")) if p}
            except Exception:  # noqa: BLE001
                pass
        return refs
