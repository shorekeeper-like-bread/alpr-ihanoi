"""P5 DoD — Discord notifier với HTTP server GIẢ LẬP chạy local (không gọi Discord thật):
đúng multipart (payload_json + 2 file), có camera/địa điểm/giờ VN/tag; 429 → chờ retry_after rồi gửi được;
500 liên tục → outbox; server sống lại → flush_outbox() gửi đúng thứ tự; thiếu ENV → tắt êm; ảnh 12MB → nén ≤ 8MB,
file gốc không đổi."""
import hashlib
import json
import threading
import time
from email.parser import BytesParser
from email.policy import default as email_policy
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from modules.notifier_discord import AlertMessage, DiscordNotifier, display_plate, shrink_jpeg, vn_time


class FakeDiscord:
    """Server giả: trả lần lượt các phản hồi trong `script`, rồi 204. Ghi lại multipart nhận được."""

    def __init__(self):
        self.script = []
        self.received = []
        outer = self

        class H(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def do_POST(self):
                n = int(self.headers.get("Content-Length", 0))
                body = self.rfile.read(n)
                parts = {}
                if self.headers["Content-Type"].startswith("application/json"):   # tin chữ (không file)
                    parts["payload_json"] = (None, body)
                else:                                                           # multipart: payload_json + files[n]
                    msg = BytesParser(policy=email_policy).parsebytes(
                        b"Content-Type: " + self.headers["Content-Type"].encode() + b"\r\n\r\n" + body)
                    for part in msg.iter_parts():
                        name = part.get_param("name", header="content-disposition")
                        parts[name] = (part.get_filename(), part.get_payload(decode=True))
                code, js, headers = outer.script.pop(0) if outer.script else (204, None, {})
                outer.received.append({"path": self.path, "parts": parts, "code": code, "t": time.time()})
                self.send_response(code)
                for k, v in headers.items():
                    self.send_header(k, v)
                data = json.dumps(js).encode() if js is not None else b""
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

        self.srv = ThreadingHTTPServer(("127.0.0.1", 0), H)
        self.url = f"http://127.0.0.1:{self.srv.server_address[1]}/api/webhooks/123/abc"
        threading.Thread(target=self.srv.serve_forever, daemon=True).start()

    def close(self):
        self.srv.shutdown()


@pytest.fixture()
def fake():
    f = FakeDiscord()
    yield f
    f.close()


def cfg(**kw):
    d = dict(enabled=True, send_suspect=True, attach_raw_fullwindow=True, max_file_mb=8, timeout_s=5, max_retries=4)
    d.update(kw)
    return SimpleNamespace(**d)


def jpg(path, w=640, h=360, noise=False):
    img = (np.random.default_rng(0).integers(0, 255, (h, w, 3), dtype=np.uint8) if noise
           else np.full((h, w, 3), 120, np.uint8))
    cv2.imwrite(str(path), img, [cv2.IMWRITE_JPEG_QUALITY, 100])
    return path


def msg(tmp_path, level="ALERT", ts=1764126000.0, **kw):
    a = jpg(tmp_path / f"ann_{level}_{ts}.jpg")
    r = jpg(tmp_path / f"raw_{level}_{ts}.jpg")
    d = dict(level=level, plate_read="51F12345", plate_watch="51F12345", score=100.0, camera_id="cam_c161_14",
             camera_name="Hoàng Quốc Việt - Nguyễn Văn Huyên", location="50 Hoàng Quốc Việt, Nghĩa Đô, Hà Nội",
             lat=21.0465, lon=105.7983, timestamp=ts, sha256_raw="ab" * 32, n_reads=3,
             annotated_path=str(a), raw_path=str(r), created=ts)
    d.update(kw)
    return AlertMessage(**d)


def env(url, uid="123456789012345678"):
    return {"ALPR_DISCORD_WEBHOOK": url, "ALPR_DISCORD_USER_ID": uid}


def test_multipart_content_camera_location_vn_time_and_tag(fake, tmp_path):
    n = DiscordNotifier(cfg(), tmp_path / "outbox", env=env(fake.url), sleep=lambda s: None)
    assert n.send(msg(tmp_path)) == "sent"
    rec = fake.received[0]
    assert rec["path"].endswith("?wait=true")
    parts = rec["parts"]
    assert set(parts) == {"payload_json", "files[0]", "files[1]"}
    assert parts["files[0]"][0] == "annotated.jpg" and parts["files[1]"][0] == "raw_fullwindow.jpg"
    p = json.loads(parts["payload_json"][1])
    assert p["content"].startswith("<@123456789012345678>")
    assert p["allowed_mentions"] == {"parse": [], "users": ["123456789012345678"]}   # không bao giờ @everyone
    e = p["embeds"][0]
    text = json.dumps(e, ensure_ascii=False)
    assert "51F-123.45" in text and "Hoàng Quốc Việt - Nguyễn Văn Huyên" in text and "Nghĩa Đô" in text
    assert "google.com/maps?q=21.046500,105.798300" in text
    assert vn_time(1764126000.0) in text and "(giờ VN" in text           # 1764126000 = 10:00:00 26/11/2025 giờ VN
    assert e["image"]["url"] == "attachment://annotated.jpg" and e["color"] == 0xE53935
    assert [a["filename"] for a in p["attachments"]] == ["annotated.jpg", "raw_fullwindow.jpg"]
    assert all(len(f["value"]) <= 1024 for f in e["fields"]) and len(e["title"]) <= 256


def test_vn_time_and_display_plate():
    assert vn_time(1764126000.0) == "10:00:00 — 26/11/2025"
    assert display_plate("51F12345") == "51F-123.45" and display_plate("59X112345") == "59X1-123.45"
    assert display_plate("51F1234") == "51F-1234" and display_plate("51LD12345") == "51LD-123.45"


def test_429_waits_retry_after_then_sends(fake, tmp_path):
    fake.script = [(429, {"retry_after": 1.5}, {}), (429, {}, {"Retry-After": "0.7"})]
    slept = []
    n = DiscordNotifier(cfg(), tmp_path / "outbox", env=env(fake.url), sleep=slept.append)
    assert n.send(msg(tmp_path)) == "sent"
    assert slept == [1.5, 0.7] and len(fake.received) == 3


def test_500_forever_goes_to_outbox_with_backoff(fake, tmp_path):
    fake.script = [(500, {}, {})] * 10
    slept = []
    n = DiscordNotifier(cfg(), tmp_path / "outbox", env=env(fake.url), sleep=slept.append)
    assert n.send(msg(tmp_path)) == "queued_outbox"
    assert slept == [2.0, 4.0, 8.0, 16.0] and len(fake.received) == 5
    assert len(list((tmp_path / "outbox").glob("*.json"))) == 1


def test_4xx_no_retry_goes_to_outbox(fake, tmp_path):
    fake.script = [(404, {"message": "Unknown Webhook"}, {})]
    n = DiscordNotifier(cfg(), tmp_path / "outbox", env=env(fake.url), sleep=lambda s: None)
    assert n.send(msg(tmp_path)) == "queued_outbox" and len(fake.received) == 1


def test_network_down_then_flush_in_order_no_duplicates(tmp_path, caplog):
    # cổng không ai nghe → lỗi kết nối
    dead = "http://127.0.0.1:9/api/webhooks/1/x"
    n = DiscordNotifier(cfg(timeout_s=0.5), tmp_path / "outbox", env=env(dead), sleep=lambda s: None)
    with caplog.at_level("WARNING"):
        for ts in (1000.0, 2000.0, 3000.0):
            assert n.send(msg(tmp_path, ts=ts, created=ts)) == "queued_outbox"
    assert "127.0.0.1:9" not in caplog.text and "webhooks" not in caplog.text      # không in URL ra log
    files = sorted((tmp_path / "outbox").glob("*.json"))
    assert len(files) == 3
    # có mạng lại
    f = FakeDiscord()
    try:
        n.webhook = f.url
        assert n.flush_outbox() == 3
        order = [json.loads(r["parts"]["payload_json"][1])["embeds"][0]["timestamp"] for r in f.received]
        assert order == sorted(order) and len(f.received) == 3
        assert list((tmp_path / "outbox").glob("*.json")) == []
        assert n.flush_outbox() == 0 and len(f.received) == 3                      # không gửi trùng
    finally:
        f.close()


def test_flush_stops_at_first_failure_to_keep_order(fake, tmp_path):
    n = DiscordNotifier(cfg(max_retries=0), tmp_path / "outbox", env=env(fake.url), sleep=lambda s: None)
    fake.script = [(500, {}, {}), (500, {}, {})]
    for ts in (1.0, 2.0):
        n.send(msg(tmp_path, ts=ts, created=ts))
    fake.script = [(204, None, {}), (500, {}, {})]     # tin 1 OK, tin 2 lỗi → dừng, giữ tin 2
    assert n.flush_outbox() == 1
    assert len(list((tmp_path / "outbox").glob("*.json"))) == 1


def test_missing_env_disables_quietly(tmp_path, caplog):
    with caplog.at_level("WARNING"):
        n = DiscordNotifier(cfg(), tmp_path / "outbox", env={}, sleep=lambda s: None)
    assert not n.enabled and n.send(msg(tmp_path)) == "disabled"
    assert "ALPR_DISCORD_WEBHOOK" in caplog.text


def test_outbox_drops_when_evidence_deleted(fake, tmp_path):
    n = DiscordNotifier(cfg(max_retries=0), tmp_path / "outbox", env=env(fake.url), sleep=lambda s: None)
    fake.script = [(500, {}, {})]
    m = msg(tmp_path)
    n.send(m)
    import os
    os.remove(m.annotated_path)                         # janitor đã xoá
    assert n.flush_outbox() == 0 and list((tmp_path / "outbox").glob("*.json")) == []


def test_12mb_image_compressed_for_sending_original_unchanged(fake, tmp_path):
    big = jpg(tmp_path / "big.jpg", w=4200, h=3000, noise=True)
    size0 = big.stat().st_size
    assert size0 > 12 * 1024 * 1024 * 0.9
    sha0 = hashlib.sha256(big.read_bytes()).hexdigest()
    n = DiscordNotifier(cfg(), tmp_path / "outbox", env=env(fake.url), sleep=lambda s: None)
    assert n.send(msg(tmp_path, annotated_path=str(big), raw_path=str(big))) == "sent"
    for k in ("files[0]", "files[1]"):
        assert len(fake.received[0]["parts"][k][1]) <= 8 * 1024 * 1024
    assert hashlib.sha256(big.read_bytes()).hexdigest() == sha0 and big.stat().st_size == size0


def test_shrink_jpeg_passthrough_small():
    ok, b = cv2.imencode(".jpg", np.zeros((10, 10, 3), np.uint8))
    assert shrink_jpeg(b.tobytes(), 1000) == b.tobytes()


def test_suspect_not_sent_when_disabled(fake, tmp_path):
    n = DiscordNotifier(cfg(send_suspect=False), tmp_path / "outbox", env=env(fake.url), sleep=lambda s: None)
    assert n.send(msg(tmp_path, level="SUSPECT")) == "disabled" and fake.received == []


def test_text_only_alert_when_no_evidence_image(fake, tmp_path):
    n = DiscordNotifier(cfg(), tmp_path / "outbox", env=env(fake.url), sleep=lambda s: None)
    assert n.send(msg(tmp_path, annotated_path=None, raw_path=None)) == "sent"
    parts = fake.received[0]["parts"]
    assert set(parts) == {"payload_json"}                           # không có file đính kèm
    p = json.loads(parts["payload_json"][1])
    assert p["attachments"] == [] and "image" not in p["embeds"][0]
    assert "Không có ảnh" in json.dumps(p, ensure_ascii=False) and "51F-123.45" in json.dumps(p, ensure_ascii=False)
