"""tools/send_discord_image.py: dựng tin multipart, nén ảnh quá cỡ, thử lại 429/5xx, chặn ảnh debug_crops."""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

from tools import send_discord_image as S


def _img(path: Path, w=320, h=200, ext=".jpg") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    img = np.random.default_rng(0).integers(0, 255, (h, w, 3), np.uint8)
    cv2.imwrite(str(path.with_suffix(ext)), img)
    return path.with_suffix(ext)


def test_blocked_debug_crops_and_non_images(tmp_path):
    assert "debug_crops" in S.blocked(_img(tmp_path / "debug_crops" / "train" / "a"))
    (tmp_path / "x.txt").write_text("x")
    assert "không phải ảnh" in S.blocked(tmp_path / "x.txt")
    assert S.blocked(tmp_path / "khong_co.jpg") == "không thấy file"
    assert S.blocked(_img(tmp_path / "ok")) is None


def test_build_request_embeds_first_image_and_shrinks_big(tmp_path):
    a = _img(tmp_path / "a", 1600, 1200)
    b = tmp_path / "b.png"
    cv2.imwrite(str(b), np.full((200, 320, 3), 120, np.uint8))    # PNG nhỏ → giữ nguyên định dạng
    payload, files = S.build_request([a, b], "Xin chào", max_bytes=60_000)
    assert payload["embeds"][0]["image"]["url"] == "attachment://anh1.jpg"
    assert [x["filename"] for x in payload["attachments"]] == ["anh1.jpg", "anh2.png"]
    assert len(files[0][1][1]) <= 60_000                 # ảnh lớn đã được nén bản gửi
    assert files[0][0] == "files[0]" and files[1][1][2] == "image/png"
    assert payload["allowed_mentions"] == {"parse": []}


class Resp:
    def __init__(self, code, body=None):
        self.status_code, self._b = code, body or {}

    def json(self):
        return self._b


class Http:
    def __init__(self, codes):
        self.codes, self.calls = list(codes), []

    def post(self, url, data=None, files=None, timeout=None):
        self.calls.append((url, json.loads(data["payload_json"])))
        c = self.codes.pop(0)
        if c == "err":
            raise ConnectionError("mất mạng")
        return Resp(c, {"retry_after": 0.5} if c == 429 else None)


def test_post_retries_rate_limit_and_network_then_sends():
    waits = []
    http = Http([429, "err", 500, 200])
    st, code = S.post("https://x/hook", {"content": "a"}, [], http, retries=4, sleep=waits.append)
    assert (st, code) == ("sent", 200) and waits == [0.5, 2.0, 4.0]
    assert http.calls[0][0] == "https://x/hook?wait=true"


def test_post_rejected_4xx_and_gives_up():
    assert S.post("https://x/hook", {}, [], Http([404]), sleep=lambda s: None) == ("rejected", 404)
    assert S.post("https://x/hook", {}, [], Http(["err"] * 3), retries=2, sleep=lambda s: None) == ("failed", None)


def test_main_dry_run_sends_nothing(tmp_path, monkeypatch, capsys):
    a = _img(tmp_path / "a")
    monkeypatch.setattr("sys.argv", ["x", str(a), "--dry-run"])
    assert S.main() == 0
    assert "KHÔNG gửi" in capsys.readouterr().out


def test_main_refuses_debug_crops(tmp_path, monkeypatch):
    a = _img(tmp_path / "debug_crops" / "f")
    monkeypatch.setattr("sys.argv", ["x", str(a)])
    assert S.main() == 2
