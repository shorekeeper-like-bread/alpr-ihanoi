"""Bí mật chỉ đọc từ ENV: biến của tiến trình trước, rồi biến môi trường User của Windows (setx) — không đọc file."""
from __future__ import annotations

import sys

import pytest

from modules import env_secrets as E


def test_explicit_env_only_and_stripped():
    assert E.get_secret("X", {"X": "  abc \n"}) == "abc"
    assert E.get_secret("X", {}) == ""


def test_process_env_wins_then_user_env(monkeypatch):
    monkeypatch.setenv("ALPR_TEST_SECRET", "tien-trinh")
    monkeypatch.setattr(E, "user_env", lambda n: "registry")
    assert E.get_secret("ALPR_TEST_SECRET") == "tien-trinh"
    monkeypatch.delenv("ALPR_TEST_SECRET")
    assert E.get_secret("ALPR_TEST_SECRET") == "registry"
    monkeypatch.setattr(E, "user_env", lambda n: None)
    assert E.get_secret("ALPR_TEST_SECRET") == ""


@pytest.mark.skipif(sys.platform != "win32", reason="registry Windows")
def test_user_env_missing_name_is_none():
    assert E.user_env("ALPR_KHONG_TON_TAI_123") is None


def test_discord_notifier_reads_user_env(monkeypatch, tmp_path):
    from types import SimpleNamespace
    from modules.notifier_discord import DiscordNotifier
    monkeypatch.delenv("ALPR_DISCORD_WEBHOOK", raising=False)
    monkeypatch.setattr(E, "user_env", lambda n: "https://example.invalid/hook" if n == "ALPR_DISCORD_WEBHOOK" else None)
    cfg = SimpleNamespace(enabled=True, max_file_mb=8, timeout_s=1, max_retries=1, send_suspect=True,
                          attach_raw_fullwindow=False, outbox_dir="outbox", flush_every_s=60)
    n = DiscordNotifier(cfg, tmp_path)
    assert n.enabled and n.webhook.endswith("/hook")
