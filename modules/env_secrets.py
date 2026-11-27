"""env_secrets.py — Đọc BÍ MẬT (webhook, token) CHỈ từ biến môi trường, không bao giờ từ config/file.

Thứ tự: biến môi trường của tiến trình → (Windows) biến môi trường User trong registry (HKCU\\Environment).
Vì sao (26/11): `setx` / "Edit environment variables" chỉ ghi vào registry; chương trình ĐANG chạy (terminal của ứng
dụng, Explorer chưa làm mới...) và mọi tiến trình con của nó không thấy biến mới cho tới khi mở lại → hệ thống báo
"thiếu ALPR_DISCORD_WEBHOOK" dù người dùng đã đặt. Đọc thẳng registry User vẫn là ENV (không phải file cấu hình).
Không bao giờ log giá trị.
"""
from __future__ import annotations

import os
import sys


def user_env(name: str) -> str | None:
    """Biến môi trường mức User của Windows (registry), None nếu không có / không phải Windows."""
    if sys.platform != "win32":
        return None
    try:
        import winreg
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, "Environment") as k:
            val, _ = winreg.QueryValueEx(k, name)
        return str(val) if val else None
    except OSError:
        return None


def get_secret(name: str, env=None) -> str:
    """Giá trị đã strip hoặc "" nếu không có. env khác None (test) → chỉ dùng env đó, không đọc registry."""
    if env is not None:
        return (env.get(name) or "").strip()
    return (os.environ.get(name) or user_env(name) or "").strip()
