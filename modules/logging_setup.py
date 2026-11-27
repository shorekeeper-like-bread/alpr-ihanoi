"""logging_setup.py — Cấu hình logging cho toàn app.

- Console (rich nếu có, không thì StreamHandler thường) + file `logs/app.log`
  xoay vòng 10MB x 5 file (Mục 5.9).
- Định dạng có tên thread để dễ lần theo T0..T5.
- Nhắc lại ràng buộc C6: KHÔNG BAO GIỜ log biển số không khớp watchlist.
"""
from __future__ import annotations

import logging
import sys
from logging.handlers import RotatingFileHandler
from pathlib import Path

LOG_FORMAT = "%(asctime)s.%(msecs)03d %(levelname)-7s [%(threadName)s] %(name)s: %(message)s"
DATE_FORMAT = "%Y-%m-%d %H:%M:%S"

_configured = False


def ensure_utf8_stdio() -> None:
    """Console Windows khi bị pipe/redirect dùng cp1252 → in tiếng Việt sẽ UnicodeEncodeError.
    Ép stdout/stderr sang UTF-8 (ký tự không mã hoá được thì thay thế, không crash)."""
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError):
            pass


def setup_logging(log_dir: str | Path = "logs", level: int | str = logging.INFO,
                  console: bool = True, max_bytes: int = 10 * 1024 * 1024,
                  backup_count: int = 5) -> logging.Logger:
    """Gọi 1 lần lúc khởi động. Gọi lại sẽ không thêm handler trùng."""
    global _configured
    root = logging.getLogger()
    if _configured:
        root.setLevel(level)
        return root

    root.setLevel(level)
    if console:
        ensure_utf8_stdio()
    log_dir = Path(log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)

    fh = RotatingFileHandler(log_dir / "app.log", maxBytes=max_bytes,
                             backupCount=backup_count, encoding="utf-8")
    fh.setFormatter(logging.Formatter(LOG_FORMAT, DATE_FORMAT))
    root.addHandler(fh)

    if console:
        try:
            from rich.logging import RichHandler
            ch: logging.Handler = RichHandler(rich_tracebacks=True, show_path=False,
                                              log_time_format="[%H:%M:%S]")
            ch.setFormatter(logging.Formatter("[%(threadName)s] %(name)s: %(message)s"))
        except ImportError:
            ch = logging.StreamHandler(sys.stderr)
            ch.setFormatter(logging.Formatter(LOG_FORMAT, DATE_FORMAT))
        root.addHandler(ch)

    # Thư viện bên thứ ba hay log rất nhiều
    for noisy in ("urllib3", "PIL", "matplotlib", "ultralytics"):
        logging.getLogger(noisy).setLevel(logging.WARNING)

    _configured = True
    return root
