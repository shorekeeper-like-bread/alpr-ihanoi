import logging

from modules import logging_setup


def test_setup_logging_rotating_file(tmp_path, monkeypatch):
    monkeypatch.setattr(logging_setup, "_configured", False)
    root = logging.getLogger()
    before = list(root.handlers)
    try:
        logging_setup.setup_logging(tmp_path, console=False)
        logging_setup.setup_logging(tmp_path, console=False)  # gọi lại không thêm handler trùng
        new = [h for h in root.handlers if h not in before]
        assert len(new) == 1
        logging.getLogger("t").info("xin chào")
        for h in new:
            h.flush()
        text = (tmp_path / "app.log").read_text(encoding="utf-8")
        assert "xin chào" in text and "[MainThread]" in text
    finally:
        for h in [h for h in root.handlers if h not in before]:
            root.removeHandler(h); h.close()
        monkeypatch.setattr(logging_setup, "_configured", False)
