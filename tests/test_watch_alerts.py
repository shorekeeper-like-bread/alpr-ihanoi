"""tools/watch_alerts.py: chỉ báo dòng cảnh báo ghi SAU lúc bắt đầu, không cắt dòng ghi dở, sang file tháng mới."""
from __future__ import annotations

import csv
import io

from modules.alerter import CSV_COLUMNS
from tools import watch_alerts as W


def _row(plate="51LD12345", level="ALERT"):
    r = {c: "" for c in CSV_COLUMNS}
    r.update(level=level, plate_read=plate, plate_watch=plate, score="100.0", camera_id="cam_x",
             camera_name="Ngã tư thử", timestamp_iso="2026-11-26T22:30:00+0700", evidence_path="ev.jpg")
    return r


def _write(p, rows, header=True):
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=CSV_COLUMNS)
    if header:
        w.writeheader()
    for r in rows:
        w.writerow(r)
    with open(p, "a", encoding="utf-8", newline="") as f:
        f.write(buf.getvalue())


def test_only_new_rows_after_snapshot(tmp_path):
    p = tmp_path / "detections_2026-11.csv"
    _write(p, [_row("30A99999")])                       # cảnh báo CŨ — không được báo lại
    seen = W.snapshot(tmp_path)
    assert W.new_rows(tmp_path, seen) == []
    _write(p, [_row()], header=False)
    rows = W.new_rows(tmp_path, seen)
    assert [r["plate_read"] for r in rows] == ["51LD12345"]
    assert W.new_rows(tmp_path, seen) == []


def test_partial_line_waits_and_new_month_file(tmp_path):
    p = tmp_path / "detections_2026-11.csv"
    _write(p, [])
    seen = W.snapshot(tmp_path)
    with open(p, "a", encoding="utf-8", newline="") as f:
        f.write("2026-11-26T22:30:00+0700,ALERT,cam")       # đang ghi dở, chưa xuống dòng
    assert W.new_rows(tmp_path, seen) == []
    _write(tmp_path / "detections_2026-12.csv", [_row("51F12345")])   # file tháng mới: đọc từ đầu
    rows = W.new_rows(tmp_path, seen)
    assert [r["plate_read"] for r in rows] == ["51F12345"]


def test_summarize_formats_plate():
    s = W.summarize(_row())
    assert s["plate_read"] == "51LD-123.45" and s["level"] == "ALERT" and s["evidence_path"] == "ev.jpg"


def test_main_times_out_without_alerts(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr("sys.argv", ["x", "--root", str(tmp_path), "--timeout", "0.2", "--poll", "0.05"])
    assert W.main() == 3
    assert "chưa có cảnh báo" in capsys.readouterr().out
