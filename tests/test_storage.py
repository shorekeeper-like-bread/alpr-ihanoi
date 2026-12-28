"""P5 — janitor: retention, quota, bảo vệ ảnh outbox, debug_crops 24h/500MB; StorageGuard."""
import json
import os
import time

from modules.alerter import StorageGuard
from modules.storage import Janitor, outbox_refs


def mk(p, size=1000, age_days=0.0):
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(b"x" * size)
    t = time.time() - age_days * 86400
    os.utime(p, (t, t))
    return p


def test_retention_deletes_old_but_protects_outbox(tmp_path):
    ev, ob = tmp_path / "evidences", tmp_path / "outbox"
    old = mk(ev / "2026-10-01" / "evidence_a.jpg", age_days=40)
    old_ref = mk(ev / "2026-10-01" / "evidence_b.jpg", age_days=40)
    new = mk(ev / "2026-11-25" / "evidence_c.jpg", age_days=1)
    ob.mkdir()
    (ob / "x.json").write_text(json.dumps({"annotated_path": str(old_ref), "raw_path": None}), encoding="utf-8")
    j = Janitor(ev, ob, retention_days=30, max_evidence_gb=10)
    s = j.run_once()
    assert not old.exists() and old_ref.exists() and new.exists()
    assert s["deleted_age"] == 1 and s["protected"] == 1
    assert str(old_ref.resolve()) in outbox_refs(ob)


def test_quota_deletes_oldest_until_90_percent(tmp_path):
    ev = tmp_path / "evidences"
    files = [mk(ev / "d" / f"e{i}.jpg", size=300_000, age_days=10 - i) for i in range(10)]   # 3 MB, e0 cũ nhất
    j = Janitor(ev, tmp_path / "outbox", retention_days=30, max_evidence_gb=2_000_000 / 1024**3)  # trần 2 MB
    j.run_once()
    left = [f for f in files if f.exists()]
    assert sum(f.stat().st_size for f in left) <= 0.9 * 2_000_000
    assert left == files[-len(left):]                   # xoá từ cũ nhất


def test_empty_day_dirs_removed(tmp_path):
    ev = tmp_path / "evidences"
    mk(ev / "2026-01-01" / "evidence.jpg", age_days=300)
    Janitor(ev, tmp_path / "ob", retention_days=30).run_once()
    assert not (ev / "2026-01-01").exists()


def test_gitkeep_is_never_deleted(tmp_path):
    keep = mk(tmp_path / "evidences" / ".gitkeep", size=0, age_days=300)
    Janitor(tmp_path / "evidences", tmp_path / "ob", retention_days=30).run_once()
    assert keep.exists()


def test_debug_crops_24h_and_500mb(tmp_path):
    dbg = tmp_path / "debug_crops"
    old = mk(dbg / "a.jpg", age_days=1.5)
    new = mk(dbg / "b.jpg", age_days=0.1)
    Janitor(tmp_path / "ev", tmp_path / "ob", debug_dir=dbg).run_once()
    assert not old.exists() and new.exists()


def test_storage_guard_thresholds(tmp_path):
    g = StorageGuard(tmp_path, warn_gb=2, pause_mb=500, free_fn=lambda p: 3 * 1024**3)
    assert g.can_write()
    g = StorageGuard(tmp_path, warn_gb=2, pause_mb=500, free_fn=lambda p: 1 * 1024**3)
    assert g.can_write()                                 # chỉ cảnh báo
    g = StorageGuard(tmp_path, warn_gb=2, pause_mb=500, free_fn=lambda p: 100 * 1024**2)
    assert not g.can_write()                             # < 500MB → tạm ngừng ghi evidence
