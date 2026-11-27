"""Test cho modules/config.py (P0)."""
import copy
from pathlib import Path

import pytest
import yaml

from modules.config import AppConfig, ConfigError, load_config, parse_config

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture()
def base() -> dict:
    return yaml.safe_load((ROOT / "tests" / "fixtures" / "config_sample.yaml").read_text(encoding="utf-8"))


def test_sample_config_loads():
    cfg = load_config(ROOT / "tests" / "fixtures" / "config_sample.yaml")
    assert isinstance(cfg, AppConfig)
    cam = cfg.source.cameras[0]
    assert cam.id == "cam01" and cam.roi == (120, 210, 640, 360)
    assert cam.ignore_masks == [(0, 0, 220, 30)]
    assert cam.lat == pytest.approx(10.7296)
    assert cfg.enhancer.variants == ["raw", "clahe", "sharp"]
    assert cfg.alert.discord.max_file_mb == 8
    assert cfg.gpu.vram_budget_gb == 5.0
    assert cfg.ocr.backend == "rapidocr"  # Plan B đã chốt (Paddle bị Smart App Control chặn)


def test_defaults_minimal():
    cfg = parse_config({"source": {"type": "replay"}})
    assert cfg.detector.min_plate_h_px == 12
    assert cfg.aggregator.track_timeout_s == 4
    assert cfg.watchlist.fuzzy_threshold == 85
    assert cfg.debug.save_unmatched_crops is False and cfg.debug.save_train_frames is False
    assert cfg.alert.telegram.enabled is False


@pytest.mark.parametrize("path,value,needle,bad", [
    (("source", "type"), "rtsp", "source.type", "'rtsp'"),
    (("source", "capture_fps"), 0, "source.capture_fps", "0"),
    (("detector", "imgsz"), 650, "detector.imgsz", "650"),
    (("watchlist", "fuzzy_threshold"), 120, "watchlist.fuzzy_threshold", "120"),
    # Lỗi trỏ đúng phần tử sai trong list
    (("enhancer", "variants"), ["raw", "magic"], "enhancer.variants.1", "'magic'"),
    (("ocr", "backend"), "tesseract", "ocr.backend", "'tesseract'"),
])
def test_invalid_values_report_field_and_value(base, path, value, needle, bad):
    d = copy.deepcopy(base)
    d[path[0]][path[1]] = value
    with pytest.raises(ConfigError) as ei:
        parse_config(d)
    msg = str(ei.value)
    assert needle in msg
    assert f"giá trị: {bad}" in msg


def test_vehicle_imgsz_per_stage(base):
    d = copy.deepcopy(base)
    assert parse_config(d).detector.vehicle_shape == 640              # không khai báo → dùng imgsz
    d["detector"]["vehicle_imgsz"] = [704, 1088]
    det = parse_config(d).detector
    assert det.vehicle_shape == [704, 1088] and det.imgsz == 640      # tầng biển giữ imgsz
    d["detector"]["vehicle_imgsz"] = 1088
    assert parse_config(d).detector.vehicle_shape == 1088
    for bad in ([700, 1088], 1000, [1, 2, 3], [16, 32]):
        d["detector"]["vehicle_imgsz"] = bad
        with pytest.raises(ConfigError, match="vehicle_imgsz"):
            parse_config(d)


def test_unknown_field_rejected(base):
    d = copy.deepcopy(base)
    d["detector"]["vehicle_cof"] = 0.4  # gõ sai tên
    with pytest.raises(ConfigError, match="detector.vehicle_cof"):
        parse_config(d)


def test_bad_roi(base):
    d = copy.deepcopy(base)
    d["source"]["cameras"][0]["roi"] = [10, 10, 0, 100]
    with pytest.raises(ConfigError, match="roi"):
        parse_config(d)


def test_duplicate_camera_id(base):
    d = copy.deepcopy(base)
    d["source"]["cameras"].append(copy.deepcopy(d["source"]["cameras"][0]))
    with pytest.raises(ConfigError, match="trùng"):
        parse_config(d)


def test_lat_without_lon(base):
    d = copy.deepcopy(base)
    del d["source"]["cameras"][0]["lon"]
    with pytest.raises(ConfigError, match="lat và lon"):
        parse_config(d)


def test_mss_requires_window_title(base):
    d = copy.deepcopy(base)
    d["source"]["window_title"] = ""
    with pytest.raises(ConfigError, match="window_title"):
        parse_config(d)


def test_missing_file(tmp_path):
    with pytest.raises(ConfigError, match="Không tìm thấy"):
        load_config(tmp_path / "nope.yaml")


def test_bad_yaml(tmp_path):
    p = tmp_path / "c.yaml"
    p.write_text("source: [unclosed", encoding="utf-8")
    with pytest.raises(ConfigError, match="YAML"):
        load_config(p)


def test_no_secrets_fields():
    # Bí mật phải lấy từ ENV, không được có field trong config
    dump = str(AppConfig.model_json_schema()).lower()
    for bad in ("webhook", "token", "chat_id", "user_id"):
        assert bad not in dump
