"""config.py — Pydantic models cho config.yaml (Mục 6 của PROMPT_ALPR_v2.1).

Load bằng `load_config(path)`. Sai field/giá trị -> in lỗi rõ ràng (tên field + giá trị) rồi thoát.
Bí mật (Discord webhook, Telegram token) KHÔNG nằm ở đây: lấy từ biến môi trường.
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator


class _Strict(BaseModel):
    # Cấm field lạ để bắt lỗi gõ sai tên trong config.yaml
    model_config = ConfigDict(extra="forbid")


# ---------------------------------------------------------------- source
class CameraConfig(_Strict):
    id: str = Field(min_length=1)
    name: str = ""
    roi: tuple[int, int, int, int]                      # x, y, w, h (tương đối so với cửa sổ)
    ignore_masks: list[tuple[int, int, int, int]] = []  # x, y, w, h (tương đối so với ROI)
    location: str = ""
    lat: float | None = Field(default=None, ge=-90, le=90)
    lon: float | None = Field(default=None, ge=-180, le=180)

    @field_validator("roi")
    @classmethod
    def _roi_positive(cls, v: tuple[int, int, int, int]):
        x, y, w, h = v
        if x < 0 or y < 0 or w <= 0 or h <= 0:
            raise ValueError(f"roi phải có x,y >= 0 và w,h > 0, nhận {list(v)}")
        return v

    @field_validator("ignore_masks")
    @classmethod
    def _masks_positive(cls, v):
        for m in v:
            x, y, w, h = m
            if x < 0 or y < 0 or w <= 0 or h <= 0:
                raise ValueError(f"ignore_masks phải có x,y >= 0 và w,h > 0, nhận {list(m)}")
        return v

    @model_validator(mode="after")
    def _latlon_pair(self):
        if (self.lat is None) != (self.lon is None):
            raise ValueError("lat và lon phải cùng có hoặc cùng bỏ trống")
        return self


class RotCamConfig(_Strict):
    """Camera trong app iHanoi để xoay vòng (P3, 2026-11-25)."""
    id: str = Field(min_length=1)
    code: str = Field(pattern=r"^C\d{3}\.\d{2}$")   # mã camera duy nhất trong app, vd "C161.14"
    search: str = Field(min_length=2)              # từ khoá tìm (tên đường, gõ không dấu cũng được)
    name: str = ""
    location: str = ""
    lat: float | None = Field(default=None, ge=-90, le=90)
    lon: float | None = Field(default=None, ge=-180, le=180)


class PhoneRotationConfig(_Strict):
    dwell_s: float = Field(default=80, gt=5, lt=90)   # app iHanoi tự thoát màn camera sau ~90s
    settle_s: float = Field(default=4, ge=0, le=30)   # chờ video tải xong rồi mới tính frame
    adb_path: str = "../tools_ext/scrcpy/adb.exe"
    serial: str | None = None
    # adb: lấy hình bằng adb screencap (KHÔNG cần cửa sổ trên PC, ~6 fps với 3 luồng) — mặc định, bền cho 24/24.
    # window: chụp cửa sổ scrcpy bằng mss (~10 fps) nhưng cửa sổ phải LUÔN hiện, không bị che/thu nhỏ.
    # adb: chụp từng ảnh screencap (~2.5 ảnh/s) · scrcpy: luồng video H.264 (~7 khung video mới/s, modules/sources/
    # scrcpy_source.py) · window: cửa sổ scrcpy + mss (cũ)
    capture: Literal["adb", "scrcpy", "window"] = "adb"
    scrcpy_max_fps: int = Field(default=30, ge=1, le=60)
    scrcpy_bit_rate: int = Field(default=16_000_000, ge=1_000_000, le=100_000_000)
    adb_workers: int = Field(default=3, ge=1, le=6)
    # png: `screencap -p` (điện thoại nén PNG, ~1.4s/ảnh khi app phát video) · raw: RGBA không nén, chỉ adb_raw_rows hàng
    # đầu màn hình (None = cả màn) — đo 26/11: raw 0..1160 nhanh ~2x PNG. Định dạng lạ → tự quay về png.
    adb_format: Literal["png", "raw"] = "png"
    adb_raw_rows: int | None = Field(default=None, ge=1)
    keep_awake: bool = True      # main.py tự chạy scrcpy không cửa sổ để giữ điện thoại thức (cần scrcpy.exe cạnh adb)
    video_crop: tuple[int, int, int, int] | None = None   # (W, H, X, Y) pixel gốc điện thoại; None = phone_mirror.json
    cameras: list[RotCamConfig] = []
    # Danh mục toàn bộ camera (tools/scan_ihanoi_catalog.py). Có catalog → xoay vòng cameras + mọi camera trong
    # catalog (bỏ trùng mã). catalog_wards: chỉ lấy camera thuộc các phường này (so khớp không dấu, chứa chuỗi).
    catalog: str | None = None
    catalog_wards: list[str] = []
    # Ưu tiên camera ĐỌC ĐƯỢC BIỂN (tools/rank_cameras.py → data/camera_quality.json): camera điểm ≥ priority_min_score
    # được ghé priority_repeat lần mỗi vòng (rải đều), các camera khác vẫn ghé 1 lần/vòng. File không có → bỏ qua.
    priority_file: str | None = None
    priority_min_score: float = Field(default=50, ge=0, le=100)
    priority_repeat: int = Field(default=3, ge=1, le=10)
    # Video trong app ĐỨNG HÌNH (chạy thật 26/11 17:07: C069.10 đứng ~45s/80s — khung y hệt nhau) → không có khung mới
    # nào qua change detection suốt freeze_skip_s giây thì bỏ sang camera kế tiếp thay vì chờ hết dwell. 0 = tắt.
    freeze_skip_s: float = Field(default=20, ge=0)

    @model_validator(mode="after")
    def _uniq(self):
        for attr in ("id", "code"):
            vals = [getattr(c, attr) for c in self.cameras]
            dup = {v for v in vals if vals.count(v) > 1}
            if dup:
                raise ValueError(f"phone_rotation.cameras có {attr} trùng: {sorted(dup)}")
        return self


class SourceConfig(_Strict):
    type: Literal["mss", "replay", "playwright", "phone"] = "mss"
    window_title: str = ""
    capture_fps: float = Field(default=10, gt=0, le=60)
    change_threshold: float = Field(default=2.0, ge=0, le=255)
    force_every_s: float = Field(default=10, gt=0)
    replay_path: str = "data/samples/"
    replay_refresh_s: float = Field(default=3.0, gt=0)
    # --- thêm ở P2 (ngoài Mục 6, đều tuỳ chọn) ---
    replay_crop_rois: bool = False   # True: ảnh replay là ảnh cả cửa sổ → cắt ROI như mss
    replay_loop: bool = False        # True: hết ảnh thì phát lại từ đầu
    window_size: tuple[int, int] | None = None  # (w, h) cửa sổ lúc chọn ROI — select_roi.py ghi; lệch → cảnh báo
    cameras: list[CameraConfig] = []

    @field_validator("window_size")
    @classmethod
    def _ws_positive(cls, v):
        if v is not None and (v[0] <= 0 or v[1] <= 0):
            raise ValueError(f"window_size phải > 0, nhận {list(v)}")
        return v

    @model_validator(mode="after")
    def _check(self):
        ids = [c.id for c in self.cameras]
        dup = {i for i in ids if ids.count(i) > 1}
        if dup:
            raise ValueError(f"camera id bị trùng: {sorted(dup)}")
        if self.type == "mss" and not self.window_title:
            raise ValueError("source.window_title bắt buộc khi source.type = mss")
        if self.type == "phone" and len(self.cameras) > 1:
            raise ValueError("source.type = phone dùng tối đa 1 mục trong source.cameras (ROI/ignore_masks của khung video)")
        return self


# ---------------------------------------------------------------- detector / enhancer / ocr
class DetectorConfig(_Strict):
    vehicle_model: str = "data/models/yolo11n.engine"
    plate_model: str = "data/models/plate_det.engine"
    imgsz: int = Field(default=640, ge=32)
    # Cỡ input tầng XE: None = dùng imgsz. Số nguyên (vuông) hoặc [cao, rộng]. Khung video iHanoi 1080x704 → [704, 1088]
    # (giữ nguyên độ phân giải gốc): đo 53 khung thật 26/11 bắt 49 xe so với 28 xe ở 640 (xe máy xa bị bỏ khi thu nhỏ).
    vehicle_imgsz: int | list[int] | None = None
    vehicle_conf: float = Field(default=0.35, gt=0, lt=1)
    # Lấy cả lớp person làm người lái xe 2 bánh (ban đêm COCO chỉ thấy người, không thấy xe máy) — xem detector.py
    riders: bool = True
    # Chia khung thành N×N ô chồng lấn chạy thêm (0/1 = tắt): xe máy nhỏ ở xa được "phóng to" cho model thấy (kiểu SAHI).
    vehicle_tiles: int = Field(default=0, ge=0, le=4)
    plate_conf: float = Field(default=0.30, gt=0, lt=1)
    min_plate_h_px: int = Field(default=12, ge=1)

    @field_validator("imgsz")
    @classmethod
    def _mult32(cls, v: int):
        if v % 32:
            raise ValueError(f"imgsz phải chia hết cho 32, nhận {v}")
        return v

    @field_validator("vehicle_imgsz")
    @classmethod
    def _veh_mult32(cls, v):
        if v is None:
            return v
        vals = [v] if isinstance(v, int) else list(v)
        if len(vals) not in (1, 2) or any(x < 32 or x % 32 for x in vals):
            raise ValueError(f"vehicle_imgsz phải là 1 số hoặc [cao, rộng], mỗi số ≥32 và chia hết cho 32, nhận {v}")
        return vals[0] if len(vals) == 1 else vals

    @property
    def vehicle_shape(self) -> int | list[int]:
        """Cỡ input thực dùng cho tầng xe."""
        return self.imgsz if self.vehicle_imgsz is None else self.vehicle_imgsz


class SuperResConfig(_Strict):
    enabled: bool = False
    model: str = "data/models/FSRCNN_x3.pb"


class EnhancerConfig(_Strict):
    upscale: int = Field(default=3, ge=1, le=8)
    superres: SuperResConfig = SuperResConfig()
    variants: list[Literal["raw", "clahe", "sharp", "bin"]] = ["raw", "clahe", "sharp"]

    @field_validator("variants")
    @classmethod
    def _non_empty(cls, v):
        if not v:
            raise ValueError("enhancer.variants không được rỗng")
        return v


class FusionConfig(_Strict):
    # Trộn nhiều khung của CÙNG 1 biển (cùng track) rồi đọc lại — modules/fusion.py. Không bịa chi tiết như AI phóng to.
    enabled: bool = False
    when: Literal["fail", "always"] = "fail"     # fail: chỉ khi khung hiện tại đọc không ra; always: mọi khung (tốn OCR gấp đôi)
    min_frames: int = Field(default=3, ge=2, le=16)
    max_frames: int = Field(default=6, ge=2, le=32)
    max_age_s: float = Field(default=3.0, gt=0)
    min_corr: float = Field(default=0.75, ge=0, le=1)
    sharpen: float = Field(default=0.5, ge=0, le=3)


class OcrConfig(_Strict):
    # rapidocr: PP-OCRv6 chữ chung · crnn: bộ đọc biển VN tự train (tools/train_plate_ocr.py) · consensus: cả hai phải
    # đọc RA CÙNG chữ mới nhận (ít báo nhầm nhất) · paddle: Plan A (bị Smart App Control chặn trên máy này)
    backend: Literal["paddle", "rapidocr", "crnn", "consensus"] = "paddle"
    crnn_model: str = "data/models/plate_ocr_crnn.onnx"
    crnn_min_conf: float = Field(default=0.0, ge=0, le=1)   # dòng CRNN có conf thấp hơn → coi như không đọc được
    batch_size: int = Field(default=16, ge=1, le=256)
    two_line_aspect_max: float = Field(default=2.0, gt=0)
    # Biển 2 DÒNG thấp hơn mức này → KHÔNG OCR (không đoán, Mục 5.3). Đo 26/11 trên camera iHanoi thật: biển 2 dòng cao
    # 14–32 px (mỗi dòng 7–16 px) → 0/5 lần "hợp lệ" là đúng (vd "30X-xxx.xx" → <chuỗi sai>), còn biển 1 dòng ≥ 12 px
    # đọc đúng 14/14. Đánh giá P4 (biển giả): 2 dòng ≥ 32 px mới đúng ≥ 90%. 0 = tắt.
    min_two_line_h_px: int = Field(default=32, ge=0)
    fusion: FusionConfig = FusionConfig()


# ---------------------------------------------------------------- aggregator / watchlist
class AggregatorConfig(_Strict):
    track_timeout_s: float = Field(default=4, gt=0)
    max_reads_per_track: int = Field(default=8, ge=1)
    max_active_tracks: int = Field(default=50, ge=1)


class WatchlistConfig(_Strict):
    path: str = "data/stolen_vehicles.txt"
    fuzzy_threshold: float = Field(default=85, ge=0, le=100)
    suspect_min_hits: int = Field(default=2, ge=1)
    reload_every_s: float = Field(default=30, gt=0)


# ---------------------------------------------------------------- alert
class DiscordConfig(_Strict):
    enabled: bool = True
    send_suspect: bool = True
    attach_raw_fullwindow: bool = True
    max_file_mb: float = Field(default=8, gt=0)
    timeout_s: float = Field(default=10, gt=0)
    max_retries: int = Field(default=4, ge=0)
    outbox_dir: str = "outbox/"
    flush_every_s: float = Field(default=60, gt=0)


class TelegramConfig(_Strict):
    enabled: bool = False
    send_photo: bool = True


class AlertConfig(_Strict):
    cooldown_s: float = Field(default=300, ge=0)
    sound_file: str = "data/alarm.wav"
    popup: bool = True
    discord: DiscordConfig = DiscordConfig()
    telegram: TelegramConfig = TelegramConfig()


# ---------------------------------------------------------------- storage / debug / gpu
class StorageConfig(_Strict):
    evidence_dir: str = "evidences/"
    retention_days: float = Field(default=30, gt=0)
    max_evidence_gb: float = Field(default=2.0, gt=0)
    janitor_interval_s: float = Field(default=600, gt=0)


class DebugConfig(_Strict):
    save_unmatched_crops: bool = False
    # Thu khung hình làm dữ liệu train YOLO (P7): lưu frame camera vào debug_crops/train/images/ (janitor tự xoá sau
    # 24h / khi debug_crops > 500MB). Frame chứa biển số của người qua đường → CHỈ bật khi đang thu dữ liệu train.
    save_train_frames: bool = False
    train_frames_every_s: float = Field(default=6.0, gt=0)


class GpuConfig(_Strict):
    device: int = Field(default=0, ge=0)
    half: bool = True
    vram_budget_gb: float = Field(default=5.0, gt=0)


class AppConfig(_Strict):
    source: SourceConfig
    phone_rotation: PhoneRotationConfig = PhoneRotationConfig()
    detector: DetectorConfig = DetectorConfig()
    enhancer: EnhancerConfig = EnhancerConfig()
    ocr: OcrConfig = OcrConfig()
    aggregator: AggregatorConfig = AggregatorConfig()
    watchlist: WatchlistConfig = WatchlistConfig()
    alert: AlertConfig = AlertConfig()
    storage: StorageConfig = StorageConfig()
    debug: DebugConfig = DebugConfig()
    gpu: GpuConfig = GpuConfig()

    @model_validator(mode="after")
    def _phone_needs_cams(self):
        if self.source.type == "phone" and not self.phone_rotation.cameras and not self.phone_rotation.catalog:
            raise ValueError("source.type = phone cần phone_rotation.cameras hoặc phone_rotation.catalog")
        if self.source.type == "phone" and self.phone_rotation.capture == "window":
            if not self.source.window_title or len(self.source.cameras) != 1:
                raise ValueError("phone_rotation.capture = window cần source.window_title và đúng 1 ROI trong "
                                 "source.cameras (khung video trong cửa sổ chiếu)")
        return self


# ---------------------------------------------------------------- loading
class ConfigError(Exception):
    pass


def format_validation_error(err: ValidationError) -> str:
    lines = []
    for e in err.errors():
        loc = ".".join(str(p) for p in e["loc"]) or "<root>"
        val = e.get("input")
        val_s = repr(val)
        if len(val_s) > 80:
            val_s = val_s[:77] + "..."
        lines.append(f"  - {loc}: {e['msg']} (giá trị: {val_s})")
    return "Config không hợp lệ:\n" + "\n".join(lines)


def parse_config(data: dict) -> AppConfig:
    """Validate dict -> AppConfig. Raise ConfigError với thông báo dễ đọc."""
    if not isinstance(data, dict):
        raise ConfigError("Config phải là một mapping YAML ở cấp gốc")
    try:
        return AppConfig.model_validate(data)
    except ValidationError as e:
        raise ConfigError(format_validation_error(e)) from None


def load_config(path: str | Path = "config.yaml") -> AppConfig:
    p = Path(path)
    if not p.is_file():
        raise ConfigError(f"Không tìm thấy file config: {p}")
    try:
        data = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
    except yaml.YAMLError as e:
        raise ConfigError(f"Lỗi cú pháp YAML trong {p}: {e}") from None
    return parse_config(data)


def load_config_or_exit(path: str | Path = "config.yaml") -> AppConfig:
    try:
        return load_config(path)
    except ConfigError as e:
        from modules.logging_setup import ensure_utf8_stdio
        ensure_utf8_stdio()
        print(str(e), file=sys.stderr)
        raise SystemExit(2)
