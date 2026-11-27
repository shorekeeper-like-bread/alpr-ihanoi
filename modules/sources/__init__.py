"""Nguồn frame: mss (thật), replay (test/đánh giá), playwright (tuỳ chọn, chưa làm)."""
from __future__ import annotations

from modules.sources.base import Frame, FrameSource

__all__ = ["Frame", "FrameSource", "create_source"]


def create_source(cfg, app_cfg=None, root=".") -> FrameSource:
    """Tạo FrameSource từ `SourceConfig` (modules.config). type=phone cần thêm app_cfg (phone_rotation)."""
    if cfg.type == "phone":
        if app_cfg is None:
            raise ValueError("source.type = phone cần truyền app_cfg")
        from modules.phone_rotator import build_phone_source
        return build_phone_source(app_cfg, root)
    if cfg.type == "mss":
        from modules.sources.mss_source import MssSource
        return MssSource(cfg.window_title, cfg.cameras, expected_window_size=cfg.window_size)
    if cfg.type == "replay":
        from modules.sources.replay_source import ReplaySource
        return ReplaySource(cfg.replay_path, refresh_s=cfg.replay_refresh_s, cameras=cfg.cameras,
                            crop_rois=cfg.replay_crop_rois, loop=cfg.replay_loop)
    if cfg.type == "playwright":
        raise NotImplementedError("PlaywrightSource là tuỳ chọn (Mục 5.1.6), chưa được làm")
    raise ValueError(f"source.type không hỗ trợ: {cfg.type}")
