"""tools/video_sharpness.py: ảnh bị phóng to từ nguồn nhỏ → độ phân giải hiệu dụng thấp; ảnh chi tiết thật → cao."""
import cv2
import numpy as np

from tools.video_sharpness import effective_factor


def _detail(w=400, h=260, seed=0):
    return np.random.default_rng(seed).integers(0, 255, (h, w, 3), dtype=np.uint8)


def test_full_detail_image_uses_all_pixels():
    f, _ = effective_factor(_detail())
    assert f >= 0.95


def test_upscaled_image_has_low_effective_resolution():
    small = _detail(200, 130)
    up = cv2.resize(small, (400, 260), interpolation=cv2.INTER_CUBIC)
    f, curve = effective_factor(up)
    assert 0.45 <= f <= 0.8 and curve[-1][0] == 1.0
    f_full, _ = effective_factor(_detail())
    assert f_full >= 1.2 * f                      # ảnh chi tiết thật: rộng hiệu dụng lớn hơn rõ ảnh phóng to
