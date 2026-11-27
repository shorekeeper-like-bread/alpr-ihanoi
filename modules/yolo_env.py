"""yolo_env.py — Import ultralytics an toàn cho dự án (MỌI chỗ dùng YOLO phải import qua đây).

1. YOLO_AUTOINSTALL=false: ultralytics không được tự `pip install` (nó sẽ cài lại opencv-python → ghi đè cv2
   của opencv-contrib-python, xem PROGRESS.md).
2. Tắt gửi thống kê sử dụng (events/sentry) TRONG PROCESS, không ghi vào file settings dùng chung của máy:
   dự án chạy local (C1), không gửi gì ra ngoài ngoài cảnh báo Discord.
3. Không tự kiểm tra cập nhật / tải gì nếu đặt ALPR_YOLO_OFFLINE=1 (mặc định: cho phép tải model lần đầu).
"""
from __future__ import annotations

import os

os.environ["YOLO_AUTOINSTALL"] = "false"
if os.environ.get("ALPR_YOLO_OFFLINE") == "1":
    os.environ["YOLO_OFFLINE"] = "true"

import ultralytics  # noqa: E402
from ultralytics import YOLO  # noqa: E402
from ultralytics.utils import SETTINGS  # noqa: E402

dict.__setitem__(SETTINGS, "sync", False)   # chỉ trong RAM, không gọi _save()
try:
    from ultralytics.utils import events as _ev
    _ev.events.enabled = False
except Exception:  # noqa: BLE001 — phiên bản khác có thể không có module này
    pass

# 4. Model .onnx chạy qua onnxruntime-gpu 1.32 cần DLL CUDA 13 từ các gói nvidia-* trong venv; thiếu bước này
#    ORT lặng lẽ chạy CPU (đã gặp với RapidOCR ở P0). Torch (CUDA 12.8) + ORT (CUDA 13) chung process: đã kiểm
#    chứng OK (check_env mục 9).
from modules.gpu_env import prepare_gpu  # noqa: E402

prepare_gpu()                                  # torch trước, rồi preload DLL ORT (xem gpu_env.py)

__all__ = ["YOLO", "ultralytics", "telemetry_disabled"]


def telemetry_disabled() -> bool:
    try:
        from ultralytics.utils import events as _ev
        return (not _ev.events.enabled) and not SETTINGS["sync"]
    except Exception:  # noqa: BLE001
        return not SETTINGS["sync"]
