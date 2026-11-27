"""gpu_env.py — Thứ tự nạp DLL CUDA khi torch (CUDA 12.8) và onnxruntime-gpu (CUDA 13) chung 1 process.

LỖI ĐÃ GẶP (2026-11-26, test_integration): nếu onnxruntime.preload_dlls() chạy TRƯỚC khi import torch, process đã
nạp cudnn64_9.dll bản CUDA 13 (9.28) → torch nạp cudnn_cnn64_9.dll của nó thì Windows trả về DLL cùng tên đã nạp →
"OSError [WinError 127] The specified procedure could not be found ... cudnn_cnn64_9.dll".
Thứ tự đúng: import torch (nạp bộ DLL của torch) → rồi mới preload_dlls cho ORT. ORT khi đó dùng chung cuDNN của
torch; kết quả OCR GPU đã kiểm chứng trùng với CPU (check_env mục 11).
MỌI chỗ dùng onnxruntime phải gọi prepare_gpu() trước.
"""
from __future__ import annotations

_done = False


def prepare_gpu() -> None:
    global _done
    if _done:
        return
    torch_cudnn = False
    try:
        import torch  # noqa: F401 — PHẢI nạp trước (xem docstring)
        if torch.cuda.is_available():
            torch.zeros(1, device="cuda")      # ép nạp hết DLL CUDA/cuDNN của torch ngay
            import torch.backends.cudnn as _c
            torch_cudnn = bool(_c.version())
    except Exception:  # noqa: BLE001 — không có torch/GPU vẫn chạy được ORT CPU
        pass
    try:
        import contextlib
        import io

        import onnxruntime as ort
        # Chạy thật 26/11: ORT 1.32 in ra console mỗi lần khởi động (a) "WARNING: The installed PyTorch ... uses CUDA
        # 12.x ... install PyTorch for CUDA 13.x" — đúng là cố ý trộn 2 bản CUDA, đã xử lý ở đây; (b) "[W:onnxruntime]
        # No registered plugin EP device found for 'CUDAExecutionProvider'" cho MỖI session — API plugin EP mới, CUDA EP
        # vẫn chạy (log "Using ... CUDAExecutionProvider", det ~50 ms). Cả hai vô hại nhưng làm người dùng tưởng lỗi →
        # nuốt (a), hạ log mặc định của ORT xuống ERROR cho (b). Lỗi thật (ERROR/FATAL) vẫn hiện.
        ort.set_default_logger_severity(3)
        # torch đã nạp cuDNN 9 → KHÔNG nạp thêm bộ cuDNN CUDA 13 (gây STATUS_ENTRYPOINT_NOT_FOUND 0xc0000139 khi tải
        # DLL cùng tên); chỉ nạp CUDA runtime/cuBLAS 13 mà ORT cần và torch không có. Thiếu bước này ORT chạy CPU.
        with contextlib.redirect_stdout(io.StringIO()):
            ort.preload_dlls(cuda=True, cudnn=not torch_cudnn, msvc=True, directory="")
    except Exception:  # noqa: BLE001
        pass
    _done = True
