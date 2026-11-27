"""check_env.py — Kiểm tra môi trường cho web_alpr_system (Mục 8 của PROMPT_ALPR_v2.1).

In PASS / WARN / FAIL cho từng mục:
  1. nvidia-smi thấy GPU, compute capability 12.0 (Blackwell)
  2. torch.cuda.is_available() và 'sm_120' trong torch.cuda.get_arch_list()
  3. paddle.utils.run_check() OK trên GPU
  4. Torch + Paddle cùng chạy trong 1 process
  5. TensorRT import được (WARN nếu không có — có fallback ONNX/PyTorch)
  6. mss chụp được màn hình, DPI awareness được set, in scale factor
  7. Dung lượng ổ đĩa trống

Mỗi mục chạy trong SUBPROCESS riêng (cùng interpreter) để một lỗi native (segfault/abort
khi Paddle và Torch tranh CUDA) không làm chết cả script và vẫn ghi nhận được là FAIL.

Chạy:  python tools/check_env.py            (tất cả)
       python tools/check_env.py --only 2 4 (chỉ vài mục)
       python tools/check_env.py --json     (thêm 1 dòng JSON tổng kết ở cuối)
Mục bổ sung (Plan B): 8. ONNX Runtime GPU · 9. Torch + ORT chung process · 10. RapidOCR rec trên GPU.
Exit code: 0 nếu các mục bắt buộc không FAIL, 1 nếu ngược lại. Mục bắt buộc phụ thuộc
`ocr.backend` trong config.yaml: paddle → 1,2,3 · rapidocr → 1,2,8,9,10.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULT_TAG = "@@CHECK_RESULT@@"

# ============================================================== các mục kiểm tra
# Mỗi hàm trả về (status, message) với status ∈ {"PASS", "WARN", "FAIL"}.


def check_1_nvidia_smi():
    exe = shutil.which("nvidia-smi")
    if not exe:
        return "FAIL", "Không tìm thấy nvidia-smi trong PATH (chưa cài driver NVIDIA?)"
    out = subprocess.run(
        [exe, "--query-gpu=name,compute_cap,driver_version,memory.total,memory.used",
         "--format=csv,noheader,nounits"],
        capture_output=True, text=True, timeout=30)
    if out.returncode != 0 or not out.stdout.strip():
        return "FAIL", f"nvidia-smi lỗi: {out.stderr.strip() or out.stdout.strip()}"
    rows = [r.split(", ") for r in out.stdout.strip().splitlines()]
    name, cc, drv, mem_total, mem_used = [x.strip() for x in rows[0]]
    msg = f"{name} · CC {cc} · driver {drv} · VRAM {mem_total} MiB (đang dùng {mem_used} MiB)"
    if len(rows) > 1:
        msg += f" · tổng {len(rows)} GPU, dùng GPU 0"
    if cc != "12.0":
        return "FAIL", msg + " — compute capability khác 12.0 (không phải Blackwell sm_120 như kế hoạch)"
    if "5050" not in name:
        return "WARN", msg + " — không phải RTX 5050 nhưng CC 12.0 vẫn đúng kiến trúc"
    return "PASS", msg


def check_2_torch():
    import torch
    ver = torch.__version__
    cuda_ver = torch.version.cuda
    if not torch.cuda.is_available():
        return "FAIL", f"torch {ver} (CUDA build {cuda_ver}): torch.cuda.is_available() = False"
    archs = torch.cuda.get_arch_list()
    name = torch.cuda.get_device_name(0)
    cap = torch.cuda.get_device_capability(0)
    msg = (f"torch {ver} · CUDA build {cuda_ver} · cuDNN {torch.backends.cudnn.version()} · "
           f"{name} cap {cap[0]}.{cap[1]} · archs {archs}")
    if "sm_120" not in archs:
        return "FAIL", msg + " — thiếu sm_120, cần bản cu128 (torch >= 2.7)"
    # Chạy thật 1 phép tính FP16 trên GPU để chắc kernel sm_120 chạy được
    a = torch.randn(256, 256, device="cuda", dtype=torch.float16)
    b = (a @ a).float().sum().item()
    torch.cuda.synchronize()
    if b != b:  # NaN
        return "FAIL", msg + " — matmul FP16 trên GPU ra NaN"
    return "PASS", msg + " · matmul FP16 OK"


def _smart_app_control_state() -> str | None:
    """Đọc trạng thái Smart App Control (Windows 11). Trả 'On'/'Off'/'Evaluation' hoặc None."""
    if sys.platform != "win32":
        return None
    try:
        import winreg
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE,
                            r"SYSTEM\CurrentControlSet\Control\CI\Policy") as k:
            v, _ = winreg.QueryValueEx(k, "VerifiedAndReputablePolicyState")
        return {0: "Off", 1: "On", 2: "Evaluation"}.get(int(v), f"unknown({v})")
    except OSError:
        return None


def _import_paddle():
    """Import paddle; nếu Windows chặn DLL thì raise RuntimeError có giải thích rõ."""
    os.environ.setdefault("FLAGS_allocator_strategy", "auto_growth")
    try:
        import paddle
    except ImportError as e:
        if "Application Control" in str(e) or "policy has blocked" in str(e):
            raise RuntimeError(
                f"Windows chặn DLL của Paddle (Smart App Control = {_smart_app_control_state()}). "
                "File libpaddle.pyd/phi.dll không có chữ ký số. Đã chọn Plan B (ocr.backend: rapidocr), "
                f"xem PROGRESS.md. Lỗi gốc: {e}") from None
        raise
    return paddle


def check_3_paddle():
    paddle = _import_paddle()
    ver = paddle.__version__
    if not paddle.device.is_compiled_with_cuda():
        return "FAIL", f"paddle {ver} không phải bản GPU (is_compiled_with_cuda = False)"
    cuda_ver = paddle.version.cuda()
    cudnn_ver = paddle.version.cudnn()
    n_gpu = paddle.device.cuda.device_count()
    if n_gpu < 1:
        return "FAIL", f"paddle {ver} (CUDA {cuda_ver}) không thấy GPU nào"
    # run_check() in ra stdout; chỉ cần nó không raise
    paddle.utils.run_check()
    paddle.set_device("gpu:0")
    x = paddle.randn([256, 256], dtype="float32")
    s = float(paddle.matmul(x, x).sum())
    if s != s:
        return "FAIL", "matmul trên GPU ra NaN"
    return "PASS", (f"paddle {ver} · CUDA {cuda_ver} · cuDNN {cudnn_ver} · {n_gpu} GPU · "
                    f"run_check OK · matmul GPU OK")


def check_4_torch_paddle_same_process():
    steps = []
    # Thứ tự giống app thật: T1 (torch/ultralytics) import trước, T2 (paddle) sau
    import torch
    a = torch.randn(512, 512, device="cuda")
    ta = float((a @ a).sum().item()); steps.append("torch#1")
    try:
        paddle = _import_paddle()
    except RuntimeError as e:  # bị Windows chặn → không phải xung đột CUDA
        return "SKIP", f"Chưa kết luận được vì Paddle không import được: {str(e)[:160]}"
    paddle.set_device("gpu:0")
    x = paddle.randn([512, 512])
    pa = float(paddle.matmul(x, x).sum()); steps.append("paddle#1")
    # Xen kẽ thêm vài vòng để bắt lỗi context CUDA
    for i in range(3):
        a = torch.randn(512, 512, device="cuda")
        ta = float((a @ a).sum().item())
        x = paddle.randn([512, 512])
        pa = float(paddle.matmul(x, x).sum())
    torch.cuda.synchronize()
    steps.append("interleave x3")
    # Chạy song song trên 2 thread (giống T1 và T2 thật)
    import threading
    errs = []

    def t_torch():
        try:
            for _ in range(20):
                y = torch.randn(256, 256, device="cuda"); (y @ y).sum().item()
        except Exception as e:  # noqa: BLE001
            errs.append(f"torch thread: {e!r}")

    def t_paddle():
        try:
            paddle.set_device("gpu:0")
            for _ in range(20):
                z = paddle.randn([256, 256]); float(paddle.matmul(z, z).sum())
        except Exception as e:  # noqa: BLE001
            errs.append(f"paddle thread: {e!r}")

    th = [threading.Thread(target=t_torch), threading.Thread(target=t_paddle)]
    [t.start() for t in th]; [t.join(60) for t in th]
    if errs:
        return "FAIL", "Lỗi khi chạy 2 thread song song: " + "; ".join(errs)
    steps.append("2 threads x20")
    if ta != ta or pa != pa:
        return "FAIL", "Kết quả NaN khi chạy chung"
    vram = torch.cuda.memory_allocated() / 2**20
    return "PASS", (f"OK ({' → '.join(steps)}) · torch alloc {vram:.0f} MiB → "
                    f"T2 có thể chạy chung process")


def _ort_cuda_session(model_bytes: bytes):
    sys.path.insert(0, str(ROOT))
    from modules.gpu_env import prepare_gpu
    prepare_gpu()                       # torch TRƯỚC rồi mới preload DLL ORT (xem modules/gpu_env.py)
    import onnxruntime as ort
    return ort, ort.InferenceSession(model_bytes, providers=["CUDAExecutionProvider", "CPUExecutionProvider"])


def _matmul_onnx() -> bytes:
    from onnx import TensorProto, helper
    x = helper.make_tensor_value_info("x", TensorProto.FLOAT, [256, 256])
    y = helper.make_tensor_value_info("y", TensorProto.FLOAT, [256, 256])
    g = helper.make_graph([helper.make_node("MatMul", ["x", "x"], ["y"])], "g", [x], [y])
    m = helper.make_model(g, opset_imports=[helper.make_opsetid("", 17)])
    m.ir_version = 9
    return m.SerializeToString()


def check_8_onnxruntime_gpu():
    """Plan B cho OCR (rapidocr) và fallback detector: ONNX Runtime trên GPU."""
    import numpy as np
    ort, s = _ort_cuda_session(_matmul_onnx())
    used = s.get_providers()
    x = np.random.rand(256, 256).astype(np.float32)
    y = s.run(None, {"x": x})[0]
    err = float(np.abs(y - x @ x).max() / np.abs(x @ x).max())
    msg = f"onnxruntime {ort.__version__} · providers {used} · rel err {err:.1e}"
    if "CUDAExecutionProvider" not in used:
        return "WARN", msg + " — chỉ chạy CPU (thiếu DLL CUDA? cài onnxruntime-gpu[cuda,cudnn])"
    if err > 1e-2:
        return "FAIL", msg + " — sai số lớn"
    return "PASS", msg


def check_9_torch_ort_same_process():
    """Torch (CUDA 12.8) + ONNX Runtime (CUDA 13) cùng 1 process, 2 thread song song."""
    import threading

    import numpy as np
    import torch
    a = torch.randn(512, 512, device="cuda"); (a @ a).sum().item()
    ort, s = _ort_cuda_session(_matmul_onnx())
    if "CUDAExecutionProvider" not in s.get_providers():
        return "WARN", "ORT không dùng được CUDA — bỏ qua (xem mục 8)"
    x = np.random.rand(256, 256).astype(np.float32)
    errs = []

    def t_torch():
        try:
            for _ in range(30):
                y = torch.randn(256, 256, device="cuda"); (y @ y).sum().item()
        except Exception as e:  # noqa: BLE001
            errs.append(f"torch: {e!r}")

    def t_ort():
        try:
            for _ in range(30):
                s.run(None, {"x": x})
        except Exception as e:  # noqa: BLE001
            errs.append(f"ort: {e!r}")

    th = [threading.Thread(target=t_torch), threading.Thread(target=t_ort)]
    [t.start() for t in th]; [t.join(60) for t in th]
    if errs:
        return "FAIL", "; ".join(errs)
    return "PASS", "torch + onnxruntime CUDA chạy chung process, 2 thread x30 OK"


def check_10_rapidocr_gpu():
    """Plan B OCR thật: RapidOCR chỉ recognition, ONNX Runtime CUDA, trên 1 biển giả vẽ bằng OpenCV.

    LƯU Ý (đã kiểm chứng): phải gọi ort.preload_dlls() TRƯỚC khi tạo RapidOCR, nếu không
    RapidOCR lặng lẽ fallback CPU (chỉ in 1 dòng WARNING).
    """
    import cv2
    import numpy as np
    sys.path.insert(0, str(ROOT))
    from modules.gpu_env import prepare_gpu
    prepare_gpu()
    from rapidocr import RapidOCR
    eng = RapidOCR(params={"EngineConfig.onnxruntime.use_cuda": True, "Global.log_level": "error",
                           "Global.use_det": False, "Global.use_cls": False, "Global.use_rec": True})
    img = np.full((60, 260, 3), 255, np.uint8)
    cv2.putText(img, "51F-123.45", (8, 44), cv2.FONT_HERSHEY_SIMPLEX, 1.3, (0, 0, 0), 3)
    res = eng(img)
    providers = eng.text_rec.session.session.get_providers()
    t0 = time.perf_counter()
    for _ in range(10):
        eng(img)
    ms = (time.perf_counter() - t0) / 10 * 1000
    txt = res.txts[0] if res.txts else ""
    from importlib.metadata import version as _pkg_version
    rec = eng.cfg.Rec
    msg = (f"rapidocr {_pkg_version('rapidocr')} · Rec {getattr(rec.ocr_version, 'value', rec.ocr_version)} "
           f"{getattr(rec.model_type, 'value', rec.model_type)} · providers {providers} · đọc '{txt}' "
           f"(score {res.scores[0]:.3f}) · {ms:.1f} ms/crop")
    if txt.replace("-", "").replace(".", "") != "51F12345":
        return "FAIL", msg + " — đọc sai biển giả"
    if "CUDAExecutionProvider" not in providers:
        return "WARN", msg + " — chạy CPU, chưa dùng GPU"
    return "PASS", msg


def check_11_ocr_gpu_equals_cpu():
    """torch (cuDNN CUDA 12.8) + ORT (CUDA 13) chung process: OCR trên GPU phải cho KẾT QUẢ TRÙNG CPU."""
    sys.path.insert(0, str(ROOT))
    from modules.gpu_env import prepare_gpu
    prepare_gpu()
    import torch
    from rapidocr import RapidOCR
    from tools.synth_plates import make_dataset
    data = [d[0] for d in make_dataset(24, heights=(20, 30, 48), seed=7, severity=0.6)]
    base = {"Global.log_level": "error", "Global.use_det": False, "Global.use_cls": False, "Global.use_rec": True}
    gpu = RapidOCR(params={**base, "EngineConfig.onnxruntime.use_cuda": True})
    cpu = RapidOCR(params={**base, "EngineConfig.onnxruntime.use_cuda": False})
    rg, rc = gpu.recognize_txt(data), cpu.recognize_txt(data)
    prov = gpu.text_rec.session.session.get_providers()
    same = sum(a == b for a, b in zip(rg.txts, rc.txts))
    dmax = max(abs(a - b) for a, b in zip(rg.scores, rc.scores))
    msg = (f"torch {torch.__version__} nạp trước · ORT providers {prov} · {same}/{len(data)} chuỗi trùng CPU · "
           f"lệch score max {dmax:.4f}")
    if "CUDAExecutionProvider" not in prov:
        return "WARN", msg + " — ORT không dùng GPU"
    if same < len(data) - 1 or dmax > 0.05:
        return "FAIL", msg + " — GPU khác CPU, nghi xung đột cuDNN giữa torch và ORT"
    return "PASS", msg


def check_5_tensorrt():
    try:
        import tensorrt as trt
    except ImportError:
        return "WARN", "tensorrt chưa cài — sẽ fallback ONNX Runtime GPU / PyTorch FP16 (cài ở P3)"
    except Exception as e:  # noqa: BLE001
        return "WARN", f"tensorrt import lỗi: {e!r} — fallback ONNX/PyTorch"
    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    fp16 = getattr(builder, "platform_has_fast_fp16", None)
    return "PASS", f"tensorrt {trt.__version__} · builder OK · fast FP16 = {fp16}"


def check_6_mss_dpi():
    if sys.platform != "win32":
        return "WARN", "Không phải Windows — bỏ qua DPI; chỉ Replay mode dùng được"
    import ctypes
    # Phải set DPI awareness TRƯỚC mọi thao tác lấy toạ độ (Mục 5.1.2)
    try:
        hr = ctypes.windll.shcore.SetProcessDpiAwareness(2)  # PROCESS_PER_MONITOR_DPI_AWARE
        dpi_set = (hr == 0)
        dpi_note = "SetProcessDpiAwareness(2) OK" if dpi_set else f"SetProcessDpiAwareness trả {hr:#x}"
    except Exception as e:  # noqa: BLE001
        dpi_set, dpi_note = False, f"SetProcessDpiAwareness lỗi: {e!r}"
    awareness = ctypes.c_int(-1)
    try:
        ctypes.windll.shcore.GetProcessDpiAwareness(None, ctypes.byref(awareness))
    except Exception:  # noqa: BLE001
        pass
    # Scale factor của màn hình chính
    try:
        scale = ctypes.windll.shcore.GetScaleFactorForDevice(0)  # DEVICE_PRIMARY → % (100, 125, 150...)
    except Exception:  # noqa: BLE001
        scale = None
    try:
        dpi = ctypes.windll.user32.GetDpiForSystem()
    except Exception:  # noqa: BLE001
        dpi = None

    import mss
    import numpy as np
    with mss.MSS() as sct:  # mss >= 10.2: mss.mss() đã deprecated
        mons = sct.monitors[1:]
        mon = sct.monitors[1]
        t0 = time.perf_counter()
        shot = sct.grab(mon)
        ms = (time.perf_counter() - t0) * 1000
        img = np.asarray(shot)
    mean = float(img[..., :3].mean())
    msg = (f"mss {getattr(mss, '__version__', '?')} · {len(mons)} màn hình · màn chính "
           f"{mon['width']}x{mon['height']} · grab {ms:.0f} ms · mean pixel {mean:.1f} · "
           f"{dpi_note} · awareness={awareness.value} · scale {scale}% · DPI {dpi}")
    if img.size == 0:
        return "FAIL", msg + " — ảnh rỗng"
    if mean < 1.0:
        return "WARN", msg + " — ảnh gần như đen hoàn toàn (xem Mục 11: windows-capture)"
    if not dpi_set and awareness.value != 2:
        return "WARN", msg + " — DPI awareness chưa đúng per-monitor, ROI có thể lệch"
    return "PASS", msg


def check_7_disk():
    usage = shutil.disk_usage(ROOT)
    free_gb = usage.free / 1024**3
    msg = f"Ổ chứa dự án ({ROOT.anchor}) còn trống {free_gb:.1f} GB / {usage.total / 1024**3:.0f} GB"
    if free_gb < 0.5:
        return "FAIL", msg + " — < 500MB: sẽ tạm ngừng ghi evidence"
    if free_gb < 2:
        return "WARN", msg + " — < 2GB"
    return "PASS", msg


CHECKS = {
    1: ("nvidia-smi / GPU", check_1_nvidia_smi, 60),
    2: ("PyTorch CUDA sm_120", check_2_torch, 180),
    3: ("PaddlePaddle GPU", check_3_paddle, 300),
    4: ("Torch + Paddle cùng process", check_4_torch_paddle_same_process, 300),
    5: ("TensorRT", check_5_tensorrt, 120),
    6: ("mss + DPI", check_6_mss_dpi, 60),
    7: ("Dung lượng ổ đĩa", check_7_disk, 30),
    # Mục bổ sung (ngoài 7 mục của Mục 8): kiểm tra Plan B vì Paddle có thể bị Windows chặn
    8: ("ONNX Runtime GPU (Plan B OCR)", check_8_onnxruntime_gpu, 120),
    9: ("Torch + ONNX Runtime cùng process", check_9_torch_ort_same_process, 300),
    10: ("RapidOCR recognition trên GPU", check_10_rapidocr_gpu, 180),
    11: ("OCR GPU trùng CPU (torch + ORT chung cuDNN)", check_11_ocr_gpu_equals_cpu, 300),
}
# DoD P0: các mục bắt buộc không được FAIL, tuỳ theo ocr.backend trong config.yaml.
# Người dùng đã chọn Plan B (2026-11-25) vì Smart App Control chặn Paddle → mục 3 thay bằng 8, 9, 10.
REQUIRED_BY_BACKEND = {"paddle": (1, 2, 3), "rapidocr": (1, 2, 8, 9, 10, 11)}


def _ocr_backend() -> str:
    try:
        import yaml
        cfg = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8")) or {}
        return (cfg.get("ocr") or {}).get("backend", "paddle")
    except Exception:  # noqa: BLE001
        return "paddle"


# ============================================================== chạy trong subprocess
def _run_single(num: int) -> None:
    """Chế độ con: chạy 1 check, in kết quả dạng JSON có tag ở dòng cuối."""
    _, fn, _ = CHECKS[num]
    try:
        status, msg = fn()
    except ModuleNotFoundError as e:
        status, msg = "FAIL", f"Thiếu module: {e.name}"
    except Exception as e:  # noqa: BLE001
        status, msg = "FAIL", f"{type(e).__name__}: {e}"
    sys.stdout.flush()
    print(RESULT_TAG + json.dumps({"status": status, "msg": msg}, ensure_ascii=False), flush=True)


def _run_in_subprocess(num: int, verbose: bool) -> tuple[str, str, float]:
    _, _, timeout = CHECKS[num]
    env = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONUTF8="1")
    t0 = time.perf_counter()
    try:
        p = subprocess.run([sys.executable, str(Path(__file__).resolve()), "--single", str(num)],
                           capture_output=True, text=True, encoding="utf-8", errors="replace",
                           timeout=timeout, env=env, cwd=ROOT)
    except subprocess.TimeoutExpired:
        return "FAIL", f"Quá thời gian {timeout}s (treo?)", time.perf_counter() - t0
    dt = time.perf_counter() - t0
    result = None
    for line in p.stdout.splitlines():
        if line.startswith(RESULT_TAG):
            result = json.loads(line[len(RESULT_TAG):])
    if verbose:
        extra = "\n".join(ln for ln in (p.stdout + p.stderr).splitlines() if not ln.startswith(RESULT_TAG))
        if extra.strip():
            print("    | " + extra.strip().replace("\n", "\n    | "))
    if result is None:
        tail = (p.stderr or p.stdout).strip().splitlines()[-3:]
        return "FAIL", (f"Tiến trình con chết với exit code {p.returncode} "
                        f"(crash native?) · {' | '.join(tail)}"), dt
    return result["status"], result["msg"], dt


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", type=int, nargs="+", choices=sorted(CHECKS))
    ap.add_argument("--single", type=int, choices=sorted(CHECKS), help=argparse.SUPPRESS)
    ap.add_argument("--verbose", "-v", action="store_true", help="in cả output của tiến trình con")
    ap.add_argument("--json", action="store_true", help="in thêm 1 dòng JSON tổng kết")
    args = ap.parse_args()

    if args.single:
        _run_single(args.single)
        return 0

    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")  # console Windows cp1252/cp1258
        except Exception:  # noqa: BLE001
            pass

    print(f"Python {sys.version.split()[0]} · {sys.executable}")
    use_color = sys.stdout.isatty() and not os.environ.get("NO_COLOR")
    if use_color and sys.platform == "win32":
        os.system("")  # bật xử lý ANSI escape trên console Windows cũ
    colors = ({"PASS": "\033[92m", "WARN": "\033[93m", "FAIL": "\033[91m", "SKIP": "\033[90m"} if use_color
              else {"PASS": "", "WARN": "", "FAIL": "", "SKIP": ""})
    reset = "\033[0m" if use_color else ""
    results = {}
    for num in (args.only or sorted(CHECKS)):
        title = CHECKS[num][0]
        status, msg, dt = _run_in_subprocess(num, args.verbose)
        results[num] = {"title": title, "status": status, "msg": msg, "seconds": round(dt, 1)}
        print(f"[{colors[status]}{status}{reset}] {num}. {title} ({dt:.1f}s)\n       {msg}")

    backend = _ocr_backend()
    required = REQUIRED_BY_BACKEND.get(backend, REQUIRED_BY_BACKEND["paddle"])
    req_fail = [n for n in required if results.get(n, {}).get("status") == "FAIL"]
    print()
    print(f"ocr.backend = {backend} → mục bắt buộc: {list(required)}")
    if req_fail:
        print(f"{colors['FAIL']}P0 DoD CHƯA ĐẠT{reset}: mục {req_fail} FAIL")
    elif all(n in results for n in required):
        print(f"{colors['PASS']}P0 DoD ĐẠT{reset}: mục {list(required)} không FAIL")
    else:
        print(f"P0 DoD: chưa chạy đủ mục bắt buộc {list(required)}")
    if 4 in results:
        st4 = results[4]["status"]
        print("Mục 4 → " + {"PASS": "Torch + Paddle chạy chung 1 process OK",
                             "SKIP": "chưa kết luận (Paddle không import được)"}.get(
            st4, "FAIL → T2 dùng process riêng (multiprocessing spawn)"))
    if args.json:
        print(json.dumps(results, ensure_ascii=False))
    return 1 if req_fail else 0


if __name__ == "__main__":
    sys.exit(main())
