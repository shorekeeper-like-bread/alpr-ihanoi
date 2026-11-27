"""export_engines.py — Xuất model .pt → .engine (TensorRT FP16) → fallback .onnx, rồi KIỂM TRA bản xuất (Mục 5.2).

Với mỗi model .pt có trong config (detector.vehicle_model / plate_model, cùng tên gốc):
  1. Thử TensorRT engine FP16 (cần gói `tensorrt`; chưa cài → bỏ qua, ghi rõ lý do).
  2. Thử ONNX (opset mặc định của ultralytics, FP16 nếu có GPU).
  3. Kiểm tra: chạy bản xuất trên cùng ảnh thử với bản .pt, so số box và độ lệch toạ độ.
Detector.resolve_model tự ưu tiên .engine → .onnx → .pt, nên file nào xuất OK sẽ được dùng ở lần chạy sau.
Xoá file .onnx/.engine để quay về PyTorch.

    .venv\\Scripts\\python.exe tools\\export_engines.py              # xuất + kiểm tra
    .venv\\Scripts\\python.exe tools\\export_engines.py --only onnx  # bỏ qua TensorRT
"""
from __future__ import annotations

import argparse
import shutil
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from modules.config import load_config  # noqa: E402
from modules.logging_setup import ensure_utf8_stdio  # noqa: E402


def test_image(imgsz: int) -> np.ndarray:
    """Ảnh thử có vật thể: dùng ảnh mẫu bus.jpg của ultralytics nếu có, không thì ảnh nhiễu."""
    try:
        from ultralytics.utils import ASSETS
        import cv2
        img = cv2.imread(str(ASSETS / "bus.jpg"))
        if img is not None:
            return img
    except Exception:  # noqa: BLE001
        pass
    return np.random.default_rng(0).integers(0, 255, (imgsz, imgsz, 3), dtype=np.uint8)


def compare(yolo_cls, ref_pt: Path, exported: Path, img, imgsz: int, device) -> str:
    a = yolo_cls(str(ref_pt), task="detect").predict(img, imgsz=imgsz, device=device, verbose=False, conf=0.25)[0]
    t0 = time.perf_counter()
    m = yolo_cls(str(exported), task="detect")
    b = m.predict(img, imgsz=imgsz, device=device, verbose=False, conf=0.25)[0]
    t = []
    for _ in range(10):
        t1 = time.perf_counter()
        m.predict(img, imgsz=imgsz, device=device, verbose=False, conf=0.25)
        t.append((time.perf_counter() - t1) * 1000)
    na, nb = len(a.boxes), len(b.boxes)
    msg = f"box: pt={na} · {exported.suffix}={nb} · {np.median(t):.1f} ms/ảnh (p50, 10 lần)"
    if na and nb == na:
        da = a.boxes.xyxy.cpu().numpy()
        db = b.boxes.xyxy.cpu().numpy()
        diff = max(float(np.abs(da[i] - db).sum(1).min()) for i in range(na))
        msg += f" · lệch toạ độ max {diff:.1f}px"
    return msg + f" · nạp+chạy đầu {(time.perf_counter() - t0):.1f}s"


def main() -> int:
    ensure_utf8_stdio()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", choices=["engine", "onnx"])
    ap.add_argument("--config", default=str(ROOT / "config.yaml"))
    ap.add_argument("--model", choices=["xe", "bien"], help="chỉ xuất 1 model")
    ap.add_argument("--fp32", action="store_true",
                    help="xuất ONNX FP32 (đo 26/11: model biển FP16 mất 3/18 lần đọc trên iHanoi, FP32 không chậm hơn)")
    a = ap.parse_args()
    cfg = load_config(a.config)
    from modules.yolo_env import YOLO
    import torch
    cuda = torch.cuda.is_available()
    device = 0 if cuda else "cpu"
    q16 = 16 if cuda and not a.fp32 else None              # ONNX FP16 trừ khi --fp32
    img = test_image(cfg.detector.imgsz)

    rc = 0
    # ONNX/TensorRT có shape CỐ ĐỊNH → mỗi tầng xuất đúng cỡ input của nó (xe: detector.vehicle_imgsz, biển: imgsz).
    for label, model_path, imgsz in (("xe", cfg.detector.vehicle_model, cfg.detector.vehicle_shape),
                                     ("bien", cfg.detector.plate_model, cfg.detector.imgsz)):
        if a.model and a.model != label:
            continue
        pt = (ROOT / model_path).with_suffix(".pt")
        if not pt.is_file():
            print(f"[{label}] bỏ qua: không có {pt.relative_to(ROOT)}")
            continue
        print(f"\n[{label}] {pt.relative_to(ROOT)} · imgsz {imgsz}")
        done = False
        if a.only in (None, "engine"):
            try:
                import tensorrt  # noqa: F401
                out = Path(YOLO(str(pt)).export(format="engine", quantize=16 if cuda else None, device=device, imgsz=imgsz, verbose=False))
                print(f"  TensorRT OK → {out.name} · {compare(YOLO, pt, out, img, imgsz, device)}")
                done = True
            except ImportError:
                print("  TensorRT: bỏ qua — chưa cài gói `tensorrt` (lớn ~1–2GB, cần hỏi người dùng trước khi cài)")
            except Exception as e:  # noqa: BLE001
                print(f"  TensorRT LỖI: {type(e).__name__}: {e}")
        if not done and a.only in (None, "onnx"):
            try:
                out = Path(YOLO(str(pt)).export(format="onnx", quantize=q16, device=device, imgsz=imgsz,
                                                simplify=False, verbose=False))  # simplify cần onnxslim (chưa cài)
                dst = pt.with_suffix(".onnx")
                if out != dst:
                    shutil.move(str(out), dst)
                print(f"  ONNX OK → {dst.name} · {compare(YOLO, pt, dst, img, imgsz, device)}")
                done = True
            except Exception as e:  # noqa: BLE001
                print(f"  ONNX LỖI: {type(e).__name__}: {e}")
        if not done:
            print("  → giữ PyTorch .pt (FP16 trên GPU)")
            rc = 1
    return rc


if __name__ == "__main__":
    sys.exit(main())
