"""plate_crnn.py — Bộ đọc DÒNG CHỮ biển số VN tự train (CRNN: CNN + BiLSTM + CTC), chạy ONNX Runtime.

Vì sao (đo 26/11, tools/eval_ocr.py trên 400 crop biển thật có nhãn của Kaggle topkek69): rapidocr (PP-OCRv6 chữ
chung) chỉ đúng 71.6% trong các lần đọc ra chuỗi ĐÚNG ĐỊNH DẠNG biển — lỗi chủ yếu MẤT KÝ TỰ và nhầm 6→5, 9→5, D→0.
Model này chỉ học 36 ký tự biển (0-9, A-Z) trên dòng chữ biển VN (cả ảnh nhỏ/mờ/nén như camera iHanoi).

- Đầu vào: 1 DÒNG chữ (biển 1 dòng = cả crop; biển 2 dòng = từng nửa, PlateReader đã cắt) → xám, cao 32, giữ tỉ lệ,
  rộng tối đa 160 (độn phải bằng màu trung vị) → [-1, 1].
- Đầu ra: CTC 40 bước x 37 lớp (0 = blank). Giải mã tham lam; độ tin cậy = TÍCH xác suất các ký tự đã ra (thận trọng:
  1 ký tự mơ hồ là đủ kéo xuống) — PlateReader chọn ứng viên hợp lệ có conf cao nhất.
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

CHARS = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"
H, W = 32, 160


def preprocess(img: np.ndarray, h: int = H, w: int = W) -> np.ndarray:
    """BGR/xám → float32 (1, h, w) trong [-1, 1]."""
    g = img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    ih, iw = g.shape[:2]
    nw = max(4, min(w, round(iw * h / max(1, ih))))
    r = cv2.resize(g, (nw, h), interpolation=cv2.INTER_AREA if ih > h else cv2.INTER_CUBIC)
    out = np.full((h, w), float(np.median(r)), np.float32)
    out[:, :nw] = r
    return ((out / 255.0 - 0.5) / 0.5)[None]


def encode(text: str) -> list[int]:
    return [CHARS.index(c) + 1 for c in text if c in CHARS]


def greedy_decode(probs: np.ndarray) -> tuple[str, float]:
    """probs (T, C) softmax → (chuỗi, tích xác suất các ký tự đã ra)."""
    idx = probs.argmax(1)
    out, conf, prev = [], 1.0, 0
    for t, k in enumerate(idx):
        if k != 0 and k != prev:
            out.append(CHARS[k - 1])
            conf *= float(probs[t, k])
        prev = k
    return "".join(out), (conf if out else 0.0)


def build_model(n_classes: int = len(CHARS) + 1):
    """Mạng CRNN nhỏ (~2M tham số). Chỉ cần torch lúc TRAIN; lúc chạy dùng file .onnx."""
    import torch.nn as nn

    def cbr(i, o, k=3, p=1):
        return [nn.Conv2d(i, o, k, padding=p, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True)]

    class CRNN(nn.Module):
        def __init__(self):
            super().__init__()
            self.cnn = nn.Sequential(
                *cbr(1, 32), nn.MaxPool2d(2, 2),                    # 16 x 80
                *cbr(32, 64), nn.MaxPool2d(2, 2),                   # 8 x 40
                *cbr(64, 128), *cbr(128, 128), nn.MaxPool2d((2, 1), (2, 1)),   # 4 x 40
                *cbr(128, 256), *cbr(256, 256), nn.MaxPool2d((2, 1), (2, 1)),  # 2 x 40
                *cbr(256, 256, k=(2, 1), p=0),                      # 1 x 40
                nn.Dropout2d(0.1))
            self.rnn = nn.LSTM(256, 128, num_layers=2, bidirectional=True, batch_first=True, dropout=0.1)
            self.fc = nn.Linear(256, n_classes)

        def forward(self, x):                                       # x: (B, 1, 32, 160)
            f = self.cnn(x).squeeze(2).permute(0, 2, 1)             # (B, 40, 256)
            y, _ = self.rnn(f)
            return self.fc(y)                                       # (B, 40, C) logits

    return CRNN()


class CrnnRecognizer:
    """Chạy file .onnx (xuất bởi tools/train_plate_ocr.py). recognize(list ảnh dòng) → [(chuỗi, conf)]."""

    def __init__(self, model_path: str | Path, use_cuda: bool = True, batch: int = 64):
        from modules.gpu_env import prepare_gpu
        prepare_gpu()
        import onnxruntime as ort
        prov = (["CUDAExecutionProvider"] if use_cuda else []) + ["CPUExecutionProvider"]
        self.sess = ort.InferenceSession(str(model_path), providers=prov)
        self.inp = self.sess.get_inputs()[0].name
        self.batch = batch
        self.providers = self.sess.get_providers()
        self.recognize([np.full((32, 100, 3), 200, np.uint8)] * 2)          # warm-up

    def recognize(self, imgs: list[np.ndarray]) -> list[tuple[str, float]]:
        out: list[tuple[str, float]] = []
        for s in range(0, len(imgs), self.batch):
            x = np.stack([preprocess(im) for im in imgs[s:s + self.batch]]).astype(np.float32)
            logits = self.sess.run(None, {self.inp: x})[0]                 # (B, T, C)
            e = np.exp(logits - logits.max(-1, keepdims=True))
            probs = e / e.sum(-1, keepdims=True)
            out += [greedy_decode(p) for p in probs]
        return out
