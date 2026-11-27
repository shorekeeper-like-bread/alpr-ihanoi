"""viewer.py — Cửa sổ XEM TRỰC TIẾP kết quả YOLO của pipeline đang chạy (main.py --view).

T1 (DetectorWorker) gọi `on_detections(frame, det)` sau mỗi khung → chỉ giữ THAM CHIẾU tới khung MỚI NHẤT trong RAM
(khung trước bị thay ngay, không hàng đợi). Thread chính gọi `pump(ms)` thay cho time.sleep: vẽ khung xe/biển rồi
cv2.imshow + cv2.waitKey (cửa sổ OpenCV phải được tạo và bơm sự kiện trong CÙNG một thread).
Không ghi ảnh nào xuống đĩa, không vẽ/không log chuỗi biển số (OCR chạy ở T2, cửa sổ chỉ có khung phát hiện).
Nhấn q / Esc hoặc bấm X → đóng cửa sổ, hệ thống VẪN chạy (Ctrl+C trong terminal mới dừng hệ thống).
"""
from __future__ import annotations

import logging
import sys
import threading
import time

import cv2
import numpy as np

log = logging.getLogger(__name__)

VIEW_TITLE = "ALPR - YOLO nhan dien (q: dong cua so)"
COLORS = {"car": (0, 200, 255), "motorcycle": (0, 255, 0), "bus": (255, 128, 0), "truck": (255, 0, 255),
          "rider": (255, 255, 0)}     # BGR: vàng cam · xanh lá · xanh dương · tím · xanh ngọc (khác hẳn xe máy)
PLATE_COLOR = (0, 0, 255)


def fold_ascii(s: str) -> str:
    """cv2.putText không vẽ được chữ có dấu → bỏ dấu."""
    from modules.phone_rotator import fold
    return fold(s).upper() if s else ""


def draw(img: np.ndarray, det, backend: str, plate_ok: bool, fps: float, cam_name: str = "",
         extra: list[str] | None = None) -> np.ndarray:
    """Vẽ khung xe (màu theo loại, nhãn #track loại conf) + khung biển (đỏ) + dòng trạng thái. Trả về ảnh mới."""
    out = img.copy()
    for v in det.vehicles:
        c = COLORS.get(v.cls_name, (200, 200, 200))
        x1, y1, x2, y2 = v.box
        cv2.rectangle(out, (x1, y1), (x2, y2), c, 2)
        label = f"#{v.track_id if v.track_id is not None else '-'} {v.cls_name} {v.conf:.2f}"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        cv2.rectangle(out, (x1, max(0, y1 - th - 6)), (x1 + tw + 4, y1), c, -1)
        cv2.putText(out, label, (x1 + 2, y1 - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)
        for p in v.plates:
            cv2.rectangle(out, tuple(p.box[:2]), tuple(p.box[2:]), PLATE_COLOR, 2)
    n_plates = sum(len(v.plates) for v in det.vehicles)
    hud = [f"camera: {fold_ascii(cam_name)}",
           f"{len(det.vehicles)} xe | {n_plates} bien | det {det.det_ms:.0f} ms | {fps:.1f} khung/s | {backend}",
           "bien so: " + ("co model" if plate_ok else "CHUA CO MODEL (chi phat hien xe)")]
    if not det.tracking_reliable:
        hud.append(f"tracking kem tin cay: cach frame truoc {det.gap_s:.1f}s")
    hud += extra or []
    for i, t in enumerate(hud):
        y = 22 + 22 * i
        cv2.putText(out, t, (8, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(out, t, (8, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
    return out


def screen_size() -> tuple[int, int]:
    if sys.platform == "win32":
        try:
            import ctypes
            u = ctypes.windll.user32
            return int(u.GetSystemMetrics(0)), int(u.GetSystemMetrics(1))
        except Exception:  # noqa: BLE001
            pass
    return 1920, 1080


def fit_scale(w: int, h: int, sw: int, sh: int, frac_w: float = 0.6, frac_h: float = 0.8) -> float:
    """Tỉ lệ thu nhỏ để khung w x h vừa frac_w x frac_h màn hình (không phóng to)."""
    if w <= 0 or h <= 0:
        return 1.0
    return max(0.2, min(1.0, frac_w * sw / w, frac_h * sh / h))


class FrameViewer:
    def __init__(self, names: dict[str, str] | None = None, backend: str = "", plate_ok: bool = True,
                 pos: tuple[int, int] = (600, 40), stale_s: float = 3.0):
        self.names = names or {}
        self.backend, self.plate_ok, self.pos, self.stale_s = backend, plate_ok, pos, stale_s
        self._lock = threading.Lock()
        self._latest = None                 # (image, det, camera_id, t) — chỉ khung mới nhất
        self._seq = 0
        self._shown_seq = 0
        self._fps = 0.0
        self._last_t = 0.0
        self._created = False
        self.closed = False
        self.shown = 0
        try:                                    # không DPI-aware → Windows phóng ảnh 150% (mờ, quá to): xem 1:1
            from modules.capture import set_dpi_awareness
            set_dpi_awareness()
        except Exception:  # noqa: BLE001
            pass

    # ---- gọi từ T1
    def on_detections(self, frame, det) -> None:
        if self.closed:
            return
        now = time.monotonic()
        with self._lock:
            if self._last_t:
                self._fps = 0.8 * self._fps + 0.2 / max(1e-3, now - self._last_t)
            self._last_t = now
            self._latest = (frame.image, det, frame.camera_id, now)
            self._seq += 1

    # ---- gọi từ thread chính
    def pump(self, wait_ms: int = 100) -> None:
        """Hiện khung mới (nếu có) rồi chờ sự kiện cửa sổ tối đa wait_ms — dùng THAY cho time.sleep."""
        if self.closed:
            time.sleep(wait_ms / 1000)
            return
        with self._lock:
            latest, seq, fps = self._latest, self._seq, self._fps
        if latest is not None and (seq != self._shown_seq or time.monotonic() - latest[3] > self.stale_s):
            self._shown_seq = seq
            try:
                self._show(latest, fps)
            except cv2.error as e:              # không có màn hình / OpenCV không có GUI → tắt cửa sổ, hệ thống vẫn chạy
                log.warning("Không mở được cửa sổ xem (%s) — tắt --view, hệ thống vẫn chạy", e)
                self.closed = True
                return
        k = cv2.waitKey(max(1, wait_ms)) & 0xFF
        if self._created and (k in (ord("q"), 27) or self._window_gone()):
            self.close()
            log.info("Đã đóng cửa sổ xem YOLO — hệ thống vẫn chạy (Ctrl+C trong terminal để dừng)")

    def _show(self, latest, fps: float) -> None:
        img, det, cam, t = latest
        age = time.monotonic() - t
        extra = [f"cho camera moi... (khung cuoi cach {age:.0f}s)"] if age > self.stale_s else []
        view = draw(img, det, self.backend, self.plate_ok, fps if age <= self.stale_s else 0.0,
                    self.names.get(cam, cam), extra)
        h, w = view.shape[:2]
        s = fit_scale(w, h, *screen_size())
        if s < 1.0:
            view = cv2.resize(view, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
        first = not self._created
        if first:
            cv2.namedWindow(VIEW_TITLE, cv2.WINDOW_AUTOSIZE)
            cv2.moveWindow(VIEW_TITLE, *self.pos)
            self._created = True
            log.info("Cửa sổ xem YOLO: '%s' (q / Esc để đóng cửa sổ)", VIEW_TITLE)
        cv2.imshow(VIEW_TITLE, view)
        self.shown += 1
        if first:
            self._bring_to_front()

    @staticmethod
    def _bring_to_front() -> None:
        """Mở từ terminal thì cửa sổ OpenCV hay nằm SAU cửa sổ khác → đẩy lên trên 1 lần (không giữ luôn trên cùng)."""
        prop = getattr(cv2, "WND_PROP_TOPMOST", None)
        if prop is None:
            return
        try:
            cv2.setWindowProperty(VIEW_TITLE, prop, 1)
            cv2.setWindowProperty(VIEW_TITLE, prop, 0)
        except cv2.error:
            pass

    def _window_gone(self) -> bool:
        try:
            return cv2.getWindowProperty(VIEW_TITLE, cv2.WND_PROP_VISIBLE) < 1
        except cv2.error:
            return True

    def close(self) -> None:
        self.closed = True
        with self._lock:
            self._latest = None
        if self._created:
            try:
                cv2.destroyWindow(VIEW_TITLE)
                cv2.waitKey(1)
            except cv2.error:
                pass
            self._created = False
