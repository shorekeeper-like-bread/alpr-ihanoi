"""main.py — Chạy toàn bộ hệ thống ALPR (P6, Mục 4.1).

Luồng: T0 capture → frame_q(4, bỏ frame cũ nhất) → T1 detect+track → crop_q(64) → T2 enhance+OCR → read_q →
T3 aggregate/vote/match → alert_q → T4 alert I/O (evidence, CSV, âm thanh, popup, Discord) · T5 janitor.
Thread chính: khởi tạo, giám sát (tự khởi động lại thread crash, tối đa 3 lần/phút — quá thì dừng hệ thống),
log metrics mỗi 30s, Ctrl+C → thoát sạch ≤ 5s.

    .venv\\Scripts\\python.exe main.py                                   # theo config.yaml (vd source.type: phone)
    .venv\\Scripts\\python.exe main.py --replay data\\samples --duration 120 --no-sound --no-popup
    .venv\\Scripts\\python.exe main.py --view                            # + cửa sổ xem khung YOLO (xe/biển) trực tiếp
Bí mật (Discord/Telegram) chỉ đọc từ biến môi trường — xem README.
"""
from __future__ import annotations

import argparse
import logging
import os
import queue
import sys
import threading
import time
from collections import deque
from pathlib import Path
from typing import Callable

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

log = logging.getLogger("main")

QUEUE_SIZES = {"frame": 4, "crop": 64, "read": 256, "alert": 256}
MAX_RESTARTS_PER_MIN = 3


# ====================================================================== supervisor
class Supervisor:
    """Chạy các thread worker; worker crash (exception thoát khỏi run) → log traceback + khởi động lại,
    tối đa MAX_RESTARTS_PER_MIN lần/phút cho mỗi thread, quá thì đặt stop_event và báo lỗi (fatal)."""

    def __init__(self, stop_event: threading.Event, max_per_min: int = MAX_RESTARTS_PER_MIN,
                 clock: Callable[[], float] = time.monotonic):
        self.stop_event, self.max_per_min, self.clock = stop_event, max_per_min, clock
        self.specs: dict[str, Callable[[], None]] = {}
        self.threads: dict[str, threading.Thread] = {}
        self.state: dict[str, str] = {}
        self.restart_times: dict[str, deque] = {}
        self.restarts_total = 0
        self.fatal: str | None = None

    def add(self, name: str, target: Callable[[], None]) -> None:
        self.specs[name] = target

    def _runner(self, name: str) -> None:
        try:
            self.specs[name]()
            self.state[name] = "done"
        except BaseException:  # noqa: BLE001
            self.state[name] = "crashed"
            log.exception("Thread %s CRASH", name)

    def _start(self, name: str) -> None:
        self.state[name] = "running"
        t = threading.Thread(target=self._runner, args=(name,), name=name, daemon=True)
        self.threads[name] = t
        t.start()

    def start_all(self, exclude: tuple = ()) -> None:
        for name in self.specs:
            if name not in exclude:
                self._start(name)

    def start_one(self, name: str) -> None:
        self._start(name)

    def check(self) -> bool:
        """Gọi định kỳ từ thread chính. False = hệ thống phải dừng (fatal)."""
        for name, st in list(self.state.items()):
            if st != "crashed" or self.stop_event.is_set():
                continue
            now = self.clock()
            times = self.restart_times.setdefault(name, deque())
            while times and now - times[0] > 60:
                times.popleft()
            if len(times) >= self.max_per_min:
                self.fatal = f"thread {name} crash quá {self.max_per_min} lần/phút"
                log.critical("DỪNG HỆ THỐNG: %s", self.fatal)
                self.stop_event.set()
                return False
            times.append(now)
            self.restarts_total += 1
            log.warning("Khởi động lại thread %s (lần %d trong 60s)", name, len(times))
            self._start(name)
        return self.fatal is None

    def alive(self, name: str) -> bool:
        t = self.threads.get(name)
        return t is not None and t.is_alive()

    def join_all(self, deadline: float) -> list[str]:
        stuck = []
        for name, t in self.threads.items():
            t.join(max(0.0, deadline - time.monotonic()))
            if t.is_alive():
                stuck.append(name)
        return stuck


# ====================================================================== pipeline
def camera_meta(cfg, root: Path, source=None) -> dict:
    meta = {}
    for c in cfg.source.cameras:
        meta[c.id] = {"name": c.name, "location": c.location, "lat": c.lat, "lon": c.lon}
    if cfg.source.type == "phone":
        rot = getattr(source, "rotator", None)       # dùng lại danh sách của bộ xoay (khỏi đọc catalog + log 2 lần)
        if rot is not None and getattr(rot, "cameras", None):
            cams = rot.cameras
        else:
            from modules.phone_rotator import rotation_cameras
            cams = rotation_cameras(cfg.phone_rotation, root)
        for c in cams:
            meta[c.id] = {"name": c.name, "location": c.location, "lat": c.lat, "lon": c.lon}
    return meta


class Pipeline:
    def __init__(self, cfg, root: str | Path = ROOT, source=None, detector=None, ocr_backend=None, notifier=None,
                 sound: bool = True, popup: bool | None = None, console: bool = True, start_janitor: bool = True,
                 view: bool = False):
        from modules.aggregator import Aggregator, AggregatorWorker, WatchlistManager
        from modules.alerter import Alerter, AlerterWorker, StorageGuard
        from modules.capture import CaptureWorker, ChangeDetector, put_drop_oldest
        from modules.detector import Detector, DetectorWorker
        from modules.enhancer import Enhancer
        from modules.notifier_discord import DiscordNotifier
        from modules.ocr_engine import OcrWorker, PlateReader, create_backend
        from modules.sources import create_source
        from modules.storage import Janitor, JanitorWorker

        self.cfg, self.root = cfg, Path(root)
        self.stop_event = threading.Event()
        self.queues = {k: queue.Queue(maxsize=v) for k, v in QUEUE_SIZES.items()}
        q = self.queues

        # ---- T0
        self.source = source if source is not None else create_source(cfg.source, cfg, self.root)
        masks = {c.id: list(c.ignore_masks) for c in cfg.source.cameras}
        default = list(cfg.source.cameras[0].ignore_masks) if cfg.source.type == "phone" and cfg.source.cameras else []
        self.capture = CaptureWorker(self.source, q["frame"], self.stop_event, cfg.source.capture_fps,
                                     ChangeDetector(cfg.source.change_threshold, cfg.source.force_every_s, masks,
                                                    default_masks=default))
        # ---- T1
        self.detector = detector if detector is not None else Detector(cfg.detector, cfg.gpu, self.root)
        # warm-up chạy TRONG thread T1 (DetectorWorker.run) — cache cuDNN của PyTorch là theo thread
        self._train_last: dict[str, float] = {}
        self.cam_meta = camera_meta(cfg, self.root, self.source)
        self.viewer = None
        if view:                                     # --view: cửa sổ xem khung YOLO (chỉ hiển thị, không ghi đĩa)
            from modules.viewer import FrameViewer
            self.viewer = FrameViewer({k: m.get("name") or k for k, m in self.cam_meta.items()},
                                      getattr(self.detector, "vehicle_backend", ""),
                                      getattr(self.detector, "plate_path", None) is not None)
        callbacks = []
        if cfg.debug.save_train_frames:
            callbacks.append(self._save_train_frame)
        if self.viewer is not None:
            callbacks.append(self.viewer.on_detections)
        self.det_worker = DetectorWorker(self.detector, q["frame"], q["crop"], self.stop_event,
                                         on_detections=self._fan_out(callbacks))
        # ---- T2
        e = cfg.enhancer
        backend = ocr_backend if ocr_backend is not None else create_backend(cfg.ocr)
        self.reader = PlateReader(backend, Enhancer(e.upscale, e.variants, e.superres.enabled,
                                                    self.root / e.superres.model),
                                  cfg.detector.min_plate_h_px, cfg.ocr.two_line_aspect_max,
                                  min_two_line_h_px=cfg.ocr.min_two_line_h_px)
        self.ocr_worker = OcrWorker(self.reader, q["crop"], q["read"], self.stop_event, cfg.ocr.batch_size,
                                    fusion=cfg.ocr.fusion)
        # ---- T3
        self.watchlist = WatchlistManager(self.root / cfg.watchlist.path, cfg.watchlist.fuzzy_threshold,
                                          cfg.watchlist.reload_every_s)
        if not self.watchlist.watchlist.plates:
            log.warning("Watchlist RỖNG (%s) — hệ thống chạy nhưng sẽ không báo động gì", cfg.watchlist.path)

        def emit(ev):
            try:
                q["alert"].put(ev, timeout=5)          # cảnh báo không được bỏ — chờ T4 tối đa 5s
            except queue.Full:
                log.error("alert_q đầy — buộc bỏ cảnh báo cũ nhất")
                put_drop_oldest(q["alert"], ev)
        self.agg = Aggregator(self.watchlist, emit, cfg.aggregator.track_timeout_s, cfg.aggregator.max_reads_per_track,
                              cfg.aggregator.max_active_tracks, cfg.watchlist.suspect_min_hits, cfg.alert.cooldown_s,
                              on_unmatched=self._save_debug_crop if cfg.debug.save_unmatched_crops else None)
        self.agg_worker = AggregatorWorker(self.agg, q["read"], q["alert"], self.stop_event)
        # ---- T4
        self.notifier = notifier if notifier is not None else DiscordNotifier(
            cfg.alert.discord, self.root / cfg.alert.discord.outbox_dir)
        self.alerter = Alerter(cfg, self.root, self.cam_meta, self.notifier, StorageGuard(self.root),
                               sound=sound, popup=popup, console=console)
        self.alert_worker = AlerterWorker(self.alerter, q["alert"], self.stop_event,
                                          cfg.alert.discord.flush_every_s)
        # ---- T5
        self.janitor = Janitor(self.root / cfg.storage.evidence_dir, self.root / cfg.alert.discord.outbox_dir,
                               cfg.storage.retention_days, cfg.storage.max_evidence_gb, self.root / "debug_crops")
        self.janitor_worker = JanitorWorker(self.janitor, self.stop_event, cfg.storage.janitor_interval_s)

        self.supervisor = Supervisor(self.stop_event)
        for name, target in (("T0-capture", self.capture.run), ("T1-detect", self.det_worker.run),
                             ("T2-ocr", self.ocr_worker.run), ("T3-aggregate", self.agg_worker.run),
                             ("T4-alert", self.alert_worker.run)):
            self.supervisor.add(name, target)
        if start_janitor:
            self.supervisor.add("T5-janitor", self.janitor_worker.run)
        from modules.metrics import Metrics
        self.metrics = Metrics(self)
        self.train_frames_saved = 0
        if cfg.debug.save_train_frames:
            log.warning("debug.save_train_frames ĐANG BẬT: frame camera được lưu vào debug_crops/train/images/ mỗi "
                        "%.0fs/camera (dữ liệu cá nhân — Luật 91/2025; janitor tự xoá sau 24h/500MB). Chỉ bật khi thu "
                        "dữ liệu train YOLO.", cfg.debug.train_frames_every_s)
        if cfg.debug.save_unmatched_crops:
            log.warning("debug.save_unmatched_crops ĐANG BẬT: crop biển KHÔNG khớp được lưu vào debug_crops/ "
                        "(dữ liệu cá nhân — Luật 91/2025; tự xoá sau 24h/500MB). Chỉ bật khi thu dữ liệu train.")

    @staticmethod
    def _fan_out(callbacks: list) -> Callable | None:
        """Gộp nhiều callback on_detections của T1 thành một (None nếu không có)."""
        if not callbacks:
            return None
        if len(callbacks) == 1:
            return callbacks[0]

        def both(frame, det):
            for cb in callbacks:
                cb(frame, det)
        return both

    def _save_train_frame(self, frame, det) -> None:
        """debug.save_train_frames: lưu frame (đã qua change detection) mỗi train_frames_every_s / camera vào
        debug_crops/train/images/ để gán nhãn + fine-tune YOLO (tools/pseudo_label.py, tools/train_yolo.py)."""
        now = time.time()
        if now - self._train_last.get(frame.camera_id, 0.0) < self.cfg.debug.train_frames_every_s:
            return
        self._train_last[frame.camera_id] = now
        import cv2
        d = self.root / "debug_crops" / "train" / "images"
        d.mkdir(parents=True, exist_ok=True)
        name = (f"{frame.camera_id}_{time.strftime('%Y%m%d_%H%M%S', time.localtime(frame.timestamp))}"
                f"_{int(frame.timestamp * 1000) % 1000:03d}.jpg")
        try:
            ok, buf = cv2.imencode(".jpg", frame.image, [cv2.IMWRITE_JPEG_QUALITY, 92])
            if ok:
                (d / name).write_bytes(buf.tobytes())
                self.train_frames_saved += 1
        except OSError:
            log.exception("Không lưu được frame train")

    def _save_debug_crop(self, buf) -> None:
        if not buf.best or not buf.best.get("crop_jpeg"):
            return
        d = self.root / "debug_crops" / time.strftime("%Y-%m-%d")
        d.mkdir(parents=True, exist_ok=True)
        (d / f"{time.strftime('%H%M%S')}_{int(time.time() * 1000) % 1000:03d}_{buf.camera_id}.jpg").write_bytes(
            buf.best["crop_jpeg"])

    # ------------------------------------------------------------------ vòng đời
    def start(self, ready_timeout_s: float = 120.0) -> None:
        """Khởi động T1..T5 trước, chờ T1 warm-up xong (trong chính thread T1) rồi mới cho T0 chụp — để frame đầu
        tiên không phải chờ warm-up (A4: frame → ALERT ≤ 1.5s)."""
        self.supervisor.start_all(exclude=("T0-capture",))
        if not self.det_worker.ready.wait(ready_timeout_s):
            log.warning("T1 chưa warm-up xong sau %.0fs — vẫn bắt đầu chụp", ready_timeout_s)
        self.supervisor.start_one("T0-capture")

    def finished(self) -> bool:
        """Nguồn hữu hạn (replay) đã chạy hết và T4 đã xử lý xong sentinel."""
        return self.supervisor.state.get("T4-alert") == "done"

    def stop(self, timeout_s: float = 5.0) -> float:
        t0 = time.monotonic()
        self.stop_event.set()
        deadline = t0 + timeout_s - 0.3
        for qq in self.queues.values():              # đánh thức các get() đang chờ
            try:
                qq.put_nowait(None)
            except queue.Full:
                pass
        stuck = self.supervisor.join_all(deadline)
        try:
            closer = threading.Thread(target=self.source.close, daemon=True)
            closer.start()
            closer.join(max(0.1, deadline - time.monotonic()))
        except Exception:  # noqa: BLE001
            pass
        dt = time.monotonic() - t0
        if stuck:
            log.warning("Thread chưa dừng kịp sau %.1fs: %s (daemon — sẽ bị huỷ khi thoát)", dt, stuck)
        log.info("Đã dừng trong %.2fs", dt)
        return dt

    def health_check(self) -> None:
        """Nguồn điện thoại: 15 phút không mở được camera nào (app bị đăng xuất, rút cáp, điện thoại khoá...) →
        ERROR rõ ràng, nhắc lại mỗi 15 phút — tránh hệ thống 'chạy' nhưng thực ra không theo dõi gì."""
        rot = getattr(self.source, "rotator", None)
        if rot is None:
            return
        now = time.monotonic()
        if not hasattr(self, "_health"):
            self._health = {"opened": rot.stats.opened, "t": now, "warned": 0.0}
        h = self._health
        Pipeline._battery_check(self, rot, now)
        if rot.stats.opened != h["opened"]:
            h["opened"], h["t"] = rot.stats.opened, now
            return
        if now - h["t"] >= 900 and now - h["warned"] >= 900:
            h["warned"] = now
            log.error("15 PHÚT KHÔNG MỞ ĐƯỢC CAMERA NÀO — hệ thống KHÔNG đang theo dõi. Kiểm tra: điện thoại còn cắm, "
                      "mở khoá, app iHanoi còn đăng nhập. Lỗi cuối: %s", rot.stats.last_error or "—")

    def _battery_check(self, rot, now: float) -> None:
        """Mỗi 10 phút đọc pin điện thoại. Đo thật 26/11: cắm cổng USB của PC, màn hình sáng + app chạy liên tục → pin
        vẫn TỤT ~5%/giờ (55% → 24% sau 6 giờ) → báo sớm để người dùng đổi sang củ sạc / hub USB có nguồn."""
        bat = getattr(getattr(rot, "dev", None), "battery", None)
        if bat is None or now - getattr(self, "_bat_t", -1e9) < 600:
            return
        self._bat_t = now
        try:
            r = bat()
        except Exception:  # noqa: BLE001
            return
        if not r:
            return
        level, plugged = r
        prev = getattr(self, "_bat_prev", None)
        self._bat_prev = level
        if level <= 15 or (level <= 30 and prev is not None and level < prev):
            log.warning("Pin điện thoại %d%% (%s) và đang giảm — sạc qua cổng USB máy tính không đủ khi chạy 24/24: "
                        "dùng củ sạc hoặc hub USB có nguồn riêng, nếu không điện thoại sẽ tắt và hệ thống ngừng theo dõi.",
                        level, "đang cắm" if plugged else "KHÔNG cắm sạc")

    def run(self, duration_s: float | None = None, metrics_every_s: float = 30.0) -> int:
        self.start()
        keep_pc_awake(True)
        t_end = None if not duration_s else time.monotonic() + duration_s
        next_metrics = time.monotonic() + metrics_every_s
        next_health = time.monotonic() + 60
        rc = 0
        try:
            while not self.stop_event.is_set():
                if self.viewer is not None and not self.viewer.closed:
                    self.viewer.pump(100)             # --view: vẽ khung mới + cv2.waitKey thay cho sleep
                else:
                    time.sleep(0.25)                  # time.sleep cho phép Ctrl+C trên Windows
                if not self.supervisor.check():
                    rc = 1
                    break
                if time.monotonic() >= next_health:
                    next_health += 60
                    self.health_check()
                if self.stop_event.is_set():          # Ctrl+C / tín hiệu: T4 cũng thoát → đừng báo nhầm "hết dữ liệu"
                    break
                if self.finished():
                    log.info("Nguồn đã hết dữ liệu và mọi cảnh báo đã xử lý xong")
                    break
                if time.monotonic() >= next_metrics:
                    next_metrics += metrics_every_s
                    self.metrics.log_line()
                if t_end and time.monotonic() >= t_end:
                    break
        except KeyboardInterrupt:
            log.info("Ctrl+C — đang dừng...")
        finally:
            if self.viewer is not None:
                self.viewer.close()
            self.metrics.log_line()
            self.stop()
            keep_pc_awake(False)
        return rc


def keep_pc_awake(on: bool) -> None:
    """Không cho Windows tự NGỦ khi hệ thống đang chạy (màn hình vẫn tắt bình thường). Không đổi cài đặt nào:
    Windows tự huỷ yêu cầu khi tiến trình thoát (như trình phát video)."""
    if sys.platform != "win32":
        return
    try:
        import ctypes
        ES_CONTINUOUS, ES_SYSTEM_REQUIRED = 0x80000000, 0x00000001
        ctypes.windll.kernel32.SetThreadExecutionState(ES_CONTINUOUS | (ES_SYSTEM_REQUIRED if on else 0))
    except Exception:  # noqa: BLE001
        pass


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=str(ROOT / "config.yaml"))
    ap.add_argument("--replay", help="thư mục ảnh/video thay cho nguồn trong config (test)")
    ap.add_argument("--replay-refresh", type=float, help="giây mỗi ảnh replay (mặc định source.replay_refresh_s)")
    ap.add_argument("--duration", type=float, default=0, help="tự dừng sau N giây (0 = chạy mãi)")
    ap.add_argument("--no-sound", action="store_true")
    ap.add_argument("--no-popup", action="store_true")
    ap.add_argument("--metrics-every", type=float, default=30.0)
    ap.add_argument("--view", action="store_true",
                    help="mở cửa sổ xem trực tiếp khung YOLO (xe + biển) trên khung đang xử lý — chỉ hiển thị, không ghi đĩa")
    ap.add_argument("--collect-train", action="store_true",
                    help="bật debug.save_train_frames: lưu frame vào debug_crops/train/images để train YOLO (24h/500MB)")
    a = ap.parse_args()

    from modules.alerter import StorageGuard
    from modules.config import load_config_or_exit
    from modules.logging_setup import setup_logging
    # Test đặt ALPR_ROOT = thư mục tạm: janitor xoá file cũ trong evidences/, debug_crops/ của root, không được đụng bản thật
    root = Path(os.environ.get("ALPR_ROOT") or ROOT)
    setup_logging(root / "logs")
    cfg = load_config_or_exit(a.config)
    if a.collect_train:
        cfg.debug = cfg.debug.model_copy(update={"save_train_frames": True})
    log.info("ALPR khởi động · nguồn %s · OCR %s · watchlist %s", "replay" if a.replay else cfg.source.type,
             cfg.ocr.backend, cfg.watchlist.path)
    g = StorageGuard(root)
    log.info("Ổ đĩa trống %.1f GB", g.free() / 1024**3)
    g.can_write()
    source = None
    if a.replay:
        from modules.sources.replay_source import ReplaySource
        cams = cfg.source.cameras if len(cfg.source.cameras) == 1 and cfg.source.type != "phone" else None
        source = ReplaySource(a.replay, a.replay_refresh or cfg.source.replay_refresh_s, cameras=cams,
                              crop_rois=cfg.source.replay_crop_rois, loop=cfg.source.replay_loop)
    p = Pipeline(cfg, root, source=source, sound=not a.no_sound, popup=False if a.no_popup else None, view=a.view)
    install_signal_handlers(p.stop_event)
    rc = p.run(a.duration or None, a.metrics_every)
    if p.supervisor.fatal:
        log.critical("Thoát do lỗi: %s", p.supervisor.fatal)
    return rc


def install_signal_handlers(stop_event: threading.Event) -> None:
    """Ctrl+C (SIGINT), Ctrl+Break / đóng console (SIGBREAK, Windows) → dừng êm: đặt stop_event, Pipeline.run thoát
    vòng lặp và gọi stop() (≤ 5s, A7)."""
    import signal

    def handler(signum, frame):
        log.info("Nhận tín hiệu %s — đang dừng...", signal.Signals(signum).name)
        stop_event.set()
    signal.signal(signal.SIGINT, handler)
    if hasattr(signal, "SIGBREAK"):
        signal.signal(signal.SIGBREAK, handler)


if __name__ == "__main__":
    sys.exit(main())
