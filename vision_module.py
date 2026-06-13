"""
vision_module.py

PyQt6 tabanli YOLOv8 baret ihlal tespiti ve gercek zamanli sure izleme.
Bagimliliklar: pip install ultralytics opencv-python PyQt6
"""

import sys
import time
import threading
from typing import Optional

import cv2
import numpy as np
from ultralytics import YOLO
from PyQt6.QtCore import QThread, pyqtSignal


# Sinif tanimlari: 0 = baretsiz kafa (ihlal), 1 = baretli kafa (guvenli)
CLASS_NAMES = {0: "head", 1: "helmet"}

# Bounding box renkleri (OpenCV BGR)
BOX_COLORS = {
    "head":   (0,   0, 255),   # Kirmizi
    "helmet": (0, 255,   0),   # Yesil
}

# Sinif bazli guven esikleri — helmet icin daha yuksek esik yanlis alarmi onler
CONF_THRESHOLDS = {0: 0.20, 1: 0.80}


# ----------------------------------------------------------------------
# Dusuk seviye kamera altyapisi
# ----------------------------------------------------------------------

class _LatestFrameBuffer:
    """
    Thread-safe tek-slot kare tamponu.
    _CaptureThread yazar, VisionWorker okur; kare hic kuyruklanmaz,
    daima en taze goruntu islenir.
    """

    def __init__(self) -> None:
        self._frame: Optional[np.ndarray] = None
        self._lock = threading.Lock()

    def write(self, frame: np.ndarray) -> None:
        with self._lock:
            self._frame = frame

    def read(self) -> Optional[np.ndarray]:
        with self._lock:
            return self._frame


class _CaptureThread(threading.Thread):
    """
    Kameradan surekli kare okuyan daemon is parcacigi.
    YOLO cikarimi ne kadar yavas olursa olsun kamera tamponu dolmaz;
    ana GUI'de kasma veya donma yasanmaz.
    """

    def __init__(
        self,
        cap: cv2.VideoCapture,
        buffer: _LatestFrameBuffer,
    ) -> None:
        super().__init__(daemon=True)
        self._cap     = cap
        self._buf     = buffer
        self._running = True

    def run(self) -> None:
        try:
            while self._running:
                ret, frame = self._cap.read()
                if ret:
                    self._buf.write(frame)
                else:
                    time.sleep(0.01)
        except Exception:
            self._running = False

    def stop(self) -> None:
        self._running = False


# ----------------------------------------------------------------------
# Ana goruntu isleme is parcacigi (PyQt6 entegrasyonu)
# ----------------------------------------------------------------------

class VisionWorker(QThread):
    """
    Kamera akisini isler, ihlal suresini hesaplar ve dashboard'a sinyal gonderir.

    Sinyaller
    ---------
    frameReady(object)      : Kutulari ve HUD'u iceren islenmis BGR numpy dizisi.
    durationUpdated(float)  : Tam saniye (int) cinsinden ihlal suresi; ondalik yok.
    log_message(str)        : Konsol / loglama mesaji.
    """

    frameReady      = pyqtSignal(object)
    durationUpdated = pyqtSignal(float)
    log_message     = pyqtSignal(str)

    def __init__(
        self,
        model_path: str = "best.pt",
        camera_index: int = 0,
    ) -> None:
        super().__init__()
        self._model_path   = model_path
        self._camera_index = camera_index
        self._running      = False

        self._violation_start: Optional[float] = None
        self._violation_duration: float = 0.0
        self._last_seen_time: Optional[float] = None

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def start(self) -> None:
        self._running = True
        super().start()

    def stop(self) -> None:
        """Is parcacigini temiz sekilde durdurur."""
        self._running = False

    # ------------------------------------------------------------------
    # QThread giris noktasi
    # ------------------------------------------------------------------

    def run(self) -> None:
        if not self._running:
            return

        self.log_message.emit(f"[INFO] Model yukleniyor: {self._model_path}")
        try:
            model = YOLO(self._model_path)
        except Exception as exc:
            self.log_message.emit(f"[HATA] Model yuklenemedi: {exc}")
            return

        if not self._running:
            return

        # Windows'ta varsayilan MSMF arka ucu bazi kameralarda grabFrame hatasi
        # (-1072875772) uretir ve cihazi kilitli birakabilir. DirectShow
        # (CAP_DSHOW) arka ucu bu sorunu cozer ve release() cagrisini guvenilir
        # kilar. Diger platformlarda OpenCV'nin varsayilan arka ucu kullanilir.
        if sys.platform.startswith("win"):
            cap = cv2.VideoCapture(self._camera_index, cv2.CAP_DSHOW)
        else:
            cap = cv2.VideoCapture(self._camera_index)

        if not cap.isOpened():
            self.log_message.emit(
                f"[HATA] Kamera acilamadi (index={self._camera_index})."
            )
            # Acilamasa bile handle'i serbest birak — kilitli/zombie cihaz birakma.
            cap.release()
            return

        buf            = _LatestFrameBuffer()
        capture_thread = _CaptureThread(cap, buf)
        capture_thread.start()

        self.log_message.emit("[INFO] Kamera baslatildi, islem dongusu aktif.")

        try:
            while self._running:
                frame = buf.read()
                if frame is None:
                    self.msleep(5)   # Ilk kare gelmeden kisaca bekle
                    continue

                display          = frame.copy()   # Ham kare korunur, display uzerine cizilir
                violation_active = self._draw_detections(display, model)
                duration         = self._update_timer(violation_active)

                self._draw_hud(display, duration)

                self.frameReady.emit(display)
                self.durationUpdated.emit(float(int(duration)))   # Tam saniye, ondalik yok

        finally:
            # Once capture thread durdurulur, sonra cap serbest birakilir.
            # cap.release() bloke olan read()'i de cozdugunden join sirasi onemli:
            # Onsce thread'i durdur, kisa sure bekle, sonra release ile uyandir.
            capture_thread.stop()
            capture_thread.join(timeout=1.0)
            try:
                cap.release()
            except Exception as exc:
                self.log_message.emit(f"[UYARI] Kamera serbest birakilirken hata: {exc}")
            # release() blokede kalan capture thread'i uyandirir; son bir join ile
            # gercekten cikmasini garanti et, boylece cihaz kilidi kalmaz.
            if capture_thread.is_alive():
                capture_thread.join(timeout=1.0)
            self.log_message.emit("[INFO] Kamera kaynaklari serbest birakildi.")

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _update_timer(self, violation_active: bool) -> float:
        """
        time.monotonic() kullanir: sistem saati degisimlerinden (NTP, YSA)
        etkilenmez, her kosulda ileriye gider.
        """
        now = time.monotonic()

        if violation_active:
            self._last_seen_time = now
            if self._violation_start is None:
                self._violation_start = now
            self._violation_duration = now - self._violation_start
        else:
            if self._last_seen_time is not None:
                if (now - self._last_seen_time) > 1.5:
                    self._violation_start    = None
                    self._violation_duration = 0.0
                    self._last_seen_time     = None
            else:
                self._violation_start    = None
                self._violation_duration = 0.0

        return self._violation_duration

    def _draw_detections(self, frame: np.ndarray, model) -> bool:
        """
        YOLOv8 cikarimi + sinif bazli guven filtresi + kutu cizimi.

        Model min(CONF_THRESHOLDS) esigi ile calistirilir; bu sayede tum
        adaylar yakalanir. Helmet kutulari 0.65 altinda ise sessizce atlanir.
        En az bir 'head' esigi gectiyse True doner.
        """
        try:
            results = model(
                frame,
                conf=min(CONF_THRESHOLDS.values()),
                verbose=False,
            )
        except Exception as e:
            self.log_message.emit(f"[HATA] YOLO cikarim hatasi: {e}")
            return False

        if not results:
            return False

        violation_found = False
        for box in results[0].boxes:
            cls_id = int(box.cls[0])
            conf   = float(box.conf[0])

            if conf < CONF_THRESHOLDS.get(cls_id, 0.50):
                continue   # Esik altindaki tespiti yoksay

            label = CLASS_NAMES.get(cls_id, f"cls_{cls_id}")
            color = BOX_COLORS.get(label, (200, 200, 0))

            x1, y1, x2, y2 = map(int, box.xyxy[0])
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            cv2.putText(
                frame,
                f"{label} {conf:.0%}",
                (x1, max(y1 - 8, 58)),   # 58 px: ust banner'in altinda kalir
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65, color, 2,
            )

            if cls_id == 0:
                violation_found = True

        return violation_found

    def _draw_hud(self, frame: np.ndarray, duration: float) -> None:
        """
        Ust durum banner'i ve sag-ust zamanlayici overlay'i cizer.
        Durum: 'SAHA GUVENLI' (yesil) | '!! IHLAL TESPIT EDILDI !!' (kirmizi)
        Zamanlayici: 'NO HELMET: MM:SS' — sadece ihlal sirasinda gorunur.
        """
        h, w        = frame.shape[:2]
        elapsed_int = int(duration)

        # --- Ust tam genislik durum banner'i ---
        if elapsed_int > 0:
            banner_color = (0,   0, 180)   # BGR: koyu kirmizi
            banner_text  = "!! IHLAL TESPIT EDILDI !!"
        else:
            banner_color = (0, 110,   0)   # BGR: koyu yesil
            banner_text  = "SAHA GUVENLI"

        cv2.rectangle(frame, (0, 0), (w, 52), banner_color, -1)
        cv2.putText(
            frame, banner_text,
            (15, 37),
            cv2.FONT_HERSHEY_DUPLEX, 0.9, (255, 255, 255), 2,
        )

        # --- Sag ust zamanlayici (sadece ihlal aktifken) ---
        if elapsed_int > 0:
            minutes   = elapsed_int // 60
            seconds   = elapsed_int % 60
            timer_str = f"NO HELMET: {minutes:02d}:{seconds:02d}"

            (tw, _), _ = cv2.getTextSize(
                timer_str, cv2.FONT_HERSHEY_SIMPLEX, 0.8, 2
            )
            cv2.putText(
                frame, timer_str,
                (w - tw - 15, 85),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2,
            )


# ----------------------------------------------------------------------
# Bagimsiz test girisi (dashboard olmadan dogrulamak icin)
# ----------------------------------------------------------------------
if __name__ == "__main__":
    import sys
    from PyQt6.QtWidgets import QApplication

    app    = QApplication(sys.argv)
    worker = VisionWorker(model_path="best.pt", camera_index=0)

    worker.log_message.connect(print)
    worker.durationUpdated.connect(
        lambda d: print(f"[SURE] {int(d)} saniye", end="\r")
    )
    worker.start()

    sys.exit(app.exec())
