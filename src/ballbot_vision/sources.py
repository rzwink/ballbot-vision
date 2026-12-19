"""Frame sources: a live USB camera (threaded, fast MJPEG decode) or a video file / image folder."""
from __future__ import annotations

import threading
from pathlib import Path
from typing import Optional, Tuple

import cv2
import numpy as np

try:                                    # libjpeg-turbo: ~25% faster JPEG decoding than OpenCV (pip extra "fast")
    from turbojpeg import TJPF_BGR, TurboJPEG
    _TJ = TurboJPEG()
except Exception:                       # pragma: no cover - optional
    _TJ = None

Frame = Tuple[bool, Optional[np.ndarray], int]


class Camera:
    """A V4L2 camera read in a background thread, so decoding overlaps inference; :meth:`read`
    always returns the newest frame. With PyTurboJPEG installed, MJPEG frames are decoded with it.

    >>> cam = Camera("/dev/video0", 4656, 3496)      # Arducam 16MP, full sensor
    """

    def __init__(self, device: str | int = "/dev/video0", width: int = 1920, height: int = 1080):
        cap = cv2.VideoCapture(device, cv2.CAP_V4L2)
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        if not cap.isOpened():
            raise RuntimeError(f"Cannot open camera {device}")
        self.cap, self.frame, self.seq, self.ok = cap, None, 0, True
        self.raw = _TJ is not None and cap.set(cv2.CAP_PROP_CONVERT_RGB, 0)   # get JPEG bytes, decode ourselves
        self._cond = threading.Condition()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self):
        while self.ok:
            ok, f = self.cap.read()
            if ok and self.raw:
                try:
                    f = _TJ.decode(f.tobytes(), pixel_format=TJPF_BGR)
                except Exception:
                    ok = False
            with self._cond:
                self.ok, self.frame, self.seq = ok, f, self.seq + 1
                self._cond.notify_all()

    def read(self, last_seq: int = 0) -> Frame:
        """Block until a frame newer than `last_seq` exists; return (ok, frame, seq)."""
        with self._cond:
            self._cond.wait_for(lambda: self.seq > last_seq or not self.ok, timeout=2)
            return self.ok and self.frame is not None, self.frame, self.seq

    def close(self):
        self.ok = False
        self._thread.join(timeout=1)
        self.cap.release()


class FileFrames:
    """Frames from a video file or an image folder, in order, none dropped (repeatable tests).
    A video is stepped so it plays at about `fps` frames per second of video time."""

    def __init__(self, src: str | Path, fps: float = 10.0):
        src = Path(src)
        self.cap = None
        if src.is_dir():
            self.files = sorted(f for f in src.iterdir() if f.suffix.lower() in (".jpg", ".jpeg", ".png"))
            self.stride = 1
        else:
            self.cap = cv2.VideoCapture(str(src))
            if not self.cap.isOpened():
                raise RuntimeError(f"Cannot open {src}")
            vfps = self.cap.get(cv2.CAP_PROP_FPS) or fps
            self.stride = max(1, round(vfps / fps))
        self.i = 0

    def read(self, _seq: int = 0) -> Frame:
        if self.cap is None:
            if self.i >= len(self.files):
                return False, None, self.i
            f = cv2.imread(str(self.files[self.i])); self.i += 1
            return f is not None, f, self.i
        for _ in range(self.stride - 1):
            self.cap.grab()
        ok, f = self.cap.read(); self.i += 1
        return ok, f, self.i

    def close(self):
        if self.cap is not None:
            self.cap.release()
