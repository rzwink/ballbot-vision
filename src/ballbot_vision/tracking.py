"""One tracked ball: a constant-velocity Kalman filter plus size-check bookkeeping."""
from __future__ import annotations

from collections import deque
from typing import Optional

import cv2
import numpy as np

from .config import TrackerConfig


class Track:
    def __init__(self, track_id: int, cx: float, cy: float, size: float, score: float, cfg: TrackerConfig):
        self.id, self.cfg = track_id, cfg
        kf = cv2.KalmanFilter(4, 2)            # state: x, y, vx, vy
        kf.transitionMatrix = np.array([[1, 0, 1, 0], [0, 1, 0, 1], [0, 0, 1, 0], [0, 0, 0, 1]], np.float32)
        kf.measurementMatrix = np.array([[1, 0, 0, 0], [0, 1, 0, 0]], np.float32)
        kf.processNoiseCov = np.diag([4, 4, 25, 25]).astype(np.float32)
        kf.measurementNoiseCov = np.diag([16, 16]).astype(np.float32)
        kf.errorCovPost = np.diag([50, 50, 400, 400]).astype(np.float32)
        kf.statePost = np.array([[cx], [cy], [0], [0]], np.float32)
        self.kf, self.size, self.score = kf, size, score
        self.hits = deque([True], maxlen=5)
        self.misses, self.confirmed, self.seen_now = 0, False, True
        self.unseen = 0                        # frames since last detected (misses + coasting)
        self.sizes: deque = deque(maxlen=7)    # diameter estimates, cm
        self.dist: Optional[float] = None      # last distance estimate, m
        self.bearing: Optional[float] = None   # field mode: degrees, + = right
        self.tol = 0.35                        # field mode: allowed relative size error

    def apply_camera_motion(self, M: np.ndarray) -> None:
        """Move this track by the 2x3 camera-motion matrix M (full-frame pixels)."""
        A, b = M[:, :2], M[:, 2]
        st = self.kf.statePost
        pos = A @ st[:2, 0] + b
        vel = A @ st[2:, 0]
        self.kf.statePost = np.array([[pos[0]], [pos[1]], [vel[0]], [vel[1]]], np.float32)
        self.size *= float(np.sqrt(abs(np.linalg.det(A))))

    def predict(self):
        s = self.kf.predict()
        return float(s[0, 0]), float(s[1, 0])

    @property
    def pos(self):
        s = self.kf.statePost
        return float(s[0, 0]), float(s[1, 0])

    def gate(self) -> float:
        """How far (pixels) from the prediction a detection may be and still belong to this track."""
        return max(120.0, 3 * self.size) * (1 + 0.3 * self.misses)

    def update(self, cx: float, cy: float, size: float, score: float) -> None:
        self.kf.correct(np.array([[cx], [cy]], np.float32))
        self.size = 0.7 * self.size + 0.3 * size
        self.score = 0.7 * self.score + 0.3 * score
        self.hits.append(True); self.misses = 0; self.unseen = 0; self.seen_now = True
        if sum(self.hits) >= self.cfg.confirm:
            self.confirmed = True

    def miss(self) -> None:
        """Looked for and not found."""
        self.hits.append(False); self.misses += 1; self.seen_now = False
        self.damp()

    def coast(self) -> None:
        """Not looked for this frame (e.g. its search tile wasn't processed): just predict."""
        self.seen_now = False
        self.damp()

    def damp(self) -> None:
        self.unseen += 1
        # don't let a noisy velocity carry the box away while the ball isn't seen
        self.kf.statePost[2:] *= 0.5

    def dead(self) -> bool:
        if not self.confirmed:
            return self.misses > 2 or self.unseen > 10
        # out of view (e.g. while the robot turns) a track can't be "missed", only coasted:
        # cap that too, since its predicted position drifts
        return self.misses > self.cfg.coast or self.unseen > 3 * self.cfg.coast

    @property
    def cm(self) -> Optional[float]:
        return float(np.median(self.sizes)) if self.sizes else None

    @property
    def verdict(self) -> Optional[bool]:
        """True = likely soccer ball, False = not, None = unknown yet."""
        c = self.cfg
        if not c.size_check or len(self.sizes) < 2:
            return None
        if c.field:
            return c.ball_cm / (1 + self.tol) <= self.cm <= c.ball_cm * (1 + self.tol)
        return c.min_cm <= self.cm <= c.max_cm
