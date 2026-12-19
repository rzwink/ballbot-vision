"""Whole-image camera motion between frames (so a moving robot doesn't throw the tracker off)."""
from __future__ import annotations

from typing import Optional

import cv2
import numpy as np


class CameraMotion:
    """Estimates how the whole picture shifted / rotated / zoomed since the previous frame, using
    sparse optical flow on a small grey copy. RANSAC ignores independently moving things (the ball)."""

    def __init__(self, work_width: int = 480):
        self.work_width = work_width
        self.prev: Optional[np.ndarray] = None

    def update(self, frame_bgr: np.ndarray, want: bool = True) -> Optional[np.ndarray]:
        """Feed the next frame. Returns the 2x3 similarity transform (full-frame pixels) from the
        previous frame to this one, or None if unknown or `want` is False (the frame is still stored)."""
        H, W = frame_bgr.shape[:2]
        scale = self.work_width / W
        small = cv2.cvtColor(cv2.resize(frame_bgr, (self.work_width, int(H * scale)), interpolation=cv2.INTER_AREA),
                             cv2.COLOR_BGR2GRAY)
        prev, self.prev = self.prev, small
        if prev is None or not want or prev.shape != small.shape:
            return None
        return estimate(prev, small, scale)


def estimate(prev_small: np.ndarray, small: np.ndarray, scale: float) -> Optional[np.ndarray]:
    pts = cv2.goodFeaturesToTrack(prev_small, maxCorners=200, qualityLevel=0.01, minDistance=8)
    if pts is None or len(pts) < 12:
        return None
    nxt, st, _ = cv2.calcOpticalFlowPyrLK(prev_small, small, pts, None, winSize=(21, 21), maxLevel=3)
    ok = st.ravel() == 1
    if ok.sum() < 12:
        return None
    M, inl = cv2.estimateAffinePartial2D(pts[ok], nxt[ok], method=cv2.RANSAC, ransacReprojThreshold=2.0)
    if M is None or inl is None or inl.sum() < 10:
        return None
    M = M.astype(np.float64)
    M[:, 2] /= scale             # translation back to full-frame pixels (rotation/scale unchanged)
    return M
