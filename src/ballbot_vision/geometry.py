"""Flat-ground camera geometry and the search tiles built from it."""
from __future__ import annotations

from typing import List, Optional, Tuple

import numpy as np

Rect = Tuple[int, int, int, int]          # x0, y0, width, height


def focal_px(width: int, hfov_deg: float) -> float:
    """Focal length in pixels for an image `width` wide with horizontal field of view `hfov_deg`."""
    return (width / 2) / np.tan(np.radians(hfov_deg / 2))


class GroundPlane:
    """A pinhole camera at height `h` metres, tilted down by `pitch_deg`, looking over flat ground.

    The size and distance of a ball resting on the ground follow from where it touches the
    ground in the image; no depth model or calibration target is needed.
    """

    def __init__(self, width: int, height: int, hfov_deg: float, h: float, pitch_deg: float):
        self.W, self.H, self.h = width, height, h
        self.f = focal_px(width, hfov_deg)
        self.cx, self.cy = width / 2, height / 2
        self.p = np.radians(pitch_deg)

    def horizon_row(self) -> float:
        """Image row of the horizon (may be outside the image)."""
        return self.cy - self.f * np.tan(self.p)

    def row_at(self, dist: float) -> float:
        """Image row where the ground is `dist` metres straight ahead."""
        return self.cy + self.f * np.tan(np.arctan2(self.h, dist) - self.p)

    def ball(self, u: float, v: float, d_px: float
             ) -> Tuple[Optional[float], Optional[float], float, float]:
        """A ball seen centred at (u, v) with pixel diameter `d_px`, assumed to rest on the ground.

        Returns ``(diameter_m, distance_m, bearing_deg, angle_below_horizon_deg)``; diameter and
        distance are None when the contact point is at or above the horizon.
        """
        yb = v + d_px / 2                                   # contact point with the ground
        dv = yb - self.cy
        # ray through the contact point, rotated by the pitch
        dz = self.f * np.cos(self.p) - dv * np.sin(self.p)
        dy = self.f * np.sin(self.p) + dv * np.cos(self.p)
        dx = u - self.cx
        below = float(np.degrees(np.arctan2(dy, np.hypot(dz, dx))))
        if dy <= 1e-6:
            return None, None, float(np.degrees(np.arctan2(dx, dz))), below
        t = self.h / dy
        fwd, lat = dz * t, dx * t
        dist = float(np.hypot(fwd, lat))
        rng = float(np.sqrt(dist ** 2 + self.h ** 2))
        r2 = (u - self.cx) ** 2 + (v - self.cy) ** 2       # off-axis pixels subtend less angle
        diam = d_px * rng * self.f / (self.f ** 2 + r2)
        return float(diam), dist, float(np.degrees(np.arctan2(lat, fwd))), below


def search_tiles(g: GroundPlane, ball_cm: float, band_zoom: float = 2.0, input_size: int = 640) -> List[Rect]:
    """Search tiles in distance tiers, so a ball anywhere on the ground reaches the detector at a
    size it handles well (~16-64 px in its input).

    The farthest tier (at the horizon) is magnified `band_zoom` times; each nearer tier zooms 3x
    less, down to the distance where the whole frame shrunk to the input already shows the ball.
    """
    lo, hi = 16.0, 64.0
    ball_m = ball_cm / 100
    ball_px = lambda d: g.f * ball_m / max(d, 0.1)                   # straight-ahead pixel diameter
    full_scale = input_size / max(g.W, g.H)
    d_full = g.f * ball_m * full_scale / 24.0                        # whole frame shows the ball >= 24 px
    tiles: List[Rect] = []
    scale, d_far = band_zoom, None                                    # d_far None = horizon
    while True:
        d_near = scale * g.f * ball_m / hi                           # ball reaches `hi` input px here
        side = int(round(min(input_size / scale, g.W, g.H)))
        top = g.horizon_row() - 0.15 * side if d_far is None else g.row_at(d_far) - ball_px(d_far)
        bottom = g.row_at(max(d_near, d_full * 0.8)) + 0.5 * ball_px(max(d_near, 0.5))
        top, bottom = int(np.clip(top, 0, g.H - 32)), int(np.clip(bottom, 32, g.H))
        if bottom - top >= 16:
            rows = max(1, int(np.ceil((bottom - top) / (side * 0.9))))
            h = int(min(side, bottom - top))
            ys = np.linspace(top, max(top, bottom - h), rows).astype(int)
            n = int(np.ceil(g.W / (side * 0.9)))                    # ~10% overlap: balls on a seam stay whole
            xs = np.linspace(0, g.W - side, max(n, 1)).astype(int) if g.W > side else [0]
            tiles += [(int(x), int(y), side, h) for y in ys for x in xs]
        if d_near <= d_full or bottom >= g.H or scale <= full_scale * 1.5:
            break
        d_far, scale = d_near, scale / (hi / lo) ** 0.5 / 1.5      # 3x less zoom per tier (overlapping)
    return tiles


def square_crop(cx: float, cy: float, side: float, W: int, H: int) -> Tuple[int, int, int]:
    """A square of `side` pixels centred near (cx, cy), shifted to stay inside a W x H image."""
    side = int(min(side, W, H))
    return (int(np.clip(cx - side / 2, 0, W - side)), int(np.clip(cy - side / 2, 0, H - side)), side)
