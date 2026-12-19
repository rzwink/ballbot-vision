"""The ball tracker: detection views, association, size check."""
from __future__ import annotations

import time
from typing import Callable, List, Optional, Sequence, TextIO, Tuple

import cv2
import numpy as np

from .config import Ball, Steering, TrackerConfig
from .geometry import GroundPlane, Rect, focal_px, search_tiles, square_crop
from .motion import CameraMotion
from .tracking import Track

# A detector takes a uint8 batch (N, S, S, 3) RGB and returns per image an (K, 5) array of
# y1, x1, y2, x2, score in 0..1 input coordinates. It must have an `input_size` attribute (S).
Detector = Callable[[np.ndarray], Sequence[np.ndarray]]
# A depth estimator takes an RGB frame and returns a depth map in metres (any resolution).
Depth = Callable[[np.ndarray], np.ndarray]

View = Tuple[str, Optional[Rect], Optional[int]]     # kind ("full" / "band" / "zoom"), rect, track id


def letterbox(img: np.ndarray, size: int):
    """Fit `img` into a size x size grey square. Returns (image, scale, pad_x, pad_y)."""
    h, w = img.shape[:2]
    s = min(size / w, size / h)
    nw, nh = max(1, round(w * s)), max(1, round(h * s))
    px, py = (size - nw) // 2, (size - nh) // 2
    out = np.full((size, size, 3), 114, np.uint8)
    out[py:py + nh, px:px + nw] = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_CUBIC if s > 1 else cv2.INTER_AREA)
    return out, s, px, py


class BallTracker:
    """Finds and follows soccer balls in a stream of frames.

    Usually created with :meth:`open`, which starts the Hailo device::

        with BallTracker.open(TrackerConfig(field=True, hfov=66)) as tracker:
            balls = tracker.process(frame)       # BGR numpy image from OpenCV
            target = tracker.best                # the ball to drive to, or None

    You can also pass your own `detector` (and `depth` for indoor mode), e.g. for tests.
    """

    def __init__(self, config: Optional[TrackerConfig] = None, detector: Optional[Detector] = None,
                 depth: Optional[Depth] = None):
        self.cfg = config or TrackerConfig()
        if detector is None:
            raise ValueError("a detector is required; use BallTracker.open() to run on the Hailo")
        self.detector, self.depth = detector, depth
        self.tracks: List[Track] = []
        self.frame_no = 0
        self._next_id = 1
        self._motion = CameraMotion()
        self._ground: Optional[GroundPlane] = None
        self._tiles: List[Rect] = []
        self._tile_next = 0
        self._last_depth = -1e9
        self._runtime = None
        self.best: Optional[Ball] = None
        self._now = 0.0
        self._target_id: Optional[int] = None
        self._memory = None        # (bearing_deg, distance_m, seen_at, tracked_at) of the last target ball
        #: diagnostics of the last frame (for drawing / tuning)
        self.motion_px = 0.0
        self.views: List[View] = []
        self.detections: list = []
        self.det_log: Optional[TextIO] = None     # set to a file to log every raw detection

    # ------------------------------------------------------------------ setup
    @classmethod
    def open(cls, config: Optional[TrackerConfig] = None, model: str = "yolov11m") -> "BallTracker":
        """Start the Hailo device and load the detector (and, for indoor mode with the size check,
        the two depth models). Close with :meth:`close` or use as a context manager."""
        from .hailo import DepthEstimator, HailoRuntime, YoloBallDetector
        cfg = config or TrackerConfig()
        rt = HailoRuntime()
        try:
            det = YoloBallDetector(rt, model, cfg.batch)
            depth = DepthEstimator(rt) if cfg.size_check and not cfg.field else None
        except Exception:
            rt.close()
            raise
        self = cls(cfg, det, depth)
        self._runtime = rt
        return self

    def close(self) -> None:
        if self._runtime is not None:
            self._runtime.close()
            self._runtime = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    @property
    def ground(self) -> Optional[GroundPlane]:
        """Field mode: the ground geometry for the current frame size."""
        return self._ground

    # ------------------------------------------------------------------ per frame
    def process(self, frame_bgr: np.ndarray, t: Optional[float] = None) -> List[Ball]:
        """Track balls in the next frame. `t` is the frame time in seconds (default: now); pass
        video time when replaying files so results don't depend on processing speed.
        Returns the confirmed balls; :attr:`best` is the one to go for."""
        c = self.cfg
        now = time.monotonic() if t is None else t
        H, W = frame_bgr.shape[:2]
        self._frame_w = W
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        self.frame_no += 1
        tracks = self.tracks

        # camera-motion compensation: shift tracks by how the whole picture moved
        if c.motion:
            M = self._motion.update(frame_bgr, want=bool(tracks) or self._memory is not None)
            if M is not None:
                for tr in tracks:
                    tr.apply_camera_motion(M)
                self.motion_px = float(np.hypot(M[0, 2], M[1, 2]))
                if self._memory is not None:          # the robot turned: the remembered ball moved the other way
                    b, d, seen, tracked = self._memory
                    turned = np.degrees(np.arctan2(-M[0, 2], focal_px(W, c.hfov)))
                    self._memory = (b - turned, d, seen, tracked)
            elif tracks and self._motion.prev is not None:
                self.motion_px = 0.0
        preds = {tr.id: tr.predict() for tr in tracks}

        views = self._views(tracks, preds, W, H)
        raw, maps = self._detect(rgb, views)
        dets = self._merge(raw, views)
        self._associate(tracks, preds, dets, views, maps, W, H)
        self.tracks = tracks = [tr for tr in self.tracks if not tr.dead()]
        confirmed = [tr for tr in tracks if tr.confirmed]
        if c.size_check:
            self._size_check(confirmed, rgb, W, H, now)

        balls = [self._ball(tr, W) for tr in confirmed]
        self.best = self._pick_target(balls)
        self.views, self.detections = views, dets
        self._now = now
        b = self.best
        if b is not None and b.is_soccer is not False:
            seen = now if b.seen or self._memory is None else self._memory[2]
            self._memory = (b.bearing_deg, b.distance_m, seen, now)
        elif self._memory is not None and now - self._memory[3] > c.memory_s:
            self._memory = None             # lost for longer than memory_s: give up, search again
        return balls

    def _pick_target(self, balls: List[Ball]) -> Optional[Ball]:
        """Stick with the current target while it is still a candidate; otherwise prefer a ball that
        passed the size check, then one seen now, then the nearest, then the best score."""
        ok = [b for b in balls if b.is_soccer is not False]
        cur = next((b for b in ok if b.id == self._target_id), None)
        if cur is None:
            pool = ok or balls
            cur = max(pool, key=lambda b: (b.is_soccer is True, b.seen,
                                           -(b.distance_m if b.distance_m is not None else 1e9), b.score),
                      default=None)
        self._target_id = cur.id if cur is not None and cur.is_soccer is not False else None
        return cur

    def steering(self) -> Steering:
        """Which way to turn to centre the target ball, for the frame last passed to :meth:`process`."""
        c = self.cfg
        b = self.best if self.best is not None and self.best.is_soccer is not False else None
        if b is not None:
            turn = b.bearing_deg + c.cam_yaw_deg
            W = self._frame_w
            seen_at = self._memory[2] if self._memory else self._now
            return Steering("tracking" if b.seen else "predicting", turn, abs(turn) <= c.deadband_deg, b.distance_m,
                            float(np.clip((b.x - W / 2) / (W / 2), -1, 1)), self._now - seen_at, b)
        if self._memory is not None:
            bearing, dist, at, _ = self._memory
            turn = bearing + c.cam_yaw_deg
            off = np.tan(np.radians(bearing)) / np.tan(np.radians(c.hfov / 2))
            return Steering("remembered", turn, abs(turn) <= c.deadband_deg, dist, float(np.clip(off, -1, 1)),
                            self._now - at, None)
        return Steering("searching", None, False, None, None, None, None)

    # ------------------------------------------------------------------ steps
    def _views(self, tracks, preds, W, H) -> List[View]:
        """What to run the detector on: the whole frame, search tiles (field mode), zooms on tracks."""
        c = self.cfg
        zoom_on = []
        if c.zoom:
            n_conf, n_new = (4, 3) if c.field else (2, 1)     # a field can hold several balls at once
            # balls already rejected by the size check aren't worth zooming on
            zoom_on = sorted([t for t in tracks if t.confirmed and t.verdict is not False],
                             key=lambda t: (t.verdict is not True, -t.score))[:n_conf]
            zoom_on += sorted([t for t in tracks if not t.confirmed], key=lambda t: -sum(t.hits))[:n_new]
        locked = any(t.confirmed and t.seen_now and t.verdict is not False for t in zoom_on)
        views: List[View] = []
        if not locked or not c.zoom or self.frame_no % max(1, c.full_every) == 0:
            views.append(("full", None, None))
        if c.field:
            if self._ground is None or (self._ground.W, self._ground.H) != (W, H):
                pitch = c.cam_pitch
                if c.horizon_row is not None:         # horizon row -> tilt: atan((centre - horizon) / f)
                    pitch = float(np.degrees(np.arctan((H / 2 - c.horizon_row) / focal_px(W, c.hfov))))
                self._ground = GroundPlane(W, H, c.hfov, c.cam_height, pitch)
                self._tiles = search_tiles(self._ground, c.ball_cm, c.band_zoom, self.detector.input_size)
                self._tile_next = 0
            n = len(self._tiles)
            for k in range(min(c.band_per_frame, n)):
                views.append(("band", self._tiles[(self._tile_next + k) % n], None))
            self._tile_next = (self._tile_next + c.band_per_frame) % max(1, n)
        for t in zoom_on:
            cx, cy = preds[t.id]
            side = max(160, 8 * t.size) if c.field else max(c.min_crop, 6 * t.size)
            x0, y0, sd = square_crop(cx, cy, side, W, H)
            views.append(("zoom", (x0, y0, sd, sd), t.id))
        return views

    def _detect(self, rgb, views):
        S = self.detector.input_size
        batch, maps = [], []
        for kind, rect, _ in views:
            if rect is None:
                img, s, px, py = letterbox(rgb, S); ox = oy = 0
            else:
                x0, y0, w, h = rect
                img, s, px, py = letterbox(rgb[y0:y0 + h, x0:x0 + w], S); ox, oy = x0, y0
            batch.append(img); maps.append((s, px, py, ox, oy))
        res = self.detector(np.stack(batch))
        raw = []
        for i, (s, px, py, ox, oy) in enumerate(maps):
            for y1, x1, y2, x2, sc in res[i]:
                if sc < self.cfg.threshold:
                    continue
                X1, X2 = (x1 * S - px) / s + ox, (x2 * S - px) / s + ox
                Y1, Y2 = (y1 * S - py) / s + oy, (y2 * S - py) / s + oy
                raw.append(((X1 + X2) / 2, (Y1 + Y2) / 2, max(X2 - X1, Y2 - Y1), float(sc), i))
        raw.sort(key=lambda d: -d[3])
        if self.det_log:
            W = rgb.shape[1]
            for d in raw:
                k, r, _ = views[d[4]]
                self.det_log.write(f"{self.frame_no},{k},{r[2] if r else W},{d[0]:.1f},{d[1]:.1f},{d[2]:.1f},{d[3]:.3f}\n")
        return raw, maps

    @staticmethod
    def _merge(raw, views):
        """Merge duplicates of one ball seen by several views; keep the best box and remember whether
        a search view ("full"/"band") saw it: only those may start a new track."""
        dets = []
        for d in raw:
            search = views[d[4]][0] != "zoom"
            for e in dets:
                if np.hypot(d[0] - e[0], d[1] - e[1]) <= 0.5 * max(d[2], e[2]):
                    e[5] = e[5] or search
                    break
            else:
                dets.append([*d, search])
        return dets

    def _associate(self, tracks, preds, dets, views, maps, W, H):
        used = set()
        for t in sorted(tracks, key=lambda t: (not t.confirmed, -sum(t.hits))):
            px_, py_ = preds[t.id]
            best, bd = None, None
            for j, d in enumerate(dets):
                if j in used:
                    continue
                dist = np.hypot(d[0] - px_, d[1] - py_)
                if dist <= t.gate() and (bd is None or dist < bd):
                    best, bd = j, dist
            if best is not None:
                used.add(best); t.update(*dets[best][:4])
                continue
            # a miss only if some view looked at this spot with enough pixels on the ball;
            # otherwise (e.g. its search tile wasn't processed this frame) just coast
            looked = False
            for (kind, rect, _), (s_, *_rest) in zip(views, maps):
                x0, y0, w_, h_ = rect if rect is not None else (0, 0, W, H)
                if x0 <= px_ < x0 + w_ and y0 <= py_ < y0 + h_ and s_ * t.size >= 6:
                    looked = True
                    break
            t.miss() if looked else t.coast()
        for j, d in enumerate(dets):
            if j not in used and d[5]:
                self.tracks.append(Track(self._next_id, *d[:4], self.cfg))
                self._next_id += 1

    def _size_check(self, confirmed, rgb, W, H, now):
        c = self.cfg
        if c.field:
            g = self._ground
            for t in confirmed:
                if not t.seen_now:
                    continue
                x, y = t.pos
                diam, dist, brg, below = g.ball(x, y, t.size)
                t.bearing = brg
                if diam is None or below < -c.pitch_unc:
                    t.sizes.append(999.0)                  # above the horizon: not a ball on the ground
                    continue
                t.dist = dist
                # a tilt error of pitch_unc moves far balls' distance a lot: widen the tolerance
                t.tol = 0.35 + np.radians(c.pitch_unc) / max(np.radians(below), 1e-3)
                t.sizes.append(diam * 100 * c.size_scale)
            return
        check = [t for t in confirmed if t.seen_now]
        if self.depth is None or not check or now - self._last_depth < c.size_every:
            return
        self._last_depth = now
        z_map = self.depth(rgb)
        dh, dw = z_map.shape[:2]
        f = focal_px(W, c.hfov)
        for t in check:
            if self._too_close(t, W):
                continue            # depth isn't trustworthy up close: keep the earlier verdict
            x, y = t.pos
            u, v = int(np.clip(x * dw / W, 0, dw - 1)), int(np.clip(y * dh / H, 0, dh - 1))
            r = max(1, int(t.size / 4 * dw / W))
            z = float(np.median(z_map[max(0, v - r):v + r + 1, max(0, u - r):u + r + 1]))
            t.dist = z
            t.sizes.append(t.size * z / f * 100 * c.size_scale)

    def _too_close(self, t: Track, W: int) -> bool:
        return not self.cfg.field and t.size > self.cfg.size_max_px * W / 1920

    def _ball(self, t: Track, W: int) -> Ball:
        x, y = t.pos
        opt = lambda v: None if v is None else float(v)
        if self._ground is not None:
            bearing = self._ground.ball(x, y, t.size)[2]
        else:
            bearing = float(np.degrees(np.arctan((x - W / 2) / focal_px(W, self.cfg.hfov))))
        return Ball(id=t.id, x=x, y=y, size_px=float(t.size), score=float(t.score), seen=bool(t.seen_now),
                    is_soccer=None if t.verdict is None else bool(t.verdict), diameter_cm=opt(t.cm),
                    distance_m=opt(t.dist), bearing_deg=float(bearing), close=bool(self._too_close(t, W)))
