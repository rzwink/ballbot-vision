"""Drawing tracker results onto a frame."""
from __future__ import annotations

from typing import List, Optional

import cv2
import numpy as np

from .config import Ball
from .geometry import square_crop

GREEN, ORANGE, WHITE, GREY, MAGENTA, BLUE = (0, 255, 0), (0, 140, 255), (255, 255, 255), (160, 160, 160), \
    (255, 0, 255), (255, 128, 0)


def annotate(frame: np.ndarray, balls: List[Ball], best: Optional[Ball] = None, tracker=None,
             debug: bool = False, title: str = "", out_width: int = 1280) -> np.ndarray:
    """Draw boxes and labels (green = soccer ball, orange = rejected, white = unknown yet) and an
    inset of the best ball, then shrink to `out_width`. With `debug` and a tracker, also draw the
    detector views (magenta = search tiles, blue = zooms), the horizon, raw detections and candidates.
    Draws on `frame` in place."""
    vis = frame
    H, W = vis.shape[:2]
    lw = max(1, round(W / 1000))
    fs = W / 1600
    if debug and tracker is not None:
        for kind, rect, _ in tracker.views:
            if rect is not None:
                cv2.rectangle(vis, rect[:2], (rect[0] + rect[2], rect[1] + rect[3]),
                              BLUE if kind == "zoom" else MAGENTA, lw)
        if tracker.ground is not None:
            hy = int(tracker.ground.horizon_row())
            cv2.line(vis, (0, hy), (W, hy), MAGENTA, lw)
        for cx, cy, sz, *_ in tracker.detections:
            cv2.circle(vis, (int(cx), int(cy)), int(sz / 2) + 4, GREY, lw)
        for t in tracker.tracks:
            if not t.confirmed:
                x, y = t.pos
                cv2.putText(vis, f"?{sum(t.hits)}", (int(x), int(y)), cv2.FONT_HERSHEY_SIMPLEX, fs, GREY, 2 * lw)
    for b in balls:
        h = b.size_px / 2 + 6
        p1, p2 = (int(b.x - h), int(b.y - h)), (int(b.x + h), int(b.y + h))
        col = {True: GREEN, False: ORANGE, None: WHITE}[b.is_soccer]
        name = {True: "soccer ball", False: "not soccer", None: "ball"}[b.is_soccer]
        if b.close:
            name += " (close)"
        txt = f" ~{b.diameter_cm:.0f}cm" if b.diameter_cm else ""
        if b.distance_m is not None and b.bearing_deg is not None:
            txt += f" {b.distance_m:.1f}m {b.bearing_deg:+.0f}deg"
        cv2.rectangle(vis, p1, p2, col, 4 * lw if b.seen else lw)
        cv2.putText(vis, f"{name}{txt} {b.score:.0%}" + ("" if b.seen else " (pred)"),
                    (p1[0], max(p1[1] - 10, 30)), cv2.FONT_HERSHEY_SIMPLEX, fs * 1.2, col, 2 * lw)
    inset = int(W * 0.16)
    if best is not None:
        x0, y0, side = square_crop(best.x, best.y, max(200, 4 * best.size_px), W, H)
        vis[10:10 + inset, W - inset - 10:W - 10] = cv2.resize(frame[y0:y0 + side, x0:x0 + side].copy(), (inset, inset))
        cv2.rectangle(vis, (W - inset - 10, 10), (W - 10, 10 + inset),
                      {True: GREEN, False: ORANGE, None: WHITE}[best.is_soccer], 2 * lw)
    if title:
        cv2.putText(vis, title, (10, int(40 * fs * 1.2)), cv2.FONT_HERSHEY_SIMPLEX, fs * 1.4, WHITE, 2 * lw)
    out_h = int(round(H * out_width / W))          # keep the aspect ratio (4:3 sensors too)
    return cv2.resize(vis, (out_width, out_h), interpolation=cv2.INTER_AREA)
