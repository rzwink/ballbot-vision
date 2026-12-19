#!/usr/bin/env python3
"""Make synthetic test videos with exact ground truth, from real backgrounds + real ball sprites.

    python3 tools/make_synthetic.py            # writes testdata/synthetic/<scenario>.mp4 + _gt.csv

Each scenario is 80 frames at 10 fps (the tracker's real-world speed), 1920x1080.
Ground truth CSV: frame,ball,kind,cx,cy,diam,visible   (visible = fraction of the ball not hidden)
kind is "soccer" or "red" (red = small ~10 cm ball that should be rejected by the size check).

Realism: simulated camera (pan / shake / rotate / zoom) applied to the whole scene, rolling ball
rotation, soft shadow, motion blur from screen speed, brightness matched to the background,
sensor noise and JPEG compression like the USB camera's MJPG stream.
"""
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
DATA = ROOT / "testdata"          # generated clips and results (not in git)
ASSETS = HERE / "assets"          # ball sprites, grass photos
OUT = DATA / "synthetic"
W, H, FPS, N = 1920, 1080, 10, 80
WORLD = 1.3            # background is enlarged so the camera can pan around inside it


def load_sprite(name):
    s = cv2.imread(str(ASSETS / "sprites" / name), cv2.IMREAD_UNCHANGED)
    if s is None:
        raise SystemExit(f"missing sprite {name}")
    return s


def load_world(name):
    bg = cv2.imread(str(DATA / "backgrounds" / name))
    return cv2.resize(bg, (int(W * WORLD), int(H * WORLD)), interpolation=cv2.INTER_CUBIC)


def cam_matrix(cx, cy, angle=0.0, zoom=1.0):
    """World -> screen affine for a camera looking at world point (cx, cy)."""
    M = cv2.getRotationMatrix2D((cx, cy), angle, zoom)
    M[0, 2] += W / 2 - cx
    M[1, 2] += H / 2 - cy
    return M


def render_ball(img, sprite, cx, cy, diam, spin_deg, vel, occluders, rng):
    """Draw sprite centred at screen (cx, cy) with diameter diam. Returns visible fraction (0..1)."""
    d = int(round(diam))
    if d < 4:
        return 0.0
    pad = int(d * 0.6) + 6 + int(abs(vel[0]) + abs(vel[1]))
    size = d + 2 * pad
    spr = cv2.resize(sprite, (d, d), interpolation=cv2.INTER_CUBIC if d > sprite.shape[1] else cv2.INTER_AREA)
    canvas = np.zeros((size, size, 4), np.float32)
    canvas[pad:pad + d, pad:pad + d] = spr.astype(np.float32)
    R = cv2.getRotationMatrix2D((size / 2, size / 2), spin_deg, 1.0)          # rolling spin
    canvas = cv2.warpAffine(canvas, R, (size, size), flags=cv2.INTER_LINEAR)
    # motion blur along the screen velocity (shutter open ~40% of a frame)
    blur_len = int(np.hypot(*vel) * 0.4)
    if blur_len >= 2:
        k = np.zeros((blur_len * 2 + 1, blur_len * 2 + 1), np.float32)
        ang = np.arctan2(vel[1], vel[0])
        p0 = (blur_len - np.cos(ang) * blur_len, blur_len - np.sin(ang) * blur_len)
        p1 = (blur_len + np.cos(ang) * blur_len, blur_len + np.sin(ang) * blur_len)
        cv2.line(k, tuple(map(int, p0)), tuple(map(int, p1)), 1.0, 1)
        k /= k.sum()
        rgb_p = canvas[..., :3] * (canvas[..., 3:] / 255.0)                    # premultiplied
        rgb_p = cv2.filter2D(rgb_p, -1, k)
        a = cv2.filter2D(canvas[..., 3], -1, k)
        canvas = np.dstack([rgb_p / np.maximum(a[..., None] / 255.0, 1e-3), a])
    x0, y0 = int(round(cx - size / 2)), int(round(cy - size / 2))
    # clip to screen
    sx0, sy0, sx1, sy1 = max(0, x0), max(0, y0), min(W, x0 + size), min(H, y0 + size)
    if sx1 <= sx0 or sy1 <= sy0:
        return 0.0
    c = canvas[sy0 - y0:sy1 - y0, sx0 - x0:sx1 - x0]
    roi = img[sy0:sy1, sx0:sx1].astype(np.float32)
    # soft shadow under the ball
    sh = np.zeros(roi.shape[:2], np.float32)
    cv2.ellipse(sh, (int(cx - sx0), int(cy - sy0 + d * 0.45)), (max(1, int(d * 0.45)), max(1, int(d * 0.12))),
                0, 0, 360, 1.0, -1)
    sh = cv2.GaussianBlur(sh, (0, 0), max(1, d * 0.08)) * 0.35
    roi *= (1 - sh[..., None])
    # match brightness to the surroundings a little
    a = c[..., 3:] / 255.0
    ball_mean = (c[..., :3] * a).sum() / max(a.sum() * 3, 1)
    bg_mean = roi.mean()
    gain = float(np.clip((bg_mean / max(ball_mean, 1)) ** 0.4, 0.6, 1.25))
    # occluders hide part of the ball: zero alpha where an occluder covers the screen
    full = a.sum()
    for (ox0, oy0, ox1, oy1) in occluders:
        ix0, iy0 = max(ox0, sx0) - sx0, max(oy0, sy0) - sy0
        ix1, iy1 = min(ox1, sx1) - sx0, min(oy1, sy1) - sy0
        if ix1 > ix0 and iy1 > iy0:
            a[iy0:iy1, ix0:ix1] = 0
    vis = float(a.sum() / full) if full > 0 else 0.0
    roi = roi * (1 - a) + np.clip(c[..., :3] * gain, 0, 255) * a
    img[sy0:sy1, sx0:sx1] = roi.astype(np.uint8)
    return vis


def draw_occluders(img, occluders, rng):
    for (x0, y0, x1, y1) in occluders:
        x0c, y0c, x1c, y1c = max(0, x0), max(0, y0), min(W, x1), min(H, y1)
        if x1c > x0c and y1c > y0c:
            tex = rng.normal(0, 6, (y1c - y0c, x1c - x0c, 1))
            img[y0c:y1c, x0c:x1c] = np.clip(np.array([28, 40, 58]) + tex, 0, 255).astype(np.uint8)  # dark wood post


def camera_like(img, rng):
    img = cv2.GaussianBlur(img, (0, 0), 0.6)
    img = np.clip(img.astype(np.float32) + rng.normal(0, 2.5, img.shape), 0, 255).astype(np.uint8)
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 85])
    return cv2.imdecode(buf, cv2.IMREAD_COLOR)


# ---------------------------------------------------------------- scenarios
# Each returns, per frame t: camera (cx, cy, angle, zoom) in world coords, list of balls
# (kind, sprite, world_x, world_y, world_diam), and occluders as world rectangles.
WC = (W * WORLD / 2, H * WORLD / 2)        # world centre
SOCCER_CAM = ["soccer_hallway_live_0_55px.png", "soccer_bframe_0_52px.png", "soccer_dframe_0_50px.png"]
SOCCER_PHOTO = ["photo_just_a_soccer_ball_300px.png", "photo_soccer_ball_on_grass_300px.png"]
RED = "red_bframe_1_26px.png"


# where the real ball sat on the floor in each background (screen px) -> world coords (x WORLD, re-centred
# because the camera looks at the world centre). Ball paths are built around these so balls stay on the floor.
FLOOR = {"hallway_live_clean.jpg": (673, 395), "bframe_clean.jpg": (822, 425),
         "dframe_clean.jpg": (1027, 515), "frame_clean.jpg": (854, 560)}


def anchor(bg):
    x, y = FLOOR[bg]
    return x * WORLD, y * WORLD


def lerp(a, b, u):
    return a + (b - a) * u


def scenarios():
    rng = np.random.default_rng(7)
    S = {}

    A = {k: anchor(k) for k in FLOOR}
    hl, bf, df, fr = A["hallway_live_clean.jpg"], A["bframe_clean.jpg"], A["dframe_clean.jpg"], A["frame_clean.jpg"]

    S["static_roll_far"] = dict(bg="hallway_live_clean.jpg", desc="still camera, ball rolls slowly across the far floor (~50px)",
        cam=lambda t: (WC[0], WC[1], 0, 1),
        balls=lambda t: [("soccer", SOCCER_CAM[0], lerp(hl[0] - 150, hl[0] + 120, t / N), hl[1] + 10, 50)])
    S["approach_close"] = dict(bg="bframe_clean.jpg", desc="ball rolls toward the camera, 40px -> 420px",
        cam=lambda t: (WC[0], WC[1], 0, 1),
        balls=lambda t: [("soccer", SOCCER_PHOTO[0], lerp(bf[0], bf[0] - 150, t / N),
                          lerp(bf[1], bf[1] + 600, (t / N) ** 1.6), 40 * (420 / 40) ** ((t / N) ** 1.4))])
    S["pan_left_right"] = dict(bg="dframe_clean.jpg", desc="camera pans +-260px while ball rolls slowly (~55px)",
        cam=lambda t: (WC[0] + 260 * np.sin(2 * np.pi * t / 40), WC[1], 0, 1),
        balls=lambda t: [("soccer", SOCCER_CAM[2], lerp(df[0] - 150, df[0] + 150, t / N), df[1] + 20, 55)])
    jit = rng.normal(0, 1, (N + 5, 3))
    S["handheld_shake"] = dict(bg="frame_clean.jpg", desc="hand-held jitter (+-15px, +-2 deg), ball moving (~70px)",
        cam=lambda t: (WC[0] + 15 * jit[t, 0], WC[1] + 15 * jit[t, 1], 2 * jit[t, 2], 1),
        balls=lambda t: [("soccer", SOCCER_CAM[1], lerp(fr[0] + 150, fr[0] - 150, t / N), fr[1] + 60, 70)])
    S["fast_kick_blur"] = dict(bg="hallway_live_clean.jpg", desc="fast ball, 70px/frame with motion blur (~60px)",
        cam=lambda t: (WC[0], WC[1], 0, 1),
        balls=lambda t: [("soccer", SOCCER_CAM[0], hl[0] - 250 + ((t * 70) % 500), hl[1] + 40 - 15 * np.sin(t / 3), 60)])
    S["occluded_pass"] = dict(bg="dframe_clean.jpg", desc="ball rolls behind a post (fully hidden ~8 frames) and back out",
        cam=lambda t: (WC[0], WC[1], 0, 1),
        balls=lambda t: [("soccer", SOCCER_CAM[2], lerp(df[0] - 300, df[0] + 300, t / N), df[1] + 20, 60)],
        occ=[(df[0] - 60, df[1] - 400, df[0] + 60, df[1] + 700)])
    S["two_balls_distractor"] = dict(bg="bframe_clean.jpg", desc="soccer ball (~55px) + small red ball (~28px) both moving",
        cam=lambda t: (WC[0] + 60 * np.sin(t / 12), WC[1], 0, 1),
        balls=lambda t: [("soccer", SOCCER_CAM[1], lerp(bf[0] - 150, bf[0] + 120, t / N), bf[1] + 10, 55),
                         ("red", RED, lerp(bf[0] + 150, bf[0] - 120, t / N), bf[1] + 30, 28)])
    S["zoom_in_out"] = dict(bg="hallway_live_clean.jpg", desc="camera zooms 1.0x -> 1.7x -> 1.0x, ball still (~45px at 1x)",
        cam=lambda t: (hl[0], hl[1], 0, 1 + 0.7 * np.sin(np.pi * t / N)),
        balls=lambda t: [("soccer", SOCCER_CAM[0], hl[0], hl[1] + 10, 45)])
    S["classic_ball_mid"] = dict(bg="frame_clean.jpg", desc="black/white classic ball, mid distance (~90px), curving path",
        cam=lambda t: (WC[0], WC[1], 0, 1),
        balls=lambda t: [("soccer", SOCCER_PHOTO[1], fr[0] + 120 * np.cos(t / 14), fr[1] + 150 + 60 * np.sin(t / 9), 90)])
    S["empty_pan"] = dict(bg="bframe_clean.jpg", desc="no ball at all, camera pans and shakes (false-positive test)",
        cam=lambda t: (WC[0] + 220 * np.sin(2 * np.pi * t / 50) + 8 * jit[t, 0], WC[1] + 8 * jit[t, 1], jit[t, 2], 1),
        balls=lambda t: [])
    return S


def main():
    OUT.mkdir(exist_ok=True)
    sprites = {}
    for name, sc in scenarios().items():
        rng = np.random.default_rng(abs(hash(name)) % 2**32)
        world = load_world(sc["bg"])
        vw = cv2.VideoWriter(str(OUT / f"{name}.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (W, H))
        gt = open(OUT / f"{name}_gt.csv", "w")
        gt.write("frame,ball,kind,cx,cy,diam,visible\n")
        prev = {}
        for t in range(N):
            cx, cy, ang, zoom = sc["cam"](t)
            M = cam_matrix(cx, cy, ang, zoom)
            img = cv2.warpAffine(world, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
            occ = []
            for (x0, y0, x1, y1) in sc.get("occ", []):
                p0 = M @ np.array([x0, y0, 1.0]); p1 = M @ np.array([x1, y1, 1.0])
                occ.append((int(min(p0[0], p1[0])), int(min(p0[1], p1[1])), int(max(p0[0], p1[0])), int(max(p0[1], p1[1]))))
            for i, (kind, spr, wx, wy, wd) in enumerate(sc["balls"](t)):
                if spr not in sprites:
                    sprites[spr] = load_sprite(spr)
                sx, sy = M @ np.array([wx, wy, 1.0])
                d = wd * zoom
                vel = (sx - prev[i][0], sy - prev[i][1]) if i in prev else (0.0, 0.0)
                prev[i] = (sx, sy)
                spin = -np.degrees(wx / max(wd / 2, 1))          # rolling: spin follows distance travelled
                vis = render_ball(img, sprites[spr], sx, sy, d, spin, vel, occ, rng)
                gt.write(f"{t + 1},{i},{kind},{sx:.1f},{sy:.1f},{d:.1f},{vis:.2f}\n")
            draw_occluders(img, occ, rng)
            vw.write(camera_like(img, rng))
        vw.release(); gt.close()
        print(f"{name:22s} {sc['desc']}")
    (OUT / "README.txt").write_text(
        "Synthetic test clips made by make_synthetic.py (10 fps, 80 frames, 1920x1080).\n"
        "Ground truth per clip in <name>_gt.csv: frame,ball,kind,cx,cy,diam,visible.\n\n" +
        "\n".join(f"{n}: {s['desc']}" for n, s in scenarios().items()) + "\n")


if __name__ == "__main__":
    main()
