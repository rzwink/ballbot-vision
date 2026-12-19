#!/usr/bin/env python3
"""Synthetic soccer-field clips seen from a ball-fetching robot, with exact ground truth.

    python3 tools/make_field.py [--pitch 12] [--height 0.91] [--hfov 70]

Camera: mounted --height m above the grass, tilted --pitch degrees down, --hfov horizontal FOV,
1920x1080. The field is a regulation 105 x 68 m pitch (origin at the centre spot) with mowing
stripes and all line markings, a tree line and sky beyond. Balls are 22 cm spheres placed on the
grass. Every pixel of the ground is ray-cast, so sizes and positions follow real perspective.

Writes testdata/field/<scenario>.mp4 + <scenario>_gt.csv:
  frame,ball,kind,cx,cy,diam,visible,dist,bearing
dist = metres from the camera to the ball, bearing = degrees (+ = right).
"""
import argparse
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
DATA = ROOT / "testdata"          # generated clips and results (not in git)
ASSETS = HERE / "assets"          # ball sprites, grass photos
ap = argparse.ArgumentParser()
ap.add_argument("--pitch", type=float, default=12.0, help="camera tilt down, degrees")
ap.add_argument("--height", type=float, default=0.91, help="camera height above grass, metres")
ap.add_argument("--hfov", type=float, default=70.0)
ap.add_argument("--exposure-ms", type=float, default=4.0, help="shutter time for motion blur (daylight auto ~1-5 ms)")
ap.add_argument("--width", type=int, default=1920, help="image width (16:9); 1920 = current USB camera mode")
ap.add_argument("--out", default=str(DATA / "field"))
ap.add_argument("--only", nargs="*")
args = ap.parse_args()

W, FPS = args.width, 10
H = W * 9 // 16
F = (W / 2) / np.tan(np.radians(args.hfov / 2))
CX, CY = W / 2, H / 2
HCAM = args.height
BALL_D = 0.22
OUT = Path(args.out)

# ---------------------------------------------------------------- textures
grass_src = cv2.imread(str(ASSETS / "photos" / "soccer_ball_on_grass.jpg"))
strip = np.vstack([grass_src[60:1400, 1420:1900], grass_src[60:1400, 1420:1900][::-1]])     # right side, no ball
tile = np.hstack([strip, strip[:, ::-1]])                                                     # mirrored -> tileable
TEX_M = 0.0012                      # metres per texture pixel (grass blades ~ a few cm)
tex_pyr = [tile.astype(np.float32)]
while tex_pyr[-1].shape[1] > 16:
    tex_pyr.append(cv2.pyrDown(tex_pyr[-1]))
# overall colour of a regulation pitch from afar is a flatter green than the macro photo
GREEN_FAR = np.array([60, 125, 70], np.float32)   # BGR


def field_lines(X, Y):
    """Coverage of white line paint at field coords (metres, origin centre). Returns distance to nearest line."""
    L, Wd = 52.5, 34.0
    d = np.full(X.shape, 99.0, np.float32)

    def seg(x0, y0, x1, y1):
        nonlocal d
        px, py = X - x0, Y - y0
        vx, vy = x1 - x0, y1 - y0
        u = np.clip((px * vx + py * vy) / (vx * vx + vy * vy), 0, 1)
        d = np.minimum(d, np.hypot(px - u * vx, py - u * vy))

    for s in (-1, 1):
        seg(-L, s * Wd, L, s * Wd)                     # touchlines
        seg(s * L, -Wd, s * L, Wd)                     # goal lines
        seg(s * L, -20.16, s * (L - 16.5), -20.16)     # penalty area
        seg(s * L, 20.16, s * (L - 16.5), 20.16)
        seg(s * (L - 16.5), -20.16, s * (L - 16.5), 20.16)
        seg(s * L, -9.16, s * (L - 5.5), -9.16)        # goal area
        seg(s * L, 9.16, s * (L - 5.5), 9.16)
        seg(s * (L - 5.5), -9.16, s * (L - 5.5), 9.16)
    seg(0, -Wd, 0, Wd)                                 # halfway line
    d = np.minimum(d, np.abs(np.hypot(X, Y) - 9.15))   # centre circle
    return d


def render_scene(pose, pitch_off=0.0, roll=0.0, sky_seed=0):
    """pose = (x, y, yaw_deg) of the robot on the field. Returns BGR image and projection helper."""
    bx, by, yaw = pose
    pitch = np.radians(args.pitch + pitch_off)
    yawr = np.radians(yaw)
    rollr = np.radians(roll)
    u, v = np.meshgrid(np.arange(W, dtype=np.float32) - CX, np.arange(H, dtype=np.float32) - CY)
    # camera rays (x right, y down, z forward), apply roll then pitch
    ur = u * np.cos(rollr) + v * np.sin(rollr)
    vr = -u * np.sin(rollr) + v * np.cos(rollr)
    dz, dy = F * np.cos(pitch) - vr * np.sin(pitch), F * np.sin(pitch) + vr * np.cos(pitch)   # dy>0 = down
    dx = ur
    ground = dy > 1e-3
    t = np.where(ground, HCAM / np.maximum(dy, 1e-3), 0)
    fwd, lat = dz * t, dx * t                        # metres ahead / to the right
    # robot frame -> field frame (yaw 0 = facing +X)
    X = bx + fwd * np.cos(yawr) - lat * np.sin(yawr)
    Y = by + fwd * np.sin(yawr) + lat * np.cos(yawr)
    dist = np.hypot(fwd, lat)
    foot = np.where(ground, dist / F * (1 + dist / HCAM * 0.15), 1)   # metres covered by one pixel (grazing angle)
    # grass: pick pyramid level by footprint, sample, fade to flat far colour
    img = np.zeros((H, W, 3), np.float32)
    lvl = np.clip(np.log2(np.maximum(foot / TEX_M, 1e-6)), 0, len(tex_pyr) - 1)
    for i, tx in enumerate(tex_pyr):
        m = ground & (np.abs(lvl - i) < 1)
        rows = np.where(m.any(axis=1))[0]
        if rows.size == 0:
            continue
        r0, r1 = rows[0], rows[-1] + 1                     # only the rows this level covers
        th, tw = tx.shape[:2]
        mx = ((X[r0:r1] / (TEX_M * 2 ** i)) % tw).astype(np.float32)
        my = ((Y[r0:r1] / (TEX_M * 2 ** i)) % th).astype(np.float32)
        s = cv2.remap(tx, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)
        wgt = np.clip(1 - np.abs(lvl[r0:r1] - i), 0, 1)[..., None] * m[r0:r1, ..., None]
        img[r0:r1] += s * wgt
    far = np.clip((lvl - 3) / 4, 0, 1)[..., None]
    img = img * (1 - far) + GREEN_FAR * far
    # mowing stripes (5 m bands across the pitch) and line paint
    stripe = np.where((np.floor(X / 5.5) % 2) == 0, 1.08, 0.93)[..., None]
    img *= np.where(ground[..., None], stripe, 1)
    g_rows = np.where(ground.any(axis=1))[0]
    cover = np.zeros((H, W), np.float32)
    if g_rows.size:
        r0 = g_rows[0]
        dl = field_lines(X[r0:], Y[r0:])
        fr = foot[r0:]
        cover[r0:] = np.clip((0.06 + fr / 2 - dl) / np.maximum(fr, 1e-3), 0, 1) * np.clip(0.12 / np.maximum(fr, 1e-6), 0, 1)
    cover *= ground
    img = img * (1 - cover[..., None]) + np.array([235, 240, 240], np.float32) * cover[..., None]
    # beyond the pitch: darker rough grass
    off = ground & ((np.abs(X) > 60) | (np.abs(Y) > 40))
    img[off] = img[off] * 0.75
    # sky + tree line above the horizon (horizon = rays with dy ~ 0); trees cover ~0..2.5 deg up
    elev = np.degrees(np.arctan2(-dy, np.hypot(dz, dx)))          # degrees above horizontal
    rng = np.random.default_rng(sky_seed)
    az = (np.degrees(np.arctan2(dx, dz)) + yaw) % 360             # azimuth -> tree height profile
    prof = np.interp(az, np.linspace(0, 360, 721), 1.2 + 1.3 * np.abs(rng.normal(0, 1, 721)).cumsum() % 1.3)
    trees = (~ground) & (elev < prof)
    sky = (~ground) & ~trees
    skyc = np.array([235, 200, 160], np.float32) - np.clip(elev, 0, 30)[..., None] * np.array([3, 2, 1.0])
    img[sky] = skyc[sky]
    tc = np.array([40, 70, 45], np.float32) + rng.normal(0, 10, (H, W, 1)).astype(np.float32)
    img[trees] = tc[trees]
    img = cv2.GaussianBlur(img, (0, 0), 0.5)

    def project(px, py, pz=0.0):
        """field point -> (screen u, v, distance) or None if behind camera."""
        dxw, dyw = px - bx, py - by
        fw = dxw * np.cos(yawr) + dyw * np.sin(yawr)
        lt = -dxw * np.sin(yawr) + dyw * np.cos(yawr)
        down = HCAM - pz
        zc = fw * np.cos(pitch) + down * np.sin(pitch)
        yc = -fw * np.sin(pitch) + down * np.cos(pitch)
        if zc < 0.2:
            return None
        uu, vv = F * lt / zc, F * yc / zc
        u2 = uu * np.cos(rollr) - vv * np.sin(rollr)
        v2 = uu * np.sin(rollr) + vv * np.cos(rollr)
        return CX + u2, CY + v2, float(np.hypot(fw, lt)), float(np.degrees(np.arctan2(lt, fw))), zc

    return img, project


def load_sprite(name):
    return cv2.imread(str(ASSETS / "sprites" / name), cv2.IMREAD_UNCHANGED)


SPR = {"classic": "photo_soccer_ball_on_grass_300px.png", "redwhite": "photo_just_a_soccer_ball_300px.png",
       "yellow": "soccer_hallway_live_0_55px.png", "red": "red_bframe_1_26px.png"}


def draw_ball(img, sprite, u, v, diam, vel=(0, 0), spin=0):
    """Composite a ball sprite of diameter `diam` px centred at (u, v), sub-pixel accurate.
    Works in premultiplied alpha throughout (no division), so small balls get clean anti-aliased
    edges instead of halos. Sprites are brightened to daylight levels."""
    d = diam
    if d < 1:
        return
    ss = 4                                              # supersampling factor
    dd = max(4, int(round(d * ss)))
    s = cv2.resize(sprite, (dd, dd), interpolation=cv2.INTER_AREA if dd < sprite.shape[1] else cv2.INTER_CUBIC).astype(np.float32)
    a = s[..., 3:] / 255.0
    rgb = s[..., :3]
    lum = (rgb * a).sum() / max(a.sum() * 3, 1)         # daylight: lift dim indoor sprites
    rgb = np.clip(rgb * float(np.clip(165 / max(lum, 1), 1.0, 2.2)), 0, 255)
    bl = int(np.hypot(*vel) * args.exposure_ms * FPS / 1000 / 2 * ss)   # half the smear length, supersampled
    pad = bl + int(dd * 0.2) + 2 * ss + 2          # room for the contact shadow
    n = dd + 2 * pad
    pm = np.zeros((n, n, 3), np.float32); al = np.zeros((n, n), np.float32)
    pm[pad:pad + dd, pad:pad + dd] = rgb * a; al[pad:pad + dd, pad:pad + dd] = a[..., 0]
    if spin:
        R = cv2.getRotationMatrix2D((n / 2, n / 2), spin, 1)
        pm = cv2.warpAffine(pm, R, (n, n)); al = cv2.warpAffine(al, R, (n, n))
    if bl >= 2:
        k = np.zeros((2 * bl + 1, 2 * bl + 1), np.float32)
        ang = np.arctan2(vel[1], vel[0])
        cv2.line(k, (int(bl - np.cos(ang) * bl), int(bl - np.sin(ang) * bl)),
                 (int(bl + np.cos(ang) * bl), int(bl + np.sin(ang) * bl)), 1, 1)
        k /= k.sum()
        pm = cv2.filter2D(pm, -1, k); al = cv2.filter2D(al, -1, k)
    # place on a supersampled grid aligned to screen pixels, then box-filter down by ss
    x0f, y0f = u - n / ss / 2, v - n / ss / 2
    X0, Y0 = int(np.floor(x0f)), int(np.floor(y0f))
    ox, oy = int(round((x0f - X0) * ss)), int(round((y0f - Y0) * ss))
    m = int(np.ceil((n + max(ox, oy)) / ss)) + 1
    big_pm = np.zeros((m * ss, m * ss, 3), np.float32); big_al = np.zeros((m * ss, m * ss), np.float32)
    big_pm[oy:oy + n, ox:ox + n] = pm; big_al[oy:oy + n, ox:ox + n] = al
    pm = cv2.resize(big_pm, (m, m), interpolation=cv2.INTER_AREA)
    al = cv2.resize(big_al, (m, m), interpolation=cv2.INTER_AREA)
    sx0, sy0, sx1, sy1 = max(0, X0), max(0, Y0), min(W, X0 + m), min(H, Y0 + m)
    if sx1 <= sx0 or sy1 <= sy0:
        return
    pm = pm[sy0 - Y0:sy1 - Y0, sx0 - X0:sx1 - X0]; al = al[sy0 - Y0:sy1 - Y0, sx0 - X0:sx1 - X0, None]
    roi = img[sy0:sy1, sx0:sx1]
    sh = np.zeros(roi.shape[:2], np.float32)            # contact shadow
    cv2.ellipse(sh, (int(u - sx0), int(v - sy0 + d * 0.45)), (max(1, int(d * 0.5)), max(1, int(d * 0.12))), 0, 0, 360, 1, -1)
    roi *= 1 - (cv2.GaussianBlur(sh, (0, 0), max(0.6, d * 0.08)) * 0.4)[..., None]
    img[sy0:sy1, sx0:sx1] = roi * (1 - al) + pm


def draw_cone(img, project, x, y):
    """Orange training cone (23 cm tall, 19 cm base) as a distractor."""
    base = project(x, y, 0.0); top = project(x, y, 0.23)
    if base is None or top is None:
        return None
    u, v, dist, brg, zc = base
    hw = F * 0.095 / zc
    pts = np.array([[u - hw, v], [u + hw, v], [top[0] + hw * 0.15, top[1]], [top[0] - hw * 0.15, top[1]]], np.int32)
    cv2.fillPoly(img, [pts], (20, 110, 245), cv2.LINE_AA)
    return u, (v + top[1]) / 2, dist


def camera_like(img, rng):
    img = np.clip(img + rng.normal(0, 2.5, img.shape), 0, 255).astype(np.uint8)
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 85])
    return cv2.imdecode(buf, cv2.IMREAD_COLOR)


# ---------------------------------------------------------------- scenarios
# each: n frames; pose(t) -> (x, y, yaw); balls: list of (kind, sprite, x, y) or function of t;
# optional pitch/roll jitter and cones.
def scenarios():
    rng = np.random.default_rng(3)
    S = {}
    # robot near own goal line, centre, facing the far goal (+X)
    S["field_ranges"] = dict(n=40, desc="robot still; 12 balls at 3-60 m (detection range test)",
        pose=lambda t: (-50, 0, 0),
        balls=[("soccer", k, -50 + d, lat) for d, lat, k in
               [(3, -0.6, "classic"), (5, 1.0, "redwhite"), (8, -2.0, "yellow"), (12, 3.5, "classic"),
                (16, -5.0, "redwhite"), (20, 6.0, "classic"), (25, -8.0, "yellow"), (30, 9.0, "classic"),
                (38, -11.0, "redwhite"), (45, 12.0, "classic"), (52, -14.0, "classic"), (60, 4.0, "redwhite")]])
    S["field_drive_to_ball"] = dict(n=120, desc="robot drives 35 m straight at a ball (3 m/s, slowing at the end)",
        pose=lambda t: (-45 + 35 * (1 - (1 - t / 119) ** 1.3) - 0.6, 2.0 * (t / 119) ** 2, 4 * (t / 119) ** 2),
        balls=[("soccer", "classic", -9.0, 2.6)])
    S["field_turn_scan"] = dict(n=120, desc="robot spins 360 deg in place (36 deg/s); 5 balls at 6-35 m around it",
        pose=lambda t: (0, -10, 3 * t),
        balls=[("soccer", "classic", 8, -8), ("soccer", "redwhite", -12, -25), ("soccer", "yellow", -20, 5),
               ("soccer", "classic", 25, 10), ("soccer", "classic", 3, -40 + 0.0)])
    jit = rng.normal(0, 1, (200, 3))
    S["field_bumpy_drive"] = dict(n=100, desc="driving over bumpy grass (pitch/roll +-2 deg) toward 2 balls at 10-25 m",
        pose=lambda t: (-30 + 0.15 * t, 5, 0),
        jitter=lambda t: (2.0 * jit[t, 0], 1.5 * jit[t, 1]),
        balls=[("soccer", "classic", -5, 6), ("soccer", "redwhite", 0, 1)])
    S["field_distractors"] = dict(n=80, desc="orange cones, a small red ball and line markings near one real ball",
        pose=lambda t: (-20 + 0.1 * t, -3, 10 * np.sin(t / 25)),
        balls=[("soccer", "classic", -6, -1), ("red", "red", -9, -6)],
        cones=[(-8, -3), (-10, 0), (-12, -9), (-4, -10), (-14, 3)])
    S["field_empty"] = dict(n=80, desc="no balls; robot drives and turns over lines (false-positive test)",
        pose=lambda t: (-48 + 0.3 * t, -15 + 0.1 * t, 20 * np.sin(t / 15)), balls=[])
    return S


def main():
    OUT.mkdir(exist_ok=True, parents=True)
    sprites = {k: load_sprite(v) for k, v in SPR.items()}
    for name, sc in scenarios().items():
        if args.only and name not in args.only:
            continue
        rng = np.random.default_rng(abs(hash(name)) % 2**32)
        vw = cv2.VideoWriter(str(OUT / f"{name}.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (W, H))
        gt = open(OUT / f"{name}_gt.csv", "w")
        gt.write("frame,ball,kind,cx,cy,diam,visible,dist,bearing\n")
        prev = {}
        for t in range(sc["n"]):
            pose = sc["pose"](t)
            po, ro = sc["jitter"](t) if "jitter" in sc else (0.0, 0.0)
            img, project = render_scene(pose, po, ro, sky_seed=1)
            for (cx_, cy_) in sc.get("cones", []):
                draw_cone(img, project, cx_, cy_)
            # draw far balls first so near ones overlap correctly
            items = []
            for i, (kind, spr, x, y) in enumerate(sc["balls"]):
                dia = BALL_D if kind == "soccer" else 0.10
                p = project(x, y, dia / 2)
                if p is None:
                    continue
                u, v, dist, brg, zc = p
                items.append((dist, i, kind, spr, u, v, F * dia / zc, brg))
            for dist, i, kind, spr, u, v, d, brg in sorted(items, reverse=True):
                vel = (u - prev[i][0], v - prev[i][1]) if i in prev else (0, 0)
                prev[i] = (u, v)
                inside = -d / 2 < u < W + d / 2 and -d / 2 < v < H + d / 2
                if inside:
                    draw_ball(img, sprites[spr], u, v, d, vel, spin=(t * 7 * i) % 360)
                vis = 1.0 if (d / 2 <= u <= W - d / 2 and d / 2 <= v <= H - d / 2) else (0.5 if inside else 0.0)
                gt.write(f"{t + 1},{i},{kind},{u:.1f},{v:.1f},{d:.2f},{vis:.2f},{dist:.2f},{brg:.1f}\n")
            vw.write(camera_like(img, rng))
        vw.release(); gt.close()
        print(f"{name:22s} {sc['desc']}", flush=True)
    (OUT / "README.txt").write_text(
        f"Synthetic field clips from make_field.py: camera {HCAM} m high, pitched {args.pitch} deg down, "
        f"HFOV {args.hfov} deg, {W}x{H} @ {FPS} fps.\nGround truth: <name>_gt.csv "
        "(frame,ball,kind,cx,cy,diam,visible,dist,bearing).\n\n" +
        "\n".join(f"{n}: {s['desc']}" for n, s in scenarios().items()) + "\n")


if __name__ == "__main__":
    main()
