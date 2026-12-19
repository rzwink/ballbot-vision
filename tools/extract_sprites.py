#!/usr/bin/env python3
"""Cut ball sprites (PNG with alpha) and ball-free backgrounds out of camera frames.

python3 tools/extract_sprites.py frame1.jpg [frame2.jpg ...]
Balls are found with YOLOv11x (whole frame + 3x3 zoom grid), cut out with a
round alpha mask, and erased from the frame with inpainting.
"""
import sys
from pathlib import Path
import cv2
from ballbot_vision.models import find_model
import numpy as np
from hailo_platform import (HEF, VDevice, HailoStreamInterface, InferVStreams, ConfigureParams,
                            InputVStreamParams, OutputVStreamParams, FormatType)

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
DATA = ROOT / "testdata"          # generated clips and results (not in git)
ASSETS = HERE / "assets"          # ball sprites, grass photos


def lb(img, S=640):
    h, w = img.shape[:2]; s = min(S / w, S / h); nw, nh = round(w * s), round(h * s)
    px, py = (S - nw) // 2, (S - nh) // 2
    o = np.full((S, S, 3), 114, np.uint8)
    o[py:py + nh, px:px + nw] = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_CUBIC if s > 1 else cv2.INTER_AREA)
    return o, s, px, py


hef = HEF(str(find_model("yolov11x")))
ii, oi = hef.get_input_vstream_infos()[0], hef.get_output_vstream_infos()[0]
with VDevice() as t:
    ng = t.configure(hef, ConfigureParams.create_from_hef(hef, interface=HailoStreamInterface.PCIe))[0]
    with InferVStreams(ng, InputVStreamParams.make(ng, format_type=FormatType.UINT8),
                       OutputVStreamParams.make(ng, format_type=FormatType.FLOAT32)) as p, ng.activate(ng.create_params()):
        for path in sys.argv[1:]:
            f = cv2.imread(path); H, W = f.shape[:2]; rgb = cv2.cvtColor(f, cv2.COLOR_BGR2RGB)
            views = [(0, 0, W, H)] + [(x, y, 720, 720) for x in np.linspace(0, W - 720, 3).astype(int)
                                      for y in np.linspace(0, H - 720, 2).astype(int)]
            imgs, maps = [], []
            for x, y, w, h in views:
                o, s, px, py = lb(rgb[y:y + h, x:x + w]); imgs.append(o); maps.append((s, px, py, x, y))
            res = p.infer({ii.name: np.stack(imgs)})[oi.name]
            dets = []
            for (s, px, py, ox, oy), r in zip(maps, res):
                for y1, x1, y2, x2, sc in r[32]:
                    if sc >= 0.2:
                        dets.append(((x1 + x2) / 2 * 640 / s - px / s + ox, (y1 + y2) / 2 * 640 / s - py / s + oy,
                                     max(x2 - x1, y2 - y1) * 640 / s, float(sc)))
            dets.sort(key=lambda d: -d[3]); balls = []
            for d in dets:
                if all(np.hypot(d[0] - b[0], d[1] - b[1]) > 0.5 * max(d[2], b[2]) for b in balls):
                    balls.append(d)
            mask = np.zeros((H, W), np.uint8)
            stem = Path(path).stem
            for i, (cx, cy, d, sc) in enumerate(balls):
                r = d / 2; pad = int(r * 1.3) + 2
                cv2.circle(mask, (int(cx), int(cy)), int(r * 1.25), 255, -1)   # always erase from background
                if sc < 0.5:
                    print(f"{path}: weak ball ({sc:.0%}) at ({cx:.0f},{cy:.0f}) erased, no sprite"); continue
                x0, y0 = int(cx - pad), int(cy - pad)
                if x0 < 0 or y0 < 0 or x0 + 2 * pad > W or y0 + 2 * pad > H:
                    continue
                crop = f[y0:y0 + 2 * pad, x0:x0 + 2 * pad].copy()
                a = np.zeros(crop.shape[:2], np.uint8)
                cv2.circle(a, (pad, pad), int(r * 0.98), 255, -1, cv2.LINE_AA)
                a = cv2.GaussianBlur(a, (3, 3), 0)
                # mean colour tells soccer (yellow-green) from red ball
                hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
                hue = hsv[..., 0][(a > 128) & (hsv[..., 1] > 80)]      # saturated pixels only
                red = np.mean((hue < 12) | (hue > 165)) if hue.size else 0
                kind = "red" if red > 0.5 else "soccer"
                out = ASSETS / "sprites" / f"{kind}_{stem}_{i}_{int(d)}px.png"
                cv2.imwrite(str(out), np.dstack([crop, a]))
                print(f"{path}: {kind} ball at ({cx:.0f},{cy:.0f}) {d:.0f}px score {sc:.0%} -> {out.name}")
            bg = cv2.inpaint(f, mask, 9, cv2.INPAINT_TELEA) if mask.any() else f
            cv2.imwrite(str(DATA / "backgrounds" / f"{stem}_clean.jpg"), bg, [cv2.IMWRITE_JPEG_QUALITY, 95])
            print(f"{path}: {len(balls)} ball(s) removed -> backgrounds/{stem}_clean.jpg")
