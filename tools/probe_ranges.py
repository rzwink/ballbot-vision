#!/usr/bin/env python3
"""Per-ball detection score vs. view type on one frame of a field clip (raw detector, no tracking).
python3 tools/probe_ranges.py [clip] [hef] [frame]"""
import sys, csv
import cv2, numpy as np
from ballbot_vision.models import find_model
from hailo_platform import (HEF, VDevice, HailoStreamInterface, InferVStreams, ConfigureParams,
                            InputVStreamParams, OutputVStreamParams, FormatType)
clip = sys.argv[1] if len(sys.argv) > 1 else 'testdata/field_ranges_1920/field_ranges.mp4'
hefp = str(find_model(sys.argv[2] if len(sys.argv) > 2 else 'yolov11m'))
fr = int(sys.argv[3]) if len(sys.argv) > 3 else 1
c = cv2.VideoCapture(clip); c.set(1, fr - 1); ok, f = c.read(); rgb = cv2.cvtColor(f, cv2.COLOR_BGR2RGB); H, W = f.shape[:2]
gt = [r for r in csv.DictReader(open(clip.replace('.mp4', '_gt.csv'))) if int(r['frame']) == fr]
def lb(img, S=640):
    h, w = img.shape[:2]; s = min(S / w, S / h); nw, nh = round(w * s), round(h * s); px, py = (S - nw) // 2, (S - nh) // 2
    o = np.full((S, S, 3), 114, np.uint8); o[py:py + nh, px:px + nw] = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_CUBIC if s > 1 else cv2.INTER_AREA); return o, s, px, py
hef = HEF(hefp); ii = hef.get_input_vstream_infos()[0]; oi = hef.get_output_vstream_infos()[0]
views = {'full': [(0, 0, W, H)]}
for z in (1, 2, 3):
    side = int(640 / z)
    views[f'tiles x{z}'] = [(x, y, side, side) for x in range(0, W - side + 1, side // 2) for y in range(0, H - side + 1, side // 2)] + \
                          [(W - side, y, side, side) for y in range(0, H - side + 1, side // 2)]
with VDevice() as t:
    ng = t.configure(hef, ConfigureParams.create_from_hef(hef, interface=HailoStreamInterface.PCIe))[0]
    with InferVStreams(ng, InputVStreamParams.make(ng, format_type=FormatType.UINT8), OutputVStreamParams.make(ng, format_type=FormatType.FLOAT32)) as p, ng.activate(ng.create_params()):
        res = {}
        for name, vs in views.items():
            best = [0.0] * len(gt)
            for i in range(0, len(vs), 8):
                chunk = vs[i:i + 8]; ims, maps = [], []
                for x, y, w, h in chunk:
                    o, s, px, py = lb(rgb[y:y + h, x:x + w]); ims.append(o); maps.append((s, px, py, x, y))
                out = p.infer({ii.name: np.stack(ims)})[oi.name]
                for (s, px, py, x, y), r in zip(maps, out):
                    for y1, x1, y2, x2, sc in r[32]:
                        cx = ((x1 + x2) / 2 * 640 - px) / s + x; cy = ((y1 + y2) / 2 * 640 - py) / s + y
                        for k, g in enumerate(gt):
                            if np.hypot(cx - float(g['cx']), cy - float(g['cy'])) < max(10, float(g['diam'])):
                                best[k] = max(best[k], sc)
            res[name] = best
print(f"{clip.split('/')[-1]} frame {fr}, {hefp}")
print(f"{'dist':>6} {'px':>5}  " + "  ".join(f"{n:>9}" for n in views))
for k, g in sorted(enumerate(gt), key=lambda kg: float(kg[1]['dist'])):
    print(f"{float(g['dist']):5.0f}m {float(g['diam']):5.1f}  " + "  ".join(f"{res[n][k]:9.0%}" if res[n][k] else f"{'-':>9}" for n in views))
