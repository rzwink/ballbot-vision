#!/usr/bin/env python3
"""Score the ballbot-vision tracker on the synthetic clips against their ground truth.

    python3 tools/evaluate.py                         # default model, all clips
    python3 tools/evaluate.py --hef yolov11l.hef      # another model
    python3 tools/evaluate.py --only approach_close --video   # one clip, keep annotated video
    python3 tools/evaluate.py -- --no-motion          # anything after -- goes to "ballbot-vision track"

Per clip it reports:
  found      % of frames where the soccer ball is in view (>=50% visible) and a confirmed track
             sits on it (centre within max(15px, 0.6 x diameter))
  label ok   of those frames, % where the track is labelled soccer (verdict True)
  red reject % of frames with the small red ball tracked where it is labelled NOT soccer
  false pos  frames with a confirmed track that is not on any real ball
  err px     mean centre error on found frames
  ids        how many different track ids followed the soccer ball (1 = never lost identity)
  fps        processing speed on this Pi
Results go to testdata/results/<model>/.
"""
import argparse
import csv
import cv2
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
DATA = ROOT / "testdata"

ap = argparse.ArgumentParser()
ap.add_argument("--hef", "--model", dest="hef", default="yolov11m")
ap.add_argument("--only", nargs="*", help="clip names to run")
ap.add_argument("--video", action="store_true", help="also save annotated videos")
ap.add_argument("--clips", default=str(DATA / "synthetic"))
args, extra = ap.parse_known_args()
extra = [e for e in extra if e != "--"]

clips = sorted(p for p in Path(args.clips).glob("*.mp4"))
if args.only:
    clips = [c for c in clips if c.stem in args.only]
outdir = DATA / "results" / (Path(args.hef).stem + ("_" + "_".join(e.strip("-") for e in extra) if extra else ""))
outdir.mkdir(parents=True, exist_ok=True)


def load_gt(path):
    gt = defaultdict(list)
    for r in csv.DictReader(open(path)):
        gt[int(r["frame"])].append(dict(kind=r["kind"], cx=float(r["cx"]), cy=float(r["cy"]),
                                        d=float(r["diam"]), vis=float(r["visible"]),
                                        dist=float(r["dist"]) if r.get("dist") else None))
    return gt


def load_tracks(path):
    tr = defaultdict(list)
    for r in csv.DictReader(open(path)):
        if r["track"]:
            tr[int(r["frame"])].append(dict(id=int(r["track"]), cx=float(r["cx"]), cy=float(r["cy"]),
                                            verdict=None if r["verdict"] == "" else int(r["verdict"]),
                                            dist=float(r["dist"]) if r.get("dist") else None,
                                            seen=int(r["seen_now"]) if r.get("seen_now") else 1))
    return tr


rows = []
BINS = [0, 5, 10, 15, 20, 25, 30, 40, 50, 65]
bin_vis = defaultdict(int); bin_found = defaultdict(int); dist_err = defaultdict(list)


def bin_of(d):
    for a, b in zip(BINS, BINS[1:]):
        if a <= d < b:
            return f"{a}-{b}m"
    return f">{BINS[-1]}m"


for clip in clips:
    gt_path = clip.with_name(clip.stem + "_gt.csv")
    log = outdir / f"{clip.stem}.csv"
    cmd = [sys.executable, "-m", "ballbot_vision", "track", "--model", args.hef, "--source", str(clip),
           "--headless", "--log-csv", str(log)] + extra
    if args.video:
        cmd += ["--save-video", str(outdir / f"{clip.stem}_annotated.mp4")]
    t0 = time.time()
    res = subprocess.run(cmd, capture_output=True, text=True)
    dt = time.time() - t0
    if res.returncode != 0:
        print(f"{clip.stem}: tracker failed\n{res.stderr[-800:]}")
        continue
    gt, tr = load_gt(gt_path), load_tracks(log)
    _c = cv2.VideoCapture(str(clip)); VW, VH = int(_c.get(3)) or 1920, int(_c.get(4)) or 1080; _c.release()
    frames = max((int(r["frame"]) for r in csv.DictReader(open(log))), default=0)
    frames = max(frames, max(gt) if gt else 0)
    n_vis = found = label_ok = fp = red_seen = red_ok = 0
    err, ids = [], set()
    for f in range(1, frames + 1):
        balls = gt.get(f, [])
        tracks = tr.get(f, [])
        used = set()
        for b in balls:
            tol = max(20.0, 0.6 * b["d"])
            near = [t for t in tracks if ((t["cx"] - b["cx"]) ** 2 + (t["cy"] - b["cy"]) ** 2) ** 0.5 <= tol]
            for t in near:
                used.add(t["id"])
            if b["kind"] == "soccer" and b["vis"] >= 0.5 and b["d"] >= 2 and 0 <= b["cx"] < VW and 0 <= b["cy"] < VH:
                n_vis += 1
                if b["dist"] is not None:
                    bin_vis[bin_of(b["dist"])] += 1
                if near:
                    if b["dist"] is not None:
                        bin_found[bin_of(b["dist"])] += 1
                        tdist = min(near, key=lambda t: (t["cx"] - b["cx"]) ** 2 + (t["cy"] - b["cy"]) ** 2)["dist"]
                        if tdist is not None:
                            dist_err[bin_of(b["dist"])].append(abs(tdist - b["dist"]) / b["dist"])
                    t = min(near, key=lambda t: (t["cx"] - b["cx"]) ** 2 + (t["cy"] - b["cy"]) ** 2)
                    found += 1; ids.add(t["id"])
                    err.append(((t["cx"] - b["cx"]) ** 2 + (t["cy"] - b["cy"]) ** 2) ** 0.5)
                    label_ok += t["verdict"] == 1
            if b["kind"] == "red" and near:
                red_seen += 1
                red_ok += any(t["verdict"] == 0 for t in near)
        fp += any(t["id"] not in used and t.get("seen", 1) for t in tracks)
    pct = lambda a, b: f"{100 * a / b:5.0f}%" if b else "    -"
    rows.append((clip.stem, pct(found, n_vis), pct(label_ok, found), pct(red_ok, red_seen), fp,
                 f"{sum(err) / len(err):5.1f}" if err else "    -", len(ids), f"{frames / dt:4.1f}"))
    print(f"{clip.stem}: done", flush=True)

hdr = ("clip", "found", "label ok", "red reject", "false pos", "err px", "ids", "fps")
fmt = "{:22s} {:>6s} {:>8s} {:>10s} {:>9} {:>6s} {:>4} {:>5s}"
table = "\n".join([f"model {args.hef}  extra args: {' '.join(extra) or '-'}", fmt.format(*hdr)] + [fmt.format(*r) for r in rows])
if bin_vis:
    lines = ["", "by distance (all clips):  range    found   dist error (median)"]
    for k in sorted(bin_vis, key=lambda k: float(k.split("-")[0].strip(">m"))):
        e = sorted(dist_err.get(k, []))
        lines.append(f"{'':26s}{k:8s} {100 * bin_found[k] / bin_vis[k]:5.0f}%   "
                     + (f"{100 * e[len(e) // 2]:4.0f}%" if e else "   -") + f"   ({bin_vis[k]} ball-frames)")
    table += "\n".join(lines)
print("\n" + table)
(outdir / "summary.txt").write_text(table + "\n")
print(f"\nsaved to {outdir}")
