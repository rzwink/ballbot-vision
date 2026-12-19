"""Command line: ``ballbot-vision track ...`` and ``ballbot-vision download ...``."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from . import __version__
from .config import TrackerConfig
from .models import DEFAULT_MODELS, DETECTORS, ZOO_VERSION, download, model_dir

TRACK_HELP = """\
examples:
  ballbot-vision track                                     # USB camera, live window (q quits)
  ballbot-vision track --field --device /dev/video0 --width 4656 --height 3496 --hfov 66
  ballbot-vision track --source clip.mp4 --headless --log-csv out.csv --save-video out.mp4
"""


def _track_parser(sub):
    p = sub.add_parser("track", help="track balls from a camera or a video file",
                       epilog=TRACK_HELP, formatter_class=argparse.RawDescriptionHelpFormatter)
    d = TrackerConfig()
    g = p.add_argument_group("input / output")
    g.add_argument("--model", "--hef", default="yolov11m", help="detector: model name or .hef path (default yolov11m)")
    g.add_argument("--device", default="/dev/video0", help="camera device")
    g.add_argument("--width", type=int, default=1920, help="camera mode width (Arducam 16MP full sensor: 4656)")
    g.add_argument("--height", type=int, default=1080, help="camera mode height (Arducam 16MP full sensor: 3496)")
    g.add_argument("--source", help="video file or folder of images instead of the camera")
    g.add_argument("--file-fps", type=float, default=10.0,
                   help="for --source: the rate the tracker is assumed to run at; a 30 fps video is stepped "
                        "every 3rd frame, and timers follow video time")
    g.add_argument("--log-csv", help="write per-frame results of confirmed balls to this CSV")
    g.add_argument("--log-dets", help="write every raw detection to this CSV (for tuning)")
    g.add_argument("--save-video", help="write the annotated output to this video file (mp4)")
    g.add_argument("--headless", action="store_true", help="no window")
    g.add_argument("--debug", action="store_true", help="draw search tiles, zooms, horizon, raw detections")
    g.add_argument("--seconds", type=float, default=0, help="stop after this many seconds")

    g = p.add_argument_group("tracking")
    g.add_argument("--threshold", type=float, default=d.threshold, help="min detection score (floor 0.2)")
    g.add_argument("--confirm", type=int, default=d.confirm, help="sightings in the last 5 frames to confirm")
    g.add_argument("--coast", type=int, default=d.coast, help="frames a confirmed ball survives unseen")
    g.add_argument("--batch", type=int, default=d.batch, help="Hailo batch size")
    g.add_argument("--no-zoom", action="store_true", help="no zoomed crops around tracked balls")
    g.add_argument("--min-crop", type=int, default=d.min_crop, help="smallest zoom crop, camera pixels")
    g.add_argument("--full-every", type=int, default=d.full_every,
                   help="while locked on, look at the whole frame only every Nth frame")
    g.add_argument("--no-motion", action="store_true", help="no camera-motion compensation")

    g = p.add_argument_group("size check")
    g.add_argument("--no-size", action="store_true", help="skip the size check")
    g.add_argument("--hfov", type=float, default=d.hfov, help="camera horizontal field of view, degrees")
    g.add_argument("--size-scale", type=float, default=d.size_scale, help="multiply size estimates by this")
    g.add_argument("--min-cm", type=float, default=d.min_cm, help="indoor mode: smallest accepted diameter")
    g.add_argument("--max-cm", type=float, default=d.max_cm, help="indoor mode: largest accepted diameter")
    g.add_argument("--size-max-px", type=float, default=d.size_max_px,
                   help="indoor mode: no size readings above this ball width (per 1920 px of image width)")
    g.add_argument("--size-every", type=float, default=d.size_every, help="indoor mode: seconds between depth runs")

    g = p.add_argument_group("field mode (camera on a robot over flat ground)")
    g.add_argument("--field", action="store_true",
                   help="ground-plane size/distance/bearing, distance-tiered search tiles, no depth models")
    g.add_argument("--cam-height", type=float, default=d.cam_height, help="camera height above ground, metres")
    g.add_argument("--cam-pitch", type=float, default=d.cam_pitch, help="camera tilt down, degrees")
    g.add_argument("--pitch-unc", type=float, default=d.pitch_unc, help="expected tilt wobble from bumps, degrees")
    g.add_argument("--ball-cm", type=float, default=d.ball_cm, help="real ball diameter (size 5 = 22)")
    g.add_argument("--band-zoom", type=float, default=d.band_zoom, help="zoom of the search tiles at the horizon")
    g.add_argument("--band-per-frame", type=int, default=d.band_per_frame, help="search tiles per frame")
    g.add_argument("--horizon-row", type=float,
                   help="instead of --cam-pitch: the image row of the horizon (read it off a --debug view)")

    g = p.add_argument_group("steering output")
    g.add_argument("--json", action="store_true",
                   help="print one JSON line per frame on stdout with the steering command (status goes to stderr)")
    g.add_argument("--deadband", type=float, default=d.deadband_deg, help="degrees within which the ball counts as centred")
    g.add_argument("--memory", type=float, default=d.memory_s, help="seconds to keep steering toward a lost ball")
    g.add_argument("--cam-yaw", type=float, default=d.cam_yaw_deg,
                   help="camera mounted turned this many degrees right of the robot's forward axis")
    p.set_defaults(func=cmd_track)


def config_from_args(a) -> TrackerConfig:
    return TrackerConfig(
        threshold=a.threshold, batch=a.batch, confirm=a.confirm, coast=a.coast, zoom=not a.no_zoom,
        min_crop=a.min_crop, full_every=a.full_every, motion=not a.no_motion, hfov=a.hfov,
        size_check=not a.no_size, size_scale=a.size_scale, min_cm=a.min_cm, max_cm=a.max_cm,
        size_max_px=a.size_max_px, size_every=a.size_every, field=a.field, cam_height=a.cam_height,
        cam_pitch=a.cam_pitch, pitch_unc=a.pitch_unc, ball_cm=a.ball_cm, band_zoom=a.band_zoom,
        band_per_frame=a.band_per_frame, horizon_row=a.horizon_row, deadband_deg=a.deadband,
        memory_s=a.memory, cam_yaw_deg=a.cam_yaw)


def cmd_track(a) -> int:
    import cv2

    from .draw import annotate
    from .sources import Camera, FileFrames
    from .tracker import BallTracker

    cfg = config_from_args(a)
    source = FileFrames(a.source, a.file_fps) if a.source else Camera(a.device, a.width, a.height)
    csv = open(a.log_csv, "w") if a.log_csv else None
    if csv:
        csv.write("frame,track,cx,cy,size,seen_now,score,verdict,cm,dist,bearing\n")
    writer = None
    stats = dict(frames=0, confirmed=0, soccer=0)
    try:
        with BallTracker.open(cfg, a.model) as tracker:
            if a.log_dets:
                tracker.det_log = open(a.log_dets, "w")
            name = tracker.detector.name
            seq = 0
            clock = (lambda: tracker.frame_no / a.file_fps) if a.source else time.monotonic
            start, tick, n_tick, fps, motion_max = clock(), time.time(), 0, 0.0, 0.0
            while True:
                ok, frame, seq = source.read(seq)
                if not ok:
                    if not a.source:
                        print("camera read failed")
                    break
                balls = tracker.process(frame, t=(tracker.frame_no + 1) / a.file_fps if a.source else None)
                best, n = tracker.best, tracker.frame_no
                steer = tracker.steering()
                if a.json:
                    d = steer.as_dict()
                    d["frame"], d["t"] = n, round(time.time(), 3)
                    print(json.dumps({k: round(v, 3) if isinstance(v, float) else v for k, v in d.items()}),
                          flush=True)
                motion_max = max(motion_max, tracker.motion_px)
                stats["frames"] += 1
                stats["confirmed"] += best is not None
                stats["soccer"] += bool(best and best.is_soccer)
                n_tick += 1
                if csv:
                    for b in balls:
                        csv.write(f"{n},{b.id},{b.x:.1f},{b.y:.1f},{b.size_px:.1f},{int(b.seen)},{b.score:.3f},"
                                  f"{'' if b.is_soccer is None else int(b.is_soccer)},"
                                  f"{'' if b.diameter_cm is None else round(b.diameter_cm, 1)},"
                                  f"{'' if b.distance_m is None else round(b.distance_m, 2)},"
                                  f"{'' if b.bearing_deg is None else round(b.bearing_deg, 1)}\n")
                    if not balls:
                        csv.write(f"{n},,,,,,,,,,\n")
                wall = time.time()
                if wall - tick >= 1:
                    fps = n_tick / (wall - tick); n_tick, tick = 0, wall
                    parts = []
                    for b in balls:
                        v = {True: "soccer?", False: "NOT soccer", None: "sizing..."}[b.is_soccer]
                        v += " (close)" if b.close else ""
                        if b.diameter_cm:
                            v += f" ~{b.diameter_cm:.0f}cm"
                            v += f" @{b.distance_m:.1f}m" if b.distance_m is not None else ""
                        parts.append(f"#{b.id} {v}")
                    f = stats["frames"]
                    turn = f"{steer.state}" + (f" turn {steer.turn_deg:+.1f}deg" if steer.turn_deg is not None else "")
                    print(f"{fps:4.1f} fps  {turn}  tracked {stats['confirmed']}/{f}  passed size {stats['soccer']}/{f}  "
                          f"camera moved up to {motion_max:.0f}px/frame  now: {', '.join(parts) or 'none'}",
                          flush=True, file=sys.stderr if a.json else sys.stdout)
                    motion_max = 0.0
                if not a.headless or a.save_video:
                    vis = annotate(frame, balls, best, tracker, a.debug,
                                   f"{name}  {fps:.1f} fps  cam motion {tracker.motion_px:.0f}px")
                    if a.save_video:
                        if writer is None:
                            writer = cv2.VideoWriter(a.save_video, cv2.VideoWriter_fourcc(*"mp4v"), a.file_fps,
                                                     (vis.shape[1], vis.shape[0]))
                        writer.write(vis)
                    if not a.headless:
                        cv2.imshow("ballbot-vision (q to quit)", vis)
                        if cv2.waitKey(1) & 0xFF == ord("q"):
                            break
                if a.seconds and clock() - start >= a.seconds:
                    break
            if tracker.det_log:
                tracker.det_log.close()
    except KeyboardInterrupt:
        pass
    finally:
        source.close()
        if csv:
            csv.close()
        if writer is not None:
            writer.release()
        if not a.headless:
            cv2.destroyAllWindows()
    if a.source:
        print(f"done: {stats['frames']} frames, tracked {stats['confirmed']}, passed size {stats['soccer']}",
              file=sys.stderr if a.json else sys.stdout)
    return 0


def cmd_download(a) -> int:
    names = a.models or list(DEFAULT_MODELS)
    for p in download(names, arch=a.arch, zoo=a.zoo, dest=a.dest, force=a.force):
        print(p)
    return 0


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="ballbot-vision",
                                description="Soccer-ball detection and tracking on a Raspberry Pi with a Hailo-8.")
    p.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = p.add_subparsers(dest="cmd", required=True)
    _track_parser(sub)
    d = sub.add_parser("download", help="download compiled models from the Hailo Model Zoo",
                       description=f"Models are saved to {model_dir()} (override with $BALLBOT_MODELS).")
    d.add_argument("models", nargs="*", help=f"model names (default: {' '.join(DEFAULT_MODELS)}; "
                                              f"detectors: {', '.join(DETECTORS)})")
    d.add_argument("--arch", default="hailo8", choices=["hailo8", "hailo8l"], help="accelerator (default hailo8)")
    d.add_argument("--zoo", default=ZOO_VERSION, help="Model Zoo version matching your HailoRT")
    d.add_argument("--dest", type=Path, help="folder to save to")
    d.add_argument("--force", action="store_true", help="download again even if present")
    d.set_defaults(func=cmd_download)
    a = p.parse_args(argv)
    return a.func(a)


if __name__ == "__main__":
    sys.exit(main())
