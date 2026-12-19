# ballbot-vision

Find, track and range soccer balls with a **Raspberry Pi 5 + Hailo-8** AI accelerator, built for a
**ball-fetching robot**: a camera about 3 ft (0.9 m) above the grass that has to spot balls anywhere
on a regulation field, tell real soccer balls from other round things, and report how far away each
ball is and in which direction.

- **Detection** with a YOLO model running on the Hailo-8 (COCO "sports ball" class).
- **Steady tracking** with a Kalman filter: a ball is confirmed after 3 sightings in 5 frames and
  coasts through short gaps. Camera-motion compensation keeps tracks in place while the robot turns.
- **Range out to 60 m** with a 16 MP camera: distance-tiered search tiles zoom into the horizon so
  far balls reach the detector at a size it handles well.
- **Size check without calibration.** In field mode, flat-ground geometry gives each ball's real
  diameter, distance and bearing from its contact point. A ball of the wrong size, or one floating
  above the horizon, is rejected. In indoor mode, two depth models give a rough size instead.

## Results

On synthetic field clips (included tools render them), YOLOv11m, camera 0.91 m high, tilted 12° down:

| Distance | 1920×1080 camera, 70° | 16 MP Arducam (4656 wide), 66° |
|---|---|---|
| 0–10 m | 95% found, distance error 0–2% | 95%, 0–2% |
| 10–30 m | 88–95%, 1% | 82–92%, 0–2% |
| 30–40 m | 91%, 3% | 90%, 1% |
| 40–50 m | 72%, 6% | **88%**, 2% |
| 50–65 m | 48%, 7% | **90%**, 3% |

The first two frames of every clip always count as misses, since three sightings are needed to
confirm a ball. Other scenes: driving 35 m at a ball found it in 96% of frames. With cones, a
small red ball and line markings in view, the red ball was rejected 98% of the time. An empty field
gave 0 false alarms.

## Requirements

- Raspberry Pi 5 with a Hailo-8 (AI HAT+ 26 TOPS or M.2 module) or Hailo-8L.
- Raspberry Pi OS with HailoRT installed: `sudo apt install hailo-all`.
- OpenCV: `sudo apt install python3-opencv`, or install this package with the `[opencv]` extra.
- A USB (UVC, MJPEG) camera. Tested with an Arducam 16MP IMX519 USB camera.

`hailo_platform` (HailoRT) is not on PyPI, so it comes from the OS packages. A virtualenv must be
created with `--system-site-packages` to see it.

## Install

```bash
python3 -m venv --system-site-packages ~/ballbot && source ~/ballbot/bin/activate
pip install "ballbot-vision[fast]"      # [fast] = PyTurboJPEG, quicker decoding of 16 MP frames
ballbot-vision download                 # yolov11m + depth models from the Hailo Model Zoo
```

Models are saved to `~/.local/share/ballbot-vision/models`; set `$BALLBOT_MODELS` to use another
folder. Use `ballbot-vision download --arch hailo8l` for a Hailo-8L, and `ballbot-vision download
yolov11x` for other detectors.

## Command line

```bash
# live window (q quits), indoor mode with the depth-model size check
ballbot-vision track

# robot on a field: Arducam 16MP at full resolution, camera 0.91 m up, tilted 12 deg down
ballbot-vision track --field --device /dev/video0 --width 4656 --height 3496 --hfov 66 \
                     --cam-height 0.91 --cam-pitch 12

# show the search tiles, zooms, horizon and raw detections
ballbot-vision track --field --debug

# replay a clip without a window and log the results
ballbot-vision track --source clip.mp4 --headless --log-csv out.csv --save-video out.mp4
```

`ballbot-vision track --help` lists every option.

## Steering the robot

Each frame, `tracker.steering()` says which way to turn to centre the target ball:

```python
from ballbot_vision import BallTracker, Camera, TrackerConfig, differential_drive

cfg = TrackerConfig(field=True, hfov=66, cam_height=0.91, cam_pitch=12)
cam = Camera("/dev/video0", 4656, 3496)
with BallTracker.open(cfg) as tracker:
    seq = 0
    while True:
        ok, frame, seq = cam.read(seq)            # newest frame, BGR
        if not ok:
            break
        tracker.process(frame)
        steer = tracker.steering()
        left, right = differential_drive(steer)   # wheel speeds, -100..100 percent
        motors.set(left, right)                   # your motor driver
```

`Steering` has:

| Field | Meaning |
|---|---|
| `state` | `tracking` (seen now), `predicting` (briefly hidden), `remembered` (lost; direction corrected for how far the robot has turned since), `searching` |
| `turn_deg` | degrees to turn to face the ball, + = right; None while searching |
| `centred` | within `deadband_deg` (default 2°), so stop turning |
| `distance_m` | distance to the ball |
| `offset` | ball position across the image, -1 at the left edge to +1 at the right |
| `since_seen_s` | seconds since the ball was last detected |
| `ball` | the target `Ball`, with `id`, `x`, `y`, `size_px`, `score`, `is_soccer`, `diameter_cm`, `distance_m` and `bearing_deg` |

The target is sticky: the tracker stays with one ball until it's lost, then picks the nearest ball
that passes the size check. Balls rejected by the size check are never targets.

`differential_drive()` is a small, pure function you can tune or replace (`DriveLimits`). It turns
in proportion to `turn_deg`, with a minimum so the motors move and a deadband so a centred ball
doesn't cause wiggling. It drives forward once the ball is within 15° of centre, slows from 3 m,
stops at 0.5 m, and spins slowly while searching.

### Motors in a separate program

`--json` prints one line per frame on stdout:

```bash
ballbot-vision track --field --headless --json | python3 my_motor_controller.py
```

```json
{"state": "tracking", "turn_deg": -9.96, "centred": false, "distance_m": 8.4, "offset": -0.25,
 "since_seen_s": 0.0, "ball_id": 1, "is_soccer": true, "frame": 9, "t": 1797700834.134}
```

`BallTracker(cfg, detector=...)` accepts any detector callable, for tests or for other accelerators.

## Field mode set-up

Field mode assumes **flat ground** and a camera at a **known height and tilt**. These matter:

- `--hfov` must match the camera *mode*. Some cameras crop the sensor in lower resolutions.
  For the Arducam 16MP, every mode shows the full sensor width, so use about 66°.
- Instead of measuring the tilt, you can give `--horizon-row`: the image row where the field meets
  the sky, read off a `--debug` view. The tilt is worked out from it.
- If the camera isn't pointing along the robot's forward axis, give `--cam-yaw` (degrees, + = right).
- About 12–15° of downward tilt works well. A level camera can't see the ground for its first 2 m or so.
- `--pitch-unc` (default 1.5°) is how much the tilt wobbles over bumps. It widens the size tolerance
  for far balls, where a small tilt error changes the distance a lot.
- Turning blurs the image. Outdoors the camera chooses short exposures itself; indoors, or under a
  heavy overcast, lock a short exposure (for example `v4l2-ctl -c auto_exposure=1 -c
  exposure_time_absolute=40` for 4 ms).

## How it works

Each frame, the tracker runs the detector on several **views** in one Hailo batch:

- **The whole frame**: only every 3rd frame while a ball is locked on.
- **Search tiles** (field mode): tiers from the horizon down. The horizon tier is magnified 2×, and
  each nearer tier zooms 3× less, so a ball at any distance appears 16–64 px wide to the detector.
  A few tiles are processed per frame, in rotation.
- **Zooms** around tracked balls and promising candidates.

Detections of the same ball from several views are merged. Any track may use any detection, but
only detections from the whole frame or a search tile may start a new track, so a zoom can't invent
balls. A track only counts a miss when a view actually looked at its spot with enough resolution.

## Development

```bash
git clone <this repo> && cd ballbot-vision
python3 -m venv --system-site-packages venv && venv/bin/pip install -e ".[fast,test]"
venv/bin/python -m pytest              # unit tests, no Hailo needed
```

`tools/` holds the test-data tooling (not part of the package):

| Script | What it does |
|---|---|
| `make_field.py` | renders synthetic robot-on-a-field clips with exact ground truth (distance, bearing) |
| `make_synthetic.py` | renders indoor clips by compositing ball sprites onto real backgrounds |
| `extract_sprites.py` | cuts ball sprites out of your own camera frames |
| `evaluate.py` | runs the tracker on clips and scores detection rate, labels, false alarms and distance error |
| `probe_ranges.py` | raw detector scores per ball distance and zoom level |

```bash
python3 tools/make_field.py --width 4656 --hfov 66 --out testdata/field_arducam
python3 tools/evaluate.py --clips testdata/field_arducam -- --field --hfov 66
```

## Licences

This package is MIT licensed. The models are not included. They are downloaded from the
[Hailo Model Zoo](https://github.com/hailo-ai/hailo_model_zoo), and **the detector weights have
their own licences**: the YOLOv8 and YOLO11 models originate from Ultralytics, under AGPL-3.0.
Check that this suits your use before you ship a product.
