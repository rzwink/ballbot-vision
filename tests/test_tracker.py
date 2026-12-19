"""Tracker logic with a fake detector (no Hailo needed)."""
import numpy as np

from ballbot_vision import BallTracker, TrackerConfig


class FakeDetector:
    """Reports a ball at a given full-frame position, in whichever views contain it."""
    input_size = 640

    def __init__(self):
        self.ball = None             # (x, y, diameter) in frame pixels, or None
        self.views = None

    def __call__(self, batch):
        out = []
        for i in range(len(batch)):
            out.append(np.zeros((0, 5), np.float32))
        return out


class Harness:
    """Runs the tracker on blank frames while injecting detections where the ball is."""

    def __init__(self, cfg, W=1920, H=1080):
        self.det = FakeDetector()
        self.tr = BallTracker(cfg, self.det)
        self.W, self.H = W, H
        orig = self.tr._detect

        def fake_detect(rgb, views):
            raw, maps = orig(rgb, views)
            b = self.det.ball
            if b is not None:
                for i, (kind, rect, _) in enumerate(views):
                    x0, y0, w, h = rect if rect is not None else (0, 0, self.W, self.H)
                    if x0 <= b[0] < x0 + w and y0 <= b[1] < y0 + h:
                        raw.append((b[0], b[1], b[2], 0.9, i))
            raw.sort(key=lambda d: -d[3])
            return raw, maps
        self.tr._detect = fake_detect

    def step(self, ball):
        self.det.ball = ball
        return self.tr.process(np.zeros((self.H, self.W, 3), np.uint8), t=self.tr.frame_no / 10)


def test_confirms_after_three_sightings_and_coasts():
    h = Harness(TrackerConfig(size_check=False, motion=False))
    assert h.step((900, 500, 40)) == []
    assert h.step((902, 500, 40)) == []
    balls = h.step((904, 500, 40))
    assert len(balls) == 1 and balls[0].seen
    # disappears: coasts as a prediction for a while, then is dropped
    seen = [h.step(None) for _ in range(20)]
    assert seen[0] and not seen[0][0].seen
    assert seen[-1] == []


def test_one_off_false_positive_is_ignored():
    h = Harness(TrackerConfig(size_check=False, motion=False))
    h.step((300, 300, 30))
    for _ in range(5):
        assert h.step(None) == []


def test_field_mode_measures_distance_and_accepts_a_real_ball():
    cfg = TrackerConfig(field=True, motion=False)
    h = Harness(cfg)
    from ballbot_vision import GroundPlane
    g = GroundPlane(1920, 1080, cfg.hfov, cfg.cam_height, cfg.cam_pitch)
    v_contact = g.row_at(10.0)
    d = g.f * 0.22 / 10.0
    ball = (960, v_contact - d / 2, d)
    for _ in range(10):
        balls = h.step(ball)
    b = balls[0]
    assert b.is_soccer is True
    assert abs(b.distance_m - 10.0) < 0.6
    assert abs(b.diameter_cm - 22) < 3
    assert abs(b.bearing_deg) < 1


def test_field_mode_rejects_wrong_size_and_sky():
    cfg = TrackerConfig(field=True, motion=False)
    from ballbot_vision import GroundPlane
    g = GroundPlane(1920, 1080, cfg.hfov, cfg.cam_height, cfg.cam_pitch)
    v_contact = g.row_at(10.0)
    small = g.f * 0.07 / 10.0                          # a tennis-ball-sized thing at 10 m
    h = Harness(cfg)
    for _ in range(10):
        balls = h.step((800, v_contact - small / 2, small))
    assert balls[0].is_soccer is False
    h = Harness(cfg)                                   # something above the horizon
    for _ in range(10):
        balls = h.step((800, g.horizon_row() - 80, 20))
    assert balls[0].is_soccer is False


def test_two_balls_tracked_separately():
    h = Harness(TrackerConfig(size_check=False, motion=False))
    orig = h.tr._detect

    def two(rgb, views):
        raw, maps = orig(rgb, views)
        raw.append((1500, 700, 40, 0.8, 0))
        return raw, maps
    h.tr._detect = two
    for _ in range(4):
        balls = h.step((400, 400, 40))
    assert len(balls) == 2 and len({b.id for b in balls}) == 2


def test_steering_turns_toward_ball_and_remembers_it():
    cfg = TrackerConfig(size_check=False, motion=False, memory_s=1.0)
    h = Harness(cfg)
    assert h.tr.steering().state == "searching"
    for _ in range(4):
        h.step((1500, 540, 40))                       # right of centre
    s = h.tr.steering()
    assert s.state == "tracking" and s.turn_deg > 5 and not s.centred and s.offset > 0.5
    for x in range(1440, 900, -60):                   # robot turns: the ball slides toward the centre
        h.step((x, 540, 40))
    for _ in range(4):
        h.step((960, 540, 40))
    s = h.tr.steering()
    assert s.centred and abs(s.turn_deg) < 2
    # ball vanishes: predicted, then remembered, then forgotten
    states = []
    for _ in range(30):
        h.step(None)
        states.append(h.tr.steering().state)
    assert states[0] == "predicting" and "remembered" in states and states[-1] == "searching"


def test_left_is_negative():
    h = Harness(TrackerConfig(size_check=False, motion=False))
    for _ in range(4):
        h.step((300, 540, 40))
    assert h.tr.steering().turn_deg < 0


def test_horizon_row_sets_the_tilt():
    from ballbot_vision import GroundPlane
    from ballbot_vision.geometry import focal_px
    import math
    g = GroundPlane(1920, 1080, 70, 0.91, 12)
    h = Harness(TrackerConfig(field=True, motion=False, cam_pitch=0, horizon_row=g.horizon_row()))
    h.step(None)
    assert math.degrees(h.tr.ground.p) == __import__("pytest").approx(12, abs=0.01)
