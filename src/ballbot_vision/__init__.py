"""ballbot-vision: find and track soccer balls with a Raspberry Pi and a Hailo-8 AI accelerator.

    from ballbot_vision import BallTracker, TrackerConfig, Camera

    cam = Camera("/dev/video0", 4656, 3496)
    with BallTracker.open(TrackerConfig(field=True, hfov=66)) as tracker:
        seq = 0
        while True:
            ok, frame, seq = cam.read(seq)
            tracker.process(frame)
            steer = tracker.steering()       # steer.turn_deg: + = turn right; None while searching
            left, right = differential_drive(steer)   # wheel speeds, percent
            motors.set(left, right)
"""
__version__ = "0.1.0"

from .config import Ball, Steering, TrackerConfig
from .control import DriveLimits, differential_drive
from .geometry import GroundPlane, search_tiles
from .tracker import BallTracker

__all__ = ["Ball", "BallTracker", "Camera", "DriveLimits", "FileFrames", "GroundPlane", "Steering", "TrackerConfig", "differential_drive", "search_tiles",
           "__version__"]


def __getattr__(name):            # sources import lazily (optional TurboJPEG probing)
    if name in ("Camera", "FileFrames"):
        from . import sources
        return getattr(sources, name)
    raise AttributeError(name)
