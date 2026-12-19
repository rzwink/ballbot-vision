"""Tracker settings and the per-ball result type."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional


@dataclass
class TrackerConfig:
    """All tuning knobs of :class:`~ballbot_vision.BallTracker`.

    The defaults are the values that tested best on the Raspberry Pi 5 + Hailo-8.
    """

    # --- detection
    threshold: float = 0.2          #: minimum detection score (the Hailo NMS floor is 0.2)
    batch: int = 4                  #: Hailo batch size for the detector

    # --- tracking
    confirm: int = 3                #: sightings in the last 5 frames needed to confirm a ball
    coast: int = 12                 #: frames a confirmed ball survives without being seen
    zoom: bool = True               #: run extra zoomed crops around tracked balls
    min_crop: int = 400             #: smallest zoom crop side in camera pixels (indoor mode)
    full_every: int = 3             #: while locked on, look at the whole frame only every Nth frame
    motion: bool = True             #: compensate for camera motion (optical flow)

    # --- camera
    hfov: float = 70.0              #: horizontal field of view of the camera mode, degrees

    # --- size check (both modes)
    size_check: bool = True         #: estimate the ball's real diameter and reject wrong sizes
    size_scale: float = 1.0         #: multiply size estimates by this

    # --- indoor mode (no --field): depth models give the distance
    min_cm: float = 9.0             #: smallest diameter accepted as a soccer ball
    max_cm: float = 45.0            #: largest diameter accepted as a soccer ball
    size_max_px: float = 120.0      #: no size readings above this ball width (per 1920 px of image width)
    size_every: float = 0.5         #: seconds between depth-model runs

    # --- field mode: camera at a fixed height and tilt over flat ground
    field: bool = False             #: use ground-plane geometry instead of depth models
    cam_height: float = 0.91        #: camera height above the ground, metres
    cam_pitch: float = 12.0         #: camera tilt below horizontal, degrees
    pitch_unc: float = 1.5          #: expected tilt wobble from bumps, degrees
    ball_cm: float = 22.0           #: real ball diameter (size 5 = 22 cm)
    band_zoom: float = 2.0          #: zoom of the search tiles at the horizon
    band_per_frame: int = 4         #: search tiles processed per frame (the rest on later frames)
    horizon_row: Optional[float] = None  #: set instead of cam_pitch: image row of the horizon (easy to read off)

    # --- steering output
    deadband_deg: float = 2.0       #: |turn| below this counts as centred
    memory_s: float = 3.0           #: keep steering toward a lost ball's last direction this long
    cam_yaw_deg: float = 0.0        #: camera mounted turned right of the robot's forward axis by this much


@dataclass(frozen=True)
class Ball:
    """A confirmed ball, as returned by :meth:`BallTracker.process`.

    Image coordinates are in pixels of the frame you passed in.
    """

    id: int                              #: stable track id
    x: float                             #: centre, pixels
    y: float
    size_px: float                       #: box width, pixels
    score: float                         #: smoothed detector confidence, 0..1
    seen: bool                           #: detected in this frame (False = predicted while coasting)
    is_soccer: Optional[bool]            #: size check verdict; None until there are enough readings
    diameter_cm: Optional[float]         #: estimated real diameter
    distance_m: Optional[float]          #: estimated distance along the ground (field mode) or depth
    bearing_deg: float                   #: direction from the camera axis, degrees; + = right
    close: bool = False                  #: indoor mode: too close for a trustworthy size reading


@dataclass(frozen=True)
class Steering:
    """What the motors need: which way to turn to centre the target ball.

    ``state`` is one of:

    - ``"tracking"``: the ball is seen in this frame
    - ``"predicting"``: briefly not seen; its position is predicted
    - ``"remembered"``: lost; `turn_deg` points to where it was, corrected for how far the robot
      has turned since
    - ``"searching"``: no ball; `turn_deg` is None (spin or wander to look for one)
    """

    state: str
    turn_deg: Optional[float]        #: turn this much to face the ball; + = right, - = left
    centred: bool                    #: |turn_deg| within the deadband
    distance_m: Optional[float]      #: distance to the ball, if known
    offset: Optional[float]          #: ball position across the image: -1 left edge .. +1 right edge
    since_seen_s: Optional[float]    #: seconds since the ball was last seen
    ball: Optional[Ball]             #: the target ball (None when remembered or searching)

    def as_dict(self) -> dict:
        d = {k: getattr(self, k) for k in ("state", "turn_deg", "centred", "distance_m", "offset", "since_seen_s")}
        d["ball_id"] = self.ball.id if self.ball else None
        d["is_soccer"] = self.ball.is_soccer if self.ball else None
        return d
