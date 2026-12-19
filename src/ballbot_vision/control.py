"""From a steering command to wheel speeds: a pure function, easy to test and to tune.

    steer = tracker.steering()
    left, right = differential_drive(steer)        # -100..100 percent each
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

from .config import Steering


@dataclass(frozen=True)
class DriveLimits:
    max_turn: float = 60.0         #: fastest spin, percent
    min_turn: float = 20.0         #: below this the motors hum but don't move
    full_turn_deg: float = 30.0    #: a ball this far off-centre gets max_turn
    cruise: float = 60.0           #: forward speed toward a centred, far ball, percent
    slow_within_m: float = 3.0     #: start slowing down this close to the ball
    stop_at_m: float = 0.5         #: stop here (the pickup takes over)
    drive_within_deg: float = 15.0  #: only drive forward when the ball is this close to centre
    search_spin: float = 25.0      #: spin speed while searching (0 = stand still)


def differential_drive(s: Steering, lim: DriveLimits = DriveLimits()) -> Tuple[int, int]:
    """Wheel speeds (left, right) in percent, -100..100, for a two-wheel robot.

    Turns toward the ball (proportional, with a deadband so it doesn't wiggle when centred, and a
    minimum so the motors actually move), drives forward once the ball is roughly ahead, slows down
    as it gets close, and spins slowly while searching.
    """
    if s.turn_deg is None:                                     # searching
        return int(round(lim.search_spin)), int(round(-lim.search_spin))

    turn = 0.0
    if not s.centred:
        turn = max(-1.0, min(1.0, s.turn_deg / lim.full_turn_deg)) * lim.max_turn
        if abs(turn) < lim.min_turn:
            turn = lim.min_turn if turn > 0 else -lim.min_turn

    forward = 0.0
    if abs(s.turn_deg) <= lim.drive_within_deg and s.state in ("tracking", "predicting"):
        forward = lim.cruise
        if s.distance_m is not None:
            if s.distance_m <= lim.stop_at_m:
                forward = 0.0
            elif s.distance_m < lim.slow_within_m:
                frac = (s.distance_m - lim.stop_at_m) / (lim.slow_within_m - lim.stop_at_m)
                forward = max(lim.min_turn, lim.cruise * frac)
        # turn less sharply while driving, so the robot arcs instead of pivoting
        forward *= 1 - abs(s.turn_deg) / (2 * lim.drive_within_deg)

    left, right = forward + turn, forward - turn               # ball to the right: left wheel faster
    peak = max(abs(left), abs(right), 100.0)
    return int(round(left * 100 / peak)), int(round(right * 100 / peak))
