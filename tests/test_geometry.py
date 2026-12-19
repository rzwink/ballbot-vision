import math

import pytest

from ballbot_vision import GroundPlane, search_tiles
from ballbot_vision.geometry import focal_px


def project(g, dist, lateral, ball_m):
    """Exact pinhole projection of a ball resting on the ground (centre and pixel diameter)."""
    import numpy as np
    r = ball_m / 2
    # camera frame: x right, y down, z forward; camera at height h, pitched down by p
    Xw, Yw, Zw = lateral, g.h - r, dist                 # ball centre relative to camera (y down = below)
    c, s = math.cos(g.p), math.sin(g.p)
    x, y, z = Xw, c * Yw - s * Zw, s * Yw + c * Zw
    u, v = g.cx + g.f * x / z, g.cy + g.f * y / z
    rng = math.sqrt(Xw ** 2 + Yw ** 2 + Zw ** 2)
    return u, v, g.f * ball_m / rng


def test_focal():
    assert focal_px(1920, 90) == pytest.approx(960)


@pytest.mark.parametrize("dist,lat", [(3, 0), (10, -2), (25, 5), (50, 0)])
def test_ball_range_and_size(dist, lat):
    g = GroundPlane(1920, 1080, 70, 0.91, 12)
    u, v, d = project(g, dist, lat, 0.22)
    diam, rng, brg, below = g.ball(u, v, d)
    assert rng == pytest.approx(math.hypot(dist, lat), rel=0.05)
    assert diam == pytest.approx(0.22, rel=0.08)
    assert brg == pytest.approx(math.degrees(math.atan2(lat, dist)), abs=1.0)
    assert below > 0


def test_above_horizon_is_rejected():
    g = GroundPlane(1920, 1080, 70, 0.91, 12)
    diam, dist, _, below = g.ball(960, g.horizon_row() - 100, 20)
    assert diam is None and dist is None and below < 0


@pytest.mark.parametrize("W,H,hfov", [(1920, 1080, 70), (4656, 3496, 66)])
def test_tiles_cover_the_ground(W, H, hfov):
    g = GroundPlane(W, H, hfov, 0.91, 12)
    tiles = search_tiles(g, 22, 2.0)
    assert tiles
    for x, y, w, h in tiles:
        assert 0 <= x and x + w <= W and 0 <= y and y + h <= H
    # every column of the image just below the horizon is inside some tile
    row = int(g.horizon_row()) + 5
    for col in range(0, W, 50):
        assert any(x <= col < x + w and y <= row < y + h for x, y, w, h in tiles)
