from ballbot_vision import DriveLimits, Steering, differential_drive


def steer(state="tracking", turn=0.0, dist=10.0, deadband=2.0):
    return Steering(state, turn, turn is not None and abs(turn) <= deadband, dist, None, 0.0, None)


def test_centred_far_ball_drives_straight():
    left, right = differential_drive(steer(turn=0.5))
    assert left == right > 0


def test_ball_to_the_right_turns_right_in_place():
    left, right = differential_drive(steer(turn=40))
    assert left > 0 > right and left == -right == 60


def test_small_offset_still_moves_the_motors_but_centred_does_not_wiggle():
    left, right = differential_drive(steer(turn=-3, dist=0.3))       # close: no forward, just turn
    assert left == -20 and right == 20
    assert differential_drive(steer(turn=1, dist=0.3)) == (0, 0)


def test_slows_down_near_the_ball_and_stops():
    far = differential_drive(steer(dist=20))[0]
    near = differential_drive(steer(dist=1.5))[0]
    assert far > near > 0
    assert differential_drive(steer(dist=0.4)) == (0, 0)


def test_remembered_ball_turns_but_does_not_drive():
    left, right = differential_drive(steer(state="remembered", turn=-25))
    assert left < 0 < right and left == -right


def test_searching_spins():
    left, right = differential_drive(Steering("searching", None, False, None, None, None, None))
    assert left == -right == 25
    assert differential_drive(Steering("searching", None, False, None, None, None, None),
                              DriveLimits(search_spin=0)) == (0, 0)
