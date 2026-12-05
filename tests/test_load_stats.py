import json

import pytest

from tools.load_stats import load_stats


def ev(t, event, detail=""):
    return {"t": str(t), "event": event, "detail": detail}


def slots(t, used, capacity=4, worker=0):
    return ev(t, "decode_slots", json.dumps({"worker": worker, "used": used, "capacity": capacity}))


def test_hand_calculated_run():
    events = [
        slots(0, 0),
        ev(0, "arrive"), ev(2, "arrive"), ev(10, "arrive"),   # last arrival at 10 s
        slots(2, 2),                                           # 2 of 4 busy from 2 s
        slots(6, 4),                                           # all 4 busy from 6 s
        ev(8, "complete"),
        ev(25, "complete"), ev(30, "complete"),
    ]
    stats = load_stats(events)
    # Busy slot-seconds to t=10: 0*2 + 2*4 + 4*4 = 24; available: 4*10 = 40.
    assert stats["slot_utilization_during_arrivals"] == pytest.approx(0.6)
    assert stats["in_system_at_last_arrival"] == 2
    assert stats["drain_s"] == 20
    assert stats["last_arrival_s"] == 10


def test_occupancy_after_last_arrival_is_ignored():
    events = [slots(0, 4), ev(0, "arrive"), ev(5, "arrive"), slots(7, 0), ev(9, "complete")]
    assert load_stats(events)["slot_utilization_during_arrivals"] == pytest.approx(1.0)


def test_needs_arrivals():
    with pytest.raises(ValueError):
        load_stats([slots(0, 0)])
