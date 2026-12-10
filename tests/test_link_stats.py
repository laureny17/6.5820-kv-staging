import pytest

from tools.link_stats import link_stats

GIB = 1024**3


def ev(t, rid, event, bytes_=0, detail=""):
    return {"t": str(t), "request_id": str(rid), "event": event, "bytes": str(bytes_), "detail": detail}


def test_one_transfer_at_full_speed():
    # Link busy from 2 to 4 s out of 10 s, one transfer at full speed.
    events = [ev(0, 0, "arrive"), ev(2, 0, "prefill_end"), ev(2, 0, "net_rate", 25 * GIB),
              ev(2, 0, "net_start", 50 * GIB), ev(4, 0, "net_end", 50 * GIB), ev(10, 1, "arrive")]
    s = link_stats(events)
    assert s["link_busy_fraction"] == pytest.approx(0.2)
    assert s["link_utilization"] == pytest.approx(0.2)
    assert s["transfers_moving_when_busy"] == pytest.approx(1.0)
    assert s["transfers_waiting"] == pytest.approx(0.0)


def test_shared_link_and_waiting_cache():
    # Two caches share the link at half speed from 0 to 4 s; a third finishes
    # prefill at 0 but can't start until 4 s.
    events = [ev(0, 0, "arrive"), ev(0, 1, "arrive"), ev(0, 2, "arrive"),
              ev(0, 2, "prefill_end"),
              ev(0, 0, "net_rate", 25 * GIB), ev(0, 0, "net_start"),
              ev(0, 0, "net_rate", 12.5 * GIB), ev(0, 1, "net_rate", 12.5 * GIB), ev(0, 1, "net_start"),
              ev(4, 0, "net_end"), ev(4, 1, "net_end"), ev(4, 2, "net_start"),
              ev(8, 3, "arrive")]
    s = link_stats(events)
    assert s["link_busy_fraction"] == pytest.approx(0.5)
    assert s["link_utilization"] == pytest.approx(0.5)
    assert s["transfers_moving_when_busy"] == pytest.approx(2.0)
    assert s["transfers_waiting"] == pytest.approx(0.5)     # one cache waiting for 4 of 8 s


def test_progressive_send_before_prefill_end_is_not_waiting():
    events = [ev(0, 0, "arrive"), ev(1, 0, "net_rate", 25 * GIB, "2"), ev(1, 0, "net_start"),
              ev(2, 0, "prefill_end"), ev(3, 0, "net_group_end", 0, "2"), ev(3, 0, "net_end"),
              ev(10, 1, "arrive")]
    s = link_stats(events)
    assert s["transfers_waiting"] == 0.0
    assert s["link_busy_fraction"] == pytest.approx(0.2)
