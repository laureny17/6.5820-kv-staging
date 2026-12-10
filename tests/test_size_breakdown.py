import pytest

from tools.size_breakdown import GROUPS, breakdown, request_table


def events(waits):
    """One request per (kv_gb, wait); arrivals at t=0."""
    rows = []
    for rid, (kv_gb, wait) in enumerate(waits):
        rows += [{"t": "0", "request_id": str(rid), "event": "arrive", "bytes": "0"},
                 {"t": "0.1", "request_id": str(rid), "event": "net_start", "bytes": str(kv_gb * 1024**3)},
                 {"t": str(wait), "request_id": str(rid), "event": "first_decode_token", "bytes": "0"}]
    return rows + [{"t": "0", "request_id": "-1", "event": "decode_slots", "bytes": "0"}]


def test_groups_by_size_and_reports_waits():
    # 8 requests, sizes 1..8 GiB; bigger ones wait longer.
    table = request_table(events([(k, 10 * k) for k in range(1, 9)]))
    out = breakdown(table)
    assert list(out.index) == GROUPS
    assert out.loc["smallest 25%", "median_kv_gib"] == pytest.approx(1.5)
    assert out.loc["smallest 25%", "ref_p50_s"] == pytest.approx(15)
    assert out.loc["largest 25%", "ref_p50_s"] == pytest.approx(75)


def test_change_uses_reference_groups():
    ref = request_table(events([(k, 10.0) for k in range(1, 9)]))
    # Under the other policy small requests get faster, large ones slower.
    other = request_table(events([(k, 5.0 if k <= 2 else 20.0 if k >= 7 else 10.0) for k in range(1, 9)]))
    out = breakdown(ref, other)
    assert out.loc["smallest 25%", "p50_change_pct"] == pytest.approx(-50)
    assert out.loc["largest 25%", "p50_change_pct"] == pytest.approx(100)
    assert out.loc["25-50%", "p50_change_pct"] == pytest.approx(0)
