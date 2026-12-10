"""
How busy was the network link between prefill and decode? Measured from t=0
to the last arrival, like tools/load_stats.py:

    link_busy_fraction           share of time at least one cache was moving
    link_utilization             bytes moved / what the link could have moved
                                 (link speed is the fastest rate in the log)
    transfers_moving_when_busy   average number of caches sharing the link
                                 while it was busy
    transfers_waiting            average number of caches that had finished
                                 prefill but not started crossing the link
                                 (waiting for CPU buffer space or held by the
                                 policy), over the whole period

Usage:
    python -m tools.link_stats <run_dir>/staging_events_0.csv [...]
"""

import csv
import json
import sys


def link_stats(events) -> dict:
    events = sorted(events, key=lambda e: float(e["t"]))
    arrivals = [float(e["t"]) for e in events if e["event"] == "arrive"]
    if not arrivals:
        raise ValueError("no arrivals in event log")
    end = max(arrivals)

    rates = {}       # (request, group) -> bytes/s right now
    waiting = set()  # requests past prefill whose transfer hasn't started
    started = set()  # progressive prefill starts sending before prefill ends
    capacity = 0.0
    busy = moving_time = waiting_time = moved = 0.0
    last = 0.0

    def advance(t):
        nonlocal busy, moving_time, waiting_time, moved, last
        t = min(t, end)
        if t <= last:
            return
        dt = t - last
        total = sum(rates.values())
        if total > 0:
            busy += dt
            moving_time += dt * sum(1 for r in rates.values() if r > 0)
        waiting_time += dt * len(waiting)
        moved += dt * total
        last = t

    for e in events:
        advance(float(e["t"]))
        rid, kind = e["request_id"], e["event"]
        if kind == "prefill_end":
            if rid not in started:
                waiting.add(rid)
        elif kind == "net_start":
            started.add(rid)
            waiting.discard(rid)
        elif kind == "net_rate":
            rate = float(e["bytes"])
            rates[(rid, e["detail"])] = rate
            capacity = max(capacity, rate)
        elif kind == "net_group_end":
            rates.pop((rid, e["detail"]), None)
        elif kind == "net_end":
            for key in [k for k in rates if k[0] == rid]:
                del rates[key]
    advance(end)

    return {
        "link_busy_fraction": busy / end if end else None,
        "link_utilization": moved / (capacity * end) if capacity and end else None,
        "transfers_moving_when_busy": moving_time / busy if busy else 0.0,
        "transfers_waiting": waiting_time / end if end else None,
    }


def main(argv=None):
    for path in argv or sys.argv[1:]:
        with open(path, newline="") as f:
            print(path, json.dumps(link_stats(csv.DictReader(f)), indent=2))


if __name__ == "__main__":
    main()
