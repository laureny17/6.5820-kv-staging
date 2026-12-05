"""
How loaded was a run? Computes the load measures the arrival-rate pilot used
to label light, near-saturation, and overloaded conditions:

    slot_utilization_during_arrivals  busy decode-slot time / available slot
                                      time, from t=0 to the last arrival
    in_system_at_last_arrival         requests arrived but not completed then
    drain_s                           last completion - last arrival

Usage:
    python -m tools.load_stats <run_dir>/staging_events_0.csv [...]
"""

import csv
import json
import sys


def load_stats(events) -> dict:
    events = list(events)
    arrivals = [float(e["t"]) for e in events if e["event"] == "arrive"]
    completions = [float(e["t"]) for e in events if e["event"] == "complete"]
    if not arrivals:
        raise ValueError("no arrivals in event log")
    last_arrival = max(arrivals)

    # Time-weighted decode-slot occupancy per worker, up to the last arrival.
    busy = available = 0.0
    state = {}  # worker -> (since, used, capacity)
    for e in events:
        if e["event"] != "decode_slots":
            continue
        t = min(float(e["t"]), last_arrival)
        snap = json.loads(e["detail"])
        worker = snap["worker"]
        if worker in state:
            since, used, capacity = state[worker]
            busy += used * (t - since)
            available += capacity * (t - since)
        state[worker] = (t, snap["used"], snap["capacity"])
    for since, used, capacity in state.values():
        busy += used * (last_arrival - since)
        available += capacity * (last_arrival - since)

    return {
        "last_arrival_s": last_arrival,
        "slot_utilization_during_arrivals": busy / available if available else None,
        "in_system_at_last_arrival": len(arrivals) - sum(t <= last_arrival for t in completions),
        "drain_s": max(completions) - last_arrival if completions else None,
    }


def main(argv=None):
    for path in argv or sys.argv[1:]:
        with open(path, newline="") as f:
            print(path, json.dumps(load_stats(csv.DictReader(f)), indent=2))


if __name__ == "__main__":
    main()
