"""Compute staging metrics from the shared simulator event log."""

import argparse
import csv
import json
from collections import defaultdict
from math import isfinite
from statistics import median, quantiles

from kvstage.interface import DeferReason, EventType


def summarize(events, slo_seconds=None):
    if slo_seconds is not None and (not isfinite(slo_seconds) or slo_seconds < 0):
        raise ValueError("The SLO threshold must be finite and nonnegative")
    events = sorted(events, key=lambda row: float(row["t"]))
    horizon = max(float(row["t"]) for row in events if row["event"] == EventType.RUN_END.value)
    requests = defaultdict(list)
    slots = {}
    idle_slots = total_slots = 0.
    for row in events:
        now = float(row["t"])
        if row["event"] == EventType.DECODE_SLOTS.value:
            detail = json.loads(row["detail"])
            worker, used, capacity = (detail[key] for key in ("worker", "used", "capacity"))
            previous, old_used, old_capacity = slots.get(worker, (now, used, capacity))
            idle_slots += (now - previous) * (old_capacity - old_used)
            total_slots += (now - previous) * old_capacity
            slots[worker] = (now, used, capacity)
        elif int(row["request_id"]) >= 0:
            requests[int(row["request_id"])].append(row)
    for previous, used, capacity in slots.values():
        idle_slots += (horizon - previous) * (capacity - used)
        total_slots += (horizon - previous) * capacity

    latencies = []
    waits = dict.fromkeys([reason.value for reason in DeferReason] + ["fifo_wait"], 0.)
    staged_byte_seconds = 0.
    eligible = completed = 0
    progressive = False
    for rows in requests.values():
        times = {row["event"]: float(row["t"]) for row in rows if row["event"] != EventType.COPY_DEFERRED.value}
        arrival = times[EventType.ARRIVE.value]
        detail = next(row["detail"] for row in rows if row["event"] == EventType.ARRIVE.value)
        config = json.loads(detail or "{}")
        progressive |= config.get("progressive", False)
        eligible += config.get("output_tokens", 2) > 1
        completed += EventType.COMPLETE.value in times
        first = times.get(EventType.FIRST_DECODE_TOKEN.value)
        if first is not None:
            latencies.append(first - arrival)

        prefill_end = times.get(EventType.PREFILL_END.value)
        net_end = times.get(EventType.NET_END.value)
        if config.get("progressive"):
            # Groups can copy before all KV arrives. Only whole-request policies
            # have a single post-ingress FIFO/PCIe wait interval.
            wait_start = None
        elif config.get("direct"):
            wait_start = prefill_end
            copy_start = times.get(EventType.NET_START.value, horizon)
            if EventType.NET_START.value in times:
                waits[DeferReason.KV_NOT_READY.value] += (horizon if net_end is None else net_end) - copy_start
        else:
            wait_start = net_end
            copy_start = times.get(EventType.PCIE_START.value, horizon)
        if prefill_end is not None and not (config.get("direct") or config.get("progressive")):
            waits[DeferReason.KV_NOT_READY.value] += (horizon if net_end is None else net_end) - prefill_end
        if wait_start is not None:
            last, reason = wait_start, "fifo_wait"
            for row in rows:
                now = float(row["t"])
                if (row["event"] == EventType.COPY_DEFERRED.value and wait_start <= now <= copy_start
                        and row["detail"] != DeferReason.KV_NOT_READY.value):
                    waits[reason] += now - last
                    last, reason = now, row["detail"]
            waits[reason] += copy_start - last

        admit = times.get(EventType.DECODE_ADMIT.value, horizon)
        for row in rows:
            if row["event"] == EventType.PAGES_ALLOC.value and row["detail"] == "staged":
                staged_byte_seconds += float(row["bytes"]) * (admit - float(row["t"]))

    return {
        "requests_arrived": len(requests),
        "requests_completed": completed,
        "requests_unfinished": len(requests) - completed,
        "first_decode_tokens": len(latencies),
        "first_decode_token_p50_s": median(latencies) if latencies else None,
        "first_decode_token_p99_s": (quantiles(latencies, n=100, method="inclusive")[-1]
                                     if len(latencies) > 1 else next(iter(latencies), None)),
        "slo_seconds": slo_seconds,
        "slo_attainment": (sum(latency <= slo_seconds for latency in latencies) / eligible
                           if slo_seconds is not None and eligible else None),
        "staged_gpu_gb_seconds": staged_byte_seconds / 1e9,
        "decode_idle_slot_seconds": idle_slots,
        "decode_idle_slot_fraction": idle_slots / total_slots if total_slots else None,
        "copy_wait_request_seconds": None if progressive else waits,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("event_log")
    parser.add_argument("--slo-seconds", type=float)
    args = parser.parse_args()
    with open(args.event_log, newline="") as file:
        print(json.dumps(summarize(csv.DictReader(file), args.slo_seconds), indent=2))


if __name__ == "__main__":
    main()
