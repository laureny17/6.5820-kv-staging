from math import isclose

from kvstage.metrics import summarize


def test_metrics_from_event_rows():
    def event(t, action, request_id=0, bytes=0, detail=""):
        return dict(t=t, event=action, request_id=request_id, bytes=bytes, detail=detail)

    rows = [
        event(0, "decode_slots", -1, detail='{"worker": 0, "used": 0, "capacity": 1}'),
        event(0, "arrive"), event(1, "prefill_end"), event(2, "net_end"),
        event(3, "copy_deferred", detail="no_pages"), event(4, "copy_deferred", detail="pcie_busy"),
        event(5, "pcie_start"), event(5, "pages_alloc", bytes=2e9, detail="staged"),
        event(6, "decode_admit"),
        event(6, "decode_slots", -1, detail='{"worker": 0, "used": 1, "capacity": 1}'),
        event(7, "first_decode_token"), event(8, "complete"),
        event(8, "decode_slots", -1, detail='{"worker": 0, "used": 0, "capacity": 1}'),
        event(8, "arrive", 1), event(9, "run_end", -1),
    ]
    result = summarize(rows, slo_seconds=7)
    assert result["first_decode_token_p50_s"] == result["first_decode_token_p99_s"] == 7
    assert result["requests_unfinished"] == 1
    assert result["slo_attainment"] == 0.5
    assert result["staged_gpu_gb_seconds"] == 2
    assert result["decode_idle_slot_seconds"] == 7
    assert isclose(result["decode_idle_slot_fraction"], 7 / 9)
    assert result["copy_wait_request_seconds"] == {
        "kv_not_ready": 1, "fifo_wait": 1, "no_pages": 1,
        "pcie_busy": 1, "no_slot": 0, "policy_wait": 0,
    }
