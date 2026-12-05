"""
Hand-built simulator snapshots for testing policies without the simulator.

Defaults describe an "everything ready" situation: KV fully in CPU, plenty of
free pages, an open decode slot, idle PCIe. Override only what a test cares about.
"""

from kvstage.interface import (
    ActiveRequest, ControllerState, KVLocation, NetworkState, PendingTransfer,
    QueuedRequest, WakeReason,
)

GB = 10**9


def make_request(**overrides) -> QueuedRequest:
    fields = dict(request_id=1, prompt_tokens=4096, kv_bytes=2 * GB,
                  kv_bytes_in_cpu=2 * GB, pages_needed=256, est_copy_time=0.04,
                  est_kv_ready_time=0.0, kv_location=KVLocation.CPU)
    fields.update(overrides)
    return QueuedRequest(**fields)


def make_active(request_id=100, generated_tokens=10, pages_held=300,
                true_remaining_tokens=None) -> ActiveRequest:
    return ActiveRequest(request_id, generated_tokens, pages_held, true_remaining_tokens)


def make_state(**overrides) -> ControllerState:
    """`next_request` defaults to make_request(); pass next_request=None for an empty queue."""
    fields = dict(now=0.0, reason=WakeReason.KV_ARRIVED, next_request=make_request(),
                  active=(), free_slots=1, free_pages=1000, headroom_pages=0,
                  pcie_busy=False, next_step_end=None, step_time=lambda batch: 0.02)
    fields.update(overrides)
    return ControllerState(**fields)


def make_transfer(request_id, bytes_remaining, kv_bytes=None, ready_time=0.0,
                  started=False) -> PendingTransfer:
    return PendingTransfer(request_id, kv_bytes or bytes_remaining, bytes_remaining, ready_time,
                           started=started)


def make_network_state(*transfers, **overrides) -> NetworkState:
    """Shared link snapshot; pass PendingTransfers in queue order (oldest first)."""
    fields = dict(now=0.0, reason=WakeReason.PREFILL_DONE, link_bandwidth=25 * GB,
                  transfers=tuple(transfers), active=(), free_slots=1,
                  cpu_buffer_free=64 * GB, next_step_end=None,
                  step_time=lambda batch: 0.02)
    fields.update(overrides)
    return NetworkState(**fields)
