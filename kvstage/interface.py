"""
Contract between the simulator and KV transfer policies.

The simulator owns all resources (shared network link, CPU buffer, PCIe copy
engine, GPU pages, decode slots) and enforces capacity. A policy makes two
kinds of decisions and never mutates simulator state:

1. Network: how the shared link's bandwidth is split among pending KV
   transfers into the decode machine.
       simulator builds a NetworkState -> policy.network_weights(state)
       -> {request_id: weight}. Each transfer gets B * w / sum(w); weight 0
       pauses it. Default: equal sharing.

2. PCIe copy: when to start the CPU->GPU copy for the next queued request.
       simulator builds a ControllerState -> policy.decide(state) -> Decision
           StartCopy : simulator reserves GPU pages and starts the copy
                       (it may still refuse if capacity checks fail).
           RecheckAt : simulator calls decide() again at that time, or earlier
                       if one of the WakeReason events happens first.

Both are re-evaluated on every WakeReason event.

Units everywhere: seconds, bytes, bytes/s, pages (page size is a config value).

The simulator also writes an event log (one row per EventType occurrence)
with columns EVENT_LOG_COLUMNS. Metrics are computed from that log only.
"""

import math
from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass
from enum import Enum


class WakeReason(Enum):
    """Why the simulator is calling the policy."""
    PREFILL_DONE = "prefill_done"        # new KV ready to send over the network
    KV_ARRIVED = "kv_arrived"            # network transfer into CPU finished
    COPY_DONE = "copy_done"              # PCIe copy finished, engine is free
    PAGES_FREED = "pages_freed"          # a decode request completed
    DECODE_STEP_END = "decode_step_end"  # a decode iteration finished
    TIMER = "timer"                      # a RecheckAt time was reached


class KVLocation(Enum):
    """Where the next request's KV currently lives."""
    PREFILL_GPU = "prefill_gpu"  # direct push: not yet sent, no CPU staging
    CPU = "cpu"                  # staged policies: arriving in or held in CPU


@dataclass(frozen=True)
class ActiveRequest:
    """A request currently decoding on the decode GPU."""
    request_id: int
    generated_tokens: int
    pages_held: int
    # Ground truth from the trace: tokens still to generate, counting the one
    # from the iteration in progress (so it finishes at next_step_end when 1).
    # Only filled in for oracle runs. Real systems don't know output lengths
    # in advance, so every other policy gets None and must estimate instead.
    true_remaining_tokens: int | None = None


# ---------------------------------------------------------------------------
# Network decision
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class PendingTransfer:
    """A KV transfer that has finished prefill and not fully reached the decode machine."""
    request_id: int
    kv_bytes: int
    bytes_remaining: int
    ready_time: float          # when prefill finished and the KV became sendable
    # True once the transfer is on the link and holds its CPU buffer space.
    # A transfer that hasn't started can only start if its KV fits in
    # NetworkState.cpu_buffer_free.
    started: bool = False

    def __post_init__(self):
        if not 0 <= self.bytes_remaining <= self.kv_bytes:
            raise ValueError("bytes_remaining must be in [0, kv_bytes]")


@dataclass(frozen=True)
class NetworkState:
    """Snapshot for the network decision."""
    now: float
    reason: WakeReason
    link_bandwidth: float      # bytes/s of the shared link into the decode machine
    transfers: tuple[PendingTransfer, ...]
    active: tuple[ActiveRequest, ...]
    free_slots: int
    cpu_buffer_free: int       # bytes; simulator will not start a transfer that
                               # cannot reserve its full KV in the CPU buffer
    next_step_end: float | None
    step_time: Callable[[int], float]
    # Requests already past the network (queued for a PCIe copy, copying, or copied
    # but not decoding yet) that will take decode slots before any transfer listed
    # here. Lets a network rule skip those slots when forecasting deadlines.
    queued_ahead: int = 0


# ---------------------------------------------------------------------------
# PCIe copy decision
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class QueuedRequest:
    """The next request waiting for a copy into GPU memory (FIFO head)."""
    request_id: int
    prompt_tokens: int
    kv_bytes: int              # total KV size for the prompt
    kv_bytes_in_cpu: int       # how much has landed in the CPU buffer so far
    pages_needed: int          # GPU pages the prompt KV will occupy
    est_copy_time: float       # estimated duration of the copy StartCopy
                               # would start: PCIe for staged, network for push
    # Estimated time the KV is fully in CPU at the current network share
    # (== now if already there; None for direct push).
    est_kv_ready_time: float | None = None
    kv_location: KVLocation = KVLocation.CPU

    def __post_init__(self):
        if not 0 <= self.kv_bytes_in_cpu <= self.kv_bytes:
            raise ValueError("kv_bytes_in_cpu must be in [0, kv_bytes]")

    @property
    def kv_ready(self) -> bool:
        return self.kv_bytes_in_cpu == self.kv_bytes


@dataclass(frozen=True)
class ControllerState:
    """Snapshot for the PCIe copy decision."""
    now: float
    reason: WakeReason
    next_request: QueuedRequest | None
    active: tuple[ActiveRequest, ...]
    free_slots: int            # open decode batch slots not claimed by a staged request
    free_pages: int            # GPU pages not occupied and not held as headroom
    headroom_pages: int        # pages reserved so active requests can grow
    pcie_busy: bool
    # Absolute time the current decode iteration ends (None if GPU is idle).
    # Lets a forecaster account for a partially finished step.
    next_step_end: float | None
    # Simulator's decode step-time model: batch size -> seconds per iteration.
    step_time: Callable[[int], float]
    # Upcoming slot openings that already-staged requests will take (when more
    # requests are staged than there are open slots).
    claimed_finishes: int = 0


@dataclass(frozen=True)
class StartCopy:
    """
    Staged policies: start the CPU->GPU PCIe copy. If the KV is not yet fully
    in CPU this is a cut-through (streaming) copy that can never run ahead of
    network arrival; the simulator may reject it until streaming is supported.
    Direct push: start the network transfer into the GPU pages.
    """
    request_id: int


@dataclass(frozen=True)
class RecheckAt:
    """
    Ask again at `time` (absolute, must be > now). Use WAIT_FOR_EVENT
    (time = inf) to set no timer and wait for the next WakeReason event.
    """
    time: float
    reason: 'DeferReason | None' = None


Decision = StartCopy | RecheckAt

WAIT_FOR_EVENT = RecheckAt(math.inf)


class CopyPolicy(ABC):
    """Base class for all KV transfer policies."""

    name: str = "base"
    uses_true_remaining_tokens: bool = False
    requires_decode_slot: bool = False
    uses_direct_path: bool = False
    uses_progressive_prefill: bool = False

    @abstractmethod
    def decide(self, state: ControllerState) -> Decision:
        """PCIe decision. Called whenever the FIFO head may be copyable."""

    def network_weights(self, state: NetworkState) -> dict[int, float]:
        """
        Network decision. Return a non-negative weight per pending transfer;
        missing ids get weight 0. Default: equal sharing among all transfers.
        """
        return {t.request_id: 1.0 for t in state.transfers}

    def reserve_at_prefill_start(self, pages_needed: int, free_pages: int) -> bool:
        """
        Hook for direct push only: return True to reserve destination GPU
        pages when prefill starts (KV then bypasses the CPU buffer).
        CPU-staged policies leave this as False.
        """
        return False


# ---------------------------------------------------------------------------
# Event log
# ---------------------------------------------------------------------------

class EventType(Enum):
    """Event names written to the simulator's event log."""
    ARRIVE = "arrive"
    PREFILL_START = "prefill_start"
    PREFILL_END = "prefill_end"
    NET_START = "net_start"
    NET_END = "net_end"
    NET_RATE = "net_rate"                # transfer's bandwidth share changed;
                                         # bytes = new rate in bytes/s
    PCIE_START = "pcie_start"
    PCIE_END = "pcie_end"
    NET_GROUP_READY = "net_group_ready"
    NET_GROUP_START = "net_group_start"
    NET_GROUP_END = "net_group_end"
    PCIE_GROUP_START = "pcie_group_start"
    PCIE_GROUP_END = "pcie_group_end"
    DECODE_ADMIT = "decode_admit"
    FIRST_DECODE_TOKEN = "first_decode_token"
    COMPLETE = "complete"
    COPY_DEFERRED = "copy_deferred"      # decide() ran but no copy started
    PAGES_ALLOC = "pages_alloc"
    PAGES_FREE = "pages_free"
    DECODE_SLOTS = "decode_slots"        # detail is a JSON snapshot of worker, used and capacity
    RUN_END = "run_end"                  # run-wide event; request_id = -1


class DeferReason(Enum):
    """Why a copy did not start; logged in the 'detail' column of COPY_DEFERRED."""
    KV_NOT_READY = "kv_not_ready"
    NO_PAGES = "no_pages"
    NO_SLOT = "no_slot"
    PCIE_BUSY = "pcie_busy"
    POLICY_WAIT = "policy_wait"          # resources ok, policy chose RecheckAt


# t: sim time (s); bytes/pages: amount moved or allocated by this event
# (0 if not applicable); detail: DeferReason value for COPY_DEFERRED, else "";
# policy: policy name for the run.
EVENT_LOG_COLUMNS = ("t", "request_id", "event", "bytes", "pages", "detail", "policy")
