"""
KV transfer policies. Each one is a rule for when to move a request's KV into
decode GPU memory; see interface.py for what the simulator passes in.

Baselines:
    DirectPush    reserve GPU pages at prefill start, skip the CPU buffer
    BufferedPull  stage in CPU, copy only once the request can start decoding
    EagerStaged   stage in CPU, copy as soon as GPU pages are free

Network rules (paired with buffered pull's copy rule, so only the network
behavior differs from BufferedPull):
    BufferedPullSmallestFirst  give all link bandwidth to the pending transfer
                               with the fewest bytes left (pFabric-style)

Decode-timed:
    DecodeTimedOracle     time the copy to finish when the next decode slot
                          opens, using each active request's true remaining length
    DecodeTimedPredicted  same timing, using estimated remaining lengths from
                          a table built on the history trace
"""

import os
from abc import abstractmethod
from pathlib import Path

from kvstage.interface import (
    WAIT_FOR_EVENT, ActiveRequest, ControllerState, CopyPolicy, Decision,
    NetworkState, RecheckAt, StartCopy,
)
from kvstage.predictor import RemainingLengthTable

# Times within this many seconds count as equal, so float rounding in a
# forecast can't cause an endless series of near-zero RecheckAt delays.
TIME_EPS = 1e-9


def _can_copy(state: ControllerState) -> bool:
    """KV fully in CPU, enough free GPU pages, and the PCIe engine idle."""
    req = state.next_request
    return (req is not None
            and req.kv_ready
            and req.pages_needed <= state.free_pages
            and not state.pcie_busy)


class DirectPush(CopyPolicy):
    """
    Reserve destination pages when prefill starts if they're free; the KV then
    goes straight into GPU memory. If they weren't free, decide() is called
    after prefill and starts the direct transfer once enough pages free up.
    """
    name = "direct_push"
    uses_direct_path = True

    def reserve_at_prefill_start(self, pages_needed: int, free_pages: int) -> bool:
        return pages_needed <= free_pages

    def decide(self, state: ControllerState) -> Decision:
        req = state.next_request
        if req is not None and req.pages_needed <= state.free_pages:
            return StartCopy(req.request_id)
        return WAIT_FOR_EVENT


class BufferedPull(CopyPolicy):
    """Copy once the request could start decoding right away: needs a free decode slot too."""
    name = "buffered_pull"
    requires_decode_slot = True

    def decide(self, state: ControllerState) -> Decision:
        if _can_copy(state) and state.free_slots > 0:
            return StartCopy(state.next_request.request_id)
        return WAIT_FOR_EVENT


class EagerStaged(CopyPolicy):
    """Copy as soon as pages and PCIe allow, even if no decode slot is open yet."""
    name = "eager_staged"

    def decide(self, state: ControllerState) -> Decision:
        if _can_copy(state):
            return StartCopy(state.next_request.request_id)
        return WAIT_FOR_EVENT


class SmallestFirstNetwork:
    """
    Network rule: the pending transfer with the fewest bytes left gets the whole
    link; the rest wait. Ties go to the transfer listed first (the oldest).
    Short prompts stop queueing behind huge ones, the same idea as
    shortest-remaining-first scheduling in pFabric. Mix into a copy policy.
    """

    def network_weights(self, state: NetworkState) -> dict[int, float]:
        if not state.transfers:
            return {}
        smallest = min(state.transfers, key=lambda t: t.bytes_remaining)
        return {t.request_id: 1.0 if t is smallest else 0.0 for t in state.transfers}


class BufferedPullSmallestFirst(SmallestFirstNetwork, BufferedPull):
    """Buffered pull's copy rule with smallest-transfer-first on the network."""
    name = "buffered_pull_smallest_first"


class DecodeTimed(CopyPolicy):
    """
    If a decode slot is open, copy now (same as pull). If the batch is full,
    forecast when the next active request finishes and start the copy so it
    lands then:  start = t_slot - est_copy_time - margin,
    where margin = margin_seconds + margin_copies * est_copy_time.
    Either way the copy needs ready KV, free pages, and idle PCIe; if pages
    only free up when the slot opens, this behaves exactly like pull.

    Subclasses supply estimate_remaining(); the oracle uses ground truth.
    """

    def __init__(self, margin: float = 0.0, margin_copies: float = 0.0):
        self.margin = margin                # seconds
        self.margin_copies = margin_copies  # multiples of the copy time

    @abstractmethod
    def estimate_remaining(self, active: ActiveRequest) -> float:
        """Tokens left for this request, counting the in-progress iteration."""

    def next_slot_time(self, state: ControllerState) -> float:
        """Forecast when the earliest active request finishes."""
        if not state.active:
            return state.now
        step = state.step_time(len(state.active))
        fewest = min(self.estimate_remaining(a) for a in state.active)
        if state.next_step_end is None:  # no iteration in progress
            return state.now + fewest * step
        return state.next_step_end + max(fewest - 1, 0) * step

    def decide(self, state: ControllerState) -> Decision:
        if not _can_copy(state):
            return WAIT_FOR_EVENT
        req = state.next_request
        if state.free_slots > 0:
            return StartCopy(req.request_id)
        copy_time = req.est_copy_time
        start = (self.next_slot_time(state) - copy_time
                 - self.margin - self.margin_copies * copy_time)
        if start <= state.now + TIME_EPS:
            return StartCopy(req.request_id)
        return RecheckAt(start)


class DecodeTimedOracle(DecodeTimed):
    """Decode-timed with perfect knowledge of each request's remaining length."""
    name = "decode_timed_oracle"
    uses_true_remaining_tokens = True

    def estimate_remaining(self, active: ActiveRequest) -> float:
        if active.true_remaining_tokens is None:
            raise ValueError("oracle needs true_remaining_tokens; enable it in the simulator")
        return active.true_remaining_tokens


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_HISTORY = REPO_ROOT / "traces" / "mooncake_conv_history.csv"


class DecodeTimedPredicted(DecodeTimed):
    """
    Decode-timed with estimated remaining lengths: a median lookup table built
    from the history trace (see kvstage/predictor.py). Never sees true lengths.

    The simulator creates policies without arguments, so unset arguments come
    from environment variables:
        KV_STAGING_PREDICTOR_HISTORY  history trace CSV (default: traces/mooncake_conv_history.csv)
        KV_STAGING_GENERATION_CAP     output cap; same variable the simulator reads (default 512)
        KV_STAGING_PREDICTOR_MARGIN   safety margin in copy times, e.g. 0, 0.5, 1 (default 0)
    """

    def __init__(self, history_path=None, generation_cap=None, margin_copies=None):
        env = os.environ
        history_path = history_path or env.get("KV_STAGING_PREDICTOR_HISTORY", DEFAULT_HISTORY)
        generation_cap = generation_cap or int(env.get("KV_STAGING_GENERATION_CAP", 512))
        if margin_copies is None:
            margin_copies = float(env.get("KV_STAGING_PREDICTOR_MARGIN", 0))
        super().__init__(margin_copies=margin_copies)
        self.table = RemainingLengthTable.from_trace(history_path, generation_cap)
        # Distinct name per margin so event logs from a margin sweep stay apart.
        self.name = f"decode_timed_predicted_m{margin_copies:g}"

    def estimate_remaining(self, active: ActiveRequest) -> float:
        return self.table.estimate(active.generated_tokens)
