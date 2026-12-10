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
    BufferedPullSmallestFirstAged  same, but a transfer that has waited past a
                               limit goes first (starvation guard)
    AdmissionPullOracle        hold each transfer until its decode slot is
    AdmissionPullPredicted     close enough that it arrives just in time
                               (true vs. estimated remaining lengths)

Decode-timed:
    DecodeTimedOracle     time the copy to finish when the next decode slot
                          opens, using each active request's true remaining length
    DecodeTimedPredicted  same timing, using estimated remaining lengths from
                          a table built on the history trace
"""

import os
from abc import abstractmethod
from math import inf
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


def forecast_finish_times(active, estimate_remaining, now, next_step_end, step_time):
    """
    Forecast when each active decode request finishes, earliest first.
    A request with r tokens left (counting the in-progress step) finishes at
    next_step_end + (r - 1) * step, or now + r * step if no step is running.
    """
    if not active:
        return []
    step = step_time(len(active))
    times = []
    for a in active:
        r = estimate_remaining(a)
        if next_step_end is None:
            times.append(now + r * step)
        else:
            times.append(next_step_end + max(r - 1, 0) * step)
    return sorted(times)


class SmallestFirstNetwork:
    """
    Network rule: the pending transfer with the fewest bytes left gets the whole
    link; the rest wait. Ties go to the transfer listed first (the oldest).
    Short prompts stop queueing behind huge ones, the same idea as
    shortest-remaining-first scheduling in pFabric. Mix into a copy policy.

    Only transfers that can move are considered: ones already started, or ones
    whose KV fits in the free CPU buffer. Otherwise a small transfer that can't
    get buffer space would pause the started transfers holding that space,
    and nothing would ever finish (a deadlock seen in the first matrix).
    """

    def network_weights(self, state: NetworkState) -> dict[int, float]:
        if not state.transfers:
            return {}
        movable = [t for t in state.transfers
                   if t.started or t.kv_bytes <= state.cpu_buffer_free]
        if not movable:
            # Nothing can start yet: leave the decision to the link (equal share).
            return {t.request_id: 1.0 for t in state.transfers}
        smallest = min(movable, key=lambda t: t.bytes_remaining)
        return {t.request_id: 1.0 if t is smallest else 0.0 for t in state.transfers}


class BufferedPullSmallestFirst(SmallestFirstNetwork, BufferedPull):
    """Buffered pull's copy rule with smallest-transfer-first on the network."""
    name = "buffered_pull_smallest_first"


class BufferedPullSmallestFirstAged(BufferedPullSmallestFirst):
    """
    Smallest-first with a starvation guard. A transfer that has waited more
    than `age_limit_s` seconds since its prefill finished goes first, oldest
    first, whatever its size. Below the limit it behaves exactly like
    smallest-first.

    If the oldest overdue transfer doesn't fit in the free CPU buffer yet, no
    new transfer may start (weight 0) until it does; transfers already on the
    link keep moving, smallest first. Without this hold, smaller transfers
    keep taking each bit of freed buffer space and a large cache never gets
    in. This can't deadlock: started transfers hold their own space and
    finish, and the buffer drains as caches are copied to the decode GPU
    (every buffer size we run is larger than the largest cache).

    The link is re-decided on network events (a transfer arriving or
    finishing), so an overdue transfer takes over at the next event rather
    than at the exact moment it crosses the limit.

    The simulator creates policies without arguments; the limit comes from
    KV_STAGING_AGE_LIMIT_S (default 20).
    """

    def __init__(self, age_limit_s=None):
        if age_limit_s is None:
            age_limit_s = float(os.environ.get("KV_STAGING_AGE_LIMIT_S", 20))
        if age_limit_s < 0:
            raise ValueError("age limit must be nonnegative")
        self.age_limit_s = age_limit_s
        self.name = f"buffered_pull_smallest_first_aged{age_limit_s:g}"

    def network_weights(self, state: NetworkState) -> dict[int, float]:
        overdue = [t for t in state.transfers if state.now - t.ready_time > self.age_limit_s]
        if not overdue:
            return super().network_weights(state)
        oldest = min(overdue, key=lambda t: t.ready_time)
        if oldest.started or oldest.kv_bytes <= state.cpu_buffer_free:
            return {t.request_id: 1.0 if t is oldest else 0.0 for t in state.transfers}
        # Hold new transfers back so freed buffer space goes to the oldest one.
        started = [t for t in state.transfers if t.started]
        smallest = min(started, key=lambda t: t.bytes_remaining, default=None)
        return {t.request_id: 1.0 if t is smallest else 0.0 for t in state.transfers}


class ProgressivePrefill(EagerStaged):
    """Eager copying of KV released by four groups during prefill."""

    name = "progressive_prefill"
    uses_progressive_prefill = True


class DecodeTimed(CopyPolicy):
    """
    If a decode slot is open, copy now (same as pull). If the batch is full,
    forecast when the next slot not already claimed by a staged request opens
    and start the copy so it lands then:  start = t_slot - est_copy_time - margin,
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
        """
        Forecast when the next unclaimed slot opens: the earliest finish, after
        skipping those that already-staged requests will take (inf if none left).
        """
        times = forecast_finish_times(state.active, self.estimate_remaining, state.now,
                                      state.next_step_end, state.step_time)
        if not times:
            return state.now
        return times[state.claimed_finishes] if state.claimed_finishes < len(times) else inf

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


def load_predictor_table(history_path=None, generation_cap=None) -> RemainingLengthTable:
    """Unset arguments fall back to KV_STAGING_PREDICTOR_HISTORY / KV_STAGING_GENERATION_CAP."""
    env = os.environ
    history_path = history_path or env.get("KV_STAGING_PREDICTOR_HISTORY", DEFAULT_HISTORY)
    generation_cap = generation_cap or int(env.get("KV_STAGING_GENERATION_CAP", 512))
    return RemainingLengthTable.from_trace(history_path, generation_cap)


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
        if margin_copies is None:
            margin_copies = float(os.environ.get("KV_STAGING_PREDICTOR_MARGIN", 0))
        super().__init__(margin_copies=margin_copies)
        self.table = load_predictor_table(history_path, generation_cap)
        # Distinct name per margin so event logs from a margin sweep stay apart.
        self.name = f"decode_timed_predicted_m{margin_copies:g}"

    def estimate_remaining(self, active: ActiveRequest) -> float:
        return self.table.estimate(active.generated_tokens)


class AdmissionPull(BufferedPull):
    """
    Admission-triggered pull (DistServe-style): keep each request's KV on its
    prefill GPU until its decode slot is close, then send it so it arrives just
    in time. Copy rule is buffered pull's; only the network behavior differs.

    Network rule: forecast when each decode slot frees, skip the slots that
    requests already past the network will take, and match the rest to waiting
    transfers in queue order. A transfer gets weight 1 once
        slot_time - bytes_remaining / link_bandwidth - margin <= now
    and weight 0 (paused) before that. The send-time estimate assumes the
    transfer gets the full link; when several are sending at once they share
    it, so they can arrive a little late.

    Subclasses supply estimate_remaining(), like DecodeTimed.
    """

    def __init__(self, margin: float = 0.0):
        self.margin = margin  # seconds

    @abstractmethod
    def estimate_remaining(self, active: ActiveRequest) -> float:
        """Tokens left for this request, counting the in-progress iteration."""

    def network_weights(self, state: NetworkState) -> dict[int, float]:
        finish = forecast_finish_times(state.active, self.estimate_remaining, state.now,
                                       state.next_step_end, state.step_time)
        slots = sorted([state.now] * state.free_slots + finish)[state.queued_ahead:]
        weights = {}
        for k, transfer in enumerate(state.transfers):
            if k >= len(slots):   # no slot in sight for this one yet
                weights[transfer.request_id] = 0.0
                continue
            send_at = slots[k] - transfer.bytes_remaining / state.link_bandwidth - self.margin
            weights[transfer.request_id] = 1.0 if send_at <= state.now + TIME_EPS else 0.0
        return weights


class AdmissionPullOracle(AdmissionPull):
    """Admission pull with each active request's true remaining length."""
    name = "admission_pull_oracle"
    uses_true_remaining_tokens = True

    def estimate_remaining(self, active: ActiveRequest) -> float:
        if active.true_remaining_tokens is None:
            raise ValueError("oracle needs true_remaining_tokens; enable it in the simulator")
        return active.true_remaining_tokens


class AdmissionPullPredicted(AdmissionPull):
    """
    Admission pull with estimated remaining lengths from the history trace.
    Reads KV_STAGING_PREDICTOR_HISTORY / KV_STAGING_GENERATION_CAP like
    DecodeTimedPredicted.
    """
    name = "admission_pull_predicted"

    def __init__(self, history_path=None, generation_cap=None, margin: float = 0.0):
        super().__init__(margin)
        self.table = load_predictor_table(history_path, generation_cap)

    def estimate_remaining(self, active: ActiveRequest) -> float:
        return self.table.estimate(active.generated_tokens)
