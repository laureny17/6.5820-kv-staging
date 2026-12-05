"""
KV transfer policies. Each one is a rule for when to move a request's KV into
decode GPU memory; see interface.py for what the simulator passes in.

Baselines:
    DirectPush    reserve GPU pages at prefill start, skip the CPU buffer
    BufferedPull  stage in CPU, copy only once the request can start decoding
    EagerStaged   stage in CPU, copy as soon as GPU pages are free
"""

from kvstage.interface import (
    WAIT_FOR_EVENT, ControllerState, CopyPolicy, Decision, StartCopy,
)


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
