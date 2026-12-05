from math import inf

from kvstage.interface import CopyPolicy, RecheckAt, StartCopy


class EagerStaged(CopyPolicy):
    """Start copying the ready FIFO head as soon as memory and PCIe allow."""

    name = "eager_staged"

    def decide(self, state):
        request = state.next_request
        if request is not None and request.kv_ready and not state.pcie_busy:
            if request.pages_needed <= state.free_pages:
                return StartCopy(request.request_id)
        return RecheckAt(inf)
