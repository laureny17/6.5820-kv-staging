"""Network and PCIe transfer primitives for the staging experiment."""

from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from enum import Enum

from splitwise_sim.flow import Flow
from splitwise_sim.simulator import cancel_event, clock, schedule_event


class KVFlowKind(Enum):
    KVCacheIngress = "ingress"
    KVCacheStagingCopy = "staging_copy"
    KVCacheDirectTransfer = "direct_transfer"


@dataclass(kw_only=True)
class PagedKVFlow(Flow):
    page_pool: 'DecodePagePool'
    generation_cap: int
    can_transfer: 'Callable[[PagedKVFlow], bool] | None' = None

    def __hash__(self):
        return hash(self.node_id)

    @property
    def has_reservation(self):
        return self.request in self.page_pool.allocations

    def can_start(self):
        if self.has_reservation:
            return True
        if self.can_transfer is not None:
            return self.can_transfer(self)
        return self.page_pool.can_stage(self.request, self.generation_cap)

    def reserve_destination(self):
        if not self.has_reservation:
            self.page_pool.reserve(self.request, self.generation_cap)


@dataclass(kw_only=True, eq=False)
class GroupIngress(Flow):
    page_pool: 'DecodePagePool'
    generation_cap: int

    @property
    def has_reservation(self):
        return self.request in self.page_pool.allocations

    @property
    def allocation_bytes(self):
        return self.size

    def can_start(self):
        return super().can_start() and (
            self.has_reservation or self.page_pool.can_stage(self.request, self.generation_cap)
        )

    def reserve_destination(self):
        # Commit GPU pages before occupying CPU space so admitted groups can always drain.
        if not self.has_reservation:
            self.page_pool.reserve(self.request, self.generation_cap)
        super().reserve_destination()


@dataclass(kw_only=True, eq=False)
class GroupCopy(PagedKVFlow):
    @property
    def allocation_bytes(self):
        return self.size


class SharedTransferLink:
    """Share bandwidth by policy weight, defaulting to equal shares.

    With one active transfer allowed, this is a serial FIFO engine.
    """

    def __init__(self, name, bandwidth, max_flows, *, can_bypass=None):
        if bandwidth <= 0 or max_flows < 1:
            raise ValueError("A transfer link needs positive bandwidth and capacity")
        self.name = name
        self.bandwidth = bandwidth
        self.max_flows = max_flows
        self.can_bypass = can_bypass
        self.pending = deque()
        # Node IDs are only unique within a request.
        self.active = {}
        self.weights = None
        self.rates = {}
        self.on_rate_change = None
        self.updated_at = 0.
        self.completion_event = None
        self.on_arrival = self.start_pending
        self.on_completion = self.start_pending

    def flow_arrival(self, flow):
        flow.arrive()
        self.pending.append(flow)
        self.on_arrival()

    def remaining_bytes(self, flow):
        transfer = self.active.get(id(flow))
        if transfer is None:
            return flow.size
        _, remaining = transfer
        transferred = (clock() - self.updated_at) * self.rates[id(flow)]
        return max(0., remaining - transferred)

    def update_progress(self):
        now = clock()
        elapsed = now - self.updated_at
        for key, (flow, remaining) in self.active.items():
            self.active[key] = (flow, max(0., remaining - elapsed * self.rates[key]))
        self.updated_at = now

    def weight(self, flow):
        return 1. if self.weights is None else self.weights.get(int(flow.request.request_id), 0.)

    def set_weights(self, weights):
        if weights == self.weights:
            return
        self.update_progress()
        self.weights = weights
        self.admit_pending()
        self.refresh_rates()

    def start_pending(self):
        if not self.pending or len(self.active) >= self.max_flows:
            return

        self.update_progress()
        active_before = len(self.active)
        self.admit_pending()
        if len(self.active) > active_before:
            self.refresh_rates()

    def admit_pending(self):
        paused = deque()
        blocked = False
        while self.pending and len(self.active) < self.max_flows:
            flow = self.pending[0]
            if self.weight(flow) == 0 or (blocked and not self.can_bypass(flow)):
                paused.append(self.pending.popleft())
                continue
            if not flow.can_start():
                if self.can_bypass is None:
                    break
                # An already-reserved transfer can release pages only after it runs.
                blocked = True
                paused.append(self.pending.popleft())
                continue
            self.pending.popleft()
            flow.run()
            self.active[id(flow)] = (flow, flow.size)
        paused.extend(self.pending)
        self.pending = paused

    def refresh_rates(self):
        groups = {}
        for flow, _ in self.active.values():
            request_id = flow.request.request_id
            groups[request_id] = groups.get(request_id, 0) + 1
        weights = {key: self.weight(flow) / groups[flow.request.request_id]
                   for key, (flow, _) in self.active.items()}
        largest = max(weights.values(), default=0.)
        scaled = {key: weight / largest for key, weight in weights.items()} if largest else weights
        total = sum(scaled.values())
        rates = {key: self.bandwidth * weight / total if total else 0. for key, weight in scaled.items()}
        if self.on_rate_change is not None:
            for key, rate in rates.items():
                if self.rates.get(key) != rate:
                    self.on_rate_change(self.active[key][0], rate)
        changed = rates != self.rates
        self.rates = rates
        if changed or self.completion_event is None:
            self.schedule_completion()

    def schedule_completion(self):
        if self.completion_event is not None:
            cancel_event(self.completion_event)
            self.completion_event = None
        completions = (
            (remaining / self.rates[key] if remaining else 0., flow)
            for key, (flow, remaining) in self.active.items()
            if self.rates[key] > 0 or not remaining
        )
        next_completion = min(completions, key=lambda entry: entry[0], default=None)
        if next_completion is not None:
            delay, flow = next_completion
            if delay == 0:
                self.complete(flow)
            else:
                self.completion_event = schedule_event(delay, lambda: self.complete(flow))

    def complete(self, flow):
        self.completion_event = None
        self.update_progress()
        del self.active[id(flow)]
        del self.rates[id(flow)]
        flow.complete()
        flow.duration = flow.metrics.service_time
        flow.executor.finish_flow(flow, self)
        if flow.notify:
            flow.src.notify_flow_completion(flow)
        self.on_completion()
        self.refresh_rates()
