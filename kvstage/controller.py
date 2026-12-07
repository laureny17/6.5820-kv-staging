"""Adapt the staging simulator's PCIe queue to the copy-policy contract."""

from functools import partial
from math import ceil, inf, isfinite

from kvstage.interface import (
    ActiveRequest, ControllerState, DeferReason, KVLocation, NetworkState, PendingTransfer,
    QueuedRequest, RecheckAt, StartCopy, WakeReason,
)
from splitwise_sim.node import NodeState
from splitwise_sim.performance_model import get_decode_step_time
from splitwise_sim.simulator import cancel_event, clock, schedule_event


class StagedCopyController:
    def __init__(self, policy, network, pcie, events):
        self.policy = policy
        self.network = network
        self.pcie = pcie
        self.events = events
        self.timer = None

    def get_next_copy(self):
        if self.pcie.pending:
            return self.pcie.pending[0], None
        if self.network.active:
            ingress, _ = next(iter(self.network.active.values()))
            return next(ingress.request.successors(ingress)), ingress
        if self.network.pending:
            ingress = self.network.pending[0]
            return next(ingress.request.successors(ingress)), ingress
        return None, None

    def decode_context(self, instance, pool):
        active = tuple(
            ActiveRequest(
                request_id=int(task.request.request_id),
                generated_tokens=task.request.generated_tokens,
                pages_held=pool.allocations[task.request][0],
                true_remaining_tokens=(task.token_size - task.generated_tokens
                                       if self.policy.uses_true_remaining_tokens else None),
            )
            for task in instance.batch if task.state == NodeState.RUNNING and not task.is_complete()
        )
        event = instance.completion_events.get("iteration")
        next_step_end = event.time if active and event is not None and event.time > clock() else None
        # Requests holding GPU pages but not decoding yet (copying, or copied and
        # waiting to join the batch). Each one will take a decode slot.
        active_ids = {a.request_id for a in active}
        staged = sum(int(request.request_id) not in active_ids for request in pool.allocations)
        return active, instance.max_batch_size - len(active), staged, next_step_end

    def update_network(self, reason):
        if self.network.max_flows == 1:
            self.network.start_pending()
            return
        flows = [flow for flow, _ in self.network.active.values()]
        started = len(flows)  # active flows come first and already hold buffer space
        flows.extend(self.network.pending)
        if not flows:
            return
        copy = flows[0].request.flow_node
        buffer = flows[0].dest if self.pcie is not None else None
        active, empty_slots, staged, next_step_end = self.decode_context(copy.dest, copy.page_pool)
        state = NetworkState(
            now=clock(), reason=reason, link_bandwidth=self.network.bandwidth,
            transfers=tuple(PendingTransfer(int(flow.request.request_id), int(flow.size),
                                            ceil(self.network.remaining_bytes(flow)),
                                            flow.metrics.arrival_timestamp,
                                            started=k < started)
                            for k, flow in enumerate(flows)),
            active=active, free_slots=empty_slots,
            cpu_buffer_free=int(buffer.max_memory - buffer.memory) if buffer is not None else 0,
            next_step_end=next_step_end, step_time=partial(get_decode_step_time, copy.dest),
            queued_ahead=staged + (len(self.pcie.pending) if self.pcie is not None else 0),
        )
        weights = self.policy.network_weights(state)
        if any(not isfinite(weight) or weight < 0 for weight in weights.values()):
            raise ValueError("Network weights must be finite and nonnegative")
        self.network.set_weights(weights)

    def get_state(self, copy, ingress, reason):
        now = clock()
        pool = copy.page_pool
        instance = copy.dest
        request = copy.request
        kv_bytes = int(copy.size)
        if self.pcie is None:
            bytes_in_cpu, ready_time = 0, None
        elif ingress is None:
            bytes_in_cpu, ready_time = kv_bytes, now
        else:
            remaining = self.network.remaining_bytes(ingress)
            rate = self.network.rates.get(id(ingress), 0.)
            bytes_in_cpu = kv_bytes - max(1, ceil(remaining))
            ready_time = now + remaining / rate if rate else None
        active, empty_slots, staged, next_step_end = self.decode_context(instance, pool)
        return ControllerState(
            now=now,
            reason=reason,
            next_request=QueuedRequest(
                request_id=int(request.request_id), prompt_tokens=int(request.prompt_size),
                kv_bytes=kv_bytes, kv_bytes_in_cpu=max(0, bytes_in_cpu),
                pages_needed=0 if copy.has_reservation else pool.pages_for(request, 1),
                est_copy_time=kv_bytes / (self.pcie or self.network).bandwidth,
                est_kv_ready_time=ready_time,
                kv_location=KVLocation.CPU if self.pcie is not None else KVLocation.PREFILL_GPU,
            ),
            active=active,
            free_slots=max(0, empty_slots - staged),
            claimed_finishes=max(0, staged - empty_slots),
            free_pages=pool.capacity - pool.occupied - pool.headroom,
            headroom_pages=pool.headroom,
            pcie_busy=bool(self.pcie and self.pcie.active),
            next_step_end=next_step_end,
            step_time=partial(get_decode_step_time, instance),
        )

    def wake(self, reason):
        self.update_network(reason)
        if self.policy.uses_progressive_prefill:
            self.network.start_pending()
        if self.timer is not None:
            cancel_event(self.timer)
            self.timer = None
        copy, ingress = self.get_next_copy()
        if copy is None:
            return
        state = self.get_state(copy, ingress, reason)
        decision = self.policy.decide(state)
        if isinstance(decision, StartCopy):
            if (decision.request_id == state.next_request.request_id and ingress is None
                    and not state.pcie_busy and copy.can_start()):
                self.pcie.start_pending()
                return
        elif isinstance(decision, RecheckAt):
            if not decision.time > state.now:
                raise ValueError("A copy policy must recheck at a time strictly after now")
            if decision.time < inf:
                self.timer = schedule_event(decision.time - state.now, self.on_timer)
        else:
            raise TypeError(f"Unknown copy decision: {decision!r}")

        if ingress is not None:
            blocked = DeferReason.KV_NOT_READY
        elif not copy.can_start():
            blocked = DeferReason.NO_PAGES
        elif state.pcie_busy:
            blocked = DeferReason.PCIE_BUSY
        elif self.policy.requires_decode_slot and state.free_slots == 0:
            blocked = DeferReason.NO_SLOT
        elif isinstance(decision, RecheckAt) and decision.reason is not None:
            blocked = decision.reason
        else:
            blocked = DeferReason.POLICY_WAIT
        self.events.defer(state.next_request.request_id, blocked)

    def on_timer(self):
        self.timer = None
        self.wake(WakeReason.TIMER)


class DirectCopyController(StagedCopyController):
    """Use the direct-push policy to reserve pages and admit network transfers."""

    def __init__(self, policy, network, events):
        super().__init__(policy, network, None, events)
        self.reason = WakeReason.PREFILL_DONE

    def reserve_at_prefill_start(self, flow):
        pool = flow.page_pool
        pages = pool.pages_for(flow.request, 1)
        free = pool.capacity - pool.occupied - pool.headroom
        if (self.policy.reserve_at_prefill_start(pages, free)
                and pool.can_stage(flow.request, flow.generation_cap)):
            flow.reserve_destination()

    def wake(self, reason):
        self.reason = reason
        if self.timer is not None:
            cancel_event(self.timer)
            self.timer = None
        self.update_network(reason)
        self.network.start_pending()

    def can_transfer(self, flow):
        state = self.get_state(flow, None, self.reason)
        enough_pages = flow.page_pool.can_stage(flow.request, flow.generation_cap)
        decision = self.policy.decide(state)
        if isinstance(decision, StartCopy):
            if decision.request_id == state.next_request.request_id and enough_pages:
                return True
        elif isinstance(decision, RecheckAt):
            if not decision.time > state.now:
                raise ValueError("A copy policy must recheck at a time strictly after now")
            if decision.time < inf and (self.timer is None or decision.time < self.timer.time):
                if self.timer is not None:
                    cancel_event(self.timer)
                self.timer = schedule_event(decision.time - state.now, self.on_timer)
        else:
            raise TypeError(f"Unknown copy decision: {decision!r}")
        reason = DeferReason.POLICY_WAIT if enough_pages else DeferReason.NO_PAGES
        self.events.defer(state.next_request.request_id, reason)
        return False
