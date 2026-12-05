"""Adapt the staging simulator's PCIe queue to the copy-policy contract."""

from functools import partial
from math import ceil, inf, isfinite

from kvstage.interface import (
    ActiveRequest, ControllerState, DeferReason, NetworkState, PendingTransfer,
    QueuedRequest, RecheckAt, StartCopy, WakeReason,
)
from node import NodeState
from performance_model import get_decode_step_time
from simulator import cancel_event, clock, schedule_event


class StagedCopyController:
    def __init__(self, policy, network, pcie, events):
        if policy.uses_direct_path:
            raise ValueError("Direct push needs a direct prefill-to-GPU path; use a staged policy here")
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
            return ingress.request.flow_node, ingress
        if self.network.pending:
            ingress = self.network.pending[0]
            return ingress.request.flow_node, ingress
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
        return active, instance.max_batch_size - len(active), next_step_end

    def update_network(self, reason):
        if self.network.max_flows == 1:
            self.network.start_pending()
            return
        flows = [flow for flow, _ in self.network.active.values()]
        flows.extend(self.network.pending)
        if not flows:
            return
        copy = flows[0].request.flow_node
        buffer = flows[0].dest
        active, free_slots, next_step_end = self.decode_context(copy.dest, copy.page_pool)
        state = NetworkState(
            now=clock(), reason=reason, link_bandwidth=self.network.bandwidth,
            transfers=tuple(PendingTransfer(int(flow.request.request_id), int(flow.size),
                                            ceil(self.network.remaining_bytes(flow)),
                                            flow.request.metrics.prompt_end_timestamp)
                            for flow in flows),
            active=active, free_slots=free_slots, cpu_buffer_free=int(buffer.max_memory - buffer.memory),
            next_step_end=next_step_end, step_time=partial(get_decode_step_time, copy.dest),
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
        if ingress is None:
            bytes_in_cpu, ready_time = kv_bytes, now
        else:
            remaining = self.network.remaining_bytes(ingress)
            rate = self.network.rates.get(id(ingress), 0.)
            bytes_in_cpu = kv_bytes - max(1, ceil(remaining))
            ready_time = now + remaining / rate if rate else None
        active, free_slots, next_step_end = self.decode_context(instance, pool)
        return ControllerState(
            now=now,
            reason=reason,
            next_request=QueuedRequest(
                request_id=int(request.request_id), prompt_tokens=int(request.prompt_size),
                kv_bytes=kv_bytes, kv_bytes_in_cpu=max(0, bytes_in_cpu),
                pages_needed=pool.pages_for(request, 1), est_copy_time=kv_bytes / self.pcie.bandwidth,
                est_kv_ready_time=ready_time,
            ),
            active=active,
            free_slots=free_slots,
            free_pages=pool.capacity - pool.occupied - pool.headroom,
            headroom_pages=pool.headroom,
            pcie_busy=bool(self.pcie.active),
            next_step_end=next_step_end,
            step_time=partial(get_decode_step_time, instance),
        )

    def wake(self, reason):
        self.update_network(reason)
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
