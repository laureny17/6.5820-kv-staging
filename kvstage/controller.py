"""Adapt the staging simulator's PCIe queue to the copy-policy contract."""

from functools import partial
from math import ceil, inf

from kvstage.interface import ActiveRequest, ControllerState, QueuedRequest, RecheckAt, StartCopy, WakeReason
from node import NodeState
from performance_model import get_decode_step_time
from simulator import cancel_event, clock, schedule_event


class StagedCopyController:
    def __init__(self, policy, network, pcie):
        self.policy = policy
        self.network = network
        self.pcie = pcie
        self.timer = None

    def on_prefill_done(self):
        self.network.start_pending()
        self.wake(WakeReason.PREFILL_DONE)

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

    def get_state(self, copy, ingress, reason):
        now = clock()
        pool = copy.page_pool
        instance = copy.dest
        request = copy.request
        kv_bytes = int(copy.size)
        if ingress is None:
            bytes_in_cpu = kv_bytes
            ready_time = now
        elif id(ingress) in self.network.active:
            remaining = self.network.remaining_bytes(ingress)
            bytes_in_cpu = kv_bytes - max(1, ceil(remaining))
            ready_time = now + remaining * len(self.network.active) / self.network.bandwidth
        else:
            bytes_in_cpu, ready_time = 0, None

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
        next_step_end = event.time if active and event is not None and event.time > now else None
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
            free_slots=instance.max_batch_size - len(active),
            free_pages=pool.capacity - pool.occupied - pool.headroom,
            headroom_pages=pool.headroom,
            pcie_busy=bool(self.pcie.active),
            next_step_end=next_step_end,
            step_time=partial(get_decode_step_time, instance),
        )

    def wake(self, reason):
        if self.timer is not None:
            cancel_event(self.timer)
            self.timer = None
        copy, ingress = self.get_next_copy()
        if copy is None:
            return
        state = self.get_state(copy, ingress, reason)
        decision = self.policy.decide(state)
        if isinstance(decision, StartCopy):
            if decision.request_id == state.next_request.request_id and ingress is None:
                self.pcie.start_pending()  # Enforces PCIe and page capacity independently of the policy.
        elif isinstance(decision, RecheckAt):
            if not decision.time > state.now:
                raise ValueError("A copy policy must recheck at a time strictly after now")
            if decision.time < inf:
                self.timer = schedule_event(decision.time - state.now, self.on_timer)
        else:
            raise TypeError(f"Unknown copy decision: {decision!r}")

    def on_timer(self):
        self.timer = None
        self.wake(WakeReason.TIMER)
