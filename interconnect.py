import logging

from collections import deque
from dataclasses import dataclass, field
from enum import IntEnum

from flow import Flow
from processor import CPU, GPU
from simulator import clock, schedule_event, cancel_event, reschedule_event
from server import Server


class LinkType(IntEnum):
    DEFAULT = 0
    PCIeLink = 1
    EthernetLink = 2
    IBLink = 3
    NVLink = 4
    RDMADirectLink = 5
    DummyLink = 6


@dataclass(kw_only=True)
class Link():
    """
    Links are unidirectional edges in the cluster interconnect topology graph.
    They are the lowest-level networking equivalent of Processors.
    Instead of Tasks, Links can run (potentially multiple) Flows.
    Links have a maximum bandwidth they can support, after which point they become congested.

    TODO: replace with a higher-fidelity network model (e.g., ns-3).

    Attributes:
        link_type (LinkType): Type of the Link (e.g., NVLink, IB, etc).
        src (object): Source endpoint
        dest (object): Destination endpoint
        bandwidth (float): The maximum bandwidth supported by the Link.
        bandwidth_used (float): The bandwidth used by the Link.
        server (Server): The Server that the Processor belongs to.
        flows (List[Flow]): Flows running on this Link.
        max_flows (int): Maximum number of flows that can run in parallel on the link.
    """
    link_type: LinkType = LinkType.DEFAULT
    name: str
    src: object
    dest: object
    bandwidth: float
    bandwidth_used: float
    _bandwidth_used: float = 0
    max_flows: int
    retry: bool = True
    retry_delay: float = 1.
    overheads: dict = field(default_factory=dict)

    # queues
    pending_queue: list[Flow] = field(default_factory=list)
    executing_queue: list[Flow] = field(default_factory=list)
    completed_queue: list[Flow] = field(default_factory=list)

    @property
    def bandwidth_used(self):
        return self._bandwidth_used

    @bandwidth_used.setter
    def bandwidth_used(self, bandwidth_used):
        if type(bandwidth_used) is property:
            bandwidth_used = 0
        if bandwidth_used < 0:
            raise ValueError("Bandwidth used cannot be negative")
        elif bandwidth_used > self.bandwidth:
            raise ValueError("Cannot exceed link bandwidth")
        self._bandwidth_used = bandwidth_used

    @property
    def bandwidth_free(self):
        return self.bandwidth - self.bandwidth_used

    @property
    def peers(self):
        pass

    def flow_arrival(self, flow):
        """
        Flow arrives at the Link.
        """
        flow.instance = self
        flow.arrive()
        self.pending_queue.append(flow)
        if len(self.pending_queue) > 0 and len(self.executing_queue) < self.max_flows:
            if flow.dest.memory + flow.request.memory <= flow.dest.max_memory:
                self.run_flow(flow)
            elif self.retry:
                schedule_event(self.retry_delay, lambda link=self,flow=flow: link.retry_flow(flow))
            else:
                # will lead to OOM
                self.run_flow(flow)

    def flow_completion(self, flow):
        """
        Flow completes on this Link.
        """
        flow.complete()
        self.executing_queue.remove(flow)
        self.completed_queue.append(flow)
        flow.executor.finish_flow(flow, self)
        if flow.notify:
            flow.src.notify_flow_completion(flow)
        self.bandwidth_used -= (self.bandwidth - self.bandwidth_used)
        if len(self.pending_queue) > 0 and len(self.executing_queue) < self.max_flows:
            next_flow = self.pending_queue[0]
            if next_flow.dest.memory + next_flow.request.memory <= next_flow.dest.max_memory:
                self.run_flow(next_flow)
            elif self.retry:
                schedule_event(self.retry_delay, lambda link=self,flow=flow: link.retry_flow(flow))
            else:
                # will lead to OOM
                self.run_flow(next_flow)

    def retry_flow(self, flow):
        """
        Flow is retried on this Link.
        """
        if flow not in self.pending_queue:
            return
        if (len(self.executing_queue) < self.max_flows) and (flow.dest.memory + flow.request.memory <= flow.dest.max_memory):
            self.run_flow(flow)
        elif self.retry:
            schedule_event(self.retry_delay, lambda link=self,flow=flow: link.retry_flow(flow))
        else:
            # will lead to OOM
            self.run_flow(flow)

    def get_duration(self, flow):
        """
        FIXME: this can be shorter than prompt duration
        """
        return flow.size / (self.bandwidth - self.bandwidth_used)

    def run_flow(self, flow):
        """
        Run a Flow on this Link.
        """
        flow.run()
        self.pending_queue.remove(flow)
        self.executing_queue.append(flow)
        flow.duration = self.get_duration(flow)
        # TODO: policy on how to allocate bandwidth to multiple flows
        self.bandwidth_used += (self.bandwidth - self.bandwidth_used)
        schedule_event(flow.duration,
                       lambda link=self,flow=flow: link.flow_completion(flow))

    def preempt_flow(self, flow):
        """
        Preempt a flow on this Link.
        """
        flow.preempt()
        raise NotImplementedError


@dataclass(kw_only=True)
class PCIeLink(Link):
    """
    PCIeLink is a specific type of Link between CPUs and GPUs.
    """
    link_type: LinkType = LinkType.PCIeLink
    src: CPU
    dest: GPU


@dataclass(kw_only=True)
class EthernetLink(Link):
    """
    EthernetLink is standard Ethernet between Servers.
    """
    link_type: LinkType = LinkType.EthernetLink
    src: Server
    dest: Server


@dataclass(kw_only=True)
class IBLink(Link):
    """
    IBLink is the Infiniband Link between Servers.
    """
    link_type: LinkType = LinkType.IBLink
    src: Server
    dest: Server


@dataclass(kw_only=True)
class NVLink(Link):
    """
    NVLink is a specific type of Link between GPUs.
    """
    link_type: LinkType = LinkType.NVLink
    src: GPU
    dest: GPU


@dataclass(kw_only=True)
class RDMADirectLink(Link):
    """
    RDMADirect is the Infiniband link between GPUs across/within Servers.
    """
    link_type: LinkType = LinkType.RDMADirectLink
    src: GPU
    dest: GPU


@dataclass(kw_only=True)
class DummyLink(Link):
    """
    A Link whose bandwidth is never actually used and can hold infinite flows.
    Used to simulate delay.
    """
    link_type: LinkType = LinkType.DummyLink
    src: object = None
    dest: object = None
    max_flows: float = float("inf")

    @property
    def bandwidth_used(self):
        return self._bandwidth_used

    @bandwidth_used.setter
    def bandwidth_used(self, bandwidth_used):
        return


class SharedTransferLink:
    """Share bandwidth by policy weight, defaulting to equal shares.

    With one active transfer allowed, this is a serial FIFO engine.
    """

    def __init__(self, name, bandwidth, max_flows):
        if bandwidth <= 0 or max_flows < 1:
            raise ValueError("A transfer link needs positive bandwidth and capacity")
        self.name = name
        self.bandwidth = bandwidth
        self.max_flows = max_flows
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
        while self.pending and len(self.active) < self.max_flows:
            flow = self.pending[0]
            if self.weight(flow) == 0:
                paused.append(self.pending.popleft())
                continue
            if not flow.can_start():
                break
            self.pending.popleft()
            flow.run()
            self.active[id(flow)] = (flow, flow.size)
        paused.extend(self.pending)
        self.pending = paused

    def refresh_rates(self):
        weights = {key: self.weight(flow) for key, (flow, _) in self.active.items()}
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
