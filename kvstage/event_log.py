"""Write the simulator-to-analysis event log for staged KV runs."""

import csv
import json

from kvstage.interface import EVENT_LOG_COLUMNS, EventType
from kvstage.transfer import GroupIngress
from splitwise_sim.node import NodeState
from splitwise_sim.simulator import clock


class StagingEventLog:
    def __init__(self, policy_name):
        self.policy_name = policy_name
        self.events = []
        self.defer_reasons = {}
        self.slot_counts = {}

    def record(self, event, request_id=-1, *, timestamp=None, bytes=0, pages=0, detail=""):
        now = clock() if timestamp is None else timestamp
        self.events.append((now, int(request_id), event.value, bytes, pages, detail, self.policy_name))

    def defer(self, request_id, reason):
        if self.defer_reasons.get(request_id) != reason:
            self.defer_reasons[request_id] = reason
            self.record(EventType.COPY_DEFERRED, request_id, detail=reason.value)

    def network_rate(self, flow, rate):
        group = str(flow.node_id) if isinstance(flow, GroupIngress) else ""
        self.record(EventType.NET_RATE, flow.request.request_id, bytes=rate, detail=group)

    def decode_slots(self, instance):
        worker = instance.instance_id
        used = len(instance.token_tasks_in_batch)
        if self.slot_counts.get(worker) != used:
            self.slot_counts[worker] = used
            detail = json.dumps({"worker": worker, "used": used, "capacity": instance.max_batch_size})
            self.record(EventType.DECODE_SLOTS, detail=detail)

    def record_node(self, node, start, end, *, bytes=0, detail=""):
        if node.state in (NodeState.RUNNING, NodeState.BLOCKED, NodeState.COMPLETED):
            self.record(start, node.request.request_id, timestamp=node.metrics.start_timestamp, bytes=bytes, detail=detail)
        if end is not None and node.state == NodeState.COMPLETED:
            self.record(end, node.request.request_id, timestamp=node.metrics.completion_timestamp, bytes=bytes, detail=detail)

    def record_groups(self, groups, group_start, group_end, start, end):
        for group in groups:
            if isinstance(group, GroupIngress):
                group_id = group.node_id
                if group.state != NodeState.NONE:
                    self.record(EventType.NET_GROUP_READY, group.request.request_id,
                                timestamp=group.metrics.arrival_timestamp, bytes=int(group.size), detail=str(group_id))
            else:
                group_id = next(group.request.predecessors(group)).node_id
            self.record_node(group, group_start, group_end, bytes=int(group.size), detail=str(group_id))
        started = [g for g in groups if g.state in (NodeState.RUNNING, NodeState.COMPLETED)]
        if started:
            self.record(start, started[0].request.request_id,
                        timestamp=min(g.metrics.start_timestamp for g in started),
                        bytes=sum(int(g.size) for g in groups))
        if all(g.state == NodeState.COMPLETED for g in groups):
            self.record(end, groups[0].request.request_id,
                        timestamp=max(g.metrics.completion_timestamp for g in groups),
                        bytes=sum(int(g.size) for g in groups))

    def record_request(self, request, completed):
        copy = request.flow_node
        ingress = next(request.predecessors(copy))
        decode = next(request.successors(copy))
        direct = ingress is request.root_node
        progressive = isinstance(ingress, GroupIngress)
        detail = {"output_tokens": int(request.token_size), "direct": direct}
        if progressive:
            detail["progressive"] = True
        self.record(EventType.ARRIVE, request.request_id, timestamp=request.metrics.router_arrival_timestamp,
                    detail=json.dumps(detail))
        self.record_node(request.root_node, EventType.PREFILL_START, EventType.PREFILL_END)
        if direct:
            self.record_node(copy, EventType.NET_START, EventType.NET_END, bytes=int(copy.size))
        elif progressive:
            copies = list(request.predecessors(decode))
            ingresses = [next(request.predecessors(group)) for group in copies]
            self.record_groups(ingresses, EventType.NET_GROUP_START, EventType.NET_GROUP_END,
                               EventType.NET_START, EventType.NET_END)
            self.record_groups(copies, EventType.PCIE_GROUP_START, EventType.PCIE_GROUP_END,
                               EventType.PCIE_START, EventType.PCIE_END)
        else:
            self.record_node(ingress, EventType.NET_START, EventType.NET_END, bytes=int(ingress.size))
            self.record_node(copy, EventType.PCIE_START, EventType.PCIE_END, bytes=int(copy.size))
        self.record_node(decode, EventType.DECODE_ADMIT, None)
        first = request.metrics.first_decode_token_timestamp
        if first is not None:
            self.record(EventType.FIRST_DECODE_TOKEN, request.request_id, timestamp=first)
        if completed:
            self.record(EventType.COMPLETE, request.request_id, timestamp=request.metrics.router_completion_timestamp)

    def save(self, path):
        self.record(EventType.RUN_END)
        with open(path, "w", newline="") as file:
            writer = csv.writer(file, lineterminator="\n")
            writer.writerow(EVENT_LOG_COLUMNS)
            writer.writerows(sorted(self.events, key=lambda row: row[0]))
