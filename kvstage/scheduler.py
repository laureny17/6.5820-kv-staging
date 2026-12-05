"""SplitwiseSim scheduler for project KV transfer policies."""

from functools import partial

from splitwise_sim import utils
from splitwise_sim.flow import Flow
from splitwise_sim.scheduler import KVRoundRobinScheduler
from splitwise_sim.simulator import clock, schedule_event
from kvstage.controller import DirectCopyController, StagedCopyController
from kvstage.event_log import StagingEventLog
from kvstage.interface import WakeReason
from kvstage.memory import DecodePagePool
from kvstage.transfer import GroupCopy, GroupIngress, KVFlowKind, PagedKVFlow, SharedTransferLink


class CPUStagingBuffer:
    """Intermediate KV storage for the staging scheduler."""

    def __init__(self, max_memory, on_release, debug):
        if max_memory <= 0:
            raise ValueError("CPU staging capacity must be positive")
        self.memory = 0
        self.max_memory = max_memory
        self.on_release = on_release
        self.logger = utils.file_logger("cpu_staging") if debug else None
        if self.logger is not None:
            self.logger.info("timestamp,request_id,event,kv_bytes,reserved_bytes,capacity_bytes")

    def alloc_memory(self, request, memory):
        if self.memory + memory > self.max_memory:
            raise ValueError("CPU staging reservation exceeds capacity")
        self.memory += memory
        self.log_reservation(request, "reserve", memory)

    def free_memory(self, request, memory):
        if memory > self.memory:
            raise ValueError("CPU staging release exceeds reserved bytes")
        self.memory -= memory
        self.log_reservation(request, "release", memory)
        self.on_release()

    def log_reservation(self, request, event, memory):
        if self.logger is not None:
            self.logger.info("%s,%s,%s,%s,%s,%s", clock(), request.request_id, event,
                             memory, self.memory, self.max_memory)


class KVStagingScheduler(KVRoundRobinScheduler):
    """Route KV through a shared network and a serial CPU-to-GPU copy engine."""

    def __init__(self, pcie_bandwidth, share_network_bandwidth, cpu_buffer_gib,
                 page_tokens, generation_cap, gpu_kv_budget_gib, copy_policy, **kwargs):
        super().__init__(**kwargs)
        if not isinstance(page_tokens, int) or page_tokens < 1:
            raise ValueError("GPU KV page size must be a positive integer")
        if not isinstance(generation_cap, int) or generation_cap < 1:
            raise ValueError("Generation cap must be a positive integer")
        self.page_tokens = page_tokens
        self.generation_cap = generation_cap
        self.gpu_kv_budget = float("inf") if gpu_kv_budget_gib is None else gpu_kv_budget_gib * 1024**3
        if self.gpu_kv_budget <= 0:
            raise ValueError("GPU KV budget must be positive")
        self.decode_page_pools = {}
        self.direct = copy_policy.uses_direct_path
        self.progressive = copy_policy.uses_progressive_prefill
        self.network = SharedTransferLink(
            "StagingNetwork", self.transfer_bandwidth,
            max_flows=float("inf") if share_network_bandwidth else 1,
            can_bypass=(lambda flow: flow.has_reservation) if self.direct or self.progressive else None,
        )
        self.events = StagingEventLog(copy_policy.name)
        if self.direct:
            self.copy_controller = DirectCopyController(copy_policy, self.network, self.events)
            self.network.on_completion = partial(self.copy_controller.wake, WakeReason.KV_ARRIVED)
        else:
            self.cpu_buffer = CPUStagingBuffer(
                int(cpu_buffer_gib * 1024**3), self.network.start_pending, self.debug,
            )
            self.pcie = SharedTransferLink("StagingPCIe", pcie_bandwidth * 1024**3, max_flows=1)
            self.copy_controller = StagedCopyController(copy_policy, self.network, self.pcie, self.events)
            self.pcie.on_arrival = partial(self.copy_controller.wake, WakeReason.KV_ARRIVED)
            self.pcie.on_completion = partial(self.copy_controller.wake, WakeReason.COPY_DONE)
        self.network.on_rate_change = self.events.network_rate
        self.network.on_arrival = partial(self.copy_controller.wake, WakeReason.PREFILL_DONE)

    def add_instance(self, instance):
        super().add_instance(instance)
        if instance in self.token_instances:
            self.decode_page_pools[instance] = DecodePagePool(
                instance, self.page_tokens, self.gpu_kv_budget, self.debug, self.events,
            )
            instance.memory_release_callbacks.append(partial(self.copy_controller.wake, WakeReason.PAGES_FREED))
            instance.decode_step_callbacks.append(partial(self.copy_controller.wake, WakeReason.DECODE_STEP_END))
            instance.batch_change_callbacks.append(self.events.decode_slots)
            self.events.decode_slots(instance)

    def save_all_request_metrics(self):
        super().save_all_request_metrics()
        for request in self.executing_queue:
            self.events.record_request(request, completed=False)
        for request in self.completed_queue:
            self.events.record_request(request, completed=True)
        self.events.save(f"staging_events_{self.application.application_id}.csv")

    def add_kv_cache_transfer(self, request, src_instance, dest_instance, bandwidth):
        prompt_task = request.root_node
        token_task = next(request.successors(prompt_task))
        prompt_task.instance = src_instance
        token_task.instance = dest_instance
        if request.token_size < 1:
            raise ValueError(f"Request {request.request_id} needs at least one output token")
        request.token_size = min(request.token_size, self.generation_cap)
        request.max_seq_len = request.prompt_size + request.token_size
        token_task.token_size = request.token_size - 1  # Prefill generates the first output token.
        page_pool = self.decode_page_pools[dest_instance]
        token_task.page_pool = page_pool
        needed_pages = page_pool.pages_for(request, self.generation_cap)
        if needed_pages > page_pool.capacity:
            raise ValueError(
                f"Request {request.request_id} needs {needed_pages} decode KV pages at the generation cap, "
                f"but the decode GPU budget has {page_pool.capacity} pages"
            )
        # Transfer the same KV bytes that the prompt allocated, including its first token.
        size = prompt_task.memory
        if self.direct:
            flow = request.create_flow(
                KVFlowKind.KVCacheDirectTransfer, factory=PagedKVFlow, size=size,
                src=src_instance, dest=dest_instance, page_pool=page_pool,
                generation_cap=self.generation_cap, can_transfer=self.copy_controller.can_transfer,
            )
            flow.link = self.network
            flow.notify = True
            prompt_task.on_start = partial(self.copy_controller.reserve_at_prefill_start, flow)
            request.flow_node = flow
            request.dag.remove_edge(prompt_task, token_task)
            request.dag.add_edge(prompt_task, flow)
            request.dag.add_edge(flow, token_task)
            return
        if self.progressive:
            self.add_progressive_transfer(prompt_task, token_task, page_pool, int(size))
            return
        if size > self.cpu_buffer.max_memory:
            raise ValueError(
                f"Request {request.request_id} needs {size} CPU staging bytes, "
                f"but capacity is {self.cpu_buffer.max_memory} bytes"
            )
        ingress = request.create_flow(
            KVFlowKind.KVCacheIngress, factory=Flow, size=size, src=src_instance, dest=self.cpu_buffer,
        )
        ingress.link = self.network
        ingress.notify = True
        copy = request.create_flow(
            KVFlowKind.KVCacheStagingCopy, factory=PagedKVFlow, size=size,
            src=self.cpu_buffer, dest=dest_instance,
            page_pool=page_pool, generation_cap=self.generation_cap,
        )
        copy.link = self.pcie
        request.flow_node = copy

        request.dag.remove_edge(prompt_task, token_task)
        request.dag.add_edge(prompt_task, ingress)
        request.dag.add_edge(ingress, copy)
        request.dag.add_edge(copy, token_task)

    def add_progressive_transfer(self, prompt, decode, pool, size):
        request = prompt.request
        group_bytes, remainder = divmod(size, 4)
        if group_bytes + bool(remainder) > self.cpu_buffer.max_memory:
            raise ValueError(f"Request {request.request_id} needs more CPU staging space than the buffer holds")

        request.dag.remove_edge(prompt, decode)
        ingresses = []
        for group in range(4):
            transfer = dict(size=group_bytes + (group < remainder), page_pool=pool,
                            generation_cap=self.generation_cap)
            ingress = request.create_flow(KVFlowKind.KVCacheIngress, factory=GroupIngress,
                                          src=prompt.instance, dest=self.cpu_buffer, **transfer)
            copy = request.create_flow(KVFlowKind.KVCacheStagingCopy, factory=GroupCopy,
                                       src=self.cpu_buffer, dest=decode.instance, **transfer)
            ingress.link = self.network
            ingress.notify = True
            copy.link = self.pcie
            request.dag.add_edge(ingress, copy)
            request.dag.add_edge(copy, decode)
            ingresses.append(ingress)

        # The last group is released by prefill completion. The other groups
        # enter the same network at the quarter points of the prefill iteration.
        request.dag.add_edge(prompt, ingresses[-1])
        request.flow_node = copy
        prompt.on_start = partial(self.release_early_groups, prompt, ingresses[:-1])

    def release_early_groups(self, prompt, ingresses):
        for group, ingress in enumerate(ingresses, 1):
            schedule_event(prompt.instance.iteration_duration * group / 4,
                           partial(prompt.executor.submit_flow, ingress))
