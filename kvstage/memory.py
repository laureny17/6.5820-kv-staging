"""Paged decode GPU memory for the staging scheduler."""

from splitwise_sim.simulator import clock
from splitwise_sim.utils import file_logger
from kvstage.interface import EventType


class DecodePagePool:
    def __init__(self, instance, page_tokens, budget_bytes, debug, events):
        self.instance = instance
        self.page_tokens = page_tokens
        model = instance.model
        self.page_bytes = int(2 * page_tokens * model.architecture.hidden_size
                              * model.architecture.num_layers * model.size.dtype_size)
        available_bytes = instance.max_memory - instance.memory
        self.capacity = int(min(available_bytes, budget_bytes) // self.page_bytes)
        self.occupied = 0
        self.staged = 0
        self.headroom = 0
        self.allocations = {}
        self.events = events
        name = f"gpu_kv_pages_{instance.instance_id}"
        self.logger = file_logger(name) if debug else None
        if self.logger is not None:
            self.logger.info("timestamp,request_id,event,generated_tokens,request_pages,occupied_pages,staged_pages,"
                             "headroom_pages,capacity_pages,page_tokens,page_bytes")

    def pages_for(self, request, generated_tokens):
        tokens = request.prompt_size + generated_tokens
        return int((tokens + self.page_tokens - 1) // self.page_tokens) * int(request.batch_size)

    def can_stage(self, request, generation_cap):
        committed = self.pages_for(request, generation_cap)
        return self.occupied + self.headroom + committed <= self.capacity

    def reserve(self, request, generation_cap):
        if request in self.allocations or not self.can_stage(request, generation_cap):
            raise ValueError("Cannot reserve decode KV pages")
        prompt_pages = self.pages_for(request, 1)
        growth_pages = self.pages_for(request, generation_cap) - prompt_pages
        self.allocations[request] = (prompt_pages, growth_pages)
        self.occupied += prompt_pages
        self.staged += prompt_pages
        self.headroom += growth_pages
        self.instance.alloc_memory(request, prompt_pages * self.page_bytes)
        self.log(request, "reserve", prompt_pages)
        self.events.record(EventType.PAGES_ALLOC, request.request_id, pages=prompt_pages,
                           bytes=prompt_pages * self.page_bytes, detail="staged")

    def admit(self, request):
        pages, _ = self.allocations[request]
        self.staged -= pages
        self.log(request, "admit", pages)

    def iterations_until_growth(self, request):
        tokens = request.prompt_size + request.generated_tokens
        return int((-tokens) % self.page_tokens) + 1

    def grow(self, request):
        pages, headroom = self.allocations[request]
        updated_pages = self.pages_for(request, request.generated_tokens)
        growth = updated_pages - pages
        if not growth:
            return
        if growth < 0 or growth > headroom:
            raise ValueError("Decode KV growth exceeds its commitment")
        self.allocations[request] = (updated_pages, headroom - growth)
        self.occupied += growth
        self.headroom -= growth
        self.instance.alloc_memory(request, growth * self.page_bytes)
        self.log(request, "grow", updated_pages)
        self.events.record(EventType.PAGES_ALLOC, request.request_id, pages=growth,
                           bytes=growth * self.page_bytes, detail="growth")

    def release(self, request):
        pages, headroom = self.allocations.pop(request)
        self.occupied -= pages
        self.headroom -= headroom
        self.log(request, "release", 0)
        self.events.record(EventType.PAGES_FREE, request.request_id, pages=pages, bytes=pages * self.page_bytes)
        self.instance.free_memory(request, pages * self.page_bytes)

    def log(self, request, event, pages):
        if self.logger is not None:
            self.logger.info("%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s", clock(), request.request_id, event,
                             request.generated_tokens, pages, self.occupied, self.staged, self.headroom,
                             self.capacity, self.page_tokens, self.page_bytes)
