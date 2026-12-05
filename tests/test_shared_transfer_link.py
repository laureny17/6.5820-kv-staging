import math
from types import SimpleNamespace

from interconnect import SharedTransferLink
from simulator import Simulator, clock


def test_weight_changes_preserve_transferred_bytes(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    simulator = Simulator(end_time=10)
    link = SharedTransferLink("network", bandwidth=20, max_flows=2)
    completed = {}
    for request_id, size in ((0, 30), (1, 10)):
        flow = SimpleNamespace(
            request=SimpleNamespace(request_id=request_id), size=size, notify=False,
            arrive=lambda: None, can_start=lambda: True, run=lambda: None, complete=lambda: None,
            metrics=SimpleNamespace(service_time=0),
            executor=SimpleNamespace(finish_flow=lambda flow, _: completed.update({flow.request.request_id: clock()})),
        )
        link.flow_arrival(flow)
    link.set_weights({0: 3, 1: 1})
    simulator.schedule(0.5, lambda: link.set_weights({0: 3, 1: 0}))
    simulator.schedule(1, lambda: link.set_weights({0: 3, 1: 1}))

    simulator.run()

    assert math.isclose(completed[0], 1 + 12.5 / 15)
    assert math.isclose(completed[1], 2)
