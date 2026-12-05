from types import SimpleNamespace

from splitwise_sim.simulator import Simulator, TraceSimulator, clock


def test_time_zero_arrives_after_startup(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    startup = []
    request = SimpleNamespace(arrival_timestamp=0.0)
    cluster = SimpleNamespace(run=lambda: startup.append("cluster"))

    def arrive(loaded_request):
        assert startup == ["cluster", "router", "arbiter"]
        assert loaded_request is request
        startup.append("arrival")

    router = SimpleNamespace(run=lambda: startup.append("router"), request_arrival=arrive)
    arbiter = SimpleNamespace(run=lambda: startup.append("arbiter"))
    simulator = TraceSimulator(SimpleNamespace(requests=[request]), cluster, {}, router, arbiter, 1)
    monkeypatch.setattr(simulator, "save_results", lambda: None)

    simulator.run()

    assert startup[-1] == "arrival"


def test_end_time_keeps_boundary_events_and_censors_later_ones(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    simulator = Simulator(end_time=1)
    events = []
    simulator.schedule(1, lambda: events.append(clock()))
    simulator.schedule(1, lambda: events.append(clock()))
    simulator.schedule(2, lambda: events.append(clock()))

    simulator.run()

    assert events == [1, 1]
    assert clock() == 1
