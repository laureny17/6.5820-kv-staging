from types import SimpleNamespace

from simulator import TraceSimulator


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
