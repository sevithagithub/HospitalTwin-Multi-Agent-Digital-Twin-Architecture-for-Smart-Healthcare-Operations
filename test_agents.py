import sys
sys.path.insert(0, ".")
from backend.app.agents import run_agents

def test_agents():
    twin = {
        "icu":{"value":19,"capacity":20,"utilization":95},
        "medicine_stock":{"value":100,"capacity":1000,"utilization":10},
        "staff_available":{"value":50,"capacity":100,"utilization":50},
        "beds":{"value":95,"capacity":100,"utilization":95},
    }
    out = run_agents(twin)
    assert len(out) == 5
    assert any(x["priority"] == "HIGH" for x in out)
