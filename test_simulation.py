import sys
sys.path.insert(0, ".")
from backend.app.simulation import simulate

def test_mass_casualty():
    snap = {
        "beds":{"value":70,"capacity":100,"utilization":70},
        "icu":{"value":10,"capacity":20,"utilization":50},
        "medicine_stock":{"value":700,"capacity":1000,"utilization":70},
        "staff_available":{"value":80,"capacity":100,"utilization":80},
        "lab_queue":{"value":15,"capacity":60,"utilization":25},
        "patients":{"value":300,"capacity":500,"utilization":60},
    }
    out = simulate(snap,"mass_casualty",1.0)
    assert out["projected_state"]["beds"]["value"] == 170
    assert out["risks"]
