from csp.fleet_scheduler import generate_fleet_instance, STRESS_CONFIG, relaxed_config
import config
inst = generate_fleet_instance(relaxed_config(STRESS_CONFIG), seed=config.SEED + 100)
cands = {p["id"]: list(range(p["tw_start"], p["tw_end"] + 1)) for p in inst["parcels"]}
cap = {s: 16 for s in range(12)}
from csp.fleet_scheduler import _max_matching
_, m = _max_matching(cands, cap)
print("matched", m, "of", len(inst["parcels"]))