import sys
import csp.fleet_scheduler as fs
import config
from csp.fleet_scheduler import DAILY_CONFIG, generate_fleet_instance, bay_capacity_bound
from itertools import combinations
import time

inst = generate_fleet_instance(DAILY_CONFIG, seed=config.SEED)
print("parcels:", len(inst["parcels"]), " bay bound:", bay_capacity_bound(inst))

# Plain search with NO route pruning: matching only.
# Copies the structure of solve_backtracking_mrv_fc but skips route_ok_placed.
def search_no_route(instance, max_nodes=20000):
    S = instance["num_slots"]
    vehicles = instance["vehicles"]
    parcels = instance["parcels"]
    n = len(parcels)
    bays = instance["depot_bays"]
    ids = [v["id"] for v in vehicles]
    slot_options = []
    for k in range(bays + 1):
        slot_options.extend(combinations(ids, k))

    def capacity_of(combo):
        return sum(vehicles[v]["capacity"] for v in combo)

    def classes_of(combo):
        allowed = set()
        for v in combo:
            allowed |= vehicles[v]["capabilities"]
        return allowed

    max_slot_cap = max(capacity_of(c) for c in slot_options)

    def cands_and_caps(pattern):
        decided = len(pattern)
        cands = {}
        for p in parcels:
            opts = []
            for s in range(p["tw_start"], p["tw_end"] + 1):
                if s < decided:
                    combo = pattern[s]
                    if combo and p["parcel_class"] in classes_of(combo):
                        opts.append(s)
                else:
                    opts.append(s)
            cands[p["id"]] = opts
        cap = {s: (capacity_of(pattern[s]) if s < decided else max_slot_cap) for s in range(S)}
        return cands, cap

    stats = {"nodes": 0, "leaves": 0, "leaf_pass": 0}
    status = {"v": None}

    def search(pattern):
        if stats["nodes"] >= max_nodes:
            status["v"] = "budget_exhausted"
            return False
        if len(pattern) == S:
            stats["leaves"] += 1
            cands, cap = cands_and_caps(pattern)
            _, m = fs._max_matching(cands, cap)
            if m == n:
                stats["leaf_pass"] += 1
                return True
            return False
        for option in slot_options:
            stats["nodes"] += 1
            if stats["nodes"] >= max_nodes:
                status["v"] = "budget_exhausted"
                return False
            pattern.append(option)
            cands, cap = cands_and_caps(pattern)
            _, m = fs._max_matching(cands, cap)
            if m == n and search(pattern):
                return True
            pattern.pop()
        return False

    t0 = time.perf_counter()
    found = search([])
    ms = (time.perf_counter() - t0) * 1000
    if found:
        st = "matching_only_found_pattern"
    elif status["v"] == "budget_exhausted":
        st = "budget_exhausted"
    else:
        st = "no_pattern_exists_by_matching"
    print(f"RESULT: {st} nodes={stats['nodes']} leaves={stats['leaves']} leaf_pass={stats['leaf_pass']} ms={ms:.1f}")

search_no_route(inst)