import os
import sys
import time
from itertools import combinations, permutations
import numpy as np

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config
from world.cost_map import is_rush_hour


PROJECT_VEHICLE_CAPABILITIES = [
    ["standard", "hazmat"],
    ["standard", "cold_chain", "hazmat"],
    ["standard"],
    ["standard", "cold_chain", "hazmat"],
]
SPECIAL_CLASSES = ("standard", "cold_chain", "hazmat")
TIME_WINDOW_WIDTH_SLOTS = 3

DAILY_CONFIG = {
    "name": "daily", "num_vehicles": 4, "vehicle_capacity": 8, "num_slots": 12,
    "depot_bays": 1, "num_parcels": 58, "slot_time_budget": 45.0,
}
STRESS_CONFIG = {
    "name": "stress_test", "num_vehicles": 4, "vehicle_capacity": 8, "num_slots": 12,
    "depot_bays": 1, "num_parcels": 122, "slot_time_budget": 45.0,
}
RELAXED_BAYS = 2


def relaxed_config(cfg, bays=RELAXED_BAYS):
    out = dict(cfg)
    out["name"] = f"{cfg['name']}_bays{bays}"
    out["depot_bays"] = bays
    return out


def generate_fleet_instance(cfg, seed=config.SEED):
    rng = np.random.default_rng(seed)
    grid = config.load_grid()
    free_cells = np.argwhere(grid >= 0)

    vehicles = []
    for v in range(cfg["num_vehicles"]):
        caps = set(PROJECT_VEHICLE_CAPABILITIES[v % len(PROJECT_VEHICLE_CAPABILITIES)])
        vehicles.append({"id": v, "capacity": cfg["vehicle_capacity"], "capabilities": caps})

    parcels = []
    num_slots = cfg["num_slots"]
    for p in range(cfg["num_parcels"]):
        idx = int(rng.integers(0, len(free_cells)))
        loc = (int(free_cells[idx][0]), int(free_cells[idx][1]))
        tw_start = int(rng.integers(0, max(1, num_slots - TIME_WINDOW_WIDTH_SLOTS + 1)))
        tw_end = int(min(num_slots - 1, tw_start + TIME_WINDOW_WIDTH_SLOTS - 1))
        p_class = str(rng.choice(SPECIAL_CLASSES, p=[0.60, 0.20, 0.20]))
        parcels.append({"id": p, "loc": loc, "tw_start": tw_start, "tw_end": tw_end,
                        "parcel_class": p_class, "weight": 1})

    return {
        "name": cfg["name"], "vehicles": vehicles, "parcels": parcels,
        "num_slots": num_slots, "depot_bays": cfg["depot_bays"],
        "slot_time_budget": cfg["slot_time_budget"], "depot_loc": config.START,
    }


def travel_cost_estimate(loc_a, loc_b, slot):
    dist = abs(loc_a[0] - loc_b[0]) + abs(loc_a[1] - loc_b[1])
    base = float(config.TERRAIN_COST["road"])
    mult = float(config.RUSH_HOUR_MULTIPLIER[0]) if is_rush_hour(slot * 2) else 1.0
    return dist * (base / 3.0) * mult


def _leg_ok(loc1, s1, loc2, s2, budget):
    return travel_cost_estimate(loc1, loc2, s1) <= budget * max(1, s2 - s1)


def build_domains(instance):
    domains = {}
    for p in instance["parcels"]:
        dom = []
        for v in instance["vehicles"]:
            if p["parcel_class"] not in v["capabilities"]:
                continue
            for s in range(p["tw_start"], p["tw_end"] + 1):
                dom.append((v["id"], s))
        domains[p["id"]] = dom
    return domains


def bay_capacity_bound(instance):
    caps = sorted((v["capacity"] for v in instance["vehicles"]), reverse=True)
    return instance["num_slots"] * sum(caps[: instance["depot_bays"]])


def feasibility_report(instance):
    domains = build_domains(instance)
    empty = [pid for pid, dom in domains.items() if not dom]
    parcels = instance["parcels"]
    bound = bay_capacity_bound(instance)
    bay_ok = len(parcels) <= bound
    print(f"--- Feasibility diagnostic: {instance['name']} ---")
    print(f"Depot bays (constraint e)       : {instance['depot_bays']}")
    print(f"Parcels with empty unary domain : {len(empty)}")
    print(f"Bay-count bound (parcels)       : {bound} vs demand {len(parcels)} (bay_ok={bay_ok})")
    print("-" * 60)
    return {
        "instance": instance["name"], "depot_bays": instance["depot_bays"],
        "empty_domain_parcels": empty, "bay_bound_parcels": bound, "bay_ok": bay_ok,
    }


def _max_matching(cands, cap):
    holders = {s: [] for s in cap}
    where = {}

    def augment(p, seen):
        for s in cands[p]:
            if s in seen:
                continue
            seen.add(s)
            if len(holders[s]) < cap[s]:
                holders[s].append(p)
                where[p] = s
                return True
            for q in list(holders[s]):
                if augment(q, seen):
                    holders[s].remove(q)
                    holders[s].append(p)
                    where[p] = s
                    return True
        return False

    matched = 0
    for p in cands:
        if augment(p, set()):
            matched += 1
    return {p: where[p] for p in where}, matched


def _slot_groups(stops):
    by_slot = {}
    for s, loc in stops:
        by_slot.setdefault(s, []).append(loc)
    return sorted(by_slot.items(), key=lambda x: x[0])


def _route_ok_relaxed(stops, budget):
    """Cheap necessary test used for internal pruning. Never rejects a route the exact test accepts."""
    groups = _slot_groups(stops)
    prev_locs = None
    prev_slot = None
    for slot, locs in groups:
        if prev_locs is not None:
            best = min(travel_cost_estimate(a, b, prev_slot) for a in prev_locs for b in locs)
            if best > budget * max(1, slot - prev_slot):
                return False
        prev_locs, prev_slot = locs, slot
    return True


MAX_PARCELS_PER_SLOT_EXACT = 5


def _route_ok_exact(stops, budget):
    groups = _slot_groups(stops)
    reach = None
    prev_slot = None
    for slot, locs in groups:
        if len(locs) <= MAX_PARCELS_PER_SLOT_EXACT:
            orders = [list(p) for p in permutations(locs)] if len(locs) > 1 else [list(locs)]
        else:
            # Fast greedy nearest-neighbor ordering for 6-8 stops in a slot
            rem = list(locs)
            order = [rem.pop(0)]
            while rem:
                nxt = min(rem, key=lambda l: travel_cost_estimate(order[-1], l, slot))
                rem.remove(nxt)
                order.append(nxt)
            orders = [order]

        new_reach = {}
        for order in orders:
            if not all(travel_cost_estimate(order[i], order[i + 1], slot) <= budget
                       for i in range(len(order) - 1)):
                continue
            if reach is None:
                new_reach.setdefault(order[-1], True)
            elif any(travel_cost_estimate(pl, order[0], prev_slot) <= budget * max(1, slot - prev_slot)
                     for pl in reach):
                new_reach.setdefault(order[-1], True)
        if not new_reach:
            return False
        reach = new_reach
        prev_slot = slot
    return True


def _route_violations(assignment, instance):
    """Number of vehicles whose day-long route fails the exact constraint (d)."""
    budget = instance["slot_time_budget"]
    per_vehicle = {}
    for pid, (v_id, slot) in assignment.items():
        per_vehicle.setdefault(v_id, []).append((slot, instance["parcels"][pid]["loc"]))
    return sum(1 for stops in per_vehicle.values() if not _route_ok_exact(stops, budget))


def solve_backtracking_mrv_fc(instance, max_nodes=10000):
    """
    Search over the vehicle set serving each slot (constraint e). Internal nodes use the relaxed
    route test, so the search is fast but may discard some valid patterns. Every returned
    schedule is checked with the exact route test, so a solved result is always valid. The
    search is therefore sound but not guaranteed complete within the node budget.
    """
    t0 = time.perf_counter()
    S = instance["num_slots"]
    vehicles = instance["vehicles"]
    parcels = instance["parcels"]
    n = len(parcels)
    bays = instance["depot_bays"]
    budget = instance["slot_time_budget"]
    stats = {"nodes": 0, "leaves": 0, "leaves_rejected": 0}
    result = {"status": None}

    if n > bay_capacity_bound(instance):
        return _result("Backtracking+Matching", instance, "infeasible_by_bay_limit", None, 0, t0)

    ids = [v["id"] for v in vehicles]
    # Try largest-capacity vehicle combinations first
    slot_options = []
    for k in range(bays, -1, -1):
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

    def matching_ok(pattern):
        cands, cap = cands_and_caps(pattern)
        _, matched = _max_matching(cands, cap)
        return matched == n

    def route_ok_placed(pattern):
        decided = len(pattern)
        cands, cap = cands_and_caps(pattern)
        match, matched = _max_matching(cands, cap)
        if matched < n:
            return False
        per_vehicle = {}
        for p, s in match.items():
            if all(o < decided for o in cands[p]):
                for v in pattern[s]:
                    per_vehicle.setdefault(v, []).append((s, parcels[p]["loc"]))
        return all(_route_ok_relaxed(stops, budget) for stops in per_vehicle.values())

    def complete_check(pattern):
        stats["leaves"] += 1
        cands, cap = cands_and_caps(pattern)
        match, matched = _max_matching(cands, cap)
        if matched < n:
            return None
        assignment = {}
        load = {}
        for p, s in match.items():
            best = None
            for v in pattern[s]:
                used = load.get((v, s), 0)
                if used < vehicles[v]["capacity"] and parcels[p]["parcel_class"] in vehicles[v]["capabilities"]:
                    if best is None or used < load.get((best, s), 0):
                        best = v
            if best is None:
                return None
            assignment[p] = (best, s)
            load[(best, s)] = load.get((best, s), 0) + 1
        if _route_violations(assignment, instance) > 0:
            stats["leaves_rejected"] += 1
            return None
        return assignment

    def search(pattern):
        if stats["nodes"] >= max_nodes:
            result["status"] = "budget_exhausted"
            return None
        if len(pattern) == S:
            return complete_check(pattern)
        for option in slot_options:
            stats["nodes"] += 1
            if stats["nodes"] >= max_nodes:
                result["status"] = "budget_exhausted"
                return None
            pattern.append(option)
            if matching_ok(pattern) and route_ok_placed(pattern):
                res = search(pattern)
                if res is not None:
                    return res
            pattern.pop()
        return None

    solution = search([])
    if solution is not None:
        result["status"] = "solved"
    elif result["status"] is None:
        result["status"] = "no_valid_pattern"
    res = _result("Backtracking+Matching", instance, result["status"], solution, stats["nodes"], t0)
    res["leaves_checked"] = stats["leaves"]
    res["leaves_rejected_exact"] = stats["leaves_rejected"]
    return res


def _result(method, instance, status, solution, nodes, t0):
    return {
        "method": method,
        "instance": instance["name"],
        "solved": status == "solved",
        "status": status,
        "conflicts": 0 if status == "solved" else -1,
        "assignments_tried": nodes,
        "runtime_ms": round((time.perf_counter() - t0) * 1000.0, 3),
        "solution": solution,
    }


def count_conflicts(p_id, val, assignment, instance):
    v_id, slot = val
    parcel = instance["parcels"][p_id]
    vehicle = instance["vehicles"][v_id]
    conflicts = 0
    if not (parcel["tw_start"] <= slot <= parcel["tw_end"]):
        conflicts += 5
    if parcel["parcel_class"] not in vehicle["capabilities"]:
        conflicts += 5
    load = parcel["weight"]
    slot_vehicles = {v_id}
    stops = [(slot, parcel["loc"])]
    for other_p_id, (ov_id, os_slot) in assignment.items():
        if other_p_id == p_id:
            continue
        other = instance["parcels"][other_p_id]
        if os_slot == slot:
            slot_vehicles.add(ov_id)
        if ov_id == v_id:
            if os_slot == slot:
                load += other["weight"]
            stops.append((os_slot, other["loc"]))
    if load > vehicle["capacity"]:
        conflicts += load - vehicle["capacity"]
    if len(slot_vehicles) > instance["depot_bays"]:
        conflicts += len(slot_vehicles) - instance["depot_bays"]
    stops.sort(key=lambda x: x[0])
    for i in range(len(stops) - 1):
        s1, l1 = stops[i]
        s2, l2 = stops[i + 1]
        if not _leg_ok(l1, s1, l2, s2, instance["slot_time_budget"]):
            conflicts += 1
    return conflicts


def solve_min_conflicts(instance, max_steps=3000, seed=config.SEED):
    if len(instance["parcels"]) > bay_capacity_bound(instance):
        return _result("Min-Conflicts", instance, "infeasible_by_bay_limit", None, 0, time.perf_counter())
    rng = np.random.default_rng(seed)
    domains = build_domains(instance)
    t0 = time.perf_counter()
    if any(not d for d in domains.values()):
        return _result("Min-Conflicts", instance, "infeasible_unary", None, 0, t0)
    assignment = {p["id"]: domains[p["id"]][int(rng.integers(0, len(domains[p["id"]])))]
                  for p in instance["parcels"]}
    tried = len(assignment)
    for _ in range(max_steps):
        conflicted = [pid for pid in assignment if count_conflicts(pid, assignment[pid], assignment, instance) > 0]
        if not conflicted:
            return _result("Min-Conflicts", instance, "solved", assignment, tried, t0)
        var = int(rng.choice(conflicted))
        best_val = assignment[var]
        best_c = count_conflicts(var, best_val, assignment, instance)
        for cand in domains[var]:
            tried += 1
            c = count_conflicts(var, cand, assignment, instance)
            if c < best_c or (c == best_c and rng.random() < 0.25):
                best_c, best_val = c, cand
        assignment[var] = best_val
    rem = sum(count_conflicts(pid, assignment[pid], assignment, instance) for pid in assignment)
    res = _result("Min-Conflicts", instance, "solved" if rem == 0 else "step_limit", assignment, tried, t0)
    res["conflicts"] = rem
    return res


def run_task2_experiments(max_nodes=10000, mc_steps=3000):
    daily = generate_fleet_instance(DAILY_CONFIG, seed=config.SEED)
    stress = generate_fleet_instance(STRESS_CONFIG, seed=config.SEED + 100)
    daily_rel = generate_fleet_instance(relaxed_config(DAILY_CONFIG), seed=config.SEED)
    stress_rel = generate_fleet_instance(relaxed_config(STRESS_CONFIG), seed=config.SEED + 100)

    print(config.STAMP)
    print("=" * 110)
    print(f"TASK 2: FLEET SCHEDULING CSP COMPARISON (Instance {config.INSTANCE_ID})")
    print("=" * 110)
    feas = {i["name"]: feasibility_report(i) for i in (daily, stress, daily_rel, stress_rel)}

    results = []
    for inst, seed in ((daily, config.SEED), (stress, config.SEED + 100),
                       (daily_rel, config.SEED), (stress_rel, config.SEED + 100)):
        results.append(solve_backtracking_mrv_fc(inst, max_nodes=max_nodes))
        results.append(solve_min_conflicts(inst, max_steps=mc_steps, seed=seed))

    print(f"{'Instance':<18} {'Method':<24} {'Status':<22} {'Conflicts':>10} {'Nodes/Steps':>12} {'Time (ms)':>12}")
    print("-" * 110)
    for r in results:
        print(f"{r['instance']:<18} {r['method']:<24} {r['status']:<22} "
              f"{r['conflicts']:>10} {r['assignments_tried']:>12} {r['runtime_ms']:>12.3f}")
    print("=" * 110)
    print("Rows ending in _bays2 are a labelled relaxed experiment, not the strict instance.")

    return {
        "stamp": config.STAMP, "instance_id": config.INSTANCE_ID,
        "daily_config": DAILY_CONFIG, "stress_config": STRESS_CONFIG,
        "relaxed_bays": RELAXED_BAYS, "max_nodes": max_nodes, "mc_steps": mc_steps,
        "feasibility": feas,
        "results": [{k: v for k, v in r.items() if k != "solution"} for r in results],
    }


if __name__ == "__main__":
    run_task2_experiments()