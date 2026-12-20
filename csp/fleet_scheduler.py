import os
import sys
import time
import numpy as np

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config
from world.cost_map import is_rush_hour


# Exact Task 2 parameters from project_instance.py --project
PROJECT_VEHICLE_CAPABILITIES = [
    ["standard", "hazmat"],
    ["standard", "cold_chain", "hazmat"],
    ["standard"],
    ["standard", "cold_chain", "hazmat"],
]

SPECIAL_CLASSES = ("standard", "cold_chain", "hazmat")
TIME_WINDOW_WIDTH_SLOTS = 3

DAILY_CONFIG = {
    "name": "daily",
    "num_vehicles": 4,
    "vehicle_capacity": 8,
    "num_slots": 12,
    "depot_bays": 1,
    "num_parcels": 58,
    "slot_time_budget": 24.0,  # max scaled travel time allowed between consecutive slots
}

STRESS_CONFIG = {
    "name": "stress_test",
    "num_vehicles": 4,
    "vehicle_capacity": 8,
    "num_slots": 12,
    "depot_bays": 1,
    "num_parcels": 122,
    "slot_time_budget": 24.0,
}


def generate_fleet_instance(cfg, seed=config.SEED):
    """Deterministically generate vehicles and parcels for a CSP scheduling instance."""
    rng = np.random.default_rng(seed)
    grid = config.load_grid()
    free_cells = np.argwhere(grid >= 0)

    # Exact vehicle capabilities from project_extension
    vehicles = []
    for v in range(cfg["num_vehicles"]):
        caps = set(PROJECT_VEHICLE_CAPABILITIES[v % len(PROJECT_VEHICLE_CAPABILITIES)])
        vehicles.append({
            "id": v,
            "capacity": cfg["vehicle_capacity"],
            "capabilities": caps,
        })

    # Parcels with time_window_width_slots = 3 and classes (standard, cold_chain, hazmat)
    parcels = []
    num_slots = cfg["num_slots"]
    for p in range(cfg["num_parcels"]):
        idx = int(rng.integers(0, len(free_cells)))
        loc = (int(free_cells[idx][0]), int(free_cells[idx][1]))
        tw_start = int(rng.integers(0, max(1, num_slots - TIME_WINDOW_WIDTH_SLOTS + 1)))
        tw_end = int(min(num_slots - 1, tw_start + TIME_WINDOW_WIDTH_SLOTS - 1))
        p_class = str(rng.choice(SPECIAL_CLASSES, p=[0.60, 0.20, 0.20]))
        weight = 1
        parcels.append({
            "id": p,
            "loc": loc,
            "tw_start": tw_start,
            "tw_end": tw_end,
            "parcel_class": p_class,
            "weight": weight,
        })

    return {
        "name": cfg["name"],
        "vehicles": vehicles,
        "parcels": parcels,
        "num_slots": num_slots,
        "depot_bays": cfg["depot_bays"],
        "slot_time_budget": cfg["slot_time_budget"],
        "depot_loc": config.START,
    }


def travel_cost_estimate(loc_a, loc_b, slot):
    """
    Estimate travel cost between two cells using the OEL terrain base cost
    and rush-hour time-varying multiplier (Constraint f).
    """
    dist = abs(loc_a[0] - loc_b[0]) + abs(loc_a[1] - loc_b[1])
    base = float(config.TERRAIN_COST["road"])
    sim_t = slot * 2
    mult = float(config.RUSH_HOUR_MULTIPLIER[0]) if is_rush_hour(sim_t) else 1.0
    return dist * (base / 3.0) * mult


def build_domains(instance):
    """
    Build unary-consistent initial domains for each parcel p:
    enforces Constraint (a) time window and Constraint (b) special parcel capability.
    """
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


def is_consistent(p_id, val, assignment, instance):
    """
    Check all 6 CSP constraints when assigning parcel p_id -> (v_id, slot).
      (a) Time window (unary)
      (b) Special parcel capability (unary)
      (c) Vehicle capacity
      (d) Enough travel time between consecutive parcels (OEL cost function)
      (e) Depot bay limit per time slot
      (f) Rush-hour time-varying cost buffer (via travel_cost_estimate)
    """
    v_id, slot = val
    parcel = instance["parcels"][p_id]
    vehicle = instance["vehicles"][v_id]

    if not (parcel["tw_start"] <= slot <= parcel["tw_end"]):
        return False

    if parcel["parcel_class"] not in vehicle["capabilities"]:
        return False

    load = parcel["weight"]
    slot_vehicles = {v_id}
    same_vehicle_stops = [(slot, parcel["loc"])]

    for other_p_id, (ov_id, os_slot) in assignment.items():
        if other_p_id == p_id:
            continue
        other_parcel = instance["parcels"][other_p_id]

        if os_slot == slot:
            slot_vehicles.add(ov_id)

        if ov_id == v_id:
            if os_slot == slot:
                load += other_parcel["weight"]
            same_vehicle_stops.append((os_slot, other_parcel["loc"]))

    if load > vehicle["capacity"]:
        return False

    if len(slot_vehicles) > instance["depot_bays"]:
        return False

    same_vehicle_stops.sort(key=lambda x: x[0])
    for i in range(len(same_vehicle_stops) - 1):
        s1, loc1 = same_vehicle_stops[i]
        s2, loc2 = same_vehicle_stops[i + 1]
        slot_gap = max(1, s2 - s1)
        if travel_cost_estimate(loc1, loc2, s1) > instance["slot_time_budget"] * slot_gap:
            return False

    return True


def count_conflicts(p_id, val, assignment, instance):
    """Count total constraint violations for assigning parcel p_id -> (v_id, slot)."""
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
    same_vehicle_stops = [(slot, parcel["loc"])]

    for other_p_id, (ov_id, os_slot) in assignment.items():
        if other_p_id == p_id:
            continue
        other_parcel = instance["parcels"][other_p_id]
        if os_slot == slot:
            slot_vehicles.add(ov_id)
        if ov_id == v_id:
            load += other_parcel["weight"]
            same_vehicle_stops.append((os_slot, other_parcel["loc"]))

    if load > vehicle["capacity"]:
        conflicts += (load - vehicle["capacity"])

    if len(slot_vehicles) > instance["depot_bays"]:
        conflicts += (len(slot_vehicles) - instance["depot_bays"])

    same_vehicle_stops.sort(key=lambda x: x[0])
    for i in range(len(same_vehicle_stops) - 1):
        s1, loc1 = same_vehicle_stops[i]
        s2, loc2 = same_vehicle_stops[i + 1]
        slot_gap = max(1, s2 - s1)
        if travel_cost_estimate(loc1, loc2, s1) > instance["slot_time_budget"] * slot_gap:
            conflicts += 1

    return conflicts


def total_conflicts(assignment, instance):
    """Count total conflict score across all parcels."""
    return sum(count_conflicts(p_id, val, assignment, instance) for p_id, val in assignment.items())


def solve_backtracking_mrv_fc(instance, max_assignments=20000):
    """
    From-scratch Backtracking Search with Minimum Remaining Values (MRV)
    heuristic and Forward Checking (FC).
    """
    domains = build_domains(instance)
    stats = {"assignments_tried": 0}
    t0 = time.perf_counter()

    def backtrack(assignment, doms):
        if len(assignment) == len(instance["parcels"]):
            return assignment
        if stats["assignments_tried"] >= max_assignments:
            return None

        unassigned = [p["id"] for p in instance["parcels"] if p["id"] not in assignment]
        var = min(unassigned, key=lambda pid: len(doms[pid]))

        for val in doms[var]:
            stats["assignments_tried"] += 1
            if stats["assignments_tried"] > max_assignments:
                return None

            if not is_consistent(var, val, assignment, instance):
                continue

            assignment[var] = val

            new_doms = {k: list(v) for k, v in doms.items()}
            wipeout = False
            for other in unassigned:
                if other == var:
                    continue
                filtered = [ov for ov in new_doms[other] if is_consistent(other, ov, assignment, instance)]
                if not filtered:
                    wipeout = True
                    break
                new_doms[other] = filtered

            if not wipeout:
                res = backtrack(assignment, new_doms)
                if res is not None:
                    return res

            del assignment[var]

        return None

    solution = backtrack({}, domains)
    runtime_ms = (time.perf_counter() - t0) * 1000.0
    return {
        "method": "Backtracking+MRV+FC",
        "instance": instance["name"],
        "solved": solution is not None,
        "conflicts": 0 if solution is not None else -1,
        "assignments_tried": stats["assignments_tried"],
        "runtime_ms": round(runtime_ms, 3),
        "solution": solution,
    }


def solve_min_conflicts(instance, max_steps=1000, seed=config.SEED):
    """From-scratch Min-Conflicts Local Search for large scheduling instances."""
    rng = np.random.default_rng(seed)
    domains = build_domains(instance)
    t0 = time.perf_counter()

    assignment = {}
    for p in instance["parcels"]:
        dom = domains[p["id"]]
        if not dom:
            return {
                "method": "Min-Conflicts",
                "instance": instance["name"],
                "solved": False,
                "conflicts": -1,
                "assignments_tried": 0,
                "runtime_ms": round((time.perf_counter() - t0) * 1000.0, 3),
                "solution": None,
            }
        assignment[p["id"]] = dom[int(rng.integers(0, len(dom)))]

    assignments_tried = len(assignment)
    for step in range(max_steps):
        conflicted = [
            p["id"] for p in instance["parcels"]
            if count_conflicts(p["id"], assignment[p["id"]], assignment, instance) > 0
        ]
        if not conflicted:
            runtime_ms = (time.perf_counter() - t0) * 1000.0
            return {
                "method": "Min-Conflicts",
                "instance": instance["name"],
                "solved": True,
                "conflicts": 0,
                "assignments_tried": assignments_tried,
                "runtime_ms": round(runtime_ms, 3),
                "solution": assignment,
            }

        var = int(rng.choice(conflicted))
        dom = domains[var]
        best_val = assignment[var]
        best_c = count_conflicts(var, best_val, assignment, instance)

        for cand in dom:
            assignments_tried += 1
            c = count_conflicts(var, cand, assignment, instance)
            if c < best_c or (c == best_c and rng.random() < 0.25):
                best_c = c
                best_val = cand

        assignment[var] = best_val

    rem_conflicts = total_conflicts(assignment, instance)
    runtime_ms = (time.perf_counter() - t0) * 1000.0
    return {
        "method": "Min-Conflicts",
        "instance": instance["name"],
        "solved": rem_conflicts == 0,
        "conflicts": rem_conflicts,
        "assignments_tried": assignments_tried,
        "runtime_ms": round(runtime_ms, 3),
        "solution": assignment,
    }


def run_task2_experiments():
    """Run both solvers on both daily (58 parcels) and stress-test (122 parcels) instances."""
    daily = generate_fleet_instance(DAILY_CONFIG, seed=config.SEED)
    stress = generate_fleet_instance(STRESS_CONFIG, seed=config.SEED + 100)

    results = [
        solve_backtracking_mrv_fc(daily, max_assignments=20000),
        solve_min_conflicts(daily, max_steps=1000, seed=config.SEED),
        solve_backtracking_mrv_fc(stress, max_assignments=20000),
        solve_min_conflicts(stress, max_steps=1500, seed=config.SEED + 100),
    ]

    print(config.STAMP)
    print("=" * 94)
    print(f"TASK 2: FLEET SCHEDULING CSP COMPARISON (Instance {config.INSTANCE_ID})")
    print("=" * 94)
    print(f"{'Instance':<14} {'Method':<22} {'Solved':<8} {'Conflicts':>10} {'Assignments':>14} {'Time (ms)':>12}")
    print("-" * 94)
    for r in results:
        print(
            f"{r['instance']:<14} {r['method']:<22} {str(r['solved']):<8} "
            f"{r['conflicts']:>10} {r['assignments_tried']:>14} {r['runtime_ms']:>12.3f}"
        )
    print("=" * 94)

    return {
        "stamp": config.STAMP,
        "instance_id": config.INSTANCE_ID,
        "daily_config": DAILY_CONFIG,
        "stress_config": STRESS_CONFIG,
        "results": [
            {k: v for k, v in r.items() if k != "solution"}
            for r in results
        ],
    }


if __name__ == "__main__":
    run_task2_experiments()