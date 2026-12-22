import config
from csp.fleet_scheduler import (
    DAILY_CONFIG, STRESS_CONFIG, RELAXED_BAYS, generate_fleet_instance,
    relaxed_config, solve_backtracking_mrv_fc, travel_cost_estimate,
)
from itertools import permutations


def exact_route_ok(stops, budget):
    """
    Exact constraint (d) for one vehicle. stops: list of (slot, loc).
    Parcels in the same slot are ordered by exhaustive search for the least-travel order
    (every permutation), and each leg is checked against budget * max(1, slot gap).
    Returns (ok, reason).
    """
    by_slot = {}
    for s, loc in stops:
        by_slot.setdefault(s, []).append(loc)
    groups = sorted(by_slot.items())

    if any(len(locs) > 8 for _, locs in groups):
        return False, "more than 8 parcels in one slot"

    prev_slot, prev_last = None, None
    for slot, locs in groups:
        if len(locs) == 1:
            order_options = [locs]
        else:
            order_options = [[locs[i] for i in perm] for perm in permutations(range(len(locs)))]

        feasible_orders = []
        for order in order_options:
            ok = True
            if prev_last is not None:
                leg = travel_cost_estimate(prev_last, order[0], prev_slot)
                if leg > budget * max(1, slot - prev_slot):
                    ok = False
            for i in range(len(order) - 1):
                leg = travel_cost_estimate(order[i], order[i + 1], slot)
                if leg > budget:
                    ok = False
                    break
            if ok:
                feasible_orders.append(order)

        if not feasible_orders:
            return False, f"no order in slot {slot} satisfies constraint (d)"
        prev_slot, prev_last = slot, feasible_orders[0][-1]
    return True, "ok"


def verify(instance, assignment):
    """Check a full assignment against all constraints. Returns a list of violation strings."""
    problems = []
    parcels = instance["parcels"]
    vehicles = {v["id"]: v for v in instance["vehicles"]}
    bays = instance["depot_bays"]

    if set(assignment) != {p["id"] for p in parcels}:
        problems.append("assignment does not cover every parcel exactly once")
        return problems

    slot_vehicles = {}
    load = {}
    per_vehicle = {}
    for pid, (v_id, slot) in assignment.items():
        p = parcels[pid]
        v = vehicles[v_id]
        if not (p["tw_start"] <= slot <= p["tw_end"]):
            problems.append(f"(a) parcel {pid} slot {slot} outside window [{p['tw_start']},{p['tw_end']}]")
        if p["parcel_class"] not in v["capabilities"]:
            problems.append(f"(b) parcel {pid} class {p['parcel_class']} not carried by vehicle {v_id}")
        slot_vehicles.setdefault(slot, set()).add(v_id)
        load[(v_id, slot)] = load.get((v_id, slot), 0) + p["weight"]
        per_vehicle.setdefault(v_id, []).append((slot, p["loc"]))

    for (v_id, slot), w in load.items():
        if w > vehicles[v_id]["capacity"]:
            problems.append(f"(c) vehicle {v_id} slot {slot} load {w} > capacity {vehicles[v_id]['capacity']}")

    for slot, vs in slot_vehicles.items():
        if len(vs) > bays:
            problems.append(f"(e) slot {slot} uses {len(vs)} vehicles > depot_bays {bays}")

    budget = instance["slot_time_budget"]
    for v_id, stops in per_vehicle.items():
        ok, reason = exact_route_ok(stops, budget)
        if not ok:
            problems.append(f"(d) vehicle {v_id}: {reason}")

    return problems


def check_one(label, cfg, seed, max_nodes=20000):
    inst = generate_fleet_instance(cfg, seed=seed)
    res = solve_backtracking_mrv_fc(inst, max_nodes=max_nodes)
    print(f"[{label}] solver status: {res['status']}  nodes: {res['assignments_tried']}")
    if res["status"] != "solved":
        print(f"[{label}] nothing to verify (no solution returned)")
        return
    problems = verify(inst, res["solution"])
    if problems:
        print(f"[{label}] VERIFIED: NO. {len(problems)} violation(s):")
        for line in problems[:15]:
            print("   ", line)
    else:
        print(f"[{label}] VERIFIED: YES. Every constraint (a)-(e) holds under exact ordering.")


if __name__ == "__main__":
    print(config.STAMP)
    check_one("strict daily", DAILY_CONFIG, config.SEED)
    check_one("relaxed stress", relaxed_config(STRESS_CONFIG), config.SEED + 100)
    check_one("relaxed daily", relaxed_config(DAILY_CONFIG), config.SEED)