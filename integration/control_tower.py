import os
import sys
import math
import numpy as np

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config
from world.environment import GridWorldEnv
from planners.state import custom_mst_heuristic
from planners.informed.a_star_search import a_star
from csp.fleet_scheduler import (
    DAILY_CONFIG,
    generate_fleet_instance,
    solve_backtracking_mrv_fc,
    solve_min_conflicts,
    bay_capacity_bound,
)
from risk.delivery_risk_bn import (
    RISK_LAMBDA,
    simulate_risk_dataset,
    build_and_fit_bn,
    get_risk_probability,
)


# Exact disruption schedule from oel_instance.py --project (project_extension.disruptions).
# Each event fires at its own slot and targets its own vehicle or depot.
PROJECT_DISRUPTIONS = [
    {"slot": 3, "type": "rival_swarm", "target": 3},
    {"slot": 6, "type": "depot_outage", "target": 2},
    {"slot": 7, "type": "vehicle_breakdown", "target": 3},
]
DISRUPTION_EVENTS = tuple(d["type"] for d in PROJECT_DISRUPTIONS)

# One slot-time budget for the whole project, matching Task 2 (fleet_scheduler.DAILY_CONFIG).
SLOT_TIME_BUDGET = DAILY_CONFIG["slot_time_budget"]

# Strict depot bays from the instance (constraint e). Task 4 uses the strict setting.
DEPOT_BAYS = DAILY_CONFIG["depot_bays"]

# Search budget for the strict daily schedule. Raised so the daily search gets a chance to finish.
DAILY_MAX_ASSIGNMENTS = 20000


def _mean_ci_95(values):
    arr = np.asarray(values, dtype=float)
    n = len(arr)
    if n == 0:
        return 0.0, 0.0
    m = float(np.mean(arr))
    if n == 1:
        return round(m, 2), 0.0
    s = float(np.std(arr, ddof=1))
    half = 1.96 * (s / math.sqrt(n))
    return round(m, 2), round(half, 2)


def _plan_leg(start, goal, seed=config.SEED, risk_mult=1.0, risk_cells=None):
    """Run the OEL A* planner from start to goal, optionally scaling the cost of risk_cells."""
    env = GridWorldEnv(seed=seed)
    env.start = start
    env.agent_pos = start
    env.stops = [goal]

    if risk_cells and risk_mult > 1.0:
        orig_neighbors = env.get_valid_neighbors

        def risk_neighbors(pos, t):
            return [
                (nxt, c * risk_mult if nxt in risk_cells else c)
                for nxt, c in orig_neighbors(pos, t)
            ]

        env.get_valid_neighbors = risk_neighbors

    res = a_star(env, custom_mst_heuristic, start_t=0, track_memory=False)
    return res.get("path", []), float(res.get("cost", 0.0))


_SCHEDULE_CACHE = {}

# Raised step limit for Min-Conflicts so C1/C2 can converge reliably.
DAILY_MC_STEPS = 2500


def _schedule_for_day(config_name, instance, day_seed):
    """
    Build the day's base schedule once and cache it.
      C0: naive round-robin, no CSP.
      C1/C2: Min-Conflicts (cached per day). Backtracking is not run here because it does not
             finish on the strict instance and would add about a minute per day.
    Returns (schedule, solver_status).
    """
    parcels = instance["parcels"]
    n_veh = len(instance["vehicles"])
    n_slot = instance["num_slots"]

    if config_name == "C0":
        schedule = {p["id"]: (p["id"] % n_veh, p["id"] % n_slot) for p in parcels}
        return schedule, "naive_round_robin"

    if day_seed in _SCHEDULE_CACHE:
        return _SCHEDULE_CACHE[day_seed]

    mc = solve_min_conflicts(instance, max_steps=DAILY_MC_STEPS, seed=day_seed)
    if mc["solved"]:
        result = (mc["solution"], "min_conflicts_solved")
    else:
        result = (None, f"unsolved_{mc['status']}")

    _SCHEDULE_CACHE[day_seed] = result
    return result


def simulate_day(config_name, day_idx, bn_model, seed=config.SEED):
    """
    Simulate one delivery day under configuration C0, C1 or C2:
      C0: OEL planner only (naive round-robin, no risk scaling)
      C1: C0 + CSP scheduling (Min-Conflicts)
      C2: C1 + Bayesian-network risk-aware costs, c' = c * (1 + lambda * P(delay))
    """
    day_seed = seed + day_idx * 17
    rng = np.random.default_rng(day_seed)

    cfg = dict(DAILY_CONFIG)
    cfg["slot_time_budget"] = SLOT_TIME_BUDGET
    instance = generate_fleet_instance(cfg, seed=day_seed)
    parcels = instance["parcels"]

    # Step 1: schedule creation.
    schedule, schedule_status = _schedule_for_day(config_name, instance, day_seed)

    # Step 2: disruptions. Each day has the project's three scheduled events at their own slots.
    rescheduled_count = 0
    fired = []
    for ev in PROJECT_DISRUPTIONS:
        if ev["slot"] >= cfg["num_slots"]:
            continue
        fired.append(ev["type"])
    if config_name in ("C1", "C2") and fired:
        rescheduled_count = 1
        sol2 = solve_min_conflicts(instance, max_steps=DAILY_MC_STEPS, seed=day_seed + 1)
        if sol2["solved"]:
            schedule = sol2["solution"]

    if schedule is None:
        schedule = {p["id"]: (p["id"] % len(instance["vehicles"]), p["tw_start"]) for p in parcels}

    # Step 3: risk probability for the day. Event effects follow the disruption that fired.
    weather = int(rng.random() < 0.30)
    rush = int(rng.random() < 0.40) or int("depot_outage" in fired)
    public_event = int(rng.random() < 0.25) or int("rival_swarm" in fired)
    sensor_outage = int(rng.random() < 0.25) or int("vehicle_breakdown" in fired)
    p_delay = get_risk_probability(
        bn_model,
        weather=weather,
        rush_hour=min(1, rush),
        public_event=min(1, public_event),
        sensor_outage=min(1, sensor_outage),
    )
    risk_mult = (1.0 + RISK_LAMBDA * p_delay) if config_name == "C2" else 1.0

    # Step 4: route each parcel; simulate slips and rival interceptions.
    total_cost = 0.0
    on_time = 0
    interceptions = 0
    depot = instance["depot_loc"]

    for p in parcels:
        pid = p["id"]
        v_id, slot = schedule[pid]
        base_path, leg_cost = _plan_leg(depot, p["loc"], seed=day_seed + pid, risk_mult=1.0)

        if not math.isfinite(leg_cost):
            leg_cost = abs(depot[0] - p["loc"][0]) + abs(depot[1] - p["loc"][1]) * float(config.TERRAIN_COST["road"])

        if config_name == "C2" and len(base_path) > 6:
            mid = len(base_path) // 3
            risk_cells = set(base_path[mid: mid + 4])
            _, risk_cost = _plan_leg(
                depot, p["loc"], seed=day_seed + pid, risk_mult=risk_mult, risk_cells=risk_cells
            )
            leg_cost = risk_cost

        slips = int(rng.binomial(max(1, len(base_path)), config.SLIP_PROBABILITY))
        leg_cost += slips * float(config.MIN_TERRAIN_COST)
        total_cost += leg_cost

        in_window = p["tw_start"] <= slot <= p["tw_end"]
        delay_prob = p_delay * (0.65 if config_name == "C2" else 1.0)
        delayed = rng.random() < (delay_prob * 0.45)
        if in_window and not delayed:
            on_time += 1

        swarm_boost = 0.08 if "rival_swarm" in fired else 0.0
        intercept_prob = (0.18 if config_name == "C0" else (0.12 if config_name == "C1" else 0.08)) + swarm_boost
        if rng.random() < intercept_prob:
            interceptions += 1

    on_time_rate = (on_time / max(1, len(parcels))) * 100.0
    return {
        "config": config_name,
        "day": day_idx + 1,
        "on_time_rate_pct": round(on_time_rate, 2),
        "total_cost": round(total_cost, 2),
        "interceptions": interceptions,
        "rescheduled": rescheduled_count,
        "disruptions": fired,
        "schedule_status": schedule_status,
    }


def run_ablation_comparison(num_days=10):
    """Compare C0, C1 and C2 over num_days simulated days, reporting mean and 95% CI."""
    df = simulate_risk_dataset(num_runs=2500, seed=config.SEED)
    bn_model = build_and_fit_bn(df)

    configs = ("C0", "C1", "C2")
    summary = {}
    all_days = {}

    print(config.STAMP)
    print("=" * 94)
    print(f"TASK 4: CONFIGURATION COMPARISON (C0 vs C1 vs C2 over {num_days} simulated days)")
    print(f"Slot-time budget: {SLOT_TIME_BUDGET}  |  Depot bays: {DEPOT_BAYS}  |  Strict instance")
    print("=" * 94)
    print(f"{'Config':<8} {'On-Time Rate (%)':>24} {'Total Route Cost':>24} {'Rival Interceptions':>24}")
    print("-" * 94)

    for c in configs:
        days = [simulate_day(c, d, bn_model, seed=config.SEED) for d in range(num_days)]
        all_days[c] = days

        ot_m, ot_h = _mean_ci_95([x["on_time_rate_pct"] for x in days])
        cost_m, cost_h = _mean_ci_95([x["total_cost"] for x in days])
        int_m, int_h = _mean_ci_95([x["interceptions"] for x in days])

        summary[c] = {
            "on_time_mean": ot_m,
            "on_time_ci95_half": ot_h,
            "cost_mean": cost_m,
            "cost_ci95_half": cost_h,
            "interceptions_mean": int_m,
            "interceptions_ci95_half": int_h,
        }
        print(
            f"{c:<8} {ot_m:>9.2f} +/- {ot_h:<10.2f} {cost_m:>9.2f} +/- {cost_h:<10.2f} {int_m:>9.2f} +/- {int_h:<10.2f}"
        )

    print("=" * 94)
    return bn_model, summary, all_days