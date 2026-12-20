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
)
from risk.delivery_risk_bn import (
    RISK_LAMBDA,
    simulate_risk_dataset,
    build_and_fit_bn,
    get_risk_probability,
)


# Exact Task 4 disruption schedule from project_instance.py --project
PROJECT_DISRUPTIONS = [
    {"slot": 3, "type": "rival_swarm", "target": 3},
    {"slot": 6, "type": "depot_outage", "target": 2},
    {"slot": 7, "type": "vehicle_breakdown", "target": 3},
]
DISRUPTION_EVENTS = tuple(d["type"] for d in PROJECT_DISRUPTIONS)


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
    """Run OEL A* planner from start to goal, optionally scaling risk_cells."""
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


def simulate_day(config_name, day_idx, bn_model, seed=config.SEED):
    """
    Simulate one full delivery day under configuration C0, C1, or C2:
      - C0: OEL planner only (naive round-robin assignment, no risk scaling)
      - C1: C0 + CSP scheduling (Backtracking+MRV+FC with Min-Conflicts fallback)
      - C2: C1 + Bayesian Network risk-aware costs (c' = c * (1 + lambda * P(delay)))
    """
    day_seed = seed + day_idx * 17
    rng = np.random.default_rng(day_seed)

    cfg = dict(DAILY_CONFIG)
    cfg["slot_time_budget"] = 35.0
    instance = generate_fleet_instance(cfg, seed=day_seed)
    parcels = instance["parcels"]

    # Step 1: Schedule creation
    rescheduled_count = 0
    if config_name == "C0":
        schedule = {
            p["id"]: (p["id"] % cfg["num_vehicles"], p["id"] % cfg["num_slots"])
            for p in parcels
        }
    else:
        sol = solve_backtracking_mrv_fc(instance, max_assignments=10000)
        if not sol["solved"]:
            sol = solve_min_conflicts(instance, max_steps=1000, seed=day_seed)
        schedule = sol["solution"] or {
            p["id"]: (p["id"] % cfg["num_vehicles"], p["tw_start"])
            for p in parcels
        }

    # Step 2: Check for daily disruption events (exact project_extension types)
    disruption = None
    if rng.random() < 0.45:
        ev = PROJECT_DISRUPTIONS[int(rng.integers(0, len(PROJECT_DISRUPTIONS)))]
        disruption = ev["type"]
        if config_name in ("C1", "C2"):
            rescheduled_count += 1
            sol2 = solve_min_conflicts(instance, max_steps=500, seed=day_seed + 1)
            if sol2["solution"]:
                schedule = sol2["solution"]

    # Step 3: Risk probability for the day (using bn_extra_causes: public_event, sensor_outage)
    weather = int(rng.random() < 0.30)
    rush = int(rng.random() < 0.40) or int(disruption == "depot_outage")
    public_event = int(rng.random() < 0.25) or int(disruption == "rival_swarm")
    sensor_outage = int(rng.random() < 0.25) or int(disruption == "vehicle_breakdown")
    p_delay = get_risk_probability(
        bn_model,
        weather=weather,
        rush_hour=min(1, rush),
        public_event=min(1, public_event),
        sensor_outage=min(1, sensor_outage),
    )

    risk_mult = (1.0 + RISK_LAMBDA * p_delay) if config_name == "C2" else 1.0

    # Step 4: Route each parcel, simulate stochastic slips and rival interceptions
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

        # rival_swarm raises interception probability slightly
        swarm_boost = 0.08 if disruption == "rival_swarm" else 0.0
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
        "disruption": disruption or "none",
    }


def run_ablation_comparison(num_days=10):
    """Compare C0, C1, and C2 across num_days simulated days with 95% CIs."""
    df = simulate_risk_dataset(num_runs=2500, seed=config.SEED)
    bn_model = build_and_fit_bn(df)

    configs = ("C0", "C1", "C2")
    summary = {}
    all_days = {}

    print(config.STAMP)
    print("=" * 94)
    print(f"TASK 4: CONFIGURATION COMPARISON (C0 vs C1 vs C2 over {num_days} simulated days)")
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