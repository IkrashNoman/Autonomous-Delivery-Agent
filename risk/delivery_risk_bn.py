import os
import sys
import numpy as np
import pandas as pd

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config
from world.cost_map import is_rush_hour
from planners.state import custom_mst_heuristic
from planners.informed.a_star_search import a_star
from world.environment import GridWorldEnv

try:
    from pgmpy.models import DiscreteBayesianNetwork as BayesianNetwork
except ImportError:
    from pgmpy.models import BayesianNetwork
from pgmpy.estimators import MaximumLikelihoodEstimator
from pgmpy.inference import VariableElimination


# Exact Task 3 risk factor from project_instance.py --project
RISK_LAMBDA = 0.88
NUM_SIM_RUNS = 2500

# Network structure (6 nodes using bn_extra_causes: public_event, sensor_outage):
#   weather       -> congestion
#   rush_hour     -> congestion
#   public_event  -> congestion
#   congestion    -> delay
#   sensor_outage -> delay
BN_EDGES = [
    ("weather", "congestion"),
    ("rush_hour", "congestion"),
    ("public_event", "congestion"),
    ("congestion", "delay"),
    ("sensor_outage", "delay"),
]


def simulate_risk_dataset(num_runs=NUM_SIM_RUNS, seed=config.SEED):
    """
    Simulate delivery trips across varying city conditions to generate
    empirical counts for all 6 Bayesian Network nodes.
    """
    rng = np.random.default_rng(seed)
    rows = []

    for _ in range(num_runs):
        weather = int(rng.random() < 0.30)          # 1 = rainy
        t_step = int(rng.integers(0, config.RUSH_HOUR_CYCLE))
        rush_hour = int(is_rush_hour(t_step))       # tied to OEL rush_hour window
        public_event = int(rng.random() < 0.20)     # bn_extra_causes[0]
        sensor_outage = int(rng.random() < 0.25)    # bn_extra_causes[1]

        # Congestion depends on weather, rush_hour, and public_event
        p_cong = 0.08 + 0.30 * weather + 0.35 * rush_hour + 0.25 * public_event
        p_cong = min(0.95, p_cong)
        congestion = int(rng.random() < p_cong)

        # Delay depends on congestion and sensor_outage
        p_delay = 0.05 + 0.55 * congestion + 0.25 * sensor_outage
        p_delay = min(0.96, p_delay)
        delay = int(rng.random() < p_delay)

        rows.append({
            "weather": weather,
            "rush_hour": rush_hour,
            "public_event": public_event,
            "sensor_outage": sensor_outage,
            "congestion": congestion,
            "delay": delay,
        })

    return pd.DataFrame(rows)


def build_and_fit_bn(df):
    """Build the 6-node DAG and estimate every CPT by counting (MLE)."""
    model = BayesianNetwork(BN_EDGES)
    try:
        from pgmpy.parameter_estimator import DiscreteMLE
        model.fit(df, estimator=DiscreteMLE())
    except ImportError:
        model.fit(df, estimator=MaximumLikelihoodEstimator(model, df))
    return model


def rejection_sampling_query(model, target_var, evidence, num_samples, seed=config.SEED):
    """
    From-scratch rejection sampling on the fitted Bayesian Network.
    Samples variables in topological order using the model's CPTs.
    """
    rng = np.random.default_rng(seed)
    topo_order = ["weather", "rush_hour", "public_event", "sensor_outage", "congestion", "delay"]

    cpds = {node: model.get_cpds(node) for node in topo_order}
    accepted = 0
    target_hits = 0

    for _ in range(num_samples):
        sample = {}
        valid = True
        for node in topo_order:
            cpd = cpds[node]
            parents = list(cpd.variables[1:])
            if not parents:
                p1 = float(cpd.values[1])
            else:
                idx = tuple(sample[p] for p in parents)
                p1 = float(cpd.values[(1,) + idx])
            val = int(rng.random() < p1)
            sample[node] = val
            if node in evidence and val != evidence[node]:
                valid = False
                break

        if valid:
            accepted += 1
            if sample[target_var] == 1:
                target_hits += 1

    if accepted == 0:
        return 0.0, 0
    return target_hits / accepted, accepted


def get_risk_probability(model, weather=0, rush_hour=0, public_event=0, sensor_outage=0):
    """Compute exact P(delay=1 | evidence) using pgmpy VariableElimination."""
    infer = VariableElimination(model)
    q = infer.query(
        variables=["delay"],
        evidence={
            "weather": weather,
            "rush_hour": rush_hour,
            "public_event": public_event,
            "sensor_outage": sensor_outage,
        },
        show_progress=False,
    )
    return float(q.values[1])


def demonstrate_risk_aware_route(model, lam=RISK_LAMBDA):
    """
    Compare a baseline A* route vs. a risk-aware A* route where a high-risk
    corridor has its cost multiplied by (1 + lambda * P(delay)).
    """
    env_base = GridWorldEnv(seed=config.SEED)
    target = env_base.stops[0]
    env_base.stops = [target]

    res_base = a_star(env_base, custom_mst_heuristic, start_t=0, track_memory=False)
    base_path = res_base.get("path", [])
    base_cost = round(float(res_base.get("cost", 0.0)), 2)

    p_delay_high = get_risk_probability(model, weather=1, rush_hour=1, public_event=1, sensor_outage=1)
    risk_multiplier = 1.0 + lam * p_delay_high

    risk_cells = set()
    if len(base_path) > 6:
        mid_start = len(base_path) // 3
        mid_end = mid_start + max(3, len(base_path) // 5)
        risk_cells = set(base_path[mid_start:mid_end])

    env_risk = GridWorldEnv(seed=config.SEED)
    env_risk.stops = [target]
    orig_get_neighbors = env_risk.get_valid_neighbors

    def risk_aware_neighbors(pos, t):
        neighbors = orig_get_neighbors(pos, t)
        scaled = []
        for nxt, c in neighbors:
            if nxt in risk_cells:
                scaled.append((nxt, c * risk_multiplier))
            else:
                scaled.append((nxt, c))
        return scaled

    env_risk.get_valid_neighbors = risk_aware_neighbors
    res_risk = a_star(env_risk, custom_mst_heuristic, start_t=0, track_memory=False)
    risk_path = res_risk.get("path", [])
    risk_cost = round(float(res_risk.get("cost", 0.0)), 2)

    return {
        "target_stop": list(target),
        "risk_lambda": lam,
        "p_delay_high_risk": round(p_delay_high, 4),
        "risk_multiplier": round(risk_multiplier, 4),
        "risk_corridor_cells": len(risk_cells),
        "baseline_cost": base_cost,
        "baseline_steps": len(base_path),
        "risk_aware_cost": risk_cost,
        "risk_aware_steps": len(risk_path),
        "route_changed": base_path != risk_path,
        "baseline_path": [list(p) for p in base_path],
        "risk_aware_path": [list(p) for p in risk_path],
    }


def run_task3_experiments():
    df = simulate_risk_dataset(num_runs=NUM_SIM_RUNS, seed=config.SEED)
    model = build_and_fit_bn(df)
    infer = VariableElimination(model)

    print(config.STAMP)
    print("=" * 94)
    print(f"TASK 3: DELIVERY RISK BAYESIAN NETWORK ({NUM_SIM_RUNS} simulated runs, Instance {config.INSTANCE_ID})")
    print("=" * 94)

    queries = [
        {
            "name": "Q1: P(delay=1 | weather=1, rush_hour=1)",
            "target": "delay",
            "evidence": {"weather": 1, "rush_hour": 1},
        },
        {
            "name": "Q2: P(delay=1 | weather=0, rush_hour=0, sensor_outage=1)",
            "target": "delay",
            "evidence": {"weather": 0, "rush_hour": 0, "sensor_outage": 1},
        },
        {
            "name": "Q3a (Explaining Away base): P(rush_hour=1 | delay=1)",
            "target": "rush_hour",
            "evidence": {"delay": 1},
        },
        {
            "name": "Q3b (Explaining Away w/ weather=1): P(rush_hour=1 | delay=1, weather=1)",
            "target": "rush_hour",
            "evidence": {"delay": 1, "weather": 1},
        },
    ]

    query_results = []
    print(f"{'Query':<62} {'Exact':>8} {'RS 1k':>8} {'RS 100k':>9} {'Err 100k':>9}")
    print("-" * 94)
    for i, q in enumerate(queries):
        exact_res = infer.query(variables=[q["target"]], evidence=q["evidence"], show_progress=False)
        p_exact = float(exact_res.values[1])
        p_1k, acc_1k = rejection_sampling_query(model, q["target"], q["evidence"], 1000, seed=config.SEED + i)
        p_100k, acc_100k = rejection_sampling_query(model, q["target"], q["evidence"], 100000, seed=config.SEED + 100 + i)
        err_100k = abs(p_exact - p_100k)

        print(f"{q['name']:<62} {p_exact:>8.4f} {p_1k:>8.4f} {p_100k:>9.4f} {err_100k:>9.4f}")
        query_results.append({
            "query": q["name"],
            "exact": round(p_exact, 4),
            "rs_1000": round(p_1k, 4),
            "accepted_1000": acc_1k,
            "rs_100000": round(p_100k, 4),
            "accepted_100000": acc_100k,
            "abs_err_1000": round(abs(p_exact - p_1k), 4),
            "abs_err_100000": round(err_100k, 4),
        })

    route_cmp = demonstrate_risk_aware_route(model, lam=RISK_LAMBDA)
    print("-" * 94)
    print(f"Risk-Aware Planning (lambda={route_cmp['risk_lambda']}, P(delay|high)={route_cmp['p_delay_high_risk']}, mult={route_cmp['risk_multiplier']}x):")
    print(f"  - Baseline route  : cost={route_cmp['baseline_cost']}, steps={route_cmp['baseline_steps']}")
    print(f"  - Risk-aware route: cost={route_cmp['risk_aware_cost']}, steps={route_cmp['risk_aware_steps']}")
    print(f"  - Route changed?  : {route_cmp['route_changed']}")
    print("=" * 94)

    return {
        "stamp": config.STAMP,
        "instance_id": config.INSTANCE_ID,
        "num_sim_runs": NUM_SIM_RUNS,
        "edges": BN_EDGES,
        "queries": query_results,
        "route_comparison": {k: v for k, v in route_cmp.items() if "path" not in k},
    }


if __name__ == "__main__":
    run_task3_experiments()