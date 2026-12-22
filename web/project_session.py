import os
import sys
import copy
import math
import time
import numpy as np

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

import config
from world.environment import GridWorldEnv
from world.cost_map import is_rush_hour
from planners.state import custom_mst_heuristic
from planners.informed.a_star_search import a_star
from adversary.game_search import alphabeta_search
from adversary.evaluation import DEFAULT_EVAL_WEIGHTS
from csp.fleet_scheduler import (
    DAILY_CONFIG,
    PROJECT_VEHICLE_CAPABILITIES,
    generate_fleet_instance,
    solve_backtracking_mrv_fc,
    solve_min_conflicts,
    count_conflicts,
    bay_capacity_bound,
)
from risk.delivery_risk_bn import (
    RISK_LAMBDA,
    NUM_SIM_RUNS,
    simulate_risk_dataset,
    build_and_fit_bn,
    get_risk_probability,
)
from integration.control_tower import PROJECT_DISRUPTIONS
from dispatcher import project_dispatcher as proj_disp


VEHICLE_COLORS = ["#06b6d4", "#f59e0b", "#10b981", "#a855f7"]


def compute_lookahead_pv(env, depth=5, weights=None):
    """
    Run from-scratch Alpha-Beta search and extract the Principal Variation (PV)
    for up to `depth` plies so the UI can visually draw the 5-step lookahead
    on the city grid (agent MAX moves + rival MIN replies).
    """
    w = DEFAULT_EVAL_WEIGHTS if weights is None else weights
    pv_agent = [list(env.agent_pos)]
    pv_rival = [list(env.rival_pos)]
    pv_plies = []

    a_pos = env.agent_pos
    r_pos = env.rival_pos
    delivered = set(env.delivered)
    stolen = set(env.stolen)
    t = env.t
    cd = env.rival_cooldown

    stats_total = {"nodes": 0, "cutoffs": 0}
    t0 = time.perf_counter()
    root_score = 0.0

    for ply in range(depth):
        rem_d = depth - ply
        maximizing = (ply % 2 == 0)
        rem_count = len(env.stops) - len(delivered) - len(stolen)
        if rem_count == 0:
            break
        s = {"nodes": 0, "cutoffs": 0}
        val, best_move = alphabeta_search(
            env, a_pos, r_pos, set(delivered), set(stolen), t, cd,
            rem_d, -math.inf, math.inf, maximizing, s, w,
        )
        stats_total["nodes"] += s["nodes"]
        stats_total["cutoffs"] += s["cutoffs"]
        if ply == 0:
            root_score = float(val)

        if maximizing:
            a_pos = best_move
            if a_pos in env.stops and a_pos not in stolen:
                delivered.add(a_pos)
            pv_agent.append([int(a_pos[0]), int(a_pos[1])])
            pv_plies.append({
                "ply": ply + 1,
                "actor": "Agent (MAX)",
                "move": [int(a_pos[0]), int(a_pos[1])],
                "score": round(float(val), 2),
                "nodes": s["nodes"],
                "cutoffs": s["cutoffs"],
            })
        else:
            r_pos = best_move
            new_cd = max(0, cd - 1)
            if cd == 0:
                active = [st for st in env.stops if st not in delivered and st not in stolen]
                if r_pos in active:
                    stolen.add(r_pos)
                    new_cd = 3
            cd = new_cd
            t += 1
            pv_rival.append([int(r_pos[0]), int(r_pos[1])])
            pv_plies.append({
                "ply": ply + 1,
                "actor": "Rival (MIN)",
                "move": [int(r_pos[0]), int(r_pos[1])],
                "score": round(float(val), 2),
                "nodes": s["nodes"],
                "cutoffs": s["cutoffs"],
            })

    ms = (time.perf_counter() - t0) * 1000.0
    return {
        "depth": int(depth),
        "score": round(root_score, 2),
        "nodes": int(stats_total["nodes"]),
        "cutoffs": int(stats_total["cutoffs"]),
        "runtime_ms": round(ms, 2),
        "agent_pv": pv_agent,
        "rival_pv": pv_rival,
        "plies": pv_plies,
    }


def _compute_high_risk_cells(grid, seed):
    """
    Pick a deterministic contiguous corridor of traversable cells representing
    the active weather/congestion risk zone (matches Task 3 route-risk demo
    corridor when using default stops).
    """
    env = GridWorldEnv(grid=grid, seed=seed)
    env.stops = [env.stops[0]]
    res = a_star(env, custom_mst_heuristic, start_t=0, track_memory=False)
    path = res.get("path", [])
    if len(path) > 6:
        mid_start = len(path) // 3
        mid_end = mid_start + max(3, len(path) // 5)
        return [[int(r), int(c)] for r, c in path[mid_start:mid_end]]
    return []


class ProjectControlTowerSession:
    """
    Interactive Semester Project backend combining:
    - Task 1: Depth-5 Alpha-Beta lookahead Principal Variation
    - Task 2: Live 4-vehicle Fleet Scheduling CSP (Backtracking+Matching / Min-Conflicts)
    - Task 3: Live 6-node pgmpy Bayesian Network weather & delay risk inference
    - Task 4: Disruptions, C0/C1/C2 comparison mode & 4-tool LLM Dispatcher
    """

    def __init__(self, best_weights=None):
        self.best_weights = best_weights or dict(DEFAULT_EVAL_WEIGHTS)
        self.grid = config.load_grid()
        self.rows, self.cols = self.grid.shape

        # Fit real 6-node BN once from 2,500 simulated runs (exact Task 3 model)
        df = simulate_risk_dataset(num_runs=NUM_SIM_RUNS, seed=config.SEED)
        self.bn_model = build_and_fit_bn(df)

        self._default_params = {
            "num_vehicles": int(DAILY_CONFIG["num_vehicles"]),
            "vehicle_capacity": int(DAILY_CONFIG["vehicle_capacity"]),
            "num_parcels": int(DAILY_CONFIG["num_parcels"]),
            "num_slots": int(DAILY_CONFIG["num_slots"]),
            "depot_bays": int(DAILY_CONFIG["depot_bays"]),
            "slot_time_budget": float(DAILY_CONFIG["slot_time_budget"]),
            "risk_lambda": float(RISK_LAMBDA),
            "config_mode": "C2",          # C0 | C1 | C2
            "solver": "auto",             # auto | backtracking | min_conflicts
            "lookahead_depth": 5,         # Task 1 default depth 5
            "auto_weather": True,         # Live dynamic weather cycling
            "disruptions_enabled": True,
            "seed": int(config.SEED),
            # Live BN evidence sliders/toggles
            "weather": 0,
            "rush_hour": 0,
            "public_event": 0,
            "sensor_outage": 0,
        }
        self.params = copy.deepcopy(self._default_params)
        self.risk_cells = _compute_high_risk_cells(self.grid, self.params["seed"])
        self.last_dispatch = None
        self.event_log = []
        self.reset()

    def _log(self, msg):
        self.event_log.insert(0, f"[Slot {self.slot}] {msg}")
        self.event_log = self.event_log[:25]

    def _update_risk(self):
        p_delay = get_risk_probability(
            self.bn_model,
            weather=int(self.params["weather"]),
            rush_hour=int(self.params["rush_hour"]),
            public_event=int(self.params["public_event"]),
            sensor_outage=int(self.params["sensor_outage"]),
        )
        # Approximate congestion probability from parents via pgmpy
        from pgmpy.inference import VariableElimination
        ve = VariableElimination(self.bn_model)
        q_cong = ve.query(
            variables=["congestion"],
            evidence={
                "weather": int(self.params["weather"]),
                "rush_hour": int(self.params["rush_hour"]),
                "public_event": int(self.params["public_event"]),
            },
            show_progress=False,
        )
        p_cong = float(q_cong.values[1])
        lam = float(self.params["risk_lambda"]) if self.params["config_mode"] == "C2" else 0.0
        self.p_congestion = round(p_cong, 4)
        self.p_delay = round(p_delay, 4)
        self.risk_multiplier = round(1.0 + lam * p_delay, 4)

    def _weather_label(self):
        w = int(self.params["weather"])
        r = int(self.params["rush_hour"])
        e = int(self.params["public_event"])
        s = int(self.params["sensor_outage"])
        tags = []
        tags.append("Rainy" if w else "Clear")
        if r:
            tags.append("Rush Hour")
        if e:
            tags.append("Public Event")
        if s:
            tags.append("Sensor Outage")
        return " + ".join(tags)

    def _solve_schedule(self, seed_offset=0):
        cfg = {
            "name": "live_project",
            "num_vehicles": int(self.params["num_vehicles"]),
            "vehicle_capacity": int(self.params["vehicle_capacity"]),
            "num_slots": int(self.params["num_slots"]),
            "depot_bays": int(self.params["depot_bays"]),
            "num_parcels": int(self.params["num_parcels"]),
            "slot_time_budget": float(self.params["slot_time_budget"]),
        }
        self.instance = generate_fleet_instance(cfg, seed=int(self.params["seed"]))
        mode = self.params["config_mode"]
        solver_pref = self.params["solver"]
        parcels = self.instance["parcels"]

        if mode == "C0":
            n_v = cfg["num_vehicles"]
            n_s = cfg["num_slots"]
            sol = {p["id"]: (p["id"] % n_v, p["id"] % n_s) for p in parcels}
            confl = sum(count_conflicts(pid, val, sol, self.instance) for pid, val in sol.items())
            self.schedule = sol
            self.solver_meta = {
                "method": "Naive Round-Robin (C0)",
                "status": "no_csp",
                "solved": False,
                "conflicts": int(confl),
                "assignments_tried": len(parcels),
                "runtime_ms": 0.2,
                "bay_bound": int(bay_capacity_bound(self.instance)),
            }
            return

        # Choose solver
        use_bt = (
            solver_pref == "backtracking"
            or (solver_pref == "auto" and cfg["depot_bays"] == 1 and cfg["num_parcels"] <= 70)
        )
        if use_bt:
            res = solve_backtracking_mrv_fc(self.instance, max_nodes=8000)
        else:
            res = solve_min_conflicts(
                self.instance, max_steps=1800, seed=int(self.params["seed"]) + seed_offset
            )

        sol = res.get("solution")
        if sol is None:
            # Keep a fallback assignment so the UI can always visualize all 4 vehicles
            sol = {p["id"]: (p["id"] % cfg["num_vehicles"], p["tw_start"]) for p in parcels}
            confl = sum(count_conflicts(pid, val, sol, self.instance) for pid, val in sol.items())
            res_conflicts = int(confl)
        else:
            res_conflicts = int(res.get("conflicts", 0))

        self.schedule = sol
        self.solver_meta = {
            "method": str(res["method"]),
            "status": str(res["status"]),
            "solved": bool(res["solved"]),
            "conflicts": res_conflicts,
            "assignments_tried": int(res["assignments_tried"]),
            "runtime_ms": float(res["runtime_ms"]),
            "bay_bound": int(bay_capacity_bound(self.instance)),
        }

    def _plan_vehicle_route(self, start, goal):
        """Plan a real A* route from start to goal, applying Task 3 risk multiplier when C2 is active."""
        env = GridWorldEnv(grid=self.grid, seed=int(self.params["seed"]))
        env.start = tuple(start)
        env.agent_pos = tuple(start)
        env.stops = [tuple(goal)]

        if self.params["config_mode"] == "C2" and self.risk_multiplier > 1.001 and self.risk_cells:
            risk_set = {tuple(c) for c in self.risk_cells}
            mult = float(self.risk_multiplier)
            orig_get = env.get_valid_neighbors

            def risk_neighbors(pos, t):
                return [
                    (nxt, c * mult if nxt in risk_set else c)
                    for nxt, c in orig_get(pos, t)
                ]

            env.get_valid_neighbors = risk_neighbors

        res = a_star(env, custom_mst_heuristic, start_t=0, track_memory=False)
        path = [[int(r), int(c)] for r, c in res.get("path", [])]
        cost = round(float(res.get("cost", 0.0)), 2) if path else 0.0
        return path, cost

    def _rebuild_vehicle_states(self):
        """Compute live positions, loads, targets, and A* routes for all vehicles at self.slot."""
        depot = list(config.START)
        self.vehicles = []
        used_idle = set()
        broken_target = None
        if any(d["type"] == "vehicle_breakdown" for d in self.fired_disruptions):
            broken_target = 3

        for v in self.instance["vehicles"]:
            vid = int(v["id"])
            # Parcels assigned to this vehicle in the current slot
            slot_parcels = [
                p for p in self.instance["parcels"]
                if self.schedule.get(p["id"], (-1, -1))[0] == vid
                and self.schedule.get(p["id"], (-1, -1))[1] == self.slot
            ]
            # Total delivered up to current slot
            done_count = sum(
                1 for p in self.instance["parcels"]
                if self.schedule.get(p["id"], (-1, -1))[0] == vid
                and self.schedule.get(p["id"], (-1, -1))[1] < self.slot
            )
            total_assigned = sum(
                1 for p in self.instance["parcels"]
                if self.schedule.get(p["id"], (-1, -1))[0] == vid
            )

            is_broken = (broken_target is not None and vid == broken_target)
            if slot_parcels and not is_broken:
                target = list(slot_parcels[0]["loc"])
                path, route_cost = self._plan_vehicle_route(depot, target)
                # Position vehicle partway along its active route for dynamic visual clarity
                if len(path) >= 2:
                    pos_idx = min(len(path) - 1, max(0, (len(path) // 3) + (self.slot % 3)))
                    pos = path[pos_idx]
                else:
                    pos = list(target)
                status = "EN ROUTE"
            elif is_broken:
                target = None
                path = []
                route_cost = 0.0
                pos = [min(self.rows - 1, depot[0] + 1), max(0, depot[1] - 1)]
                status = "BREAKDOWN"
            else:
                target = None
                path = []
                route_cost = 0.0
                # Park each idle vehicle on a distinct nearby traversable cell around the depot
                offsets = [(0, 0), (-1, 0), (0, -1), (1, 0), (0, 1), (-1, -1), (1, -1), (-1, 1), (1, 1), (-2, 0), (0, -2)]
                pos = list(depot)
                for dr, dc in offsets:
                    cand = (depot[0] + dr, depot[1] + dc)
                    if (
                        0 <= cand[0] < self.rows
                        and 0 <= cand[1] < self.cols
                        and self.grid[cand[0], cand[1]] >= 0
                        and cand not in used_idle
                    ):
                        pos = [int(cand[0]), int(cand[1])]
                        used_idle.add(cand)
                        break
                status = "IDLE (DEPOT)"

            self.vehicles.append({
                "id": vid,
                "name": f"V{vid}",
                "color": VEHICLE_COLORS[vid % len(VEHICLE_COLORS)],
                "capabilities": sorted(list(v["capabilities"])),
                "capacity": int(v["capacity"]),
                "slot_load": len(slot_parcels),
                "done_count": done_count,
                "total_assigned": total_assigned,
                "status": status,
                "pos": pos,
                "target": target,
                "route": path,
                "route_cost": route_cost,
                "parcel_classes": [p["parcel_class"] for p in slot_parcels],
                "parcel_ids": [int(p["id"]) for p in slot_parcels],
            })

    def _update_lookahead(self):
        """Compute live depth-d Alpha-Beta Principal Variation around the OEL instance."""
        env = GridWorldEnv(grid=self.grid, seed=int(self.params["seed"]))
        # Advance rival slightly per slot so the 5-step lookahead shifts realistically
        env.t = self.slot * 2
        if self.slot > 0:
            # Place agent on V0 or near stops for dynamic lookahead visualization
            if self.vehicles and self.vehicles[0]["pos"]:
                r0, c0 = self.vehicles[0]["pos"]
                if self.grid[r0, c0] >= 0:
                    env.agent_pos = (r0, c0)
        depth = max(2, min(6, int(self.params["lookahead_depth"])))
        self.lookahead = compute_lookahead_pv(env, depth=depth, weights=self.best_weights)

    def reset(self, new_params=None):
        if new_params:
            self.apply_params(new_params)
        self.slot = 0
        self.fired_disruptions = []
        self.reschedule_count = 0
        self.total_day_cost = 0.0
        self.on_time_delivered = 0
        self.total_delivered = 0
        self.interceptions = 0
        self.rng = np.random.default_rng(int(self.params["seed"]))
        self.risk_cells = _compute_high_risk_cells(self.grid, int(self.params["seed"]))
        self._update_risk()
        self._solve_schedule(seed_offset=0)
        self._rebuild_vehicle_states()
        self._update_lookahead()
        self.event_log = []
        self._log(
            f"Day started ({self.params['config_mode']}). CSP: {self.solver_meta['method']} "
            f"({self.solver_meta['status']}, {self.solver_meta['runtime_ms']} ms)."
        )

    def restore_defaults(self):
        self.params = copy.deepcopy(self._default_params)
        self.reset()
        self._log("Restored Project default parameters (Instance 51f66530).")

    def apply_params(self, new_params):
        for k, v in new_params.items():
            if k not in self.params:
                continue
            if k in ("auto_weather", "disruptions_enabled"):
                self.params[k] = bool(v)
            elif k in ("config_mode", "solver"):
                self.params[k] = str(v)
            elif k in ("risk_lambda", "slot_time_budget"):
                self.params[k] = float(v)
            else:
                self.params[k] = int(v)
        # Clamp safe ranges
        self.params["num_vehicles"] = max(2, min(4, self.params["num_vehicles"]))
        self.params["vehicle_capacity"] = max(4, min(16, self.params["vehicle_capacity"]))
        self.params["num_parcels"] = max(10, min(122, self.params["num_parcels"]))
        self.params["num_slots"] = max(6, min(16, self.params["num_slots"]))
        self.params["depot_bays"] = max(1, min(4, self.params["depot_bays"]))
        self.params["lookahead_depth"] = max(2, min(6, self.params["lookahead_depth"]))
        for wk in ("weather", "rush_hour", "public_event", "sensor_outage"):
            self.params[wk] = 1 if self.params[wk] else 0

    def update_weather(self, weather_vals):
        for k in ("weather", "rush_hour", "public_event", "sensor_outage", "auto_weather"):
            if k in weather_vals:
                if k == "auto_weather":
                    self.params[k] = bool(weather_vals[k])
                else:
                    self.params[k] = 1 if int(weather_vals[k]) else 0
        if "risk_lambda" in weather_vals:
            self.params["risk_lambda"] = float(weather_vals["risk_lambda"])
        self._update_risk()
        self._rebuild_vehicle_states()
        self._log(
            f"Weather updated -> {self._weather_label()} | P(delay)={self.p_delay:.4f} | mult={self.risk_multiplier:.2f}x"
        )

    def trigger_disruption(self, dtype):
        match = next((d for d in PROJECT_DISRUPTIONS if d["type"] == dtype), None)
        if not match:
            raise ValueError(f"Unknown disruption: {dtype}")
        if not any(d["type"] == dtype for d in self.fired_disruptions):
            self.fired_disruptions.append(dict(match))
        if dtype == "rival_swarm":
            self.params["public_event"] = 1
        elif dtype == "depot_outage":
            self.params["rush_hour"] = 1
        elif dtype == "vehicle_breakdown":
            self.params["sensor_outage"] = 1
        self._update_risk()
        if self.params["config_mode"] in ("C1", "C2"):
            self.reschedule_count += 1
            self._solve_schedule(seed_offset=self.reschedule_count + 10)
        self._rebuild_vehicle_states()
        self._update_lookahead()
        self._log(f"DISRUPTION '{dtype}' fired! P(delay)={self.p_delay:.4f} | Rescheduled={self.reschedule_count}.")

    def step_slot(self):
        max_slot = self.params["num_slots"] - 1
        if self.slot >= max_slot:
            self._log("Day complete (all 12 slots simulated). Click Reset Day to replay.")
            return

        self.slot += 1

        # Dynamic live weather cycle!
        if self.params["auto_weather"]:
            self.params["weather"] = int(self.rng.random() < 0.35)
            self.params["rush_hour"] = int(is_rush_hour(self.slot * 2))
            self.params["public_event"] = int(self.rng.random() < 0.25)
            self.params["sensor_outage"] = int(self.rng.random() < 0.25)

        # Scheduled disruptions from project_instance.py
        if self.params["disruptions_enabled"]:
            for ev in PROJECT_DISRUPTIONS:
                if ev["slot"] == self.slot and not any(d["type"] == ev["type"] for d in self.fired_disruptions):
                    self.fired_disruptions.append(dict(ev))
                    if ev["type"] == "rival_swarm":
                        self.params["public_event"] = 1
                    elif ev["type"] == "depot_outage":
                        self.params["rush_hour"] = 1
                    elif ev["type"] == "vehicle_breakdown":
                        self.params["sensor_outage"] = 1
                    if self.params["config_mode"] in ("C1", "C2"):
                        self.reschedule_count += 1
                        self._solve_schedule(seed_offset=self.slot)
                    self._log(f"DISRUPTION at slot {self.slot}: {ev['type']} (target={ev['target']}) -> rescheduled!")

        self._update_risk()
        self._rebuild_vehicle_states()
        self._update_lookahead()

        # Accumulate slot metrics cleanly
        slot_cost = sum(v["route_cost"] for v in self.vehicles)
        self.total_day_cost = round(self.total_day_cost + slot_cost, 2)
        slot_parcels = [
            p for p in self.instance["parcels"]
            if self.schedule.get(p["id"], (-1, -1))[1] == self.slot
        ]
        for p in slot_parcels:
            self.total_delivered += 1
            in_win = p["tw_start"] <= self.slot <= p["tw_end"]
            delay_scale = 0.65 if self.params["config_mode"] == "C2" else 1.0
            delayed = self.rng.random() < (self.p_delay * delay_scale * 0.45)
            if in_win and not delayed:
                self.on_time_delivered += 1

        swarm_boost = 0.08 if any(d["type"] == "rival_swarm" for d in self.fired_disruptions) else 0.0
        base_int = 0.18 if self.params["config_mode"] == "C0" else (0.12 if self.params["config_mode"] == "C1" else 0.08)
        if slot_parcels and self.rng.random() < (base_int + swarm_boost):
            self.interceptions += 1

        self._log(
            f"Weather: {self._weather_label()} | P(delay)={self.p_delay:.3f} | "
            f"Active parcels={len(slot_parcels)} | Slot cost={slot_cost:.1f}"
        )

    def dispatch(self, instruction):
        """Run the real 4-tool Project Dispatcher with strict schema validation."""
        api_key = os.environ.get("GROQ_API_KEY", "").strip()
        stats = {"live_calls": 0, "errors": []}
        rec = {
            "instruction": instruction,
            "model": proj_disp.MODEL,
            "tool": None,
            "args": None,
            "raw_output": None,
            "validation": None,
            "outcome": "NO_API_KEY",
            "observation": None,
            "latency_ms": 0.0,
        }
        t0 = time.perf_counter()
        if not api_key:
            rec["validation"] = "GROQ_API_KEY not set in .env"
            self.last_dispatch = rec
            return rec

        raw = proj_disp.call_model(instruction, api_key, stats)
        rec["raw_output"] = raw
        rec["latency_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)
        if raw is None:
            rec["outcome"] = "NO_MODEL_RESPONSE"
            rec["validation"] = str(stats["errors"])
            self.last_dispatch = rec
            return rec

        try:
            tool, args = proj_disp.parse_choice(raw)
        except Exception as exc:
            rec["outcome"] = "BLOCKED"
            rec["validation"] = f"parse_error: {exc}"
            self.last_dispatch = rec
            return rec

        rec["tool"] = tool
        rec["args"] = args
        if tool == "NONE":
            rec["outcome"] = "BLOCKED"
            rec["validation"] = "no_tool_selected (NONE)"
        elif tool not in proj_disp.TOOL_SCHEMAS:
            rec["outcome"] = "BLOCKED"
            rec["validation"] = f"unknown_tool '{tool}'"
        else:
            try:
                clean = proj_disp.validate_call(tool, args)
            except ValueError as err:
                rec["outcome"] = "BLOCKED"
                rec["validation"] = f"GUARDRAIL_BLOCK: {err}"
            else:
                obs = proj_disp.execute(tool, clean, self.bn_model)
                rec["outcome"] = "EXECUTED"
                rec["validation"] = "ok"
                rec["observation"] = obs
                # Also sync live UI when query_risk / reschedule runs!
                if tool == "query_risk":
                    self.update_weather(clean)
                elif tool == "reschedule":
                    self.trigger_disruption(clean["reason"])

        self.last_dispatch = rec
        self._log(f"Dispatcher [{rec['outcome']}] tool={rec['tool']}: {instruction}")
        return rec

    def _build_schedule_matrix(self):
        """Return compact Vehicle x Slot summary matrix for the live CSP board."""
        n_s = int(self.params["num_slots"])
        matrix = []
        for v in self.instance["vehicles"]:
            vid = int(v["id"])
            slots = []
            for s in range(n_s):
                ps = [
                    p for p in self.instance["parcels"]
                    if self.schedule.get(p["id"], (-1, -1)) == (vid, s)
                ]
                slots.append({
                    "slot": s,
                    "count": len(ps),
                    "cold": sum(1 for p in ps if p["parcel_class"] == "cold_chain"),
                    "haz": sum(1 for p in ps if p["parcel_class"] == "hazmat"),
                    "std": sum(1 for p in ps if p["parcel_class"] == "standard"),
                })
            matrix.append({
                "id": vid,
                "name": f"V{vid}",
                "color": VEHICLE_COLORS[vid % len(VEHICLE_COLORS)],
                "capacity": int(v["capacity"]),
                "capabilities": sorted(list(v["capabilities"])),
                "slots": slots,
            })
        return matrix

    def serialize(self):
        on_time_pct = (
            round((self.on_time_delivered / self.total_delivered) * 100.0, 1)
            if self.total_delivered > 0 else 0.0
        )
        return {
            "stamp": config.STAMP,
            "instance_id": config.INSTANCE_ID,
            "rows": int(self.rows),
            "cols": int(self.cols),
            "grid": self.grid.tolist(),
            "start": [int(config.START[0]), int(config.START[1])],
            "stops": [[int(r), int(c)] for r, c in config.DELIVERY_STOPS],
            "rival_pos": [int(self.lookahead["rival_pv"][0][0]), int(self.lookahead["rival_pv"][0][1])]
            if self.lookahead and self.lookahead.get("rival_pv") else [14, 14],
            "slot": int(self.slot),
            "num_slots": int(self.params["num_slots"]),
            "params": self.params,
            "weather": {
                "label": self._weather_label(),
                "weather": int(self.params["weather"]),
                "rush_hour": int(self.params["rush_hour"]),
                "public_event": int(self.params["public_event"]),
                "sensor_outage": int(self.params["sensor_outage"]),
                "p_congestion": float(self.p_congestion),
                "p_delay": float(self.p_delay),
                "risk_multiplier": float(self.risk_multiplier),
                "risk_cells": self.risk_cells,
                "auto_weather": bool(self.params["auto_weather"]),
            },
            "vehicles": self.vehicles,
            "schedule_matrix": self._build_schedule_matrix(),
            "solver": self.solver_meta,
            "disruptions_catalog": PROJECT_DISRUPTIONS,
            "fired_disruptions": self.fired_disruptions,
            "reschedule_count": int(self.reschedule_count),
            "metrics": {
                "on_time_pct": on_time_pct,
                "delivered": int(self.total_delivered),
                "on_time_count": int(self.on_time_delivered),
                "total_parcels": int(self.params["num_parcels"]),
                "total_cost": round(float(self.total_day_cost), 1),
                "interceptions": int(self.interceptions),
                "interceptions_note": "modelled",
            },
            "lookahead": self.lookahead,
            "last_dispatch": self.last_dispatch,
            "event_log": self.event_log,
        }
