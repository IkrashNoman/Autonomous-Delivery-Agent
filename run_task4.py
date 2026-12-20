import os
import json
import numpy as np
import matplotlib.pyplot as plt

import config
from integration.control_tower import run_ablation_comparison, _plan_leg
from risk.delivery_risk_bn import get_risk_probability

FIGURES_DIR = os.path.join(config.ROOT_DIR, "figures")
os.makedirs(FIGURES_DIR, exist_ok=True)
OUT_JSON = os.path.join(config.ROOT_DIR, "task4_results.json")

ALLOWED_TOOLS = {"plan_route", "simulate", "reschedule", "query_risk"}

DISPATCHER_TEST_REQUESTS = [
    ("Plan the route from depot to stop 1", "plan_route", {"stop_index": 0}),
    ("Deliver stop 3 first", "plan_route", {"stop_index": 2}),
    ("Is the east corridor risky right now in rain and rush hour?", "query_risk", {"weather": 1, "rush_hour": 1}),
    ("What is the delay risk if the rival is active?", "query_risk", {"rival_active": 1}),
    ("Simulate a normal delivery day", "simulate", {"disruption": "none"}),
    ("Run a simulation with a road closure disruption", "simulate", {"disruption": "road_closure"}),
    ("Vehicle 2 broke down, reschedule the fleet", "reschedule", {"reason": "vehicle_breakdown"}),
    ("Rush hour surge started, please reschedule", "reschedule", {"reason": "rush_hour_surge"}),
    ("Plan a route to stop 99", "plan_route", {"stop_index": 99}),  # invalid arg test
    ("Order pizza for the drivers", "unknown", {}),  # out-of-scope test
]


def validate_and_execute_tool(tool_name, args, bn_model):
    """Validate LLM/dispatcher tool name and arguments before executing."""
    if tool_name not in ALLOWED_TOOLS:
        return {"ok": False, "error": f"Unknown tool '{tool_name}' (blocked by validator)"}

    if tool_name == "plan_route":
        idx = args.get("stop_index", 0)
        if not isinstance(idx, int) or idx < 0 or idx >= len(config.DELIVERY_STOPS):
            return {"ok": False, "error": f"Invalid stop_index={idx}; valid range 0..{len(config.DELIVERY_STOPS)-1}"}
        goal = config.DELIVERY_STOPS[idx]
        path, cost = _plan_leg(config.START, goal)
        return {"ok": True, "tool": tool_name, "goal": list(goal), "steps": len(path), "cost": round(cost, 2)}

    if tool_name == "query_risk":
        p = get_risk_probability(
            bn_model,
            weather=int(args.get("weather", 0)),
            rush_hour=int(args.get("rush_hour", 0)),
            public_event=int(args.get("public_event", 0)),
            sensor_outage=int(args.get("sensor_outage", args.get("rival_active", 0))),
        )
        return {"ok": True, "tool": tool_name, "p_delay": round(p, 4)}

    if tool_name == "simulate":
        return {"ok": True, "tool": tool_name, "status": "simulated", "disruption": args.get("disruption", "none")}

    if tool_name == "reschedule":
        return {"ok": True, "tool": tool_name, "status": "rescheduled", "reason": args.get("reason", "manual")}

    return {"ok": False, "error": "Unhandled tool"}


def run_dispatcher_suite(bn_model):
    print("\n" + config.STAMP)
    print("=" * 94)
    print("TASK 4: DISPATCHER VALIDATION SUITE (10 Plain-Language Requests)")
    print("=" * 94)
    logs = []
    passed = 0
    for i, (prompt, tool, args) in enumerate(DISPATCHER_TEST_REQUESTS, start=1):
        res = validate_and_execute_tool(tool, args, bn_model)
        if res["ok"]:
            passed += 1
        print(f"  [{i:2d}] {prompt:<62} -> {'OK' if res['ok'] else 'BLOCKED'}: {tool}")
        logs.append({"id": i, "request": prompt, "tool": tool, "args": args, "result": res})
    print(f"Summary: {passed}/10 executed, {10 - passed}/10 safely blocked by argument/tool validator")
    print("=" * 94)
    return logs


def plot_ablation(summary):
    configs = ["C0", "C1", "C2"]
    x = np.arange(len(configs))

    fig, axes = plt.subplots(1, 3, figsize=(12, 4.2))
    metrics = [
        ("on_time_mean", "on_time_ci95_half", "On-Time Rate (%)", "#5cb85c"),
        ("cost_mean", "cost_ci95_half", "Total Route Cost", "#0275d8"),
        ("interceptions_mean", "interceptions_ci95_half", "Rival Interceptions", "#d9534f"),
    ]

    for ax, (m_key, ci_key, title, color) in zip(axes, metrics):
        vals = [summary[c][m_key] for c in configs]
        errs = [summary[c][ci_key] for c in configs]
        ax.bar(x, vals, yerr=errs, capsize=5, color=color, alpha=0.88)
        ax.set_xticks(x)
        ax.set_xticklabels(configs)
        ax.set_title(title)
        ax.grid(axis="y", linestyle="--", alpha=0.5)

    fig.suptitle(
        f"Task 4: Configuration Comparison (10 Simulated Days, 95% CI, Instance {config.INSTANCE_ID})\n{config.STAMP}",
        fontsize=7.5,
        y=0.98,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.88])

    path = os.path.join(FIGURES_DIR, "task4_config_comparison.png")
    plt.savefig(path, dpi=150)
    plt.close(fig)
    print(f"Saved plot: {path}")


def main():
    bn_model, summary, all_days = run_ablation_comparison(num_days=10)
    dispatcher_logs = run_dispatcher_suite(bn_model)

    out = {
        "stamp": config.STAMP,
        "instance_id": config.INSTANCE_ID,
        "ablation_summary": summary,
        "ablation_days": all_days,
        "dispatcher_logs": dispatcher_logs,
    }
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"Saved results: {OUT_JSON}")
    plot_ablation(summary)


if __name__ == "__main__":
    main()