import os
import json
import numpy as np
import matplotlib.pyplot as plt

import config
from integration.control_tower import run_ablation_comparison, SLOT_TIME_BUDGET, DEPOT_BAYS
from dispatcher.project_dispatcher import run_dispatch_suite

FIGURES_DIR = os.path.join(config.ROOT_DIR, "figures")
os.makedirs(FIGURES_DIR, exist_ok=True)
OUT_JSON = os.path.join(config.ROOT_DIR, "task4_results.json")

MODELLED_NOTE = (
    "Rival interception and delay rates are modelled constants in integration/control_tower.py "
    "(interception base 0.18/0.12/0.08 for C0/C1/C2, rival_swarm boost 0.08, delay scale 0.45, "
    "C2 delay factor 0.65). They are assumptions, not outputs of a route-level rival simulation. "
    "The report must label them as modelled."
)


def plot_ablation(summary):
    configs = ["C0", "C1", "C2"]
    x = np.arange(len(configs))
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.2))
    metrics = [
        ("on_time_mean", "on_time_ci95_half", "On-Time Rate (%)", "#5cb85c"),
        ("cost_mean", "cost_ci95_half", "Total Route Cost", "#0275d8"),
        ("interceptions_mean", "interceptions_ci95_half", "Rival Interceptions (modelled)", "#d9534f"),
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


def print_dispatch_table(records, summary):
    print("\n" + config.STAMP)
    print("=" * 110)
    print(f"TASK 4: LIVE DISPATCHER SUITE ({summary['model']}, 10 requests)")
    print("=" * 110)
    print(f"{'ID':>3}  {'Model tool':<12} {'Expected':<10} {'Outcome':<18} {'Correct':<8} Failures")
    print("-" * 110)
    for r in records:
        print(
            f"{r['id']:>3}  {str(r['model_tool']):<12} {r['expect_tool']:<10} "
            f"{r['outcome']:<18} {str(r['correct']):<8} {', '.join(r['failures']) or '-'}"
        )
    print("-" * 110)
    print(f"Live Groq calls: {summary['live_calls']}/{summary['requests']}")
    print(f"Correct: {summary['correct']}/{summary['requests']}")
    print(f"Failure counts: {summary['failure_counts']}")
    print("=" * 110)


def main():
    bn_model, summary, all_days = run_ablation_comparison(num_days=10)

    records, dispatch_summary = run_dispatch_suite(bn_model)
    print_dispatch_table(records, dispatch_summary)

    out = {
        "stamp": config.STAMP,
        "instance_id": config.INSTANCE_ID,
        "slot_time_budget": SLOT_TIME_BUDGET,
        "depot_bays": DEPOT_BAYS,
        "ablation_summary": summary,
        "ablation_days": all_days,
        "modelled_parameters_note": MODELLED_NOTE,
        "dispatcher_summary": dispatch_summary,
        "dispatcher_records": records,
    }
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"Saved results: {OUT_JSON}")

    plot_ablation(summary)


if __name__ == "__main__":
    main()