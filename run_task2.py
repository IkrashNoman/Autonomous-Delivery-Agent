import os
import json
import numpy as np
import matplotlib.pyplot as plt

import config
from csp.fleet_scheduler import run_task2_experiments

FIGURES_DIR = os.path.join(config.ROOT_DIR, "figures")
os.makedirs(FIGURES_DIR, exist_ok=True)
OUT_JSON = os.path.join(config.ROOT_DIR, "task2_results.json")


def plot_csp_comparison(results):
    instances = ["daily", "stress_test", "daily_bays2", "stress_test_bays2"]
    labels = [
        "Daily\n(58, 1 bay)",
        "Stress\n(122, 1 bay)",
        "Daily\n(58, 2 bays)",
        "Stress\n(122, 2 bays)",
    ]
    bt_assign = [next(r["assignments_tried"] for r in results if r["instance"] == inst and "Backtracking" in r["method"]) for inst in instances]
    mc_assign = [next(r["assignments_tried"] for r in results if r["instance"] == inst and "Min-Conflicts" in r["method"]) for inst in instances]

    bt_time = [next(r["runtime_ms"] for r in results if r["instance"] == inst and "Backtracking" in r["method"]) for inst in instances]
    mc_time = [next(r["runtime_ms"] for r in results if r["instance"] == inst and "Min-Conflicts" in r["method"]) for inst in instances]

    x = np.arange(len(instances))
    w = 0.35

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.6))

    ax1.bar(x - w / 2, bt_assign, w, label="Backtracking + Matching", color="#0275d8")
    ax1.bar(x + w / 2, mc_assign, w, label="Min-Conflicts", color="#5cb85c")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=8.5)
    ax1.set_ylabel("Assignments / Steps Tried")
    ax1.set_title("Assignments Tried")
    ax1.legend(fontsize=8)
    ax1.grid(axis="y", linestyle="--", alpha=0.5)

    ax2.bar(x - w / 2, bt_time, w, label="Backtracking + Matching", color="#0275d8")
    ax2.bar(x + w / 2, mc_time, w, label="Min-Conflicts", color="#5cb85c")
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=8.5)
    ax2.set_ylabel("Runtime (ms)")
    ax2.set_title("Runtime Comparison")
    ax2.legend(fontsize=8)
    ax2.grid(axis="y", linestyle="--", alpha=0.5)

    fig.suptitle(f"Task 2: CSP Solver Comparison (Instance {config.INSTANCE_ID})\n{config.STAMP}", fontsize=7.5, y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.90])

    path = os.path.join(FIGURES_DIR, "task2_csp_comparison.png")
    plt.savefig(path, dpi=150)
    plt.close(fig)
    print(f"Saved plot: {path}")


def main():
    data = run_task2_experiments()
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
    print(f"Saved results: {OUT_JSON}")
    plot_csp_comparison(data["results"])


if __name__ == "__main__":
    main()