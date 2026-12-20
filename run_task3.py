import os
import json
import numpy as np
import matplotlib.pyplot as plt

import config
from risk.delivery_risk_bn import run_task3_experiments

FIGURES_DIR = os.path.join(config.ROOT_DIR, "figures")
os.makedirs(FIGURES_DIR, exist_ok=True)
OUT_JSON = os.path.join(config.ROOT_DIR, "task3_results.json")


def plot_inference_comparison(queries):
    labels = ["Q1\n(delay|W,R)", "Q2\n(delay|Rival)", "Q3a\n(rush|delay)", "Q3b\n(rush|delay,W)"]
    exact = [q["exact"] for q in queries]
    rs1k = [q["rs_1000"] for q in queries]
    rs100k = [q["rs_100000"] for q in queries]

    x = np.arange(len(labels))
    w = 0.26

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.bar(x - w, exact, w, label="Exact (pgmpy)", color="#0275d8")
    ax.bar(x, rs1k, w, label="Rejection Sampling (1,000)", color="#f0ad4e")
    ax.bar(x + w, rs100k, w, label="Rejection Sampling (100,000)", color="#5cb85c")

    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Probability")
    ax.set_title("Exact Inference vs. Rejection Sampling")
    ax.legend()
    ax.grid(axis="y", linestyle="--", alpha=0.5)

    fig.suptitle(f"Task 3: Bayesian Network Delivery Risk (Instance {config.INSTANCE_ID})\n{config.STAMP}", fontsize=7.5, y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.90])

    path = os.path.join(FIGURES_DIR, "task3_bn_inference.png")
    plt.savefig(path, dpi=150)
    plt.close(fig)
    print(f"Saved plot: {path}")


def main():
    data = run_task3_experiments()
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
    print(f"Saved results: {OUT_JSON}")
    plot_inference_comparison(data["queries"])


if __name__ == "__main__":
    main()