import os
import json
import numpy as np
import matplotlib.pyplot as plt

import config
from adversary.match_simulator import run_part_c_experiments

FIGURES_DIR = os.path.join(config.ROOT_DIR, "figures")
os.makedirs(FIGURES_DIR, exist_ok=True)
OUT_JSON = os.path.join(config.ROOT_DIR, "task1_results.json")


def plot_pruning_benchmark(pruning_rows):
    depths = [r["depth"] for r in pruning_rows]
    mm_nodes = [r["minimax_nodes"] for r in pruning_rows]
    ab_nodes = [r["alphabeta_nodes"] for r in pruning_rows]

    x = np.arange(len(depths))
    w = 0.36

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.bar(x - w / 2, mm_nodes, w, label="Minimax (unpruned)", color="#d9534f")
    ax.bar(x + w / 2, ab_nodes, w, label="Alpha-Beta Pruning", color="#0275d8")

    ax.set_yscale("log")
    ax.set_xticks(x)
    ax.set_xticklabels([f"Depth {d}" for d in depths])
    ax.set_ylabel("Nodes Searched (log scale)")
    ax.set_title(f"Task 1: Minimax vs Alpha-Beta Nodes Searched (Instance {config.INSTANCE_ID})")
    ax.legend()
    ax.grid(axis="y", linestyle="--", alpha=0.5)
    fig.suptitle(config.STAMP, fontsize=6.5, y=0.02)
    plt.tight_layout(rect=[0, 0.04, 1, 1])

    path = os.path.join(FIGURES_DIR, "task1_minimax_vs_alphabeta.png")
    plt.savefig(path, dpi=150)
    plt.close(fig)
    print(f"Saved plot: {path}")


def plot_tournament_outcomes(tournament):
    labels = ["Win", "Draw", "Loss"]
    rates = [
        tournament["win_rate_pct"],
        tournament["draw_rate_pct"],
        tournament["loss_rate_pct"],
    ]
    cis = [
        tournament["win_wilson_ci95_pct"],
        tournament["draw_wilson_ci95_pct"],
        tournament["loss_wilson_ci95_pct"],
    ]
    err_low = [max(0.0, r - c[0]) for r, c in zip(rates, cis)]
    err_high = [max(0.0, c[1] - r) for r, c in zip(rates, cis)]

    fig, ax = plt.subplots(figsize=(7, 5))
    bars = ax.bar(labels, rates, yerr=[err_low, err_high], capsize=6, color=["#5cb85c", "#f0ad4e", "#d9534f"])
    ax.set_ylim(0, 105)
    ax.set_ylabel("Percentage of Games (%)")
    ax.set_title(
        f"Task 1: {tournament['num_games']}-Game Tournament Outcomes with 95% Wilson CI\n"
        f"(Instance {config.INSTANCE_ID}, slip={config.SLIP_PROBABILITY})"
    )
    ax.grid(axis="y", linestyle="--", alpha=0.5)

    for bar, r in zip(bars, rates):
        ax.text(bar.get_x() + bar.get_width() / 2, r + 2.5, f"{r:.1f}%", ha="center", va="bottom", fontweight="bold")

    fig.suptitle(config.STAMP, fontsize=6.5, y=0.02)
    plt.tight_layout(rect=[0, 0.04, 1, 1])

    path = os.path.join(FIGURES_DIR, "task1_tournament_outcomes.png")
    plt.savefig(path, dpi=150)
    plt.close(fig)
    print(f"Saved plot: {path}")


def main():
    results = run_part_c_experiments(
        num_games=config.NUM_RIVAL_GAMES,
        search_depth=config.ADVERSARY_SEARCH_DEPTH,
    )
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"Saved results: {OUT_JSON}")

    plot_pruning_benchmark(results["pruning_benchmark"])
    plot_tournament_outcomes(results["tournament"])


if __name__ == "__main__":
    main()