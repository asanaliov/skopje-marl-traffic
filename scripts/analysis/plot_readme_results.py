"""Draws the README results charts (real_signals, seeds 42-44) into docs/.

One line per controller: mean waiting time over seeds 42-44 at each demand level, the values of the
README's results table. Where medium has two training runs, the point is their mean. The first chart
has every controller, the second only the learned ones. The third chart reads the committed CSVs
of the attempts to close the gap to actuated control on high demand, seeds 45-47.
"""

from __future__ import annotations

import argparse
import csv
import statistics
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "docs"
RESULTS = PROJECT_ROOT / "results" / "real_signals"

SCENARIOS = ("Low", "Medium", "High", "Peak")
BLUE = "#257de0"
# label, colour, line style, marker, mean wait per scenario (None: not run)
CONTROLLERS = [
    ("Static 30 s", "#9c9c9c", "-", "o", (10.60, 14.49, 19.04, 21.82)),
    ("PPO", "#f47230", "-", "s", (5.42, 8.025, 15.95, 19.74)),
    ("Webster", "#f2a600", "-", "D", (6.20, 8.78, 14.01, 17.27)),
    ("Attention PPO", "#ee7fac", "-", "^", (5.70, 8.70, 16.53, 16.50)),
    ("DQN, lr 3e-4 + 1680 steps", BLUE, (0, (4, 2)), "o", (5.20, 7.79, 13.46, 14.30)),
    ("DQN, lr 1e-3 + 3360 steps (default)", BLUE, "-", "o", (4.78, 7.35, 12.84, 13.76)),
    ("Max pressure", "#008a17", "-", "v", (4.73, 6.94, 14.05, 13.45)),
    ("Actuated", "#191919", "-", "P", (5.68, 7.44, 12.32, 11.91)),
    ("DQN, SB3 defaults", BLUE, (0, (1, 2)), "o", (None, 8.375, 16.34, None)),
]
LEARNED = ("PPO", "Attention PPO", "DQN")
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"


def draw(output: Path, controllers: list, title: str) -> Path:
    plt.rcParams.update({"font.size": 10, "text.color": INK, "axes.labelcolor": MUTED,
                         "xtick.color": MUTED, "ytick.color": MUTED, "svg.fonttype": "none", "svg.hashsalt": "readme"})
    fig, ax = plt.subplots(figsize=(9, 5))
    for label, color, style, marker, values in controllers:
        points = [(x, v) for x, v in enumerate(values) if v is not None]
        ax.plot([p[0] for p in points], [p[1] for p in points], color=color, linestyle=style,
                linewidth=2, marker=marker, markersize=7, markeredgecolor="white",
                markeredgewidth=1.2, label=label)
    ax.set_xticks(range(len(SCENARIOS)))
    ax.set_xticklabels([f"{s}\n{v} veh/h" for s, v in zip(SCENARIOS, ("900", "1,800", "3,000",
                                                                       "4,600"))])
    ax.set_xlabel("demand")
    ax.set_ylabel("mean waiting time per vehicle (s), lower is better")
    ax.set_ylim(0, 23)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(length=0)
    ax.set_title(title, loc="left", fontweight="bold")
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0), frameon=False,
              title="ordered by peak result", title_fontsize=9, alignment="left")
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, bbox_inches="tight", metadata={"Date": None})
    plt.close(fig)
    return output

REPLACES, ON_TOP, GREEN = "replaces actuated control", "runs on top of actuated control", "#008a17"
# label, group, CSV under results/real_signals, run column value (None: every row of the file)
GAP_ATTEMPTS = [
    ("Actuated (no learning)", None, "seeds_45_47/seeds_45_47.csv", "imported_actuated"),
    ("DQN (default)", REPLACES, "seeds_45_47/seeds_45_47.csv", "dqn_lr1e-3_grad3360"),
    ("300 m view", REPLACES, "approach_range/dqn_range300_high.csv", None),
    ("DQfD from actuated", REPLACES, "dqfd/dqfd_high_m0.1.csv", None),
    ("Random forest copy (no RL)", REPLACES, "forest/forest_high.csv", None),
    ("PN_D3QN", REPLACES, "pn_d3qn/pn_d3qn_plain_high.csv", None),
    ("PN_D3QN without noisy layers, selected", REPLACES,
     "ckpt_select/pn_nonoisy_plain_high_selected.csv", None),
    ("DQN on top", ON_TOP, "hybrid/dqn_hybrid_high.csv", None),
    ("DQN on top, selected", ON_TOP, "ckpt_select/hybrid_high_selected.csv", None),
    ("DQN on top + HOLD action", ON_TOP, "hybrid/dqn_hold_high.csv", None),
    ("PN_D3QN on top", ON_TOP, "pn_d3qn/pn_d3qn_hybrid_high.csv", None),
]


def held_out_waits(path: Path, run: str | None) -> list[float]:
    with path.open(newline="") as handle:
        return [float(row["average_waiting_time"]) for row in csv.DictReader(handle)
                if row["scenario"] == "high" and row["seed"] in ("45", "46", "47")
                and (run is None or row.get("run") == run)]


def draw_gap(output: Path) -> Path:
    plt.rcParams.update({"font.size": 10, "text.color": INK, "axes.labelcolor": MUTED,
                         "xtick.color": MUTED, "ytick.color": INK, "svg.fonttype": "none", "svg.hashsalt": "readme"})
    rows = [(label, group, held_out_waits(RESULTS / name, run))
            for label, group, name, run in GAP_ATTEMPTS]
    rows.sort(key=lambda row: statistics.mean(row[2]))
    fig, ax = plt.subplots(figsize=(9, 5.2))
    actuated = statistics.mean(rows[[r[0] for r in rows].index(GAP_ATTEMPTS[0][0])][2])
    ax.axvline(actuated, color=INK, linestyle=(0, (3, 3)), linewidth=0.9)
    for y, (label, group, waits) in enumerate(reversed(rows)):
        color = {None: INK, REPLACES: BLUE, ON_TOP: GREEN}[group]
        mean = statistics.mean(waits)
        ax.scatter(waits, [y] * len(waits), s=14, color=color, alpha=0.35, linewidths=0)
        ax.scatter([mean], [y], s=70, color=color, edgecolors="white", linewidths=1.2, zorder=3)
        ax.text(max(waits) + 0.08, y, f"{mean:.2f}", va="center", fontsize=9)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([row[0] for row in reversed(rows)])
    ax.set_xlim(10.7, 13.9)
    ax.set_xlabel("mean waiting time (s) on high demand, lower is better")
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(length=0)
    ax.set_title("Closing the gap to actuated control (high demand, unseen seeds 45–47)",
                 loc="left", fontweight="bold")
    handles = [plt.Line2D([], [], marker="o", linestyle="", color=c, markersize=8)
               for c in (BLUE, GREEN)]
    handles.append(plt.Line2D([], [], color=INK, linestyle=(0, (3, 3)), linewidth=0.9))
    ax.legend(handles, [REPLACES, ON_TOP, "actuated control"], loc="upper right", frameon=False,
              title="large dot: mean, small dots: the three seeds", title_fontsize=8,
              alignment="left")
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, bbox_inches="tight", metadata={"Date": None})
    plt.close(fig)
    return output


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    out = parser.parse_args(argv).output_dir
    learned = [c for c in CONTROLLERS if c[0].startswith(LEARNED)]
    print(draw(out / "results_real_signals.svg", CONTROLLERS,
               "Mean waiting time by controller and demand (real_signals, seeds 42–44)"))
    print(draw(out / "results_rl_controllers.svg", learned,
               "Learned controllers only (real_signals, seeds 42–44)"))
    print(draw_gap(out / "closing_the_gap.svg"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
