"""Run one max-pressure episode and append its metrics to a results CSV.

The controller is ``src/baselines/max_pressure.py``; it needs no training.
Example::

    python scripts/experiments/run_max_pressure.py --scenario medium --seed 42 \\
        --results-path results/real_signals/max_pressure.csv
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import replace
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.baselines.max_pressure import (
    DEFAULT_MINIMUM_GREEN_SECONDS,
    MaxPressureController,
    build_environment_config,
)
from src.demand.scenarios import SCENARIOS
from src.environment.multi_agent_environment import MultiAgentTrafficEnvironment
from src.evaluation.collector import MetricsCollector
from src.evaluation.results_writer import DEFAULT_RESULTS_PATH, append_result


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--scenario", required=True, choices=tuple(SCENARIOS))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--results-path", type=Path, default=DEFAULT_RESULTS_PATH)
    parser.add_argument(
        "--min-green",
        type=float,
        default=DEFAULT_MINIMUM_GREEN_SECONDS,
        help=f"Shortest green before a switch (default: {DEFAULT_MINIMUM_GREEN_SECONDS:g}).",
    )
    parser.add_argument(
        "--downstream-range",
        type=float,
        default=0.0,
        help="Follow each outgoing lane this many metres downstream (default: 0, the lane only).",
    )
    return parser.parse_args(argv)


def run(
    scenario: str,
    seed: int,
    results_path: Path,
    minimum_green_seconds: float,
    downstream_range_m: float = 0.0,
) -> None:
    config = build_environment_config(scenario, seed, minimum_green_seconds=minimum_green_seconds)
    collector: MetricsCollector | None = None

    def on_raw_step(traci_connection) -> None:
        if collector is not None:
            collector.record_step(traci_connection)

    environment = MultiAgentTrafficEnvironment(config, on_raw_step=on_raw_step)
    controller = MaxPressureController(environment, downstream_range_m)
    try:
        observations = controller.reset()
        collector = MetricsCollector(
            controller=controller.controller_name,
            scenario=scenario,
            seed=seed,
            monitored_lanes=sorted(
                {
                    lane
                    for signal in environment.traffic_signals.values()
                    for lane in signal.incoming_lane_ids
                }
            ),
        )
        while True:
            result = environment.step(controller.actions(observations))
            collector.add_reward(sum(result.rewards.values()))
            observations = result.observations
            if result.terminated or result.truncated:
                break
        metrics = collector.finalize(simulation_seconds=float(result.info["simulation_time"]))
        metrics = replace(
            metrics,
            demand_seconds=config.demand_seconds,
            cooldown_seconds=config.cooldown_seconds,
        )
        append_result(metrics, path=results_path)
    finally:
        environment.close()
    print(
        f"{controller.controller_name} scenario={scenario} seed={seed} "
        f"wait={metrics.average_waiting_time:.2f}s "
        f"left={metrics.active_vehicles_remaining} teleports={metrics.teleport_count}"
    )


if __name__ == "__main__":
    args = parse_args()
    run(args.scenario, args.seed, args.results_path, args.min_green, args.downstream_range)
