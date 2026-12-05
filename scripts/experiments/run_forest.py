"""Fit a random forest to actuated demonstrations, or evaluate it as a controller.

The demonstrations are the ones ``run_dqfd.py record`` writes. Evaluation rows
are labelled ``forest_actuated_copy``.

    python scripts/experiments/run_forest.py train --scenario high --demos demos.npz
    python scripts/experiments/run_forest.py evaluate --scenario high --seed 43 --allow-cross-seed
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.experiments.run_deep_marl import _common, _positive_int
from scripts.experiments.run_dqn import common_settings
from src.config import CHECKPOINT_DIR


def default_checkpoint_path(scenario: str, seed: int) -> Path:
    return CHECKPOINT_DIR / f"forest_actuated_copy_{scenario}_seed{seed}.joblib"


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    train = sub.add_parser("train")
    _common(train)
    train.add_argument("--demos", type=Path, required=True)
    train.add_argument("--trees", type=_positive_int, default=200)
    train.add_argument("--min-leaf", type=_positive_int, default=5)
    evaluate = sub.add_parser("evaluate")
    _common(evaluate)
    evaluate.add_argument("--allow-cross-seed", action="store_true")
    # the unused DQN network inside the trainer needs a size; the DQN-only options are off
    for subparser in (train, evaluate):
        subparser.set_defaults(
            hidden_size=128,
            actuated_base=False,
            actuated_hold=False,
            dueling=False,
            noisy=False,
            exit_lanes=False,
        )
    return parser.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    import numpy as np

    from src.training.deep_marl_dqn import DqnConfig
    from src.training.forest_imitation import ForestImitationTrainer

    checkpoint = args.checkpoint or default_checkpoint_path(args.scenario, args.seed)
    common = common_settings(args, checkpoint)
    if args.command == "train":
        trainer = ForestImitationTrainer(DqnConfig(**common, episodes=1))
        with np.load(args.demos) as data:
            demos = {key: data[key] for key in data.files}
        held_out = trainer.fit(demos, trees=args.trees, min_leaf=args.min_leaf)
        print(
            f"Forest agrees with actuated on {held_out:.3f} of held-out green decisions"
        )
        print(f"Saved the forest to {trainer.save_checkpoint()}")
        return 0
    config = DqnConfig(
        **common, episodes=1, allow_cross_seed_evaluation=args.allow_cross_seed
    )
    ForestImitationTrainer(config).evaluate()
    return 0


if __name__ == "__main__":
    sys.exit(main())
