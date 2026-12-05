"""Train or evaluate the parameter-shared DQN controller.

All eight selected corridor agents share one Q-network; see
``src/training/deep_marl_dqn.py``. Evaluation runs one greedy episode on the
same protocol as every other controller and appends it to
``results/experiments.csv`` under ``marl_deep_dqn`` (``_neighbor`` /
``_global`` / ``_pressure`` suffix for the other reward modes).

Requires PyTorch (``pip install torch``).

    python scripts/experiments/run_dqn.py train --scenario medium --episodes 300
    python scripts/experiments/run_dqn.py evaluate --scenario medium --seed 42
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import CHECKPOINT_DIR
from scripts.experiments.run_deep_marl import (
    DEFAULT_TRAINING_EPISODES,
    _common,
    _positive_float,
    _positive_int,
)


def default_checkpoint_path(scenario: str, seed: int, reward_mode: str) -> Path:
    """Deterministic checkpoint path from run arguments."""
    return CHECKPOINT_DIR / f"deep_marl_dqn_{reward_mode}_{scenario}_seed{seed}.pt"


def build_parser(description: str = __doc__.split("\n\n")[0]):
    """The DQN parser and its train / evaluate subparsers, for scripts that extend it."""
    parser = argparse.ArgumentParser(description=description)
    sub = parser.add_subparsers(dest="command", required=True)
    train = sub.add_parser("train")
    _common(train)
    train.add_argument("--hidden-size", type=_positive_int, default=128)
    train.add_argument(
        "--episodes",
        type=_positive_int,
        default=DEFAULT_TRAINING_EPISODES,
        help="Training episodes (default: 300, the marl_deep_ppo budget).",
    )
    train.add_argument("--resume", action="store_true")
    train.add_argument(
        "--resume-warmup",
        type=int,
        default=0,
        help="With --resume: episodes that only refill the (unsaved) replay buffer "
        "before updates start again (default: 0).",
    )
    train.add_argument("--learning-rate", type=_positive_float, default=1e-3)
    train.add_argument(
        "--lr-decay",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Decay the learning rate linearly to zero over --episodes (default: on).",
    )
    train.add_argument("--buffer-size", type=_positive_int, default=200_000)
    train.add_argument("--gradient-steps", type=_positive_int, default=3360)
    train.add_argument("--target-update-steps", type=_positive_int, default=1000)
    train.add_argument(
        "--exploration-fraction",
        type=_positive_float,
        default=0.3,
        help="Share of --episodes over which epsilon falls from 1.0 to 0.05 (default: 0.3).",
    )
    train.add_argument(
        "--gamma",
        type=_positive_float,
        default=0.99,
        help="Discount per decision step (default: 0.99).",
    )
    train.add_argument("--torch-seed", type=int, default=0)
    evaluate = sub.add_parser("evaluate")
    _common(evaluate)
    for subparser in (train, evaluate):
        subparser.add_argument(
            "--actuated-base",
            action="store_true",
            help="Act on top of the actuated programs: KEEP leaves the light to actuated.",
        )
        subparser.add_argument(
            "--actuated-hold",
            action="store_true",
            help="With --actuated-base, add a third action that holds the green.",
        )
        subparser.add_argument("--dueling", action="store_true", help="Dueling Q-network.")
        subparser.add_argument(
            "--noisy", action="store_true", help="Noisy linear layers instead of epsilon-greedy."
        )
    train.add_argument(
        "--prioritized", action="store_true", help="Proportional prioritized replay."
    )
    evaluate.add_argument("--hidden-size", type=_positive_int, default=128)
    for command in (train, evaluate):
        command.add_argument(
            "--exit-lanes",
            action="store_true",
            help="Also observe each lane's exit-lane vehicle count (as max pressure uses).",
        )
    evaluate.add_argument("--allow-cross-seed", action="store_true")
    return parser, sub, train, evaluate


def parse_args(argv=None) -> argparse.Namespace:
    return build_parser()[0].parse_args(argv)


def common_settings(args: argparse.Namespace, checkpoint: Path) -> dict:
    """Config settings shared by training and evaluation."""
    return dict(
        agent_ids=tuple(args.agents),
        scenario=args.scenario,
        seed=args.seed,
        episode_seconds=args.episode_seconds,
        cooldown_seconds=args.cooldown_seconds,
        decision_interval_seconds=args.decision_interval,
        approach_range_m=args.approach_range,
        minimum_green_seconds=args.min_green,
        actuated_base=args.actuated_base,
        actuated_hold=args.actuated_hold,
        dueling=args.dueling,
        noisy=args.noisy,
        switch_penalty=args.switch_penalty,
        waiting_weight=args.waiting_weight,
        reward_mode=args.reward_mode,
        checkpoint_path=checkpoint,
        results_path=args.results_path,
        gui=args.gui,
        hidden_size=args.hidden_size,
        observe_exit_lanes=args.exit_lanes,
    )


def train_settings(args: argparse.Namespace) -> dict:
    """Config settings only training uses."""
    return dict(
        episodes=args.episodes,
        learning_rate=args.learning_rate,
        learning_rate_decay=args.lr_decay,
        buffer_size=args.buffer_size,
        gradient_steps=args.gradient_steps,
        target_update_steps=args.target_update_steps,
        exploration_fraction=args.exploration_fraction,
        gamma=args.gamma,
        torch_seed=args.torch_seed,
        resume_warmup_episodes=args.resume_warmup,
        prioritized=args.prioritized,
    )


def main(argv=None) -> int:
    args = parse_args(argv)
    try:
        from src.training.deep_marl_dqn import DqnConfig, DqnTrainer
    except ImportError as error:
        print(f"[ERROR] PyTorch is required: pip install torch ({error})", file=sys.stderr)
        return 1

    checkpoint = args.checkpoint or default_checkpoint_path(
        args.scenario, args.seed, args.reward_mode
    )
    common = common_settings(args, checkpoint)
    print(
        f"Shared DQN over {len(args.agents)} agents: "
        f"{' '.join(args.agents)}; reward_mode={args.reward_mode}"
    )
    if args.command == "train":
        config = DqnConfig(**common, **train_settings(args))
        DqnTrainer(config).train(resume=args.resume)
    else:
        config = DqnConfig(
            **common,
            episodes=1,
            allow_cross_seed_evaluation=args.allow_cross_seed,
        )
        DqnTrainer(config).evaluate()
    return 0


if __name__ == "__main__":
    sys.exit(main())
