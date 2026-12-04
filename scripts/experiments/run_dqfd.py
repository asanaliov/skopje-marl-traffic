"""Record actuated demonstrations, then train or evaluate DQN from demonstrations.

The DQN of ``run_dqn.py`` with a head start from actuated control; see
``src/training/deep_marl_dqfd.py``. Evaluation rows are labelled
``marl_deep_dqfd``.

    python scripts/experiments/run_dqfd.py record --scenario high --demos demos.npz
    python scripts/experiments/run_dqfd.py train --scenario high --demos demos.npz
    python scripts/experiments/run_dqfd.py evaluate --scenario high --seed 43 --allow-cross-seed
"""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.experiments.run_deep_marl import _common, _positive_float, _positive_int
from scripts.experiments.run_dqn import build_parser, common_settings, train_settings
from src.config import CHECKPOINT_DIR


def default_checkpoint_path(scenario: str, seed: int, reward_mode: str) -> Path:
    return CHECKPOINT_DIR / f"deep_marl_dqfd_{reward_mode}_{scenario}_seed{seed}.pt"


def parse_args(argv=None):
    parser, sub, train, _evaluate = build_parser(__doc__.split("\n\n")[0])
    record = sub.add_parser("record")
    _common(record)
    record.add_argument("--hidden-size", type=_positive_int, default=128)
    record.add_argument("--episodes", type=_positive_int, default=10)
    record.add_argument("--demos", type=Path, required=True)
    train.add_argument("--demos", type=Path, required=True)
    train.add_argument("--pretrain-steps", type=int, default=30_000)
    train.add_argument("--margin", type=_positive_float, default=0.8)
    train.add_argument("--margin-weight", type=_positive_float, default=1.0)
    train.add_argument("--demo-fraction", type=float, default=0.25)
    train.add_argument("--epsilon-start", type=float, default=0.1)
    return parser.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    import numpy as np

    from src.training.deep_marl_dqfd import (
        DqfdConfig,
        DqfdTrainer,
        record_actuated_demonstrations,
    )

    checkpoint = args.checkpoint or default_checkpoint_path(args.scenario, args.seed, args.reward_mode)
    common = common_settings(args, checkpoint)
    if args.command == "record":
        trainer = DqfdTrainer(DqfdConfig(**common, episodes=1))
        # SUMO seeds of training episodes are seed + episode; demos use the ones after 300
        demos = record_actuated_demonstrations(trainer, args.episodes, args.seed + 1000)
        args.demos.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(args.demos, **demos)
        print(
            f"Recorded {args.episodes} actuated episodes ({demos['actions'].size} agent steps, "
            f"NEXT_GREEN in {demos['actions'][demos['expert'] > 0].mean():.3f} of green decisions); "
            f"mean wait per episode: {' '.join(f'{w:.2f}' for w in demos['wait'])}"
        )
        return 0
    if args.command == "train":
        config = DqfdConfig(
            **common,
            **train_settings(args),
            demonstrations_path=args.demos,
            pretrain_steps=args.pretrain_steps,
            margin=args.margin,
            margin_weight=args.margin_weight,
            demo_fraction=args.demo_fraction,
            epsilon_start=args.epsilon_start,
        )
        trainer = DqfdTrainer(config)
        with np.load(args.demos) as data:
            trainer.load_demonstrations({key: data[key] for key in data.files})
        resuming = args.resume and Path(checkpoint).is_file()
        if not resuming:
            trainer.pretrain()
            print(f"Pretrained: agrees with actuated on {trainer.accuracy():.3f} of green decisions")
            pretrained = Path(checkpoint).with_name(Path(checkpoint).stem + "_pretrained.pt")
            trainer.save_checkpoint(pretrained)
            print(f"Saved the pretrained network to {pretrained}")
        trainer.train(resume=args.resume)
        return 0
    config = DqfdConfig(**common, episodes=1, allow_cross_seed_evaluation=args.allow_cross_seed)
    DqfdTrainer(config).evaluate()
    return 0


if __name__ == "__main__":
    sys.exit(main())
