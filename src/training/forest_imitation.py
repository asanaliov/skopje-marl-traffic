"""A random forest that copies actuated control (behaviour cloning, no RL).

The forest is a classifier from an agent's shared observation (the same padded
vector plus agent one-hot that the DQN sees) to the action actuated took in the
recorded demonstrations of ``deep_marl_dqfd``. Only green-phase decisions are
used: in yellow the action is ignored. At evaluation it acts greedily through
the DQN episode loop, so metrics and result rows match the other deep
controllers. Its ceiling is actuated itself; the point is how well a 5 s copy
of actuated does, and which inputs its decisions depend on.
"""

from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier

from src.training.deep_marl_dqn import DqnConfig, DqnTrainer

CONTROLLER_NAME = "forest_actuated_copy"
_CHECKED = ("decision_interval_seconds", "approach_range_m", "minimum_green_seconds")


def green_decisions(
    demos: dict[str, np.ndarray],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Flatten the demonstrations to (features, actions, episode) of green decisions."""
    steps, agents, features = demos["obs"].shape
    episode = np.repeat(np.arange(len(demos["lengths"])), demos["lengths"])
    green = demos["expert"].reshape(-1) > 0
    x = demos["obs"].reshape(steps * agents, features)[green]
    y = demos["actions"].reshape(-1)[green]
    return x, y, np.repeat(episode, agents)[green]


class ForestImitationTrainer(DqnTrainer):
    """Acts with a random forest fitted to actuated's decisions."""

    controller_name = CONTROLLER_NAME

    def __init__(self, config: DqnConfig, **hooks) -> None:
        super().__init__(config, **hooks)
        self.forest: RandomForestClassifier | None = None

    def fit(
        self,
        demos: dict[str, np.ndarray],
        trees: int = 200,
        min_leaf: int = 5,
        holdout_episodes: int = 2,
    ) -> float:
        """Fit on all demonstrations; return agreement on the last episodes when held out."""
        if demos["obs"].shape[-1] != self.input_size:
            raise ValueError(
                f"Demonstrations have {demos['obs'].shape[-1]} input features, "
                f"the observation has {self.input_size}."
            )
        x, y, episode = green_decisions(demos)

        def forest() -> RandomForestClassifier:
            return RandomForestClassifier(
                n_estimators=trees,
                min_samples_leaf=min_leaf,
                n_jobs=-1,
                random_state=self.config.torch_seed,
            )

        held_out = episode >= len(demos["lengths"]) - holdout_episodes
        accuracy = float("nan")
        if 0 < holdout_episodes < len(demos["lengths"]):
            accuracy = float(
                forest().fit(x[~held_out], y[~held_out]).score(x[held_out], y[held_out])
            )
        self.forest = forest().fit(x, y)
        # one SUMO step predicts 8 rows; worker threads would only add overhead
        self.forest.n_jobs = 1
        return accuracy

    def _act(self, batch: np.ndarray, *, greedy: bool):
        actions = self.forest.predict(batch).astype(np.int64)
        zeros = np.zeros(len(actions), dtype=np.float32)
        return actions, zeros, zeros

    def save_checkpoint(self, path: Path | None = None) -> Path:
        target = Path(path or self.config.checkpoint_path or "")
        if not str(target):
            raise ValueError("A checkpoint path is required.")
        target.parent.mkdir(parents=True, exist_ok=True)
        cfg = self.config
        joblib.dump(
            {
                "forest": self.forest,
                "agent_ids": list(cfg.agent_ids),
                "scenario": cfg.scenario,
                "input_size": self.input_size,
                "settings": {key: getattr(cfg, key) for key in _CHECKED},
            },
            target,
        )
        return target

    def load_checkpoint(self, path: Path | None = None, *, for_training: bool) -> Path:
        source = Path(path or self.config.checkpoint_path or "")
        if not source.is_file():
            raise FileNotFoundError(f"Checkpoint not found: {source}")
        payload = joblib.load(source)
        cfg = self.config
        expected = {
            "agent_ids": list(cfg.agent_ids),
            "scenario": cfg.scenario,
            "input_size": self.input_size,
            **{key: getattr(cfg, key) for key in _CHECKED},
        }
        stored = {**payload, **payload["settings"]}
        for key, value in expected.items():
            if stored.get(key) != value:
                raise ValueError(
                    f"Checkpoint {key}={stored.get(key)!r} does not match this run ({value!r})."
                )
        self.forest = payload["forest"]
        return source
