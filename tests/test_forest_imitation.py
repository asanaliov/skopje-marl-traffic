"""Tests for the random forest copy of actuated control, using the fake SUMO env."""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("torch")
pytest.importorskip("sklearn")

from src.training.deep_marl_dqn import DqnConfig
from src.training.forest_imitation import (
    CONTROLLER_NAME,
    ForestImitationTrainer,
    green_decisions,
)
from tests.test_deep_marl_dqfd import AGENTS, record
from tests.test_deep_marl_dqfd import make_trainer as make_dqfd_trainer
from tests.test_gym_wrapper import FakeEnvironment, _specs


def make_trainer(tmp_path, **overrides) -> ForestImitationTrainer:
    settings = {
        "agent_ids": AGENTS,
        "episodes": 1,
        "checkpoint_path": tmp_path / "forest.joblib",
        "results_path": tmp_path / "results.csv",
        "hidden_size": 16,
    }
    settings.update(overrides)
    return ForestImitationTrainer(
        DqnConfig(**settings),
        environment_factory=lambda resolved: FakeEnvironment(resolved),
        space_specs=_specs(AGENTS),
    )


def demos(tmp_path, episodes=3):
    return record(make_dqfd_trainer(tmp_path), episodes)


def test_green_decisions_keeps_only_expert_rows(tmp_path):
    recorded = demos(tmp_path)
    recorded["expert"][0, 0] = 0.0
    x, y, episode = green_decisions(recorded)
    assert len(x) == len(y) == len(episode) == recorded["expert"].sum()
    assert episode.max() == len(recorded["lengths"]) - 1


def test_forest_copies_the_teacher_and_survives_a_checkpoint(tmp_path):
    trainer = make_trainer(tmp_path)
    recorded = demos(tmp_path)
    assert trainer.fit(
        recorded, trees=10, min_leaf=1, holdout_episodes=1
    ) == pytest.approx(1.0)
    batch = recorded["obs"][0]
    actions, _, _ = trainer._act(batch, greedy=True)
    trainer.save_checkpoint()
    loaded = make_trainer(tmp_path)
    loaded.load_checkpoint(for_training=False)
    assert np.array_equal(loaded._act(batch, greedy=True)[0], actions)
    assert loaded.controller_name == CONTROLLER_NAME


def test_checkpoint_rejects_another_decision_interval(tmp_path):
    trainer = make_trainer(tmp_path)
    trainer.fit(demos(tmp_path), trees=5, holdout_episodes=0)
    trainer.save_checkpoint()
    with pytest.raises(ValueError, match="decision_interval_seconds"):
        make_trainer(tmp_path, decision_interval_seconds=2.0).load_checkpoint(
            for_training=False
        )


def test_demonstrations_must_match_the_network_input(tmp_path):
    recorded = demos(tmp_path)
    recorded["obs"] = recorded["obs"][..., :-1]
    with pytest.raises(ValueError, match="input features"):
        make_trainer(tmp_path).fit(recorded)


def test_run_script_parses_train_and_evaluate():
    from scripts.experiments.run_forest import parse_args

    trained = parse_args(["train", "--scenario", "high", "--demos", "d.npz"])
    assert (trained.trees, trained.min_leaf, trained.hidden_size) == (200, 5, 128)
    evaluated = parse_args(["evaluate", "--scenario", "high", "--allow-cross-seed"])
    assert evaluated.allow_cross_seed


def test_run_script_args_fill_the_shared_dqn_settings(tmp_path):
    from scripts.experiments.run_dqn import common_settings
    from scripts.experiments.run_forest import parse_args

    for argv in (
        ["train", "--scenario", "high", "--demos", "d.npz"],
        ["evaluate", "--scenario", "high"],
    ):
        settings = common_settings(parse_args(argv), tmp_path / "forest.joblib")
        assert not settings["actuated_base"] and not settings["dueling"]
