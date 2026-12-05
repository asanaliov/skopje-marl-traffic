"""Tests for DQN from demonstrations, using the fake SUMO env."""

from __future__ import annotations

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from src.environment.actions import TrafficAction
from src.training.deep_marl_dqfd import (
    CONTROLLER_NAME,
    DqfdConfig,
    DqfdTrainer,
    record_actuated_demonstrations,
)
from tests.test_gym_wrapper import FakeEnvironment, _specs

AGENTS = ("A19", "A26")


class ActuatedFake(FakeEnvironment):
    """The fake env, stepped without actions as actuated control is."""

    def step(self, actions):
        assert actions is None
        return super().step({})


def make_trainer(tmp_path, **overrides) -> DqfdTrainer:
    settings = dict(
        agent_ids=AGENTS,
        episodes=2,
        checkpoint_path=tmp_path / "dqfd.pt",
        results_path=tmp_path / "results.csv",
        hidden_size=16,
        minibatch_size=8,
        gradient_steps=5,
        target_update_steps=3,
        buffer_size=1000,
        pretrain_steps=40,
    )
    settings.update(overrides)
    return DqfdTrainer(
        DqfdConfig(**settings),
        environment_factory=lambda resolved: FakeEnvironment(resolved),
        space_specs=_specs(AGENTS),
    )


def record(trainer, episodes=2):
    return record_actuated_demonstrations(
        trainer, episodes, 100, environment_factory=lambda resolved: ActuatedFake(resolved)
    )


def test_recording_labels_a_phase_change_in_green_as_next_green(tmp_path):
    demos = record(make_trainer(tmp_path))
    steps = demos["lengths"].sum()
    assert demos["obs"].shape[:2] == (steps, len(AGENTS))
    first = demos["lengths"][0]
    assert np.array_equal(demos["obs"][1:first], demos["next_obs"][: first - 1])
    # the fake moves to the next phase every step while green
    assert (demos["actions"] == TrafficAction.NEXT_GREEN.value).all()
    assert (demos["expert"] == 1.0).all()
    assert np.isnan(demos["wait"]).all()


def test_demonstrations_must_match_the_network_input(tmp_path):
    demos = record(make_trainer(tmp_path))
    demos["obs"] = demos["obs"][..., :-1]
    with pytest.raises(ValueError, match="input features"):
        make_trainer(tmp_path).load_demonstrations(demos)


def test_pretraining_learns_to_copy_the_teacher(tmp_path):
    trainer = make_trainer(tmp_path, pretrain_steps=300, learning_rate=1e-2)
    trainer.load_demonstrations(record(trainer))
    trainer.pretrain()
    assert trainer.accuracy() == pytest.approx(1.0)


def test_margin_loss_is_zero_once_the_teacher_wins_by_the_margin(tmp_path):
    trainer = make_trainer(tmp_path, margin=0.5)
    with torch.no_grad():
        trainer.network.q_head.weight.zero_()
        trainer.network.q_head.bias.copy_(torch.tensor([0.0, 1.0]))
    trainer.load_demonstrations(record(trainer))
    _td, margin, _q = trainer._gradient_step(trainer._sample_demos(8))
    assert margin == pytest.approx(0.0)


def test_training_mixes_in_demonstrations_and_starts_at_low_epsilon(tmp_path):
    trainer = make_trainer(tmp_path)
    trainer.load_demonstrations(record(trainer))
    trainer.pretrain()
    assert trainer.epsilon(1) == pytest.approx(0.1)
    summaries = trainer.train()
    assert len(summaries) == 2
    assert trainer.buffer.size > 0


def test_checkpoint_is_labelled_dqfd_and_checks_the_demo_settings(tmp_path):
    trainer = make_trainer(tmp_path)
    assert trainer.controller_name == CONTROLLER_NAME == "marl_deep_dqfd"
    trainer.save_checkpoint()
    with pytest.raises(ValueError, match="margin"):
        make_trainer(tmp_path, margin=0.5).load_checkpoint(for_training=True)


def test_run_script_parses_record_and_train():
    from scripts.experiments.run_dqfd import parse_args

    recorded = parse_args(["record", "--scenario", "high", "--demos", "d.npz"])
    assert recorded.episodes == 10
    trained = parse_args(["train", "--scenario", "high", "--demos", "d.npz"])
    assert (trained.pretrain_steps, trained.margin, trained.epsilon_start) == (30_000, 0.8, 0.1)
