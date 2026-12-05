"""DQN from demonstrations (DQfD, Hester et al. 2018) with actuated control as the teacher.

The shared DQN (``marl_deep_dqn``) starts from random weights and has to find
on its own what actuated control already does well in heavy traffic. DQfD
gives it a head start:

1. ``record_actuated_demonstrations`` runs SUMO's own actuated programs
   untouched (``step(None)`` applies no action) and records, every decision
   interval, each agent's usual observation, the local reward and the action
   actuated took: ``NEXT_GREEN`` if it left the current green within the
   interval, otherwise ``KEEP``. Actuated uses the same 7-60 s greens and fixed
   phase order as the agents, so its behaviour maps onto their two actions; a
   switch is credited to the decision before it, up to 5 s early.
2. ``DqfdTrainer.pretrain`` fits the Q-network to the demonstrations alone
   with the double-DQN TD loss plus a large-margin loss: the teacher's action
   must score at least ``margin`` above the other action. The margin is only
   applied in green phases, where the action is a real choice.
3. Training then continues as normal DQN, starting at a low epsilon so that
   random actions do not erase the copied behaviour. The demonstrations stay
   in their own buffer and make up ``demo_fraction`` of every minibatch, with
   the margin loss on that part.

Simplifications against the paper: one-step returns only (no n-step term),
uniform instead of prioritised replay, and no extra L2 penalty.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn

from src.environment.actions import TrafficAction
from src.environment.gym_wrapper import _CorridorRunner
from src.environment.multi_agent_environment import MultiAgentTrafficEnvironment
from src.evaluation.collector import MetricsCollector
from src.training.deep_marl_dqn import DqnConfig, DqnTrainer, ReplayBuffer

CONTROLLER_NAME = "marl_deep_dqfd"


@dataclass(frozen=True, slots=True)
class DqfdConfig(DqnConfig):
    """DQN settings plus the demonstration settings."""

    demonstrations_path: Path | None = None
    pretrain_steps: int = 30_000
    """Gradient steps on the demonstrations alone before the first episode."""
    margin: float = 0.8
    """How far the teacher's action must score above the other one (paper: 0.8)."""
    margin_weight: float = 1.0
    demo_fraction: float = 0.25
    """Share of every training minibatch drawn from the demonstrations."""
    epsilon_start: float = 0.1

    def __post_init__(self) -> None:
        DqnConfig.__post_init__(self)
        if self.pretrain_steps < 0:
            raise ValueError("pretrain_steps must be zero or greater.")
        if self.margin < 0 or self.margin_weight < 0:
            raise ValueError("margin and margin_weight must be zero or greater.")
        if not 0.0 <= self.demo_fraction < 1.0:
            raise ValueError("demo_fraction must be in [0, 1).")


def record_actuated_demonstrations(
    trainer: DqnTrainer,
    episodes: int,
    first_sumo_seed: int,
    environment_factory: Any | None = None,
) -> dict[str, np.ndarray]:
    """Run actuated control for ``episodes`` and return its transitions.

    Arrays are per episode, shaped (steps, agents, ...) like a training
    rollout, so rewards can go through the trainer's return scaler one episode
    at a time. ``wait`` holds each episode's mean waiting time, to check that
    the recording really is actuated control.
    """
    agents = trainer.config.agent_ids
    obs, actions, rewards, next_obs, expert, lengths, waits = [], [], [], [], [], [], []
    for episode in range(episodes):
        collector: list[MetricsCollector] = []

        def factory(resolved, sink=collector):
            def on_raw_step(traci_connection: Any) -> None:
                if sink:
                    sink[0].record_step(traci_connection)

            return MultiAgentTrafficEnvironment(resolved, on_raw_step=on_raw_step)

        runner = _CorridorRunner(
            trainer._environment_config(),
            environment_factory=environment_factory or factory,
            normalization=None,
            space_specs=trainer._space_specs,
        )
        try:
            current = runner.start(first_sumo_seed + episode)
            environment = runner.environment
            measured = environment_factory is None
            if measured:
                collector.append(
                    MetricsCollector(
                        controller="imported_actuated",
                        scenario=trainer.config.scenario,
                        seed=trainer.config.seed,
                        monitored_lanes=sorted(
                            {
                                lane
                                for agent_id in agents
                                for lane in environment.traffic_signals[agent_id].incoming_lane_ids
                            }
                        ),
                    )
                )
            batch = trainer._stack(runner.vectors(current))
            steps = 0
            while True:
                result = environment.step(None)
                following = result.observations
                next_batch = trainer._stack(runner.vectors(following))
                green = [current[a].is_green_phase for a in agents]
                switched = [
                    green[i] and following[a].current_phase_index != current[a].current_phase_index
                    for i, a in enumerate(agents)
                ]
                obs.append(batch)
                next_obs.append(next_batch)
                actions.append(
                    np.where(switched, TrafficAction.NEXT_GREEN.value, TrafficAction.KEEP.value)
                )
                expert.append(np.array(green, dtype=np.float32))
                rewards.append(np.array([result.rewards[a] for a in agents], dtype=np.float32))
                steps += 1
                current, batch = following, next_batch
                if result.terminated or result.truncated:
                    break
            lengths.append(steps)
            if measured:
                seconds = float(result.info["simulation_time"])
                waits.append(collector[0].finalize(simulation_seconds=seconds).average_waiting_time)
            else:
                waits.append(float("nan"))
        finally:
            runner.close()
    return {
        "obs": np.stack(obs),
        "actions": np.stack(actions).astype(np.int64),
        "rewards": np.stack(rewards),
        "next_obs": np.stack(next_obs),
        "expert": np.stack(expert),
        "lengths": np.array(lengths, dtype=np.int64),
        "wait": np.array(waits, dtype=np.float64),
    }


class DqfdTrainer(DqnTrainer):
    """Shared DQN that first learns from actuated demonstrations."""

    controller_name = CONTROLLER_NAME
    hyperparameters = (
        *DqnTrainer.hyperparameters,
        "pretrain_steps",
        "margin",
        "margin_weight",
        "demo_fraction",
    )

    def __init__(self, config: DqfdConfig, **hooks) -> None:
        super().__init__(config, **hooks)
        self.demo_buffer: ReplayBuffer | None = None
        self.demo_expert: np.ndarray | None = None

    def load_demonstrations(self, demonstrations: dict[str, np.ndarray]) -> None:
        """Fill the demonstration buffer; rewards go through the return scaler per episode."""
        obs = demonstrations["obs"]
        if obs.shape[-1] != self.input_size:
            raise ValueError(
                f"Demonstrations have {obs.shape[-1]} input features, the network expects "
                f"{self.input_size}; record them with the same observation settings."
            )
        size = obs.shape[0] * obs.shape[1]
        rewards = np.empty_like(demonstrations["rewards"])
        start = 0
        for length in demonstrations["lengths"]:
            rewards[start : start + length] = self.reward_scaler.scale(
                demonstrations["rewards"][start : start + length]
            )
            start += length
        self.demo_buffer = ReplayBuffer(size, self.input_size)
        self.demo_buffer.add(
            obs.reshape(size, -1),
            demonstrations["actions"].reshape(-1),
            rewards.reshape(-1),
            demonstrations["next_obs"].reshape(size, -1),
            np.zeros(size, dtype=np.float32),
        )
        self.demo_expert = demonstrations["expert"].reshape(-1).astype(np.float32)

    def _sample_demos(self, count: int) -> dict[str, torch.Tensor]:
        index = self.rng.integers(0, self.demo_buffer.size, size=count)
        buffer = self.demo_buffer
        return {
            "obs": torch.from_numpy(buffer.obs[index]),
            "actions": torch.from_numpy(buffer.actions[index]),
            "rewards": torch.from_numpy(buffer.rewards[index]),
            "next_obs": torch.from_numpy(buffer.next_obs[index]),
            "dones": torch.from_numpy(buffer.dones[index]),
            "expert": torch.from_numpy(self.demo_expert[index]),
        }

    def _gradient_step(self, batch: dict[str, torch.Tensor]) -> tuple[float, float, float]:
        """One double-DQN step with the margin loss on the teacher's samples."""
        cfg = self.config
        q_values, _ = self.network(batch["obs"])
        chosen = q_values.gather(1, batch["actions"][:, None]).squeeze(1)
        with torch.no_grad():
            next_actions = self.network(batch["next_obs"])[0].argmax(dim=-1, keepdim=True)
            next_q = self.target_network(batch["next_obs"])[0].gather(1, next_actions).squeeze(1)
            target = batch["rewards"] + cfg.gamma * (1.0 - batch["dones"]) * next_q
        td_loss = nn.functional.smooth_l1_loss(chosen, target)
        margins = cfg.margin * (
            1.0 - nn.functional.one_hot(batch["actions"], q_values.shape[-1]).float()
        )
        violation = (q_values + margins).max(dim=-1).values - chosen
        expert = batch["expert"]
        margin_loss = (violation * expert).sum() / expert.sum().clamp(min=1.0)
        loss = td_loss + cfg.margin_weight * margin_loss
        self.optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.network.parameters(), cfg.max_grad_norm)
        self.optimizer.step()
        self.gradient_step_count += 1
        if self.gradient_step_count % cfg.target_update_steps == 0:
            self.target_network.load_state_dict(self.network.state_dict())
        return td_loss.item(), margin_loss.item(), chosen.mean().item()

    def pretrain(self) -> tuple[float, float, float]:
        """Fit the network to the demonstrations alone; returns mean td, margin, q."""
        if self.demo_buffer is None:
            raise RuntimeError("load_demonstrations() must be called before pretrain().")
        window: list[tuple[float, float, float]] = []
        means = (0.0, 0.0, 0.0)
        for step in range(1, self.config.pretrain_steps + 1):
            window.append(self._gradient_step(self._sample_demos(self.config.minibatch_size)))
            if step % 5000 == 0 or step == self.config.pretrain_steps:
                means = tuple(float(v) for v in np.mean(window, axis=0))
                print(
                    f"Pretrain step {step}: td_loss={means[0]:.4f} "
                    f"margin_loss={means[1]:.4f} mean_q={means[2]:.4f}",
                    flush=True,
                )
                window.clear()
        return means

    def accuracy(self) -> float:
        """Share of the teacher's green-phase decisions the greedy network repeats."""
        buffer = self.demo_buffer
        with torch.no_grad():
            q_values, _ = self.network(torch.from_numpy(buffer.obs[: buffer.size]))
        agree = (q_values.argmax(dim=-1).numpy() == buffer.actions[: buffer.size]).astype(np.float32)
        expert = self.demo_expert[: buffer.size]
        return float((agree * expert).sum() / max(expert.sum(), 1.0))

    def _update(self, rollout: dict[str, np.ndarray]) -> tuple[float, float, float]:
        if self.demo_buffer is None:
            return super()._update(rollout)
        cfg = self.config
        obs = rollout["obs"]
        next_obs = np.concatenate([obs[1:], rollout["last_batch"][None]], axis=0)
        dones = np.zeros(obs.shape[:2], dtype=np.float32)
        dones[-1] = float(bool(rollout["terminated"]))
        self.buffer.add(
            obs.reshape(-1, obs.shape[-1]),
            rollout["actions"].reshape(-1),
            rollout["rewards"].reshape(-1),
            next_obs.reshape(-1, obs.shape[-1]),
            dones.reshape(-1),
        )
        demo_count = round(cfg.minibatch_size * cfg.demo_fraction)
        losses, q_means = [], []
        for _ in range(cfg.gradient_steps):
            online = self.buffer.sample(cfg.minibatch_size - demo_count, self.rng)
            online["expert"] = torch.zeros(cfg.minibatch_size - demo_count)
            demos = self._sample_demos(demo_count)
            batch = {key: torch.cat([online[key], demos[key]]) for key in online}
            td, _margin, q = self._gradient_step(batch)
            losses.append(td)
            q_means.append(q)
        return float(np.mean(losses)), float(np.mean(q_means)), self.epsilon(self.completed_episodes + 1)


__all__ = [
    "CONTROLLER_NAME",
    "DqfdConfig",
    "DqfdTrainer",
    "record_actuated_demonstrations",
]
