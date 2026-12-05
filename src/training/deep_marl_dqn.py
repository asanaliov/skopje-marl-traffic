"""Parameter-shared DQN for the corridor junctions.

The value-based counterpart of ``marl_deep_ppo``: the same observations, local
reward, padded input with a one-hot agent ID, episodes and 2x128 network, but
one Q-value head instead of policy and value heads. Each agent picks the action
with the highest Q-value (epsilon-greedy while training).

* Every agent step goes into one shared replay buffer, so a single update learns
  from all eight junctions and from older episodes.
* Double DQN: the online network picks the next action and a target network,
  copied every ``target_update_steps`` gradient steps, scores it.
* Epsilon falls linearly from ``epsilon_start`` to ``epsilon_end`` over the
  first ``exploration_fraction`` of the episodes, so a resume lands on the same
  value.
* The replay buffer is not saved in checkpoints, so a resumed run starts with
  an empty one. ``resume_warmup_episodes`` lets a resumed run only collect
  experience for that many episodes before training again, instead of fitting
  hard to a buffer holding a single episode.

Three optional extensions, all off by default (together they are PN_D3QN,
Cai and Wei 2024; each follows its original paper):

* ``dueling`` (Wang et al. 2016): Q(s, a) = V(s) + A(s, a) - mean_a A(s, a).
* ``noisy`` (Fortunato et al. 2018): factorised Gaussian noise on every linear
  layer replaces epsilon-greedy; greedy evaluation uses the mean weights.
* ``prioritized`` (Schaul et al. 2016): proportional prioritized replay with
  importance-sampling weights, beta rising linearly to 1 over the episodes.

Defaults are the tuned settings (Nov 2026, seeds 42-44): the SB3 values,
except learning rate 1e-3 and 3360 gradient steps per episode. Round 2 found
lr 3e-4 + 1680 steps; raising each further helped on medium, and the
combination beat lr 3e-4 + 1680 on low, medium, high and peak.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn

from src.training.deep_marl import DeepMarlConfig, DeepMarlTrainer

CONTROLLER_NAME = "marl_deep_dqn"


@dataclass(frozen=True, slots=True)
class DqnConfig(DeepMarlConfig):
    """Deep MARL settings with the tuned DQN defaults."""

    learning_rate: float = 1e-3
    max_grad_norm: float = 10.0
    minibatch_size: int = 256
    buffer_size: int = 200_000
    gradient_steps: int = 3360
    """Gradient steps after each episode, four per decision step."""
    target_update_steps: int = 1000
    epsilon_start: float = 1.0
    epsilon_end: float = 0.05
    exploration_fraction: float = 0.3
    resume_warmup_episodes: int = 0
    """After a resume, episodes that only refill the replay buffer (no updates)."""
    dueling: bool = False
    noisy: bool = False
    prioritized: bool = False
    priority_alpha: float = 0.6
    priority_beta_start: float = 0.4

    def __post_init__(self) -> None:
        # zero-argument super() fails in a dataclass with slots.
        DeepMarlConfig.__post_init__(self)
        for name in ("buffer_size", "gradient_steps", "target_update_steps"):
            if getattr(self, name) <= 0:
                raise ValueError(f"{name} must be greater than zero.")
        if not 0.0 <= self.epsilon_end <= self.epsilon_start <= 1.0:
            raise ValueError("Need 0 <= epsilon_end <= epsilon_start <= 1.")
        if not 0.0 < self.exploration_fraction <= 1.0:
            raise ValueError("exploration_fraction must be in (0, 1].")
        if self.resume_warmup_episodes < 0:
            raise ValueError("resume_warmup_episodes must be zero or greater.")
        if not 0.0 <= self.priority_alpha <= 1.0 or not 0.0 <= self.priority_beta_start <= 1.0:
            raise ValueError("priority_alpha and priority_beta_start must be in [0, 1].")


def _scaled_noise(size: int) -> torch.Tensor:
    noise = torch.randn(size)
    return noise.sign() * noise.abs().sqrt()


class NoisyLinear(nn.Module):
    """Linear layer with learned factorised Gaussian noise (Fortunato et al. 2018).

    Fresh noise is drawn on every forward pass in training mode; in eval mode
    the layer uses its mean weights, so greedy evaluation is deterministic.
    """

    def __init__(self, in_features: int, out_features: int, sigma0: float = 0.5) -> None:
        super().__init__()
        self.in_features, self.out_features = in_features, out_features
        bound = 1.0 / math.sqrt(in_features)
        self.weight_mu = nn.Parameter(torch.empty(out_features, in_features).uniform_(-bound, bound))
        self.bias_mu = nn.Parameter(torch.empty(out_features).uniform_(-bound, bound))
        sigma = sigma0 / math.sqrt(in_features)
        self.weight_sigma = nn.Parameter(torch.full((out_features, in_features), sigma))
        self.bias_sigma = nn.Parameter(torch.full((out_features,), sigma))

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        if not self.training:
            return nn.functional.linear(inputs, self.weight_mu, self.bias_mu)
        noise_in, noise_out = _scaled_noise(self.in_features), _scaled_noise(self.out_features)
        weight = self.weight_mu + self.weight_sigma * torch.outer(noise_out, noise_in)
        bias = self.bias_mu + self.bias_sigma * noise_out
        return nn.functional.linear(inputs, weight, bias)


class SharedQNetwork(nn.Module):
    """The ``marl_deep_ppo`` MLP body with one Q-value per action."""

    def __init__(
        self,
        input_size: int,
        hidden_size: int,
        action_count: int = 2,
        *,
        dueling: bool = False,
        noisy: bool = False,
    ):
        super().__init__()
        linear = NoisyLinear if noisy else nn.Linear
        self.body = nn.Sequential(
            linear(input_size, hidden_size),
            nn.Tanh(),
            linear(hidden_size, hidden_size),
            nn.Tanh(),
        )
        self.dueling = dueling
        if dueling:
            self.value_head = linear(hidden_size, 1)
            self.advantage_head = linear(hidden_size, action_count)
        else:
            self.q_head = linear(hidden_size, action_count)

    def forward(self, inputs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # the (scores, values) pair the shared trainer expects; greedy = argmax
        features = self.body(inputs)
        if self.dueling:
            advantages = self.advantage_head(features)
            q_values = self.value_head(features) + advantages - advantages.mean(dim=-1, keepdim=True)
        else:
            q_values = self.q_head(features)
        return q_values, q_values.max(dim=-1).values


class ReplayBuffer:
    """Fixed-size ring buffer of single-agent transitions."""

    def __init__(self, capacity: int, input_size: int) -> None:
        self.capacity = capacity
        self.obs = np.zeros((capacity, input_size), dtype=np.float32)
        self.next_obs = np.zeros((capacity, input_size), dtype=np.float32)
        self.actions = np.zeros(capacity, dtype=np.int64)
        self.rewards = np.zeros(capacity, dtype=np.float32)
        self.dones = np.zeros(capacity, dtype=np.float32)
        self.position = 0
        self.size = 0

    def add(self, obs, actions, rewards, next_obs, dones) -> None:
        for start in range(0, len(actions), self.capacity):
            end = min(start + self.capacity, len(actions))
            index = (self.position + np.arange(end - start)) % self.capacity
            self.obs[index] = obs[start:end]
            self.actions[index] = actions[start:end]
            self.rewards[index] = rewards[start:end]
            self.next_obs[index] = next_obs[start:end]
            self.dones[index] = dones[start:end]
            self.position = int((index[-1] + 1) % self.capacity)
            self.size = min(self.size + end - start, self.capacity)

    def sample(self, count: int, rng: np.random.Generator) -> dict[str, torch.Tensor]:
        return self._batch(rng.integers(0, self.size, size=count))

    def _batch(self, index: np.ndarray) -> dict[str, torch.Tensor]:
        return {
            "obs": torch.from_numpy(self.obs[index]),
            "actions": torch.from_numpy(self.actions[index]),
            "rewards": torch.from_numpy(self.rewards[index]),
            "next_obs": torch.from_numpy(self.next_obs[index]),
            "dones": torch.from_numpy(self.dones[index]),
        }


class PrioritizedReplayBuffer(ReplayBuffer):
    """Proportional prioritized replay (Schaul et al. 2016).

    Each transition is drawn with probability p_i / sum p, where p_i is
    (|TD error| + 1e-6) ** alpha; new transitions get the largest priority seen
    so far. Importance-sampling weights (N P(i)) ** -beta, divided by their
    batch maximum, correct the bias of the non-uniform draw.
    """

    def __init__(self, capacity: int, input_size: int, alpha: float) -> None:
        super().__init__(capacity, input_size)
        self.alpha = alpha
        self.priorities = np.zeros(capacity, dtype=np.float64)
        self.max_priority = 1.0

    def add(self, obs, actions, rewards, next_obs, dones) -> None:
        start = self.position
        super().add(obs, actions, rewards, next_obs, dones)
        index = (start + np.arange(min(len(actions), self.capacity))) % self.capacity
        self.priorities[index] = self.max_priority

    def sample(self, count: int, rng: np.random.Generator, beta: float = 1.0):
        cumulative = np.cumsum(self.priorities[: self.size])
        total = cumulative[-1]
        index = np.searchsorted(cumulative, rng.random(count) * total, side="right")
        index = np.minimum(index, self.size - 1)
        weights = (self.size * self.priorities[index] / total) ** -beta
        batch = self._batch(index)
        batch["weights"] = torch.from_numpy((weights / weights.max()).astype(np.float32))
        batch["index"] = index
        return batch

    def update_priorities(self, index: np.ndarray, td_errors: np.ndarray) -> None:
        priorities = (np.abs(td_errors) + 1e-6) ** self.alpha
        self.priorities[index] = priorities
        self.max_priority = max(self.max_priority, float(priorities.max()))


class DqnTrainer(DeepMarlTrainer):
    """Trains and evaluates the shared DQN on the corridor wrapper."""

    controller_name = CONTROLLER_NAME
    hyperparameters = (
        *DeepMarlTrainer.hyperparameters,
        "buffer_size",
        "gradient_steps",
        "target_update_steps",
        "epsilon_start",
        "epsilon_end",
        "exploration_fraction",
        "dueling",
        "noisy",
        "prioritized",
        "priority_alpha",
        "priority_beta_start",
    )
    evaluation_hyperparameters = (*DeepMarlTrainer.evaluation_hyperparameters, "dueling", "noisy")
    log_names = ("td_loss", "mean_q", "epsilon")

    def __init__(self, config: DqnConfig, **hooks) -> None:
        super().__init__(config, **hooks)
        self.target_network = self._build_network()
        self.target_network.load_state_dict(self.network.state_dict())
        if config.prioritized:
            self.buffer = PrioritizedReplayBuffer(
                config.buffer_size, self.input_size, config.priority_alpha
            )
        else:
            self.buffer = ReplayBuffer(config.buffer_size, self.input_size)
        self.gradient_step_count = 0
        self.warmup_episodes_left = 0

    def _build_network(self) -> nn.Module:
        cfg = self.config
        actions = 3 if cfg.actuated_hold else 2
        return SharedQNetwork(
            self.input_size, cfg.hidden_size, actions, dueling=cfg.dueling, noisy=cfg.noisy
        )

    def epsilon(self, episode: int) -> float:
        cfg = self.config
        if cfg.noisy:
            return 0.0
        progress = (episode - 1) / max(1.0, cfg.exploration_fraction * cfg.episodes)
        return max(cfg.epsilon_end, cfg.epsilon_start - progress * (cfg.epsilon_start - cfg.epsilon_end))

    def priority_beta(self, episode: int) -> float:
        cfg = self.config
        progress = min(1.0, (episode - 1) / max(1, cfg.episodes - 1))
        return cfg.priority_beta_start + progress * (1.0 - cfg.priority_beta_start)

    def _act(self, batch: np.ndarray, *, greedy: bool):
        # noisy layers explore in training mode and use their mean weights in eval mode
        self.network.train(not greedy)
        with torch.no_grad():
            q_values, best = self.network(torch.from_numpy(batch))
        actions = q_values.argmax(dim=-1).numpy()
        if not greedy:
            explore = self.rng.random(len(actions)) < self.epsilon(self.completed_episodes + 1)
            random_actions = self.rng.integers(0, q_values.shape[-1], size=len(actions))
            actions = np.where(explore, random_actions, actions)
        # PPO's log-probs and values are unused here
        zeros = np.zeros(len(actions), dtype=np.float32)
        return actions, zeros, best.numpy()

    def _update(self, rollout: dict[str, np.ndarray]) -> tuple[float, float, float]:
        cfg = self.config
        obs = rollout["obs"]  # (steps, agents, features)
        next_obs = np.concatenate([obs[1:], rollout["last_batch"][None]], axis=0)
        dones = np.zeros(obs.shape[:2], dtype=np.float32)
        # a time-limit stop is not a real end, so only termination stops bootstrapping
        dones[-1] = float(bool(rollout["terminated"]))
        self.buffer.add(
            obs.reshape(-1, obs.shape[-1]),
            rollout["actions"].reshape(-1),
            rollout["rewards"].reshape(-1),
            next_obs.reshape(-1, obs.shape[-1]),
            dones.reshape(-1),
        )
        if self.warmup_episodes_left > 0:
            self.warmup_episodes_left -= 1
            print(f"Resume warm-up: buffer {self.buffer.size} transitions, no update this episode")
            return 0.0, 0.0, self.epsilon(self.completed_episodes + 1)

        losses, q_means = [], []
        self.network.train()
        self.target_network.train()
        beta = self.priority_beta(self.completed_episodes + 1)
        for _ in range(cfg.gradient_steps):
            if cfg.prioritized:
                batch = self.buffer.sample(cfg.minibatch_size, self.rng, beta)
            else:
                batch = self.buffer.sample(cfg.minibatch_size, self.rng)
            q_values, _ = self.network(batch["obs"])
            chosen = q_values.gather(1, batch["actions"][:, None]).squeeze(1)
            with torch.no_grad():
                # double dqn: online net picks the action, target net scores it
                next_actions = self.network(batch["next_obs"])[0].argmax(dim=-1, keepdim=True)
                next_q = self.target_network(batch["next_obs"])[0].gather(1, next_actions).squeeze(1)
                target = batch["rewards"] + cfg.gamma * (1.0 - batch["dones"]) * next_q
            if cfg.prioritized:
                elementwise = nn.functional.smooth_l1_loss(chosen, target, reduction="none")
                loss = (batch["weights"] * elementwise).mean()
                self.buffer.update_priorities(
                    batch["index"], (chosen - target).detach().numpy()
                )
            else:
                loss = nn.functional.smooth_l1_loss(chosen, target)
            self.optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(self.network.parameters(), cfg.max_grad_norm)
            self.optimizer.step()
            self.gradient_step_count += 1
            if self.gradient_step_count % cfg.target_update_steps == 0:
                self.target_network.load_state_dict(self.network.state_dict())
            losses.append(loss.item())
            q_means.append(chosen.mean().item())
        return float(np.mean(losses)), float(np.mean(q_means)), self.epsilon(self.completed_episodes + 1)

    def load_checkpoint(self, path: Path | None = None, *, for_training: bool) -> Path:
        source = super().load_checkpoint(path, for_training=for_training)
        self.target_network.load_state_dict(self.network.state_dict())
        if for_training:
            self.warmup_episodes_left = self.config.resume_warmup_episodes
        return source
