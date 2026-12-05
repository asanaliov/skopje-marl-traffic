# Adaptive Traffic Lights in Skopje with Multi-Agent RL

Eight traffic lights on one Skopje corridor are controlled by reinforcement-learning agents in SUMO and compared
with fixed-time, Webster, actuated and max-pressure control. The learned controllers are a shared PPO, PPO with
self-attention across the junctions, and a shared Double DQN; tabular Q-learning variants were compared earlier on
the original network.

**Highlights** (default DQN, held-out demand seeds 45–47, which were never used for training or tuning):

- **Up to 53% less waiting than fixed-time control.** The DQN beats a fixed 30 s plan in every scenario
  (33–53%) and a Webster plan in every scenario (7–24%).
- **Beats SUMO's actuated control on low demand** (4.79 vs 5.28 s), stays within 3% of it on medium (7.61 vs
  7.42 s), and does not gridlock on high (1–7 vehicles left).
- **Matches actuated control on high demand** when DQN learns to correct it instead of replacing it (11.70 vs
  11.79 s). See [Closing the gap](#closing-the-gap-to-actuated-control-high-demand).
- **A strict, fair comparison.** Every learner gets the same budget and tuning protocol, and the baselines include
  actuated control and max pressure.
- **Every failure traced to its cause:** a jam at one junction (A26), caused by a queue longer than the agents'
  150 m view. Tuning DQN removed it.
- **Honest about the limits.** Max pressure, a fixed rule with the agents' view, is the best controller on low and
  medium demand. Actuated control stays ahead under heavy load. Several further ideas did not beat it, including
  PN_D3QN (2024).

## Results (real_signals)

Final network (`SKOPJE_NETWORK=real_signals`). Learned controllers train for 300 episodes on demand seed 42 and are
evaluated on seeds 42, 43 and 44. Values are the mean ± standard deviation over the three seeds (the spread comes
from the demand, not from training); two values mean two training runs with different torch seeds. Low and peak
were trained once per setting.

![Mean waiting time of every controller at each demand level](docs/results_real_signals.svg)

![Mean waiting time of the learned controllers at each demand level](docs/results_rl_controllers.svg)

<details>
<summary>The numbers behind the chart</summary>

| Controller | Low wait (s) | Medium wait (s) | High wait (s) | High: vehicles left | Peak wait (s) | Peak: vehicles left |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `static_fixed_time` | 10.60 ±0.03 | 14.49 ±0.16 | 19.04 ±0.45 | 4–20 | 21.82 ±1.81 | 206–315 |
| `webster_fixed_time` | 6.20 ±0.25 | 8.78 ±0.08 | 14.01 ±0.29 | 17–43 | 17.27 ±3.86 | 131–700 |
| `imported_actuated` | 5.68 ±0.20 | 7.44 ±0.25 | **12.32** ±0.23 | 0–2 | **11.91** ±0.28 | 5–13 |
| `max_pressure` | **4.73** ±0.32 | **6.94** ±0.34 | 14.05 ±1.34 | 47–218 | 13.45 ±0.37 | 64–112 |
| `marl_deep_ppo` | 5.42 ±0.05 | 8.10 ±0.18 / 7.95 ±0.08 | 15.95 ±0.58 | 165–174 | 19.74 ±1.02 | 388–463 |
| `marl_attention_ppo` | 5.70 ±0.07 | 8.66 ±0.03 / 8.74 ±0.18 | 16.53 ±0.72 | 98–103 | 16.50 ±0.80 | 198–299 |
| `marl_deep_dqn`, SB3 default settings | – | 8.23 ±0.49 / 8.52 ±0.16 | 16.34 ±0.20 | 153–159 | – | – |
| `marl_deep_dqn`, lr 3e-4 + 1680 steps | 5.20 ±0.25 | 7.78 ±0.21 / 7.80 ±0.22 | 13.46 ±0.27 | 1–7 | 14.30 ±1.46 | 135–229 |
| `marl_deep_dqn`, lr 1e-3 + 3360 steps (current defaults) | 4.78 ±0.22 | 7.35 ±0.33 | 12.84 ±0.41 | 0–2 | 13.76 ±1.66 | 49–211 |

</details>

- RL beats fixed-time control: the default DQN is 49% better than static and 16% better than Webster on medium.
- Against actuated control the default DQN wins on low (16% better), ties on medium (0.09 s, inside the 0.3 s
  run-to-run noise), and is 4% behind on high and 16% behind on peak. Plain PPO also beats actuated on low.
- The spread across seeds is often as large as the gap between controllers. On peak, actuated stays within
  ±0.28 s while every learned controller varies by ±0.8–1.7 s.
- On peak, the seed-42 Webster plan gridlocks on seed 43 (21.67 s, 700 vehicles left) but not on 42 and 44
  (14.49 s, 15.64 s): the known weakness of a fixed plan under different demand.
- Self-attention does not help in light traffic: on medium it is about 0.7 s worse than the same PPO without
  attention, in both training runs. Under heavy load it leaves fewer vehicles behind: 98–103 instead of 165–174 on
  high, and 198–299 instead of 388–463 on peak.
- On high, both PPOs jam at A26 (Kuzman): a queue grows past the 150 m the agent observes, so neither its
  observation nor its reward sees it. Both tuned DQNs, with the same observation, serve that approach and leave 0–7 vehicles.
- 500 episodes instead of 300 did not help (attention PPO on high: 16.75 s).
- Max pressure, a fixed rule with no training, is the best controller on low and medium (0.4 s ahead of the DQN on
  medium) but jams on high and peak; on high it is A26 again, like PPO. With the same 150 m view it cannot see the
  end of the A26 queue; see [Max pressure](#max-pressure).

**Metric.** "Wait" is the mean over all vehicles of SUMO's accumulated waiting time, counted over a 100 s window
(SUMO's `--waiting-time-memory` default). Stuck vehicles count at most 100 s each, so vehicles still in the network
at the end (3600 s of demand plus 600 s without new vehicles) are reported next to it.

Raw rows: `results/real_signals/experiments.csv`, `torchseed1.csv` (second training runs), `test_ep500.csv`,
`tuning/` (PPO tuning) and `tuning_dqn/` (DQN tuning and the tuned DQNs; `*_lr3e-4_grad1680.csv` and
`*_lr1e-3_grad3360.csv` per scenario).

### Held-out seeds 45–47

Seeds 42–44 were also used to choose the settings, so this is the clean test: the same seed-42 checkpoints and the
baselines, evaluated on demand seeds 45, 46 and 47, which were never used for training or tuning. Mean wait (s) over
the three seeds, with the range of vehicles left at the end in brackets.

| Controller | Low | Medium | High | Peak |
| --- | ---: | ---: | ---: | ---: |
| `static_fixed_time` | 10.13 (0–1) | 14.36 (1–5) | 18.83 (4–52) | 19.77 (129–205) |
| `webster_fixed_time` | 6.17 (0–1) | 8.55 (1–2) | 13.56 (9–18) | 16.28 (136–290) |
| `imported_actuated` | 5.28 (0–1) | 7.42 (0–2) | **11.79** (1–3) | **11.62** (1–9) |
| `max_pressure` | **4.69** (0–1) | **6.99** (0–2) | 12.71 (11–82) | 12.59 (5–28) |
| `marl_deep_ppo` | 5.20 (0–1) | 8.26 (1–2) | 15.70 (146–180) | 19.61 (381–458) |
| `marl_attention_ppo` | 5.70 (0–1) | 8.96 (1–2) | 15.50 (72–73) | 16.78 (225–289) |
| `marl_deep_dqn`, tuned (lr 3e-4, 1680 steps) | 4.96 (0–1) | 7.56 (0–2) | 12.76 (0–2) | 12.43 (49–120) |
| `marl_deep_dqn`, lr 1e-3, 3360 steps | 4.79 (0–1) | 7.61 (0–2) | 12.65 (1–7) | 12.34 (14–73) |

- The ranking from seeds 42–44 holds, so tuning on those seeds did not overfit them. DQN beats actuated on low
  (9% with lr 1e-3) and is close behind on medium, high and peak (3%, 7% and 6%). PPO and attention PPO still jam on peak.
- Seeds 45–47 are slightly easier for most controllers (e.g. actuated high 11.79 vs 12.32, peak 11.62 vs 11.91),
  so compare controllers within one seed set, not across sets.
- Max pressure is again the best on low and medium, and behind the DQN and actuated on high and peak.

Raw rows: `results/real_signals/seeds_45_47/seeds_45_47.csv` (max pressure, all seeds:
`results/real_signals/max_pressure.csv`); `run_eval.py` in the same folder reruns them (demand for seeds 45–47 is generated as described under Running). The medium/high rows of PPO,
attention PPO and the lr 3e-4 DQN were evaluated on the first machine from the same seed-42 checkpoints
(`deep_marl_local_*`, `deep_marl_attention_local_*`, `tuning_dqn/lr3e-4_grad1680.pt`, `tuning_dqn/high_lr3e-4_grad1680.pt`).

### Closing the gap to actuated control (high demand)

After tuning, DQN was still behind actuated control on high demand. Each attempt below starts from the default DQN
(lr 1e-3, 3360 steps), changes one thing, and trains for 300 episodes on seed 42. "Selected" is the snapshot with the
best result on seed 43 (snapshots at episodes 25–250 and the final one), evaluated on 45–47.

Mean wait in seconds, with the range of vehicles left in brackets:

| Attempt | Flags | Seeds 42–44 | Seeds 45–47 |
| --- | --- | ---: | ---: |
| `imported_actuated` | – | **12.32** (0–2) | 11.79 (1–3) |
| DQN (default) | – | 12.84 (0–2) | 12.65 (1–7) |
| 300 m view, caps scaled | `--approach-range 300` | 13.05 (0–4) | 12.60 (2–7) |
| DQfD: pre-trained on 10 actuated episodes | `run_dqfd.py` | 12.90 (0–2) | 12.48 (1–2) |
| random forest copy of actuated (no RL) | `run_forest.py` | 12.86 (0–2) | 12.39 (1–2) |
| PN_D3QN | `--dueling --noisy --prioritized` | 13.10 (0–3) | 12.80 (1–2) |
| PN_D3QN without noisy layers, selected ep. 250 | `--dueling --prioritized` | 13.29 (0–2) | 12.39 (1–1) |
| DQN on top of actuated | `--actuated-base` | 12.76 (0–2) | 12.09 (0–3) |
| the same, selected ep. 150 | `--actuated-base` | – | **11.70** (1–2) |
| with a third HOLD action | `--actuated-base --actuated-hold` | 12.80 (0–2) | 12.14 (1–2) |
| PN_D3QN on top of actuated | `--actuated-base --dueling --noisy --prioritized` | 12.68 (0–2) | 12.13 (0–2) |

![Mean waiting time of every attempt on high demand, seeds 45–47](docs/closing_the_gap.svg)

- **Seeing more** did not help. That covers the 300 m view above, and exit-lane counts in the observation
  (`--exit-lanes`) on medium (7.46 vs 7.61 s).
- **Deciding every 2 s** instead of 5 s (`--decision-interval 2 --gamma 0.996`, with gradient steps, target updates and buffer scaled by 2.5, so the
  horizon and updates per decision stay the same) was much
  worse: 17.20 s on seed 42 after 100 episodes, so the run was stopped. The Q-values of the two actions became
  almost equal, a known weakness of Q-learning at small time steps.
- **Copying actuated control** agreed with it on 92–93% of decisions. The copies still ended about 0.5 s behind it,
  and RL did not improve on them. On seed 42, the agents' own reward also ranks actuated control first
  (−57.3k vs −63.1k for DQN). So DQN is not optimising a different goal; it just does not find the better policy.
- **PN_D3QN** (Cai & Wei, *Sci. Rep.* 14:14116, 2024) adds a dueling head, noisy-net exploration and prioritized
  replay, each implemented as in its original paper and not tuned further. It learned more slowly than DQN and ended
  level with it. In short runs, removing the noisy layers was the only change that made it learn faster, and the
  full run without them was the best attempt at replacing actuated control. It was still 0.6 s behind.
- **On top of actuated**: actuated control keeps running every second, and every 5 s each agent either leaves it
  alone or ends the green early. The agent learned to act mainly at A19 and A20. The selected snapshot ties with
  actuated control: better on seed 47, worse on 45 and 46. Its snapshots on seed 42 ranged from 12.28 to 13.89 s.

Code: PRs #95–#103. Raw rows: `results/real_signals/{approach_range,exit_lanes,interval,dqfd,forest,hybrid,pn_d3qn,ckpt_select}/`;
held-out seeds 45–47 for every training run, including the second medium runs: `results/real_signals/fresh_seeds/`.

### Max pressure

Max pressure (Varaiya, 2013) is the standard non-learning opponent for RL signal control. Every 5 s each light
computes a pressure for each of its green phases: for every incoming lane the phase serves, the vehicles on that
lane (up to 150 m upstream) minus the mean number of vehicles on the lanes it leads into, summed over the lanes. If
another green phase has more pressure than the current one, the light asks for `NEXT_GREEN`, otherwise `KEEP`. It
uses the agents' observation, actions and safety layer (7 s minimum, 60 s maximum green, original phase order), so
only the decision rule differs from PPO and DQN. Because the phase order is fixed, it reaches the busiest phase by
stepping through the cycle. Code: `src/baselines/max_pressure.py`.

Variants tried on seeds 42–44 (mean wait in s):

| Variant | Medium | High |
| --- | ---: | ---: |
| count only stopped vehicles (7 s minimum green) | 8.58 | 14.94 |
| stopped vehicles, 10 / 15 / 20 / 25 s minimum green (medium only) | 10.25 / 10.85 / 12.17 / 13.09 | – |
| move on only if the *next* green phase has more pressure (stopped vehicles) | 10.62 | – |
| **count all vehicles (as PressLight and CityFlow do; chosen)** | **6.94** | 14.05 |
| all vehicles, exit lanes counted up to 150 m downstream | 7.16 | 13.74 |
| all vehicles, 300 m view instead of 150 m (not comparable with the agents) | 7.59 | 13.42 |

- With a 7 s minimum green it switches often (180–300 phase changes per hour per light on medium); longer minimum
  greens were worse, because the fixed order makes it give every phase on the way to the busiest one a full minimum green.
- On high it jams at A26 like PPO (92 vehicles queued within 150 m of A26 at the end of demand on seed 44; A9 and A18 then fill
  up): the queue grows past 150 m, so the extra vehicles add no pressure, and A26's last phase serves a single lane
  against phases with two or three. With a 300 m view, 11–29 vehicles are
  left on high instead of 47–218. The tuned DQN clears A26 with the same 150 m view.

## How the settings were chosen

Change one setting at a time from the current best, train on seed 42, evaluate on seeds 42–44; tune on medium,
then confirm on high. Promising changes get a second training run, because two runs of the same settings can differ
by up to 0.3 s. Tuning and evaluation used the same seeds, so the final check is on held-out seeds 45–47 (table above).

**PPO** (tuned on attention PPO, 150 episodes per run; plain PPO shares the defaults). Runs a–p were on the network
before #78 (the Kuzman fix), F on the fixed one.

| Run | Change from the previous best | Medium (s) | Kept? |
| --- | --- | ---: | --- |
| a | linear learning-rate decay | 8.64 | yes |
| b | + 10 instead of 4 update epochs | 8.48 | yes |
| c | decide every 2 s instead of 5 s | 9.05 | no |
| e | neighbor-aware reward | 8.99 | no |
| h | count vehicles up to 150 m before the stop line | 9.04 | not alone |
| j | 150 m + minimum green 7 s instead of 10 s | 8.11 | yes |
| p | pressure instead of local reward | 8.06 | no (same as j) |
| F | j on the fixed network | 8.04 | final |

**DQN** (300 episodes per run, starting from Stable-Baselines3 values). An episode gives 6,720 decisions; they go
into a replay buffer of the last 200,000, and after each episode the network takes gradient steps on random batches of 256.

| Change | Concretely | Medium (s) |
| --- | --- | ---: |
| none (SB3 default) | lr 1e-4, 840 gradient steps per episode | 8.23 / 8.52 |
| bigger learning rate | lr 3e-4 | 8.12 |
| more gradient steps | 1680 per episode | 8.12 |
| smaller replay buffer | 50,000 | 8.31 |
| slower target network | synced every 5000 steps | 8.39 |
| less exploration | random actions in the first 10% of episodes | 8.56 |
| lr 3e-4 + 1680 steps | both | 7.78 / 7.80 |
| lr 1e-3 + 1680 steps | even bigger learning rate | 7.50 (one run) |
| lr 3e-4 + 3360 steps | 4x the default steps | 7.49 (one run) |
| bigger network | 2x256 | 7.84 |
| **lr 1e-3 + 3360 steps** | both raised again (current defaults) | **7.35** (one run) |

No single change beat the run-to-run noise; the combination did, in both runs, and the same settings removed the
A26 jam on high. Raising both again (lr 1e-3, 3360 steps) beat lr 3e-4 + 1680 on all four scenarios, so it is the
default. Learning more from each sample helped; buffer size, target speed and network size did not.

## Controllers

| Label | What it is |
| --- | --- |
| `static_fixed_time` | fixed 30 s greens, original phase order |
| `webster_fixed_time` | fixed plans optimised with Webster's method (`real_signals` only) |
| `imported_actuated` | SUMO actuated programs: extend green while detectors see traffic, 7–60 s |
| `max_pressure` | moves on when another green phase has more pressure (vehicles waiting − vehicles on the exit lanes); same view and actions as the agents |
| `marl_deep_ppo` | one PPO network shared by all 8 agents; local observation and reward |
| `marl_attention_ppo` | the same, plus one self-attention layer across the junctions (needs all 8 observations at run time) |
| `marl_deep_dqn` | shared Double DQN with replay buffer and target network; same observation, reward and network size |
| `independent_rl`, `multi_agent_*`, `marl_neighbor_reward`, `marl_global_reward` | tabular Q-learning variants (original network) |

Agents choose `KEEP` or `NEXT_GREEN` every 5 s; a safety layer enforces minimum/maximum green and yellow.
Observations per incoming lane (up to 150 m upstream): queue, vehicle count, mean waiting time, mean speed, plus the
current phase. Local reward: −(queue) − 0.1 × (lane waiting time).

## Setup

Python 3.11. **Linux** (SUMO comes from the `eclipse-sumo` pip package):

```bash
python3.11 -m venv .venv && source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu   # optional: CPU-only torch
pip install -r requirements.txt -r requirements-dev.txt eclipse-sumo==1.27.1
export SUMO_HOME="$(python -c 'import sumo; print(sumo.SUMO_HOME)')"   # add this line to .venv/bin/activate
python scripts/setup/check_setup.py
```

**Windows:** install [SUMO](https://sumo.dlr.de/docs/Downloads.php), set `SUMO_HOME`, add its `bin` to `PATH`, then
`pip install -r requirements.txt -r requirements-dev.txt` and `python scripts/setup/check_setup.py`.

## Running

Set these first (PowerShell: `$env:NAME="value"`):

```bash
export SKOPJE_NETWORK=real_signals                 # final network; default is the original one
export SKOPJE_LIBSUMO=1                            # SUMO in-process: ~2.5x faster, identical results, no GUI
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1         # one torch thread: ~3x faster for these small networks
```

Baselines (no training):

```bash
python scripts/experiments/run_static_fixed_time_suite.py --scenarios medium high --seeds 42 43 44
python scripts/experiments/run_imported_actuated_suite.py --scenarios medium high --seed 42
python scripts/experiments/run_imported_actuated_experiment.py --scenario medium --seed 42 --webster
python scripts/experiments/run_max_pressure.py --scenario medium --seed 42 --results-path results/real_signals/max_pressure.csv
```

Learned controllers: the same pattern for `run_deep_marl.py` (PPO), `run_attention_ppo.py` and `run_dqn.py`:

```bash
python scripts/experiments/run_dqn.py train    --scenario medium --seed 42
python scripts/experiments/run_dqn.py evaluate --scenario medium --seed 42
python scripts/experiments/run_dqn.py evaluate --scenario medium --seed 43 --allow-cross-seed \
    --checkpoint checkpoints/real_signals/deep_marl_dqn_local_medium_seed42.pt
```

Each evaluation appends one row to `results/real_signals/experiments.csv` (or `results/experiments.csv` on the
original network). Checkpoints refuse to load if the network, scenario, agents or settings don't match. `--resume`
continues an interrupted run (keep `--episodes` unchanged; DQN restarts with an empty replay buffer).

Seed 42 demand ships with the repo. For other seeds run `generate_traffic_demand.py --scenario <s> --seed <n>`
(without `SKOPJE_NETWORK`), then `scripts/setup/make_real_signals_configs.py`.

Results and analysis:

```bash
python scripts/analysis/summarize_experiments.py --results results/real_signals/experiments.csv
python scripts/analysis/experiment_matrix.py results/real_signals          # which runs are done or missing
python scripts/analysis/merge_results.py other_machine.csv                 # merge rows from another machine
python scripts/sumo_visualization/watch_trained_controller.py --controller deep-marl --scenario medium   # GUI replay
python -m pytest                                                           # tests
```

Every script is described in [scripts.md](scripts.md) (`./helpme` or `.\helpme.bat` lists them).

## Networks

| Variant | Agents | Use |
| --- | --- | --- |
| `original` (default) | A9, A18, A19, A20, A24, A25, A26, A29 | earlier results, kept for the record |
| `real_signals` | the same, with A21 instead of A29 | final results |

`real_signals` recodes the signals to real Skopje behaviour after a site check (including A19), joins the stub
junctions at Kuzman (A26) into one signalised junction, gives actuated control and the agents the same 7 s minimum
green, and adds two heavier scenarios: `peak` (4,600 vehicles, 50% choose the fastest route when they depart) and
`stress` (5,400). A network change changes what agents observe, so retrain after any network change.

| Scenario | Vehicles / hour | Rerouting |
| --- | ---: | ---: |
| low / medium / high | 900 / 1,800 / 3,000 | none |
| peak / stress | 4,600 / 5,400 | 50% |

## Original network results (for the record)

Mean waiting time (s), seeds 42–44, before `real_signals`:

| Controller | Low | Medium | High |
| --- | ---: | ---: | ---: |
| `static_fixed_time` | 7.65 | 10.33 | 15.17 |
| `imported_actuated` | 4.31 | 6.01 | 10.44 |
| `independent_rl` | 4.46 | 6.89 | 11.44 |
| `multi_agent_independent_rl` | 5.53 | 7.68 | 13.60 |
| `multi_agent_spatial_rl` | 5.84 | 7.24 | 14.01 |
| `marl_neighbor_reward` | 5.27 | 8.00 | 17.25 |
| `marl_global_reward` | 5.91 | 7.57 | 14.31 |
| `marl_deep_ppo` | 5.28 | 7.42 | 12.68 |

Actuated was best in every scenario; deep PPO beat the independent tabular multi-agent controller in all three. Source: `results/experiments.csv`.

## Project layout

```
src/            agents, baselines, demand, environment (SUMO + Gym/PettingZoo wrappers), evaluation, training
scripts/        experiments, analysis, demand, setup, network and environment inspection, visualization
sumo/skopje/    network, demand, configs and design notes (documentation/)
results/        result CSVs; checkpoints/ holds trained models
```

Design notes in `sumo/skopje/documentation/`: `selected_corridor.md`, `traffic_demand.md`,
`traffic_agent_interface.md`, `real_signals_network.md`, and one file per baseline.

**Status.**
- Done: baselines (including max pressure), tabular and deep MARL, PPO and DQN tuning, `real_signals`, low, medium,
  high and peak results, the held-out evaluation on seeds 45–47, and the high-demand gap experiments.
- Not done: demand calibrated to measured counts, and training on many demand seeds.
