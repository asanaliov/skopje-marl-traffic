"""Final held-out evaluation on demand seeds 45, 46 and 47 (never used for training or tuning).

- static, Webster and imported actuated baselines on low, medium, high and peak
- seed-42 checkpoints available on this machine: PPO, attention PPO and tuned DQN on low and peak,
  and the lr1e-3 + 3360-step DQN on all four scenarios

Each job writes its own CSV and log next to this script, so parallel runs never share a file.
"""
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent
ENV = dict(os.environ, SKOPJE_NETWORK="real_signals", SKOPJE_LIBSUMO="1",
           OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", PYTHONUNBUFFERED="1")
EXP = "scripts/experiments/"
CKPT = "checkpoints/real_signals/"
SEEDS = ("45", "46", "47")
LEARNED = {
    "ppo": ("run_deep_marl.py", CKPT + "deep_marl_local_{s}_seed42.pt", ("low", "peak")),
    "attention": ("run_attention_ppo.py", CKPT + "deep_marl_attention_local_{s}_seed42.pt", ("low", "peak")),
    "dqn": ("run_dqn.py", CKPT + "deep_marl_dqn_local_{s}_seed42.pt", ("low", "peak")),
    "dqn_lr1e-3_grad3360": ("run_dqn.py", CKPT + "improve/dqn_{s}_lr1e-3_grad3360.pt",
                            ("low", "medium", "high", "peak")),
}

jobs = []
for s in ("peak", "high", "medium", "low"):  # slowest first
    for n in SEEDS:
        jobs.append((f"static_fixed_{s}_{n}", [EXP + "run_static_fixed_time_suite.py", "--scenarios", s, "--seeds", n]))
        jobs.append((f"imported_actuated_{s}_{n}", [EXP + "run_imported_actuated_experiment.py", "--scenario", s, "--seed", n]))
        jobs.append((f"webster_{s}_{n}", [EXP + "run_imported_actuated_experiment.py", "--scenario", s, "--seed", n, "--webster"]))
        for name, (script, ckpt, scenarios) in LEARNED.items():
            if s in scenarios:
                jobs.append((f"{name}_{s}_{n}", [EXP + script, "evaluate", "--scenario", s, "--seed", n,
                                                 "--allow-cross-seed", "--checkpoint", ckpt.format(s=s)]))


def run(job):
    name, args = job
    csv = OUT / f"{name}.csv"
    if csv.exists():
        print(f"{name}: skip (exists)", flush=True)
        return 0
    flag = "--results-path" if "evaluate" in args else "--output"
    with open(OUT / f"{name}.log", "w", encoding="utf-8") as log:
        code = subprocess.call([sys.executable, *args, flag, str(csv)], cwd=ROOT, env=ENV,
                               stdout=log, stderr=subprocess.STDOUT)
    print(f"{name}: exit {code}", flush=True)
    return code


if __name__ == "__main__":
    with ThreadPoolExecutor(max_workers=12) as pool:
        codes = list(pool.map(run, jobs))
    print(f"done: {codes.count(0)}/{len(codes)} ok")
