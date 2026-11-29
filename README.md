# Assignment 3 - DQN and DDQN

This repository trains DQN and DDQN agents for CartPole-v1, Acrobot-v1, and MountainCar-v0. It logs metrics to Weights & Biases, runs 100 greedy test episodes, saves metrics, and records a video for each trained run.

## Setup

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
wandb login
```

If PyTorch does not install for your local Python version, install the command recommended by the official PyTorch selector, then rerun the remaining packages.

## First short smoke test

```powershell
python run_training.py --env CartPole-v1 --algo dqn --steps 2000 --wandb-mode disabled --run-name smoke-test
```

## Baseline experiments

Run one command for each environment/algorithm pair:

```powershell
python run_training.py --env CartPole-v1 --algo dqn --run-name cartpole-dqn
python run_training.py --env CartPole-v1 --algo ddqn --run-name cartpole-ddqn
python run_training.py --env Acrobot-v1 --algo dqn --run-name acrobot-dqn
python run_training.py --env Acrobot-v1 --algo ddqn --run-name acrobot-ddqn
python run_training.py --env MountainCar-v0 --algo dqn --run-name mountaincar-dqn
python run_training.py --env MountainCar-v0 --algo ddqn --run-name mountaincar-ddqn
```

The script automatically performs 100 final greedy test episodes, writes `metrics.json`, records one MP4 video, and logs to W&B.

## Hyperparameter experiments

Change one variable at a time for each environment, for example:

```powershell
python run_training.py --env CartPole-v1 --algo ddqn --gamma 0.95 --run-name cartpole-gamma-095
python run_training.py --env CartPole-v1 --algo ddqn --epsilon-decay 10000 --run-name cartpole-fast-epsilon
python run_training.py --env CartPole-v1 --algo ddqn --learning-rate 0.0003 --run-name cartpole-lr-0003
python run_training.py --env CartPole-v1 --algo ddqn --replay-size 50000 --run-name cartpole-replay-50k
python run_training.py --env CartPole-v1 --algo ddqn --batch-size 64 --run-name cartpole-batch-64
```

Use the same pattern for Acrobot and MountainCar. Keep the W&B run links and place the final charts in `REPORT_TEMPLATE.md`.

## DQN vs DDQN target

```text
DQN:  y = r + gamma * max_a Q_target(s_next, a)
DDQN: y = r + gamma * Q_target(s_next, argmax_a Q_online(s_next, a))
```

DDQN separates action selection from action evaluation, reducing DQN’s maximization bias.
