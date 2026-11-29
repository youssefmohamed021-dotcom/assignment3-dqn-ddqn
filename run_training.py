"""Train DQN or DDQN on CartPole-v1, Acrobot-v1, or MountainCar-v0.

Example:
python run_training.py --env CartPole-v1 --algo dqn --steps 100000 --wandb-mode online
"""
import argparse
import json
import os
import random
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch
import wandb

from q_controller import ValueBasedLearner
from experience_store import ExperienceMemory


DEFAULT_STEPS = {"CartPole-v1": 100_000, "Acrobot-v1": 250_000, "MountainCar-v0": 300_000}


def exploration_rate(step, start, end, decay):
    """Exponential epsilon schedule, clipped at epsilon_end."""
    return end + (start - end) * np.exp(-step / decay)


def benchmark_agent(learner, env_id, episodes=100, seed=10_000):
    env = gym.make(env_id)
    returns, lengths = [], []
    for episode in range(episodes):
        state, _ = env.reset(seed=seed + episode)
        done = False
        total_reward = 0.0
        length = 0
        while not done:
            action = learner.choose_action(state, epsilon=0.0)
            state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            total_reward += reward
            length += 1
        returns.append(total_reward)
        lengths.append(length)
    env.close()
    return {
        "test_return_mean": float(np.mean(returns)),
        "test_return_std": float(np.std(returns)),
        "test_duration_mean": float(np.mean(lengths)),
        "test_duration_std": float(np.std(lengths)),
        "test_returns": returns,
        "test_durations": lengths,
    }


def capture_episode(learner, env_id, output_dir, name):
    """Record one greedy evaluation episode after training."""
    env = gym.make(env_id, render_mode="rgb_array")
    env = gym.wrappers.RecordVideo(env, video_folder=output_dir, name_prefix=name, episode_trigger=lambda _: True)
    state, _ = env.reset(seed=2026)
    done = False
    while not done:
        action = learner.choose_action(state, epsilon=0.0)
        state, _, terminated, truncated, _ = env.step(action)
        done = terminated or truncated
    env.close()


def set_reproducibility(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def train_experiment(args):
    set_reproducibility(args.seed)
    device = "cuda" if torch.cuda.is_available() and not args.cpu else "cpu"
    env = gym.make(args.env)
    state_dim = int(np.prod(env.observation_space.shape))
    action_dim = env.action_space.n
    learner = ValueBasedLearner(state_dim, action_dim, args.algo, args.learning_rate, args.gamma, args.hidden_dim, device)
    experience_memory = ExperienceMemory(args.replay_size)

    config = vars(args).copy()
    config.update({"state_dim": state_dim, "action_dim": action_dim, "device": device})
    run = wandb.init(project=args.wandb_project, entity=args.wandb_entity or None, config=config, mode=args.wandb_mode, name=args.run_name)

    state, _ = env.reset(seed=args.seed)
    episode_return, episode_length, episode = 0.0, 0, 0
    losses = []
    for step in range(1, args.steps + 1):
        epsilon = exploration_rate(step, args.epsilon_start, args.epsilon_end, args.epsilon_decay)
        action = learner.choose_action(state, epsilon)
        next_state, reward, terminated, truncated, _ = env.step(action)
        done = terminated or truncated
        experience_memory.remember(state, action, reward, next_state, done)
        state = next_state
        episode_return += reward
        episode_length += 1

        if len(experience_memory) >= max(args.batch_size, args.learning_starts):
            loss, q_mean, target_mean = learner.learn_batch(experience_memory, args.batch_size)
            losses.append(loss)
            if step % args.log_interval == 0:
                wandb.log({"train/loss": loss, "train/q_mean": q_mean, "train/target_mean": target_mean, "train/epsilon": epsilon}, step=step)

        if step % args.target_update == 0:
            learner.synchronize_target()

        if done:
            episode += 1
            wandb.log({"train/episode_return": episode_return, "train/episode_duration": episode_length, "train/episode": episode, "train/epsilon": epsilon}, step=step)
            state, _ = env.reset()
            episode_return, episode_length = 0.0, 0

        if step % args.eval_interval == 0 or step == args.steps:
            metrics = benchmark_agent(learner, args.env, args.test_episodes)
            wandb.log({f"eval/{k}": v for k, v in metrics.items() if not isinstance(v, list)}, step=step)
            print(f"step={step} | return={metrics['test_return_mean']:.2f} +/- {metrics['test_return_std']:.2f} | duration={metrics['test_duration_mean']:.2f}")

    env.close()
    result_dir = Path(args.results_dir) / args.env / args.algo / (args.run_name or f"seed_{args.seed}")
    result_dir.mkdir(parents=True, exist_ok=True)
    learner.export_weights(result_dir / "model.pt")
    final_metrics = benchmark_agent(learner, args.env, args.test_episodes)
    with open(result_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(final_metrics, f, indent=2)
    capture_episode(learner, args.env, str(Path(args.video_dir) / args.env / args.algo), args.run_name or f"seed_{args.seed}")
    wandb.log({f"final/{k}": v for k, v in final_metrics.items() if not isinstance(v, list)})
    run.finish()
    print("Saved model and test metrics to", result_dir)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--env", choices=list(DEFAULT_STEPS), required=True)
    parser.add_argument("--algo", choices=["dqn", "ddqn"], required=True)
    parser.add_argument("--steps", type=int, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--epsilon-start", type=float, default=1.0)
    parser.add_argument("--epsilon-end", type=float, default=0.05)
    parser.add_argument("--epsilon-decay", type=float, default=30_000)
    parser.add_argument("--replay-size", type=int, default=100_000)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--learning-starts", type=int, default=1_000)
    parser.add_argument("--target-update", type=int, default=1_000)
    parser.add_argument("--hidden-dim", type=int, default=128)
    parser.add_argument("--eval-interval", type=int, default=10_000)
    parser.add_argument("--test-episodes", type=int, default=100)
    parser.add_argument("--log-interval", type=int, default=250)
    parser.add_argument("--wandb-project", default="assignment3-dqn-ddqn")
    parser.add_argument("--wandb-entity", default="")
    parser.add_argument("--wandb-mode", choices=["online", "offline", "disabled"], default="online")
    parser.add_argument("--run-name", default="")
    parser.add_argument("--results-dir", default="results")
    parser.add_argument("--video-dir", default="videos")
    parser.add_argument("--cpu", action="store_true")
    args = parser.parse_args()
    if args.steps is None:
        args.steps = DEFAULT_STEPS[args.env]
    train_experiment(args)
