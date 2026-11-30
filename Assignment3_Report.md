# Assignment 3: DQN and DDQN

**Course:** CMPS458 Reinforcement Learning  
**Team:** Youssef Sherif Amin (1200968), Abdelrahman Mahmoud (4230179)  
**GitHub:** https://github.com/youssefmohamed021-dotcom/assignment3-dqn-ddqn  
**Weights & Biases:** https://forge.coreweave.com/wandb/deslayer624-cufe-2026/assignment3-dqn-ddqn

## 1. Implementation

We implemented Deep Q-Networks (DQN) and Double Deep Q-Networks (DDQN) in PyTorch for CartPole-v1, Acrobot-v1, and MountainCar-v0. The agent uses an MLP action-value network, an experience replay buffer, epsilon-greedy exploration, and a periodically synchronized target network. Every final model was evaluated using 100 greedy test episodes. We logged training return, episode duration, epsilon, loss, Q-values, targets, evaluation metrics, configurations, and run history to Weights & Biases. Evaluation videos are included in the GitHub repository.

The DQN target was:

`r + gamma * max_a Q_target(s_next, a)`

The DDQN target was:

`r + gamma * Q_target(s_next, argmax_a Q_online(s_next, a))`

DDQN separates action selection from action evaluation, which is intended to reduce maximization bias.

## 2. Experimental protocol

- Environments: CartPole-v1, Acrobot-v1, MountainCar-v0
- Algorithms: DQN and DDQN
- Baseline training: 50,000 steps for CartPole and 100,000 steps for Acrobot and MountainCar
- Evaluation: 100 greedy test episodes per final agent
- Default seed: 42
- Default hyperparameters: gamma = 0.99, learning rate = 0.001, epsilon start/end = 1.0/0.05, epsilon decay = 30,000, replay capacity = 100,000, batch size = 128

For CartPole DDQN, one hyperparameter was changed at a time while keeping the other settings fixed. This makes the comparison attributable to the changed parameter.

## 3. Baseline results

For CartPole, a higher return and longer duration are better. For Acrobot and MountainCar, rewards are negative per time step, so a less-negative return and shorter duration are better.

| Environment | Algorithm | Training steps | Mean test return | Std. return | Mean duration | Std. duration |
|---|---:|---:|---:|---:|---:|---:|
| CartPole-v1 | DQN | 50,000 | 95.09 | 2.15 | 95.09 | 2.15 |
| CartPole-v1 | DDQN | 50,000 | 92.30 | 2.75 | 92.30 | 2.75 |
| Acrobot-v1 | DQN | 100,000 | -83.85 | 18.46 | 84.85 | 18.46 |
| Acrobot-v1 | DDQN | 100,000 | -77.35 | 9.42 | 78.35 | 9.42 |
| MountainCar-v0 | DQN | 100,000 | -200.00 | 0.00 | 200.00 | 0.00 |
| MountainCar-v0 | DDQN | 100,000 | -200.00 | 0.00 | 200.00 | 0.00 |

### CartPole

The DQN baseline finished slightly above DDQN in this one controlled seed (95.09 versus 92.30 average test duration). Both agents learned behavior better than the short smoke test, but neither reached the 500-step limit reliably. Their small standard deviations indicate that their final greedy policies were consistent, even though their achieved performance was modest.

### Acrobot

DDQN performed better than DQN. Its average test return was less negative (-77.35 versus -83.85) and its average duration was shorter (78.35 versus 84.85). DDQN was also more stable: its duration standard deviation was 9.42, compared with 18.46 for DQN. This is consistent with DDQN reducing overly optimistic action estimates.

### MountainCar

Both baseline methods ended at the 200-step time limit, with return -200. This is not a runtime error; it shows that the baseline configuration did not discover a reliable strategy in 100,000 steps. MountainCar has delayed reward and requires sustained left-right motion to build momentum, making exploration substantially harder than in CartPole. DDQN briefly improved at 80,000 steps during evaluation, but that behavior was not retained by the final policy.

### End-to-end training time

The following elapsed times were recovered from the W&B local run logs, from run initialization to completion. They include training, final evaluation, video recording, and W&B shutdown/sync, so they are useful end-to-end comparisons rather than pure GPU-training times.

| Environment | DQN elapsed time | DDQN elapsed time | Comparison |
|---|---:|---:|---|
| CartPole-v1 | 8 min 42 s | 7 min 59 s | DDQN was about 43 s faster |
| Acrobot-v1 | 18 min 42 s | 16 min 24 s | DDQN was about 2 min 18 s faster |
| MountainCar-v0 | 11 min 50 s | 11 min 48 s | Effectively the same |

The timing differences are small relative to the total experiment workflow and can vary by CPU load. Both algorithms used identical step budgets and hardware; the important result is that DDQN did not introduce a meaningful runtime penalty while improving Acrobot performance and stability.

## 4. Hyperparameter study: CartPole DDQN

| Run | Changed parameter | Final mean return/duration | Std. duration | Observation |
|---|---|---:|---:|---|
| Baseline | default | 92.30 | 2.75 | Reference run |
| Gamma 0.95 | gamma: 0.99 -> 0.95 | 182.29 | 49.24 | Higher average, but much less stable |
| Fast epsilon | decay: 30,000 -> 10,000 | 206.71 | 18.29 | Improved final result; more exploitation arrived earlier |
| Lower learning rate | learning rate: 0.001 -> 0.0003 | 238.65 | 19.05 | Best final average among the tested settings |
| Smaller replay buffer | replay size: 100,000 -> 50,000 | 92.30 | 2.75 | No observed change in this 50,000-step run |
| Smaller batch | batch size: 128 -> 64 | 101.72 | 4.74 | Small improvement, with stable final behavior |

The lower learning rate was the strongest tested CartPole setting. It likely made Q-value updates less noisy and avoided some instability visible in the default baseline. Faster epsilon decay also improved performance, although it increased variation relative to the baseline. The 50,000 replay buffer matched the baseline exactly because the experiment ran for 50,000 steps, so the smaller capacity did not meaningfully discard older transitions before training ended. The gamma 0.95 experiment had a higher average result but a high standard deviation, so it was not the most reliable option.

## 5. Suitability of DQN and DDQN

DQN and DDQN are suitable for all three environments because they have discrete action spaces and low-dimensional vector observations. CartPole is the easiest setting because the feedback is immediate and the dynamics are comparatively simple. Acrobot is harder because the agent must coordinate swings before reaching the goal. MountainCar is the most difficult of the three baselines because successful behavior depends on a multi-step momentum-building sequence and the useful terminal outcome is delayed. The MountainCar result demonstrates that DQN/DDQN can be applicable without being sufficient under untuned exploration and training budgets.

## 6. Reproducibility and artifacts

- Python: 3.13
- PyTorch: 2.15.0
- Gymnasium: 1.4.0
- Weights & Biases: 0.31.2
- All runs used the project link above and saved a `metrics.json` file locally.
- The repository contains implementation files, environment-specific evaluation videos, and installation instructions. W&B contains the full run configurations and charts.

Representative commands:

```powershell
python run_training.py --env CartPole-v1 --algo dqn --steps 50000 --run-name cartpole-dqn-baseline
python run_training.py --env CartPole-v1 --algo ddqn --steps 50000 --run-name cartpole-ddqn-baseline
python run_training.py --env Acrobot-v1 --algo dqn --steps 100000 --run-name acrobot-dqn-baseline
python run_training.py --env Acrobot-v1 --algo ddqn --steps 100000 --run-name acrobot-ddqn-baseline
python run_training.py --env MountainCar-v0 --algo dqn --steps 100000 --run-name mountaincar-dqn-baseline
python run_training.py --env MountainCar-v0 --algo ddqn --steps 100000 --run-name mountaincar-ddqn-baseline
```
