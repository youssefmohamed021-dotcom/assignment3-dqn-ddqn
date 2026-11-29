# Assignment 3 - DQN and DDQN

## Team
- Name / ID:
- Name / ID:
- GitHub repository:
- Weights & Biases dashboard:

## Setup
We implemented DQN and DDQN in PyTorch with an MLP Q-network, replay buffer, target network, epsilon-greedy behavior, and periodic greedy evaluation. The only difference between DQN and DDQN is the bootstrap target: DQN uses the target network to both select and evaluate the maximum action, while DDQN selects with the online network and evaluates with the target network.

## Experiment protocol
- Environments: CartPole-v1, Acrobot-v1, MountainCar-v0
- Algorithms: DQN and DDQN
- Tests: 100 greedy episodes for every final trained agent
- Metrics: mean / standard deviation of test return and test episode duration
- W&B charts: training reward, episode duration, loss, epsilon, evaluation return, and evaluation duration

## Results table

| Environment | Algorithm | Training steps | Mean test return | Std test return | Mean test duration | Std test duration | W&B run link |
|---|---:|---:|---:|---:|---:|---:|---|
| CartPole-v1 | DQN | | | | | | |
| CartPole-v1 | DDQN | | | | | | |
| Acrobot-v1 | DQN | | | | | | |
| Acrobot-v1 | DDQN | | | | | | | |
| MountainCar-v0 | DQN | | | | | | |
| MountainCar-v0 | DDQN | | | | | | | |

Insert the real W&B comparison charts and one video link/file per environment here.

## Discussion questions

### 1. DQN versus DDQN: training time and performance
Use the completed table and W&B curves. State whether DDQN’s reduced overestimation improved final performance or stability in each environment. Do not claim it is always better: report the observed result.

### 2. Agent stability
Discuss the 100-test duration distribution. A small standard deviation means the learned greedy policy behaves consistently; a large one suggests sensitivity to stochastic initial conditions or incomplete learning.

### 3. Hyperparameters
- **Gamma:** higher gamma values distant rewards more; too low can hurt tasks with delayed reward.
- **Epsilon decay:** slow decay explores longer; overly fast decay can lock in weak behavior.
- **Learning rate:** too high can destabilize Q-values; too low learns slowly.
- **Replay size:** a larger buffer increases diversity and preserves rare useful transitions, but uses more memory.
- **Batch size:** larger batches reduce gradient noise but cost more computation and may reduce update frequency on a small machine.

### 4. Suitability of DQN/DDQN
CartPole normally suits DQN/DDQN well because its observation vector and discrete action space are small. Acrobot and MountainCar are more difficult because useful rewards are delayed and exploration is harder. DQN/DDQN still apply because the actions are discrete, but their success depends strongly on exploration, reward structure, and stable hyperparameters.

## Reproducibility
Include the exact commands/configurations used, the random seeds, Python version, PyTorch version, Gymnasium version, and W&B project link.
