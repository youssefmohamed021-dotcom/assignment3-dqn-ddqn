from collections import deque
import random
import numpy as np


class ExperienceMemory:
    """Fixed-size replay buffer for off-policy DQN training."""

    def __init__(self, capacity: int):
        self.buffer = deque(maxlen=capacity)

    def remember(self, state, action, reward, next_state, done):
        self.buffer.append((
            np.asarray(state, dtype=np.float32),
            int(action),
            float(reward),
            np.asarray(next_state, dtype=np.float32),
            float(done),
        ))

    def draw_batch(self, batch_size: int):
        batch = random.sample(self.buffer, batch_size)
        states, actions, rewards, next_states, dones = map(np.asarray, zip(*batch))
        return states, actions, rewards, next_states, dones

    def __len__(self):
        return len(self.buffer)
