import random
import numpy as np
import torch
from torch import nn

from value_network import ActionValueNet


class ValueBasedLearner:
    """DQN/DDQN agent. DDQN differs only in how the bootstrap target is selected."""

    def __init__(
        self,
        state_dim,
        action_dim,
        algorithm="dqn",
        learning_rate=1e-3,
        gamma=0.99,
        hidden_dim=128,
        device="cpu",
    ):
        if algorithm not in {"dqn", "ddqn"}:
            raise ValueError("algorithm must be 'dqn' or 'ddqn'")
        self.action_dim = action_dim
        self.algorithm = algorithm
        self.gamma = gamma
        self.device = torch.device(device)
        self.online = ActionValueNet(state_dim, action_dim, hidden_dim).to(self.device)
        self.target = ActionValueNet(state_dim, action_dim, hidden_dim).to(self.device)
        self.target.load_state_dict(self.online.state_dict())
        self.target.eval()
        self.optimizer = torch.optim.Adam(self.online.parameters(), lr=learning_rate)
        self.loss_fn = nn.SmoothL1Loss()

    def choose_action(self, state, epsilon=0.0):
        if random.random() < epsilon:
            return random.randrange(self.action_dim)
        state_t = torch.as_tensor(state, dtype=torch.float32, device=self.device).unsqueeze(0)
        with torch.no_grad():
            return int(self.online(state_t).argmax(dim=1).item())

    def learn_batch(self, experience_memory, batch_size):
        states, actions, rewards, next_states, dones = experience_memory.draw_batch(batch_size)
        states = torch.as_tensor(states, dtype=torch.float32, device=self.device)
        actions = torch.as_tensor(actions, dtype=torch.int64, device=self.device).unsqueeze(1)
        rewards = torch.as_tensor(rewards, dtype=torch.float32, device=self.device).unsqueeze(1)
        next_states = torch.as_tensor(next_states, dtype=torch.float32, device=self.device)
        dones = torch.as_tensor(dones, dtype=torch.float32, device=self.device).unsqueeze(1)

        q_pred = self.online(states).gather(1, actions)
        with torch.no_grad():
            if self.algorithm == "dqn":
                # DQN: target network both selects and evaluates max action.
                next_q = self.target(next_states).max(dim=1, keepdim=True).values
            else:
                # DDQN: online network selects; target network evaluates.
                next_actions = self.online(next_states).argmax(dim=1, keepdim=True)
                next_q = self.target(next_states).gather(1, next_actions)
            target = rewards + self.gamma * (1.0 - dones) * next_q

        loss = self.loss_fn(q_pred, target)
        self.optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.online.parameters(), max_norm=10.0)
        self.optimizer.step()
        return float(loss.item()), float(q_pred.mean().item()), float(target.mean().item())

    def synchronize_target(self):
        self.target.load_state_dict(self.online.state_dict())

    def export_weights(self, path):
        torch.save({"model_state_dict": self.online.state_dict(), "algorithm": self.algorithm}, path)
