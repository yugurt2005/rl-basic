from policy import Policy_Network
from critic import Critic_Network
import torch
import numpy as np


class REINFORCE:
    """Episodic actor-critic agent for discrete action spaces."""

    def __init__(self, obs_space_dims: int, action_space_dims: int):
        """Initializes an actor-critic agent for a discrete action space.

        Args:
            obs_space_dims: Dimension of the observation space
            action_space_dims: Number of discrete actions
        """

        self.actor_learning_rate = 1e-4
        self.critic_learning_rate = 3e-4
        self.gamma = 0.99
        self.eps = 1e-6
        self.value_loss_coef = 0.5

        self.probs = []  # Stores log-probability of the sampled action
        self.rewards = []
        self.states = []

        self.net = Policy_Network(obs_space_dims, action_space_dims)
        self.critic_net = Critic_Network(obs_space_dims)
        self.actor_optimizer = torch.optim.AdamW(self.net.parameters(), lr=self.actor_learning_rate)
        self.critic_optimizer = torch.optim.AdamW(
            self.critic_net.parameters(), lr=self.critic_learning_rate
        )

    def sample_action(self, state: np.ndarray) -> int:
        """Returns a discrete action, conditioned on the policy and observation.

        Args:
            state: Observation from the environment

        Returns:
            action: Discrete action to be performed
        """
        state_tensor = torch.tensor(np.array([state]), dtype=torch.float32)
        logits = self.net(state_tensor)

        distrib = torch.distributions.Categorical(logits=logits[0])
        action = distrib.sample()
        log_prob = distrib.log_prob(action)

        self.probs.append(log_prob)
        self.states.append(state_tensor)

        return int(action.item())

    def update(self):
        """Updates actor and critic using Monte Carlo returns."""
        if not self.rewards:
            return

        running_g = 0
        returns = []

        for R in self.rewards[::-1]:
            running_g = R + self.gamma * running_g
            returns.insert(0, running_g)

        returns_tensor = torch.tensor(returns, dtype=torch.float32)
        states_tensor = torch.cat(self.states, dim=0)
        values = self.critic_net(states_tensor).squeeze(-1)

        # Use a detached baseline for actor updates.
        advantages = returns_tensor - values.detach()
        advantages = (advantages - advantages.mean()) / (advantages.std() + self.eps)

        log_probs = torch.stack(self.probs)
        actor_loss = -(log_probs * advantages).mean()
        critic_loss = torch.nn.functional.mse_loss(values, returns_tensor)
        total_loss = actor_loss + self.value_loss_coef * critic_loss

        self.actor_optimizer.zero_grad()
        self.critic_optimizer.zero_grad()
        total_loss.backward()
        self.actor_optimizer.step()
        self.critic_optimizer.step()

        self.probs = []
        self.rewards = []
        self.states = []
