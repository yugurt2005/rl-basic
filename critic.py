import torch
from torch import nn


class Critic_Network(nn.Module):
    """State-value network V(s)."""

    def __init__(self, obs_space_dims: int, value_dims: int = 1):
        """Initializes a neural network that estimates state values.

        Args:
            obs_space_dims: Dimension of the observation space
            value_dims: Number of outputs for value estimation
        """
        super().__init__()

        hidden_space1 = 16
        hidden_space2 = 32

        self.net = nn.Sequential(
            nn.Linear(obs_space_dims, hidden_space1),
            nn.Tanh(),
            nn.Linear(hidden_space1, hidden_space2),
            nn.Tanh(),
            nn.Linear(hidden_space2, value_dims),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Returns value estimates conditioned on the observation.

        Args:
            x: Observation from the environment

        Returns:
            Predicted state value(s)
        """
        return self.net(x.float())
