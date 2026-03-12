import torch
from torch import nn

class Policy_Network(nn.Module):
    """Parametrized Policy Network."""

    def __init__(self, obs_space_dims: int, action_space_dims: int):
        """Initializes a neural network that estimates action probabilities
        for a discrete action space.

        Args:
            obs_space_dims: Dimension of the observation space
            action_space_dims: Number of discrete actions
        """
        super().__init__()

        hidden_space1 = 16
        hidden_space2 = 32

        self.net = nn.Sequential(
            nn.Linear(obs_space_dims, hidden_space1),
            nn.Tanh(),
            nn.Linear(hidden_space1, hidden_space2),
            nn.Tanh(),
            nn.Linear(hidden_space2, action_space_dims),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Returns action logits conditioned on the observation.

        Args:
            x: Observation from the environment

        Returns:
            Action logits (unnormalized log-probabilities)
        """
        return self.net(x.float())
