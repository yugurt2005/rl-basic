import torch
from torch import nn

class CriticNetwork(nn.Module):
    def __init__(self, obs_space_dims: int):
        super().__init__()

        self.model = nn.Sequential(
            nn.Linear(obs_space_dims, 128),
            nn.ReLU(),
            nn.Linear(128, 128),
            nn.ReLU(),
            nn.Linear(128, 1),
        )

    def forward(self, state) -> torch.Tensor:
        state_tensor = torch.as_tensor(state, dtype=torch.float32)
        return self.model(state_tensor).squeeze(-1)