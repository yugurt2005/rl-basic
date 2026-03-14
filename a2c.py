import torch

from policy import PolicyNetwork
from critic import CriticNetwork


class A2C:
    def __init__(
        self,
        obs_space_dims: int,
        act_space_dims: int,
        n_steps: int = 5,
        gamma: float = 0.99,
        eta: float = 1e-3,
    ):
        self.obs_space_dims = obs_space_dims
        self.act_space_dims = act_space_dims

        self.n_steps = n_steps
        self.gamma = gamma

        self.policy = PolicyNetwork(obs_space_dims, act_space_dims)
        self.critic = CriticNetwork(obs_space_dims)

        self.optimizer = torch.optim.Adam(
            list(self.policy.parameters()) + list(self.critic.parameters()),
            lr=eta,
        )

        self.entropy_data = []
        self.reward_data = []
        self.actor_loss_data = []
        self.critic_loss_data = []

    def select(self, state: torch.Tensor):
        logits = self.policy(state)

        pd = torch.distributions.Categorical(logits=logits)

        action = pd.sample()

        return action.item(), pd.log_prob(action), self.critic(state), pd.entropy()

    def update(
        self,
        states: list[torch.Tensor],
        log_probs: list[torch.Tensor],
        values: list[torch.Tensor],
        rewards: list[float],
        entropies: list[torch.Tensor],
    ) -> tuple[float, float]:
        n = len(rewards)

        advantages = []
        returns = []

        running_return = self.critic(states[n]).item() if len(states) > n else 0.0
        for step in reversed(range(n)):
            running_return = rewards[step] + self.gamma * running_return
            returns.append(running_return)

            advantage = running_return - values[step].item()
            advantages.append(advantage)

        returns.reverse()
        advantages.reverse()

        actor_loss = torch.tensor(0.0)
        critic_loss = torch.tensor(0.0)
        entropy_loss = torch.tensor(0.0)
        for i in range(n):
            actor_loss -= log_probs[i] * advantages[i]
            critic_loss += 0.1 * (returns[i] - values[i]) ** 2
            entropy_loss -= 0.01 * entropies[i]
        actor_loss /= n
        critic_loss /= n
        entropy_loss /= n
        loss = actor_loss + critic_loss + entropy_loss

        self.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.policy.parameters(), 1.0)
        self.optimizer.step()

        self.reward_data.append(rewards)
        self.actor_loss_data.append(actor_loss.item())
        self.critic_loss_data.append(critic_loss.item())

        return actor_loss.item(), critic_loss.item()

    def save(self, path: str) -> None:
        torch.save(
            {
                "policy_state_dict": self.policy.state_dict(),
                "critic_state_dict": self.critic.state_dict(),
                "optimizer_state_dict": self.optimizer.state_dict(),
                "n_steps": self.n_steps,
                "gamma": self.gamma,
                "obs_space_dims": self.obs_space_dims,
                "act_space_dims": self.act_space_dims,
            },
            path,
        )

    def load(self, path: str) -> None:
        checkpoint = torch.load(path, map_location="cpu")
        self.policy.load_state_dict(checkpoint["policy_state_dict"])
        self.critic.load_state_dict(checkpoint["critic_state_dict"])
        self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
