import jax
import jax.numpy as jnp
import optax

from policy import PolicyNetwork
from critic import CriticNetwork


class PPO:

    def __init__(
        self,
        policy: PolicyNetwork,
        critic: CriticNetwork,
        key: jax.Array,
        gamma: float = 0.99,
        lam: float = 0.95,
        epsilon: float = 0.2,
    ):
        self.epochs = 1
        self.gamma = gamma
        self.lam = lam
        self.epsilon = epsilon
        self.key = key
        self.policy = policy
        self.critic = critic
        self.optimizer = optax.adam(learning_rate=3e-4)

    def get_actions(self, observations: jax.Array):
        """
        Consumes observations from separate environments.
        Produces the action, log probability of that action, and values for each environment.
        """
        logits = jax.vmap(self.policy)(observations)
        self.key, action_key = jax.random.split(self.key)
        actions = jax.random.categorical(action_key, logits=logits, axis=-1)
        log_probs = jax.vmap(jax.nn.log_softmax)(logits)[
            jnp.arange(logits.shape[0]), actions
        ]
        values = jax.vmap(self.critic)(observations)
        return actions, log_probs, values

    def compute_gae(self, rewards: jax.Array, values: jax.Array, dones: jax.Array):
        def gae_step(acc, x):
            delta, done = x
            new_advantage = delta + self.gamma * self.lam * (1 - done) * acc
            return new_advantage, new_advantage

        deltas = rewards + self.gamma * values[1:] * (1 - dones) - values[:-1]

        print(deltas.shape)

        _, advantages = jax.lax.scan(gae_step, 0.0, (deltas, dones), reverse=True)

        return advantages

    def update(
        self,
        states: jax.Array,
        rewards: jax.Array,
        actions: jax.Array,
        log_probs: jax.Array,
        values: jax.Array,
        dones: jax.Array,
    ):
        log_probs = jnp.copy(log_probs)

        # Compute advantages for all environments using vmap
        advantages = jax.vmap(self.compute_gae, in_axes=(1, 1, 1))(
            rewards, values, dones
        )
        advantages = jax.lax.stop_gradient(advantages)
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
        advantages = advantages.transpose(1, 0)

        for _ in range(self.epochs):
            _, new_log_probs, new_values = jax.vmap(self.get_actions)(states)

            new_log_probs = new_log_probs[:-1]

            ratio = jnp.exp(new_log_probs - log_probs)

            actual_surrogate = ratio * advantages
            clipped_surrogate = (
                jnp.clip(ratio, 1 - self.epsilon, 1 + self.epsilon) * advantages
            )
            surrogate = jnp.minimum(actual_surrogate, clipped_surrogate)

            pass
