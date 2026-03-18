import jax
import jax.numpy as jnp
import equinox as eqx


class CriticNetwork(eqx.Module):
    linear1: eqx.nn.Linear
    linear2: eqx.nn.Linear
    linear3: eqx.nn.Linear

    def __init__(self, obs_space_dims: int, key: jax.Array):
        key1, key2, key3 = jax.random.split(key, 3)
        self.linear1 = eqx.nn.Linear(obs_space_dims, 128, key=key1)
        self.linear2 = eqx.nn.Linear(128, 128, key=key2)
        self.linear3 = eqx.nn.Linear(128, 1, key=key3)

    def __call__(self, state: jax.Array) -> jax.Array:
        state = jnp.asarray(state, dtype=jnp.float32)
        x = jax.nn.relu(self.linear1(state))
        x = jax.nn.relu(self.linear2(x))
        x = self.linear3(x)
        return jnp.squeeze(x, axis=-1)
    