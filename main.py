import jax
import jax.numpy as jnp
import numpy as np
import gymnasium as gym
from dataclasses import dataclass

from ppo import PPO
from policy import PolicyNetwork
from critic import CriticNetwork


@dataclass
class HyperParameters:
    environments: int = 6
    iterations: int = 1
    rollout_steps: int = 64


config = HyperParameters()


def main():
    envs = gym.make_vec(
        "LunarLander-v3", num_envs=config.environments, vectorization_mode="async"
    )
    observations, _ = envs.reset(seed=42)

    obs_space = envs.single_observation_space
    act_space = envs.single_action_space
    assert isinstance(obs_space, gym.spaces.Box)
    assert isinstance(act_space, gym.spaces.Discrete)

    obs_space_dims = int(obs_space.shape[0])
    act_space_dims = int(act_space.n)

    key = jax.random.PRNGKey(42)
    key_policy, key_critic, key_ppo = jax.random.split(key, 3)

    policy = PolicyNetwork(
        obs_space_dims=obs_space_dims, act_space_dims=act_space_dims, key=key_policy
    )
    critic = CriticNetwork(obs_space_dims=obs_space_dims, key=key_critic)

    ppo = PPO(policy, critic, key_ppo)

    for _ in range(config.iterations):
        states = [jnp.asarray(observations, dtype=jnp.float32)]
        rewards = []
        actions = []
        log_probs = []
        values = []
        dones = []
        for _ in range(config.rollout_steps):
            observations = jnp.asarray(observations, dtype=jnp.float32)
            action, log_prob, value = ppo.get_actions(observations)

            observations, reward, termination, truncation, _infos = envs.step(
                np.asarray(action, dtype=np.int32)
            )
            done = np.logical_or(termination, truncation)

            states.append(jnp.asarray(observations, dtype=jnp.float32))
            rewards.append(jnp.asarray(reward, dtype=jnp.float32))
            actions.append(jnp.asarray(action, dtype=jnp.int32))
            log_probs.append(jnp.asarray(log_prob, dtype=jnp.float32))
            values.append(jnp.asarray(value, dtype=jnp.float32))
            dones.append(jnp.asarray(done, dtype=jnp.bool_))

        _, _, value = ppo.get_actions(jnp.asarray(observations, dtype=jnp.float32))
        values.append(jnp.asarray(value, dtype=jnp.float32))

        states = jnp.stack(states)
        rewards = jnp.stack(rewards)
        actions = jnp.stack(actions)
        log_probs = jnp.stack(log_probs)
        values = jnp.stack(values)
        dones = jnp.stack(dones)

        print(
            states.shape,
            rewards.shape,
            actions.shape,
            log_probs.shape,
            values.shape,
            dones.shape,
        )

        ppo.update(states, rewards, actions, log_probs, values, dones)


if __name__ == "__main__":
    main()
