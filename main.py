import gymnasium as gym
import seaborn as sns
from matplotlib import pyplot as plt
from gymnasium.spaces import Box, Discrete
from pathlib import Path
import json

from a2c import A2C


EPISODES = 2000
CHECKPOINT_EVERY = 100
CHECKPOINT_DIR = Path("checkpoints")
VIDEO_DIR = Path("videos")
METRICS_PATH = CHECKPOINT_DIR / "training_metrics.json"

env = gym.make("LunarLander-v3")


def record_policy_video(a2c: A2C, episode: int, video_dir: Path) -> None:
    eval_env = gym.make("LunarLander-v3", render_mode="rgb_array")
    record_env = gym.wrappers.RecordVideo(
        eval_env,
        video_folder=str(video_dir),
        episode_trigger=lambda _: True,
        name_prefix=f"lunarlander_episode_{episode}",
        disable_logger=True,
    )
    try:
        state, _ = record_env.reset(seed=episode)
        ended = False
        while not ended:
            action, _, _, _ = a2c.select(state)
            state, _, terminated, truncated, _ = record_env.step(action)
            ended = terminated or truncated
    finally:
        record_env.close()


def get_resume_episode(checkpoint_path: Path) -> int:
    # Expected checkpoint format: a2c_episode_<N>.pt
    return int(checkpoint_path.stem.rsplit("_", maxsplit=1)[-1])


def load_metrics(metrics_path: Path) -> tuple[list[float], list[float], list[float], list[float]]:
    if not metrics_path.exists():
        return [], [], [], []

    with metrics_path.open("r", encoding="utf-8") as f:
        payload = json.load(f)

    return (
        [float(x) for x in payload.get("episode_returns", [])],
        [float(x) for x in payload.get("episode_actor_losses", [])],
        [float(x) for x in payload.get("episode_critic_losses", [])],
        [float(x) for x in payload.get("episode_entropies", [])],
    )


def save_metrics(
    metrics_path: Path,
    episode_returns: list[float],
    episode_actor_losses: list[float],
    episode_critic_losses: list[float],
    episode_entropies: list[float],
) -> None:
    payload = {
        "episode_returns": episode_returns,
        "episode_actor_losses": episode_actor_losses,
        "episode_critic_losses": episode_critic_losses,
        "episode_entropies": episode_entropies,
    }
    with metrics_path.open("w", encoding="utf-8") as f:
        json.dump(payload, f)

def main():
    n_steps = 5
    avg_window = 50
    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    VIDEO_DIR.mkdir(parents=True, exist_ok=True)

    obs_space = env.observation_space
    act_space = env.action_space
    if not isinstance(obs_space, Box) or not isinstance(act_space, Discrete):
        raise ValueError("Expected Box observation space and Discrete action space")

    obs_space_dims = obs_space.shape[0]
    act_space_dims = int(act_space.n)

    print(f"Observation space dimensions: {obs_space_dims}")
    print(f"Action space dimensions: {act_space_dims}")

    a2c = A2C(
        obs_space_dims=obs_space_dims,
        act_space_dims=act_space_dims,
        n_steps=n_steps,
    )
    checkpoint_paths = sorted(
        CHECKPOINT_DIR.glob("a2c_episode_*.pt"),
        key=get_resume_episode,
    )
    start_episode = 0
    if checkpoint_paths:
        latest_checkpoint = checkpoint_paths[-1]
        a2c.load(str(latest_checkpoint))
        start_episode = get_resume_episode(latest_checkpoint)
        print(f"Loaded checkpoint: {latest_checkpoint} (resume at episode {start_episode + 1})")
    
    episode_returns, episode_actor_losses, episode_critic_losses, episode_entropies = load_metrics(
        METRICS_PATH
    )

    if start_episode > len(episode_returns):
        raise ValueError(
            "Loaded checkpoint episode is ahead of saved metric history. "
            "Please remove stale checkpoints or metrics file."
        )

    episode_returns = episode_returns[:start_episode]
    episode_actor_losses = episode_actor_losses[:start_episode]
    episode_critic_losses = episode_critic_losses[:start_episode]
    episode_entropies = episode_entropies[:start_episode]

    for episode_idx in range(start_episode, EPISODES):
        state, _ = env.reset()
        episode_return = 0.0
        episode_actor_loss_sum = 0.0
        episode_critic_loss_sum = 0.0
        episode_entropy_sum = 0.0
        update_steps = 0
        entropy_steps = 0

        ended = False
        while not ended:
            states = []
            log_probs = []
            values = []
            rewards = []
            entropies = []

            ended = False
            for _step in range(n_steps):
                action, log_prob, value, entropy = a2c.select(state)
                episode_entropy_sum += entropy.item()
                entropy_steps += 1

                states.append(state)
                log_probs.append(log_prob)
                values.append(value)
                entropies.append(entropy)

                state, reward, terminated, truncated, _ = env.step(action)
                rewards.append(float(reward))
                episode_return += float(reward)

                if terminated or truncated:
                    ended = True
                    break
            
            if not ended:
                states.append(state)
            
            actor_loss, critic_loss = a2c.update(states, log_probs, values, rewards, entropies)
            episode_actor_loss_sum += actor_loss
            episode_critic_loss_sum += critic_loss
            update_steps += 1
        episode_returns.append(episode_return)
        episode_actor_losses.append(episode_actor_loss_sum / update_steps)
        episode_critic_losses.append(episode_critic_loss_sum / update_steps)
        episode_entropies.append(episode_entropy_sum / entropy_steps)
        
        episode_num = episode_idx + 1
        if episode_num % CHECKPOINT_EVERY == 0:
            checkpoint_path = CHECKPOINT_DIR / f"a2c_episode_{episode_num}.pt"
            a2c.save(str(checkpoint_path))
            save_metrics(
                METRICS_PATH,
                episode_returns,
                episode_actor_losses,
                episode_critic_losses,
                episode_entropies,
            )
            record_policy_video(a2c, episode_num, VIDEO_DIR)
            print(f"Episode {episode_num} completed, checkpoint saved: {checkpoint_path}")

    save_metrics(
        METRICS_PATH,
        episode_returns,
        episode_actor_losses,
        episode_critic_losses,
        episode_entropies,
    )

    average_returns = []
    for i in range(len(episode_returns)):
        start = max(0, i - avg_window + 1)
        window = episode_returns[start : i + 1]
        average_returns.append(sum(window) / len(window))

    fig, axes = plt.subplots(4, 1, figsize=(10, 16))

    sns.lineplot(ax=axes[0], x=range(len(episode_actor_losses)), y=episode_actor_losses)
    axes[0].set_title("Actor Loss (Average per Episode)")
    axes[0].set_xlabel("Episode")
    axes[0].set_ylabel("Loss")

    sns.lineplot(ax=axes[1], x=range(len(episode_critic_losses)), y=episode_critic_losses)
    axes[1].set_title("Critic Loss (Average per Episode)")
    axes[1].set_xlabel("Episode")
    axes[1].set_ylabel("Loss")

    sns.lineplot(ax=axes[2], x=range(len(average_returns)), y=average_returns)
    axes[2].set_title(f"Average Returns ({avg_window}-Episode Window)")
    axes[2].set_xlabel("Episode")
    axes[2].set_ylabel("Average Return")

    sns.lineplot(ax=axes[3], x=range(len(episode_entropies)), y=episode_entropies)
    axes[3].set_title("Entropy (Average per Episode)")
    axes[3].set_xlabel("Episode")
    axes[3].set_ylabel("Entropy")

    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    main()
