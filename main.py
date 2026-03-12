import os
import random

import gymnasium as gym
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotext as plx
import seaborn as sns
import torch
from rich import box as rich_box
from rich.columns import Columns
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from reinforce import REINFORCE

VIDEO_DIR = "videos"
os.makedirs(VIDEO_DIR, exist_ok=True)

TOTAL_EPISODES = int(5e3)
RECORD_INTERVAL = 1000

console = Console()


def show_tui_stats(rewards: list[float], episode: int) -> None:
    """Render a terminal histogram + statistics table for the last RECORD_INTERVAL episodes."""
    arr = np.array(rewards)
    start_ep = episode - len(rewards) + 1

    # ── Histogram ────────────────────────────────────────────────────────────
    plx.clf()
    plx.theme("dark")
    plx.hist(arr.tolist(), bins=20, label="reward")
    plx.title(f"Reward Distribution  (ep {start_ep} – {episode})")
    plx.xlabel("Reward")
    plx.ylabel("Count")
    plx.show()

    # ── Stats table ──────────────────────────────────────────────────────────
    q1, median, q3 = np.percentile(arr, [25, 50, 75])
    iqr = q3 - q1

    table = Table(
        title=f"[bold]Reward Statistics[/bold]  ep {start_ep} – {episode}",
        box=rich_box.ROUNDED,
        show_header=True,
        header_style="bold magenta",
    )
    table.add_column("Metric", style="cyan", min_width=12)
    table.add_column("Value", style="bright_green", justify="right", min_width=10)

    rows = [
        ("Mean",     f"{arr.mean():.2f}"),
        ("Std Dev",  f"{arr.std():.2f}"),
        ("Min",      f"{arr.min():.2f}"),
        ("Q1 (25%)", f"{q1:.2f}"),
        ("Median",   f"{median:.2f}"),
        ("Q3 (75%)", f"{q3:.2f}"),
        ("Max",      f"{arr.max():.2f}"),
        ("IQR",      f"{iqr:.2f}"),
    ]
    for label, value in rows:
        table.add_row(label, value)

    # ── ASCII box-and-whisker ─────────────────────────────────────────────────
    lo, hi = arr.min(), arr.max()
    span = hi - lo if hi != lo else 1.0
    width = 50

    def to_pos(v: float) -> int:
        return round((v - lo) / span * (width - 1))

    p_min, p_q1, p_med, p_q3, p_max = (to_pos(v) for v in (lo, q1, median, q3, hi))

    line = [" "] * width
    for i in range(p_q1, p_q3 + 1):
        line[i] = "─"
    line[p_q1] = "├"
    line[p_q3] = "┤"
    line[p_med] = "┼"
    line[p_min] = "├"
    line[p_max] = "┤"
    for i in range(p_min, p_q1):
        line[i] = "─"
    for i in range(p_q3, p_max + 1):
        line[i] = "─"

    bw_str = "".join(line)
    scale = f"{lo:.0f}" + " " * (width - len(f"{lo:.0f}") - len(f"{hi:.0f}")) + f"{hi:.0f}"
    bw_panel = Panel(
        f"[bright_yellow]{bw_str}[/bright_yellow]\n[dim]{scale}[/dim]",
        title="Box-and-Whisker",
        border_style="yellow",
    )

    console.print(Columns([table, bw_panel], equal=False, expand=False))
    console.rule(style="dim")


rewards_over_seeds: list[list[float]] = []

for seed in [0]:
    torch.manual_seed(seed)
    random.seed(seed)
    np.random.seed(seed)

    base_env = gym.make("LunarLander-v3", render_mode="rgb_array")
    video_env = gym.wrappers.RecordVideo(
        base_env,
        video_folder=VIDEO_DIR,
        episode_trigger=lambda ep: ep % RECORD_INTERVAL == 0,
        name_prefix=f"lunarlander_seed{seed}",
    )
    wrapped_env = gym.wrappers.RecordEpisodeStatistics(video_env, 50)

    assert wrapped_env.observation_space.shape is not None
    assert hasattr(wrapped_env.action_space, "n")
    obs_space_dims = wrapped_env.observation_space.shape[0]
    action_space_dims = wrapped_env.action_space.n  # type: ignore[attr-defined]

    agent = REINFORCE(obs_space_dims, action_space_dims)
    reward_over_episodes: list[float] = []
    window: list[float] = []

    for episode in range(TOTAL_EPISODES):
        obs, info = wrapped_env.reset(seed=seed)

        done = False
        while not done:
            action = agent.sample_action(obs)
            obs, reward, terminated, truncated, info = wrapped_env.step(action)
            agent.rewards.append(reward)
            done = terminated or truncated

        ep_reward = float(wrapped_env.return_queue[-1])
        reward_over_episodes.append(ep_reward)
        window.append(ep_reward)
        agent.update()

        if episode > 0 and episode % RECORD_INTERVAL == 0:
            show_tui_stats(window[-RECORD_INTERVAL:], episode)
            avg = np.mean(window[-RECORD_INTERVAL:])
            console.print(f"[bold]Episode {episode}[/bold]  avg reward (last {RECORD_INTERVAL}): [green]{avg:.1f}[/green]\n")

    wrapped_env.close()
    rewards_over_seeds.append(reward_over_episodes)
    torch.save(agent.net.state_dict(), f"reinforce_policy_model_{seed}.pth")


# ── Final matplotlib plot ────────────────────────────────────────────────────
rewards_to_plot = [[r for r in rewards] for rewards in rewards_over_seeds]
df1 = pd.DataFrame(rewards_to_plot).melt()
df1.rename(columns={"variable": "episodes", "value": "reward"}, inplace=True)
sns.set(style="darkgrid", context="talk", palette="rainbow")
sns.lineplot(x="episodes", y="reward", data=df1).set(title="REINFORCE for LunarLander-v3")
plt.show()
