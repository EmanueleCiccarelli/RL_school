"""
Modulo Agente RL per Play2Learn Car Racing (PPO + CnnPolicy leggera per CPU).
"""

from __future__ import annotations

import math
from typing import Any

import gymnasium as gym
import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from stable_baselines3 import PPO
    from stable_baselines3.common.torch_layers import BaseFeaturesExtractor
    _SB3_AVAILABLE = True
except ImportError:
    PPO = Any  # type: ignore
    BaseFeaturesExtractor = object  # type: ignore
    _SB3_AVAILABLE = False

from play2learn_core.agent import BaseRewardTrackerCallback, create_linear_schedule
from play2learn_carracing.cnn_reward import resolve_device
from play2learn_carracing.config import DEFAULT_PPO_PARAMS


class CarRacingCnnExtractor(BaseFeaturesExtractor):
    """
    Feature extractor CNN leggero per osservazioni RGB 96x96 di CarRacing-v3.
    Dimensionato per restare eseguibile anche su CPU (Google Colab / PC locali).
    """

    def __init__(self, observation_space: gym.spaces.Box, features_dim: int = 128):
        super().__init__(observation_space, features_dim)
        n_input_channels = observation_space.shape[0]
        self.cnn = nn.Sequential(
            nn.Conv2d(n_input_channels, 16, kernel_size=5, stride=2, padding=2),
            nn.ReLU(),
            nn.Conv2d(16, 32, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 32, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
            nn.Flatten(),
        )
        with torch.no_grad():
            n_h = int(observation_space.shape[1]) if len(observation_space.shape) >= 3 else 96
            n_w = int(observation_space.shape[2]) if len(observation_space.shape) >= 3 else 96
            sample = torch.zeros((1, n_input_channels, n_h, n_w), dtype=torch.float32)
            if sample.shape[2] >= 96 and sample.shape[3] >= 96:
                sample = F.avg_pool2d(sample, kernel_size=2)
            n_flatten = int(self.cnn(sample).shape[1])

        self.linear = nn.Sequential(
            nn.Linear(n_flatten, features_dim),
            nn.ReLU(),
        )

    def forward(self, observations: torch.Tensor) -> torch.Tensor:
        x = observations.to(dtype=torch.float32)
        if x.ndim == 4 and x.shape[2] >= 96 and x.shape[3] >= 96:
            x = F.avg_pool2d(x, kernel_size=2)
        return self.linear(self.cnn(x))


class CarRacingRewardTrackerCallback(BaseRewardTrackerCallback):
    """Callback didattico Play2Learn per Car Racing con progresso pista % nella progress bar."""

    def __init__(
        self,
        total_timesteps: int,
        window_size: int = 20,
        show_progress: bool = True,
        save_checkpoints: bool = False,
        checkpoint_dir: Any = None,
        save_freq: int = 5_000,
        milestone_callback: Any = None,
        milestone_freq: int = 10_000,
        verbose: int = 0,
    ):
        super().__init__(
            total_timesteps=total_timesteps,
            show_progress=show_progress,
            save_checkpoints=save_checkpoints,
            checkpoint_dir=checkpoint_dir,
            save_freq=save_freq,
            window_size=window_size,
            milestone_callback=milestone_callback,
            milestone_freq=milestone_freq,
            verbose=verbose,
            metric_name="progress",
        )

    def _extract_metric_from_info(self, info: dict[str, Any]) -> float:
        telem = info.get("telemetry", {})
        if isinstance(telem, dict):
            return float(telem.get("progress", telem.get("max_progress", info.get("track_progress", 0.0))))
        return float(info.get("track_progress", info.get("score", 0.0)))


def create_ppo_agent(
    env: Any,
    learning_rate: float = DEFAULT_PPO_PARAMS["learning_rate"],
    total_timesteps: int = 40_000,
    seed: int = 42,
    device: str | torch.device = "auto",
) -> PPO:
    """
    Crea un agente PPO con CnnPolicy e extractor leggero per CarRacing-v3.
    Adatta automaticamente `n_steps` e `batch_size` tra GPU (CUDA) e CPU per
    massimizzare il throughput reale durante il training.
    """
    resolved_device = resolve_device(device)
    n_envs = max(1, int(getattr(env, "num_envs", 1)))
    is_cuda = resolved_device.type == "cuda"

    if is_cuda:
        base_rollout = 1024
        batch_size = 128
    else:
        base_rollout = int(DEFAULT_PPO_PARAMS["n_steps"])
        batch_size = int(DEFAULT_PPO_PARAMS["batch_size"])

    target_rollout = min(base_rollout, max(64, int(total_timesteps)))
    batch_size = min(batch_size, max(16, target_rollout))

    step_unit = batch_size // math.gcd(batch_size, n_envs)
    raw_steps = max(step_unit, target_rollout // n_envs)
    n_steps = max(step_unit, (raw_steps // step_unit) * step_unit)

    rollout_size = n_steps * n_envs
    if rollout_size < batch_size:
        batch_size = rollout_size

    lr_schedule = create_linear_schedule(learning_rate, min_value=1e-5)
    policy_kwargs = {
        "features_extractor_class": CarRacingCnnExtractor,
        "features_extractor_kwargs": {"features_dim": 128},
        "net_arch": dict(pi=[64], vf=[64]),
    }

    return PPO(
        policy="CnnPolicy",
        env=env,
        learning_rate=lr_schedule,
        n_steps=n_steps,
        batch_size=batch_size,
        n_epochs=DEFAULT_PPO_PARAMS["n_epochs"],
        gamma=DEFAULT_PPO_PARAMS["gamma"],
        gae_lambda=DEFAULT_PPO_PARAMS["gae_lambda"],
        clip_range=DEFAULT_PPO_PARAMS["clip_range"],
        ent_coef=DEFAULT_PPO_PARAMS["ent_coef"],
        vf_coef=DEFAULT_PPO_PARAMS["vf_coef"],
        max_grad_norm=DEFAULT_PPO_PARAMS["max_grad_norm"],
        policy_kwargs=policy_kwargs,
        verbose=0,
        seed=seed,
        device=resolved_device,
    )
