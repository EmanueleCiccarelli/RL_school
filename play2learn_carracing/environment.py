"""
Modulo Ambiente e Wrapper di Reward per Play2Learn Car Racing (CarRacing-v3).
"""

from __future__ import annotations

import functools
import math
import sys
from typing import Any, Callable, Optional

import gymnasium as gym
import numpy as np

try:
    from stable_baselines3.common.monitor import Monitor
    from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecEnv, VecEnvWrapper, VecMonitor, VecNormalize
    _SB3_AVAILABLE = True
except ImportError:
    Monitor = Any  # type: ignore
    DummyVecEnv = Any  # type: ignore
    SubprocVecEnv = Any  # type: ignore
    VecEnv = Any  # type: ignore
    VecEnvWrapper = object  # type: ignore
    VecMonitor = Any  # type: ignore
    VecNormalize = Any  # type: ignore
    _SB3_AVAILABLE = False

from play2learn_core.base_env import BaseRewardWrapper, build_reward_caller
from play2learn_carracing.cnn_reward import (
    _clear_precomputed_cnn_scores,
    _set_precomputed_cnn_scores,
    valuta_batch_con_cnn,
)
from play2learn_carracing.config import (
    DEFAULT_FRAME_SKIP,
    ENV_ID,
    MISSIONS,
    SKIP_ZOOM_STEPS,
    TARGET_PROGRESS_SUCCESS,
    VECNORM_PARAMS,
)


def _validate_mission(mission: str) -> dict[str, Any]:
    """Valida il nome della missione CarRacing e restituisce la relativa configurazione."""
    if mission not in MISSIONS:
        valid_keys = ", ".join(MISSIONS.keys())
        raise ValueError(
            f"Missione sconosciuta '{mission}'. Missioni disponibili: {valid_keys}"
        )
    return MISSIONS[mission]


def classify_car_racing_outcome(
    track_progress: float,
    lap_finished: bool,
    out_of_bounds: bool,
    off_track_crash: bool,
    stagnation_timeout: bool,
    terminated: bool,
    truncated: bool,
    target_progress_pct: float = TARGET_PROGRESS_SUCCESS,
) -> tuple[bool, bool, bool, bool]:
    """
    Unica fonte di verità per la classificazione dell'esito in CarRacing-v3.
    Restituisce: (is_success, is_crashed, is_timeout, is_off_track).

    Priorità rigorosa (zero falsi positivi):
      1. out_of_bounds o off_track_crash -> schianto fuori pista (is_crashed=True, is_off_track=True)
      2. lap_finished o track_progress >= target_progress_pct -> giro completato (is_success=True)
      3. stagnation_timeout, truncated o terminated -> timeout/stallo (is_timeout=True)
      4. altrimenti episodio ancora in corso
    """
    if out_of_bounds or off_track_crash:
        return False, True, False, True

    if lap_finished or float(track_progress) >= float(target_progress_pct):
        return True, False, False, False

    if stagnation_timeout or truncated or terminated:
        return False, False, True, False

    return False, False, False, False


class CarRacingRewardWrapper(BaseRewardWrapper):
    """
    Wrapper didattico Play2Learn per Gymnasium CarRacing-v3.
    - Salta automaticamente i primi `skip_zoom_steps` frame di animazione zoom iniziale.
    - Applica `frame_skip` per accelerare il training e rendere il controllo più fluido.
    - Applica `friction_scale` su ogni tile stradale per gli scenari scivolosi.
    - Passa alla `custom_reward` dello studente un frame RGB (96, 96, 3) uint8 read-only.
    - Registra telemetria fisica completa (progresso %, % su asfalto, velocità, uscite).
    """

    def __init__(
        self,
        env: gym.Env,
        reward_fn: Optional[Callable] = None,
        mission: str = "circuito_standard",
        target_progress_pct: Optional[float] = None,
        friction_scale: Optional[float] = None,
        frame_skip: int = DEFAULT_FRAME_SKIP,
        skip_zoom_steps: int = SKIP_ZOOM_STEPS,
        max_off_track_steps: Optional[int] = None,
        max_stagnation_steps: Optional[int] = None,
        tile_reward_scale: float = 1.0,
        include_original_time_penalty: bool = True,
    ):
        super().__init__(env, reward_fn=reward_fn)
        self.mission = mission
        self.mission_cfg = _validate_mission(mission)

        self.target_progress_pct = float(
            target_progress_pct
            if target_progress_pct is not None
            else float(self.mission_cfg.get("lap_complete_percent", 0.80)) * 100.0
        )
        self.friction_scale = float(
            friction_scale
            if friction_scale is not None
            else self.mission_cfg.get("friction_scale", 1.0)
        )
        self.frame_skip = max(1, int(frame_skip))
        self.skip_zoom_steps = max(0, int(skip_zoom_steps))
        self.tile_reward_scale = float(tile_reward_scale)
        self.include_original_time_penalty = bool(include_original_time_penalty)
        self.max_off_track_steps = int(
            max_off_track_steps
            if max_off_track_steps is not None
            else self.mission_cfg.get("max_off_track_steps", 40)
        )
        self.max_stagnation_steps = int(
            max_stagnation_steps
            if max_stagnation_steps is not None
            else self.mission_cfg.get("max_stagnation_steps", 60)
        )

        # Contatori telemetria episodio
        self._total_steps = 0
        self._on_track_steps = 0
        self._off_track_consecutive = 0
        self._off_track_total_steps = 0
        self._stagnation_steps = 0
        self._last_tile_count = 0
        self._max_progress = 0.0
        self._max_speed = 0.0
        self._speed_sum = 0.0

    def _apply_friction_scale(self) -> None:
        if abs(self.friction_scale - 1.0) < 1e-6:
            return
        uw = self.env.unwrapped
        road = getattr(uw, "road", None)
        if not road:
            return
        for tile in road:
            if hasattr(tile, "road_friction"):
                tile.road_friction = float(tile.road_friction) * self.friction_scale

    def _read_physics_state(self) -> tuple[float, int, float, int, bool]:
        """Restituisce (track_progress_pct, tile_count, speed, wheels_on_road, lap_finished)."""
        uw = self.env.unwrapped
        track = getattr(uw, "track", None) or []
        n_tiles = max(1, len(track))
        tile_count = int(getattr(uw, "tile_visited_count", 0))
        progress_pct = min(100.0, (tile_count / n_tiles) * 100.0)
        lap_finished = bool(getattr(uw, "new_lap", False)) or (tile_count >= n_tiles)

        car = getattr(uw, "car", None)
        if car is not None:
            speed = float(np.linalg.norm(car.hull.linearVelocity))
            wheels_on_road = sum(1 for w in car.wheels if len(w.tiles) > 0)
        else:
            speed = 0.0
            wheels_on_road = 0
        return progress_pct, tile_count, speed, wheels_on_road, lap_finished

    def get_episode_telemetry(
        self,
        is_success: bool,
        is_crashed: bool,
        is_timeout: bool,
        is_off_track: bool,
    ) -> dict[str, Any]:
        """Restituisce il dizionario telemetrico completo accumulato durante l'episodio corrente."""
        denom = max(1, self._total_steps)
        return {
            "progress": float(self._max_progress),
            "max_progress": float(self._max_progress),
            "on_track_pct": (self._on_track_steps / denom) * 100.0,
            "mean_speed": self._speed_sum / denom,
            "max_speed": float(self._max_speed),
            "off_track_steps": int(self._off_track_total_steps),
            "steps": int(self._total_steps),
            "is_success": bool(is_success),
            "is_crashed": bool(is_crashed),
            "is_timeout": bool(is_timeout),
            "is_off_track": bool(is_off_track),
        }

    def reset(self, *, seed: Optional[int] = None, options: Optional[dict] = None):
        obs, info = self.env.reset(seed=seed, options=options)
        self._apply_friction_scale()

        for _ in range(self.skip_zoom_steps):
            obs, _, term, trunc, _ = self.env.step(0)
            if term or trunc:
                break

        self._total_steps = 0
        self._on_track_steps = 0
        self._off_track_consecutive = 0
        self._off_track_total_steps = 0
        self._stagnation_steps = 0
        prog, tile_cnt, _, _, _ = self._read_physics_state()
        self._last_tile_count = tile_cnt
        self._max_progress = prog
        self._max_speed = 0.0
        self._speed_sum = 0.0
        return obs, info

    def step(self, action: Any):
        act_int = int(action)
        prev_tile_count = int(self._last_tile_count)
        substeps_run = 0
        total_orig_reward = 0.0
        term = False
        trunc = False
        info: dict[str, Any] = {}
        obs = None
        lap_finished_flag = False
        out_of_bounds_flag = False

        for _ in range(self.frame_skip):
            obs, orig_r, term, trunc, info = self.env.step(act_int)
            substeps_run += 1
            total_orig_reward += float(orig_r)
            if term or trunc:
                lap_finished_flag = bool(info.get("lap_finished", False))
                if term and not lap_finished_flag:
                    out_of_bounds_flag = True
                break
            prog_sub, _, _, _, lap_sub = self._read_physics_state()
            if lap_sub or prog_sub >= self.target_progress_pct:
                lap_finished_flag = lap_sub
                break

        progress_pct, tile_count, speed, wheels_on_road, lap_uw = self._read_physics_state()
        lap_finished = lap_finished_flag or lap_uw
        n_track_tiles = max(1, len(getattr(self.env.unwrapped, "track", None) or []))
        new_tiles = max(0, int(tile_count) - prev_tile_count)
        tile_reward_raw = float(new_tiles) * (1000.0 / float(n_track_tiles))
        tile_reward_scaled = float(self.tile_reward_scale) * tile_reward_raw
        time_penalty_reward = (-0.1 * float(substeps_run)) if self.include_original_time_penalty else 0.0

        self._total_steps += 1
        self._speed_sum += speed
        if speed > self._max_speed:
            self._max_speed = speed
        if progress_pct > self._max_progress:
            self._max_progress = progress_pct

        if wheels_on_road > 0:
            self._on_track_steps += 1
            self._off_track_consecutive = 0
        else:
            self._off_track_consecutive += 1
            self._off_track_total_steps += 1

        if tile_count > self._last_tile_count:
            self._stagnation_steps = 0
            self._last_tile_count = tile_count
        else:
            self._stagnation_steps += 1

        off_track_crash = self._off_track_consecutive >= self.max_off_track_steps
        stagnation_timeout = self._stagnation_steps >= self.max_stagnation_steps

        succ, crash, tout, off_track = classify_car_racing_outcome(
            track_progress=self._max_progress,
            lap_finished=lap_finished,
            out_of_bounds=out_of_bounds_flag,
            off_track_crash=off_track_crash,
            stagnation_timeout=stagnation_timeout,
            terminated=bool(term),
            truncated=bool(trunc),
            target_progress_pct=self.target_progress_pct,
        )

        if succ or crash:
            term = True
        elif stagnation_timeout and not term:
            trunc = True

        student_reward = 0.0
        if self.reward_fn is not None:
            obs_ro = np.array(obs, copy=True)
            obs_ro.setflags(write=False)
            student_reward = float(self.call_student_reward(obs_ro, act_int, succ, crash, tout))
            reward = float(tile_reward_scaled + time_penalty_reward + student_reward)
        else:
            if abs(self.tile_reward_scale - 1.0) < 1e-9 and self.include_original_time_penalty:
                reward = float(total_orig_reward)
            else:
                oob_penalty = -100.0 if out_of_bounds_flag else 0.0
                reward = float(tile_reward_scaled + time_penalty_reward + oob_penalty)

        info["is_success"] = succ
        info["is_crashed"] = crash
        info["is_timeout"] = tout
        info["is_off_track"] = off_track
        info["track_progress"] = float(self._max_progress)
        info["score"] = float(self._max_progress)
        info["new_tiles"] = int(new_tiles)
        info["n_track_tiles"] = int(n_track_tiles)
        info["tile_reward_raw"] = float(tile_reward_raw)
        info["tile_reward_scaled"] = float(tile_reward_scaled)
        info["time_penalty_reward"] = float(time_penalty_reward)
        info["original_gym_reward"] = float(total_orig_reward)
        info["student_reward"] = float(student_reward)
        info["last_action"] = int(act_int)

        if term or trunc:
            info["telemetry"] = self.get_episode_telemetry(succ, crash, tout, off_track)

        return obs, reward, term, trunc, info


def _make_worker_env(
    mission: str = "circuito_standard",
    frame_skip: int = DEFAULT_FRAME_SKIP,
    seed: Optional[int] = None,
    tile_reward_scale: float = 1.0,
    include_original_time_penalty: bool = True,
) -> gym.Env:
    """
    Factory top-level picklabile per i worker `SubprocVecEnv`.
    Non contiene PyTorch, CUDA né closure Python dello studente.
    """
    mission_cfg = _validate_mission(mission)
    raw_env = gym.make(
        ENV_ID,
        continuous=False,
        render_mode=None,
        lap_complete_percent=float(mission_cfg.get("lap_complete_percent", 0.80)),
        domain_randomize=bool(mission_cfg.get("domain_randomize", False)),
    )
    wrapped = CarRacingRewardWrapper(
        raw_env,
        reward_fn=None,
        mission=mission,
        frame_skip=frame_skip,
        tile_reward_scale=tile_reward_scale,
        include_original_time_penalty=include_original_time_penalty,
    )
    if seed is not None:
        wrapped.reset(seed=int(seed))
    return wrapped


class CarRacingVecRewardWrapper(VecEnvWrapper):
    """
    Applica la `custom_reward` dello studente e la `reward_cnn` nel PROCESSO PRINCIPALE
    sopra `SubprocVecEnv` / `DummyVecEnv` (prima di `VecMonitor` e `VecNormalize`).

    Vantaggi prestazionali:
      - I processi worker restano leggeri (solo fisica Box2D + Pygame, zero CUDA fork).
      - Se `reward_cnn` è fornita, valuta tutti gli N ambienti in UN SOLO batch GPU
        (un unico trasferimento uint8->GPU e un'unica copia float32->CPU per step!).
      - Gestisce correttamente `infos[i]["terminal_observation"]` in caso di auto-reset.
    """

    def __init__(
        self,
        venv: VecEnv,
        reward_fn: Callable,
        reward_cnn: Any = None,
        crop_hud: bool = False,
    ):
        super().__init__(venv)
        self.reward_fn = reward_fn
        self._caller = build_reward_caller(reward_fn)
        self.reward_cnn = reward_cnn
        self.crop_hud = bool(crop_hud)
        self._last_actions: Optional[np.ndarray] = None

    def reset(self):
        self._last_actions = None
        return self.venv.reset()

    def step_async(self, actions: np.ndarray) -> None:
        self._last_actions = np.asarray(actions)
        self.venv.step_async(actions)

    def step_wait(self):
        obs, _base_rewards, dones, infos = self.venv.step_wait()
        n_envs = len(infos)
        obs_ro_list: list[np.ndarray] = []

        for i in range(n_envs):
            info = infos[i]
            raw_obs = info["terminal_observation"] if (bool(dones[i]) and "terminal_observation" in info) else obs[i]
            obs_ro = np.array(raw_obs, copy=True)
            obs_ro.setflags(write=False)
            obs_ro_list.append(obs_ro)

        out_rewards = np.zeros((n_envs,), dtype=np.float32)
        used_cache = False
        try:
            if self.reward_cnn is not None and obs_ro_list:
                obs_batch = np.stack(obs_ro_list, axis=0)
                scores = valuta_batch_con_cnn(self.reward_cnn, obs_batch, crop_hud=self.crop_hud)
                _set_precomputed_cnn_scores(self.reward_cnn, self.crop_hud, obs_ro_list, scores)
                used_cache = True

            for i in range(n_envs):
                info = infos[i]
                if self._last_actions is not None and i < len(self._last_actions):
                    act_i = int(self._last_actions[i])
                else:
                    act_i = int(info.get("last_action", 0))
                succ = bool(info.get("is_success", False))
                crash = bool(info.get("is_crashed", False))
                tout = bool(info.get("is_timeout", False))

                student_val = self._caller(obs_ro_list[i], act_i, succ, crash, tout)
                if student_val is None:
                    raise ValueError(
                        "La tua funzione 'custom_reward' ha restituito None. "
                        "Assicurati di terminare con 'return float(reward)'."
                    )
                if hasattr(student_val, "detach") and hasattr(student_val, "numel"):
                    student_val = student_val.detach().cpu().item()
                elif hasattr(student_val, "shape") and hasattr(student_val, "item"):
                    student_val = student_val.item()
                student_r = float(student_val)
                if not math.isfinite(student_r):
                    raise ValueError(
                        f"Valore non finito restituito da 'custom_reward': {student_r} (NaN o Inf)."
                    )

                base_r = float(info.get("tile_reward_scaled", 0.0)) + float(info.get("time_penalty_reward", 0.0))
                info["student_reward"] = float(student_r)
                out_rewards[i] = np.float32(base_r + student_r)
        finally:
            if used_cache:
                _clear_precomputed_cnn_scores(self.reward_cnn, self.crop_hud, obs_ro_list)

        return obs, out_rewards, dones, infos


def _make_single_env(
    mission: str = "circuito_standard",
    reward_fn: Optional[Callable] = None,
    render_mode: Optional[str] = None,
    frame_skip: int = DEFAULT_FRAME_SKIP,
    seed: Optional[int] = None,
    tile_reward_scale: float = 1.0,
    include_original_time_penalty: bool = True,
) -> gym.Env:
    """Crea una singola istanza configurata di CarRacing-v3 con Monitor e Wrapper."""
    mission_cfg = _validate_mission(mission)
    raw_env = gym.make(
        ENV_ID,
        continuous=False,
        render_mode=render_mode,
        lap_complete_percent=float(mission_cfg.get("lap_complete_percent", 0.80)),
        domain_randomize=bool(mission_cfg.get("domain_randomize", False)),
    )
    wrapped = CarRacingRewardWrapper(
        raw_env,
        reward_fn=reward_fn,
        mission=mission,
        frame_skip=frame_skip,
        tile_reward_scale=tile_reward_scale,
        include_original_time_penalty=include_original_time_penalty,
    )
    monitored = Monitor(wrapped, info_keywords=("is_success",))
    if seed is not None:
        monitored.reset(seed=int(seed))
    return monitored


def make_parallel_envs(
    num_envs: int = 1,
    mission: str = "circuito_standard",
    reward_fn: Optional[Callable] = None,
    reward_cnn: Any = None,
    crop_hud: bool = False,
    frame_skip: int = DEFAULT_FRAME_SKIP,
    seed: int = 42,
    use_reward_norm: bool = True,
    prefer_subproc: Optional[bool] = None,
    tile_reward_scale: float = 1.0,
    include_original_time_penalty: bool = True,
) -> VecEnv:
    """
    Crea un ambiente vettoriale parallelizzato sicuro per Stable-Baselines3 PPO.
    Quando `reward_fn` è fornita, viene eseguita nel processo principale tramite
    `CarRacingVecRewardWrapper` con inferenza CNN batch su GPU/CPU.
    """
    _validate_mission(mission)

    n = max(1, int(num_envs))
    env_fns = [
        functools.partial(
            _make_worker_env,
            mission=mission,
            frame_skip=frame_skip,
            seed=(seed + rank if seed is not None else None),
            tile_reward_scale=tile_reward_scale,
            include_original_time_penalty=include_original_time_penalty,
        )
        for rank in range(n)
    ]

    use_subproc = sys.platform.startswith("linux") if prefer_subproc is None else bool(prefer_subproc)
    if len(env_fns) > 1 and use_subproc:
        try:
            vec_env: VecEnv = SubprocVecEnv(env_fns)
        except Exception:
            vec_env = DummyVecEnv(env_fns)
    else:
        vec_env = DummyVecEnv(env_fns)

    if reward_fn is not None:
        vec_env = CarRacingVecRewardWrapper(
            vec_env,
            reward_fn=reward_fn,
            reward_cnn=reward_cnn,
            crop_hud=crop_hud,
        )

    vec_env = VecMonitor(vec_env, info_keywords=("is_success",))

    if not use_reward_norm:
        return vec_env

    return VecNormalize(
        vec_env,
        norm_obs=VECNORM_PARAMS.get("norm_obs", False),
        norm_reward=VECNORM_PARAMS.get("norm_reward", True),
        clip_obs=VECNORM_PARAMS.get("clip_obs", 10.0),
        clip_reward=VECNORM_PARAMS.get("clip_reward", 10.0),
        gamma=VECNORM_PARAMS.get("gamma", 0.99),
    )
