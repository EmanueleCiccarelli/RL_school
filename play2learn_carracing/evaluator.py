"""
Modulo di Valutazione e Registrazione Video Streaming per Play2Learn Car Racing.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, Optional

import gymnasium as gym
import numpy as np

from play2learn_core.evaluator import (
    RENDER_LOCK,
    create_timelapse_mp4_streaming,
    fast_resize_into,
    render_banner_once,
    replay_actions_streaming_mp4,
)
from play2learn_carracing.config import DEFAULT_FRAME_SKIP, ENV_ID, MISSIONS
from play2learn_carracing.environment import CarRacingRewardWrapper, _validate_mission

EVAL_SEEDS = [42, 137, 211, 389, 523, 641, 757, 863, 977, 1087]


def _make_predict_fn(model: Any) -> Callable[[np.ndarray, bool], int]:
    """Predictor sicuro per CnnPolicy SB3 (gestisce trasposizione HWC -> CHW)."""
    if model is not None and hasattr(model, "predict"):
        return lambda obs, det=True: int(model.predict(obs, deterministic=det)[0])
    # Fallback pilota semplice (gas leggero)
    return lambda obs, det=True: 3


def evaluate_and_record(
    model: Any,
    mission: str = "circuito_standard",
    reward_fn: Optional[Callable] = None,
    output_dir: Optional[Path] = None,
    eval_seeds: list[int] = EVAL_SEEDS,
    max_steps: Optional[int] = None,
    frame_skip: int = DEFAULT_FRAME_SKIP,
    max_video_successes: int = 3,
    max_video_failures: int = 3,
    tile_reward_scale: float = 1.0,
    include_original_time_penalty: bool = True,
) -> dict[str, Any]:
    """Valuta il modello su seed deterministici registrando video MP4 H.264 in streaming."""
    mission_cfg = _validate_mission(mission)
    eff_max_steps = int(max_steps) if max_steps is not None else max(250, 1000 // max(1, int(frame_skip)))
    if not eval_seeds:
        return {
            "success_rate": 0.0,
            "crash_rate": 0.0,
            "timeout_rate": 0.0,
            "eval_success_rate": 0.0,
            "mean_progress": 0.0,
            "max_progress": 0.0,
            "mean_on_track_pct": 0.0,
            "mean_speed": 0.0,
            "mean_reward": 0.0,
            "total_episodes": 0,
            "history": [],
            "video_paths": [],
            "videos": [],
            "success_videos": [],
            "failure_videos": [],
            "video_filenames": [],
        }

    if output_dir is not None:
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

    def _env_factory(
        render_mode: Optional[str] = None,
        fskip: int = frame_skip,
        use_reward_fn: bool = True,
    ) -> gym.Env:
        raw = gym.make(
            ENV_ID,
            continuous=False,
            render_mode=render_mode,
            lap_complete_percent=float(mission_cfg.get("lap_complete_percent", 0.80)),
            domain_randomize=bool(mission_cfg.get("domain_randomize", False)),
        )
        return CarRacingRewardWrapper(
            raw,
            reward_fn=(reward_fn if use_reward_fn else None),
            mission=mission,
            frame_skip=fskip,
            tile_reward_scale=tile_reward_scale,
            include_original_time_penalty=include_original_time_penalty,
        )

    predict_fn = _make_predict_fn(model)

    success_count = 0
    crash_count = 0
    timeout_count = 0

    progresses: list[float] = []
    on_tracks: list[float] = []
    speeds: list[float] = []
    rewards_ep: list[float] = []
    video_paths: list[Path] = []
    history: list[dict[str, Any]] = []

    saved_succ = 0
    saved_fail = 0

    eval_env = _env_factory(render_mode=None, fskip=frame_skip)
    try:
        for idx, seed in enumerate(eval_seeds):
            obs, _ = eval_env.reset(seed=int(seed))
            step_count = 0
            ep_reward = 0.0
            actions: list[int] = []
            info: dict[str, Any] = {}

            while step_count < eff_max_steps:
                act = int(predict_fn(obs, True))
                actions.append(act)
                obs, reward, term, trunc, info = eval_env.step(act)
                ep_reward += float(reward)
                step_count += 1
                if term or trunc:
                    break

            telem = info.get("telemetry")
            if not telem:
                prog, _, _, _, lap_fin = eval_env._read_physics_state()
                is_succ_fb = bool(lap_fin or eval_env._max_progress >= eval_env.target_progress_pct)
                telem = eval_env.get_episode_telemetry(
                    is_success=is_succ_fb,
                    is_crashed=False,
                    is_timeout=not is_succ_fb,
                    is_off_track=False,
                )

            prog = float(telem.get("progress", telem.get("max_progress", 0.0)))
            on_tr = float(telem.get("on_track_pct", 0.0))
            spd = float(telem.get("max_speed", 0.0))
            is_succ = bool(telem.get("is_success", False))
            is_crash = bool(telem.get("is_crashed", False))
            is_tout = bool(telem.get("is_timeout", not is_succ and not is_crash))

            if is_succ:
                success_count += 1
            elif is_crash:
                crash_count += 1
            else:
                timeout_count += 1

            progresses.append(prog)
            on_tracks.append(on_tr)
            speeds.append(spd)
            rewards_ep.append(ep_reward)

            history.append({
                "seed": int(seed),
                "progress": prog,
                "max_progress": prog,
                "on_track_pct": on_tr,
                "max_speed": spd,
                "is_success": is_succ,
                "is_crashed": is_crash,
                "is_timeout": is_tout,
                "reward": ep_reward,
                "steps": step_count,
            })

            should_record = False
            outcome_tag = ""
            if is_succ and saved_succ < max_video_successes:
                should_record = True
                saved_succ += 1
                outcome_tag = "successo"
            elif not is_succ and saved_fail < max_video_failures:
                should_record = True
                saved_fail += 1
                outcome_tag = "fallimento"

            if should_record and output_dir is not None:
                vid_filename = f"episodio_{idx + 1:02d}_{outcome_tag}_seed_{seed}.mp4"
                vid_path = output_dir / vid_filename
                rec_env = None
                try:
                    rec_env = _env_factory(render_mode="rgb_array", fskip=frame_skip, use_reward_fn=False)
                    replay_actions_streaming_mp4(
                        render_env=rec_env,
                        seed=int(seed),
                        actions=actions,
                        output_path=vid_path,
                        physics_fps=max(1, 50 // max(1, frame_skip)),
                        render_stride=1,
                        target_width=480,
                        crf=28,
                    )
                    if vid_path.exists():
                        video_paths.append(vid_path)
                except Exception as e:
                    print(f"[play2learn] Errore video stream {vid_filename}: {e}")
                finally:
                    if rec_env is not None:
                        rec_env.close()
    finally:
        eval_env.close()

    total_runs = len(eval_seeds)
    succ_vids = [v for v in video_paths if "successo" in v.name.lower()]
    fail_vids = [v for v in video_paths if "fallimento" in v.name.lower() or "crash" in v.name.lower()]

    return {
        "success_rate": (success_count / total_runs) * 100.0,
        "crash_rate": (crash_count / total_runs) * 100.0,
        "timeout_rate": (timeout_count / total_runs) * 100.0,
        "eval_success_rate": (success_count / total_runs) * 100.0,
        "mean_progress": float(np.mean(progresses)) if progresses else 0.0,
        "max_progress": float(np.max(progresses)) if progresses else 0.0,
        "mean_on_track_pct": float(np.mean(on_tracks)) if on_tracks else 0.0,
        "mean_speed": float(np.mean(speeds)) if speeds else 0.0,
        "mean_reward": float(np.mean(rewards_ep)) if rewards_ep else 0.0,
        "total_episodes": total_runs,
        "history": history,
        "video_paths": video_paths,
        "videos": video_paths,
        "success_videos": succ_vids,
        "failure_videos": fail_vids,
        "video_filenames": [p.name for p in video_paths],
    }


def crea_gif_evoluzione_apprendimento(
    milestones: list[tuple[int, Any]],
    output_path: Path | str,
    model: Any = None,
    mission: str = "circuito_standard",
    seed: int = 42,
    max_steps_per_milestone: int = 65,
    frame_skip: int = DEFAULT_FRAME_SKIP,
    target_width: int = 420,
    fps: int = 12,
) -> Optional[Path]:
    """Genera un timelapse MP4 leggero annotato con le milestone di addestramento."""
    if not milestones:
        return None

    mission_cfg = _validate_mission(mission)
    output_path = Path(output_path)
    if output_path.suffix.lower() == ".gif":
        output_path = output_path.with_suffix(".mp4")

    final_weights = None
    if model is not None and hasattr(model, "policy"):
        try:
            final_weights = {k: v.detach().cpu().clone() for k, v in model.policy.state_dict().items()}
        except Exception:
            final_weights = None

    total_stages = len(milestones)

    def _iter_frames():
        try:
            for stage_idx, (step_num, snap) in enumerate(milestones, start=1):
                if isinstance(snap, dict) and model is not None and hasattr(model, "policy"):
                    try:
                        model.policy.load_state_dict(snap)
                    except Exception:
                        pass
                predict_fn = _make_predict_fn(model)

                raw = gym.make(
                    ENV_ID,
                    continuous=False,
                    render_mode="rgb_array",
                    lap_complete_percent=float(mission_cfg.get("lap_complete_percent", 0.80)),
                    domain_randomize=bool(mission_cfg.get("domain_randomize", False)),
                )
                env = CarRacingRewardWrapper(raw, mission=mission, frame_skip=frame_skip)
                try:
                    with RENDER_LOCK:
                        obs, _ = env.reset(seed=int(seed))
                        last_prog = 0.0
                        last_buf = None
                        for s in range(max_steps_per_milestone):
                            act = predict_fn(obs, True)
                            obs, _, term, trunc, info = env.step(act)
                            last_prog = float(info.get("track_progress", last_prog))
                            if s % 2 == 0 or term or trunc:
                                frame_arr = env.render()
                                if frame_arr is not None:
                                    h, w = frame_arr.shape[:2]
                                    out_w = target_width - (target_width % 2)
                                    out_h = max(2, int(out_w * h / w))
                                    if out_h % 2 != 0:
                                        out_h -= 1
                                    buf = np.empty((out_h, out_w, 3), dtype=np.uint8)
                                    fast_resize_into(frame_arr, buf)
                                    banner = render_banner_once(
                                        width=out_w,
                                        line1=f"Fase {stage_idx}/{total_stages} | Step {int(step_num):,}",
                                        line2=f"Circuito: {mission} | Progresso: {last_prog:.1f}%",
                                        height=34,
                                    )
                                    buf[:34, :, :] = banner
                                    last_buf = buf
                                    yield buf
                            if term or trunc:
                                break
                        if last_buf is not None:
                            for _ in range(6):
                                yield last_buf
                finally:
                    env.close()
        finally:
            if final_weights is not None and model is not None and hasattr(model, "policy"):
                try:
                    model.policy.load_state_dict(final_weights)
                except Exception:
                    pass

    return create_timelapse_mp4_streaming(_iter_frames, output_path=output_path, fps=fps, crf=28)
