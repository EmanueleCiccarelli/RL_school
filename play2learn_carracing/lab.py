"""
Modulo Orchestratore Principale per Play2Learn Car Racing (CarRacing-v3 + CNN Reward).
"""

from __future__ import annotations

import base64
import datetime
import html
import inspect
import json
import os
import re
import shutil
import sys
from pathlib import Path
from typing import Any, Callable, Optional, Sequence

import gymnasium as gym
import numpy as np
import torch

try:
    from stable_baselines3 import PPO
    _SB3_AVAILABLE = True
except ImportError:
    PPO = Any  # type: ignore
    _SB3_AVAILABLE = False

from play2learn_core.evaluator import (
    RENDER_LOCK,
    create_split_screen_comparison_mp4,
)
from play2learn_core.storage import atomic_write_json, atomic_write_text, unique_dir
from play2learn_carracing.agent import CarRacingRewardTrackerCallback, create_ppo_agent
from play2learn_carracing.cnn_reward import (
    conta_parametri_cnn,
    descrivi_cnn,
    make_cnn_reward_fn,
    resolve_device,
    stato_hardware,
    valida_reward_cnn,
)
from play2learn_carracing.config import (
    DEFAULT_EVAL_EPISODES,
    DEFAULT_FRAME_SKIP,
    DEFAULT_TIMESTEPS,
    ENV_ID,
    MISSIONS,
)
from play2learn_carracing.diagnostics import diagnose_car_racing_behavior
from play2learn_carracing.environment import (
    CarRacingRewardWrapper,
    _make_single_env,
    _validate_mission,
    make_parallel_envs,
)
from play2learn_carracing.evaluator import (
    EVAL_SEEDS,
    _make_predict_fn,
    crea_gif_evoluzione_apprendimento,
    evaluate_and_record,
)
from play2learn_carracing.favorites import (
    LoadedFavorite,
    carica_preferito,
    mostra_preferiti,
    salva_nei_preferiti,
)
from play2learn_carracing.reporting import (
    genera_report_da_timestamp,
    genera_report_esperimento,
    mostra_cronologia,
)
from play2learn_carracing.storage import (
    comprimi_archivio,
    create_run_directory,
    find_run_by_timestamp,
    get_default_runs_dir,
    load_run_metadata,
    save_run_metadata,
)
from play2learn_carracing.visualizer import (
    display_notebook_summary,
    plot_carracing_telemetry,
    plot_comparison,
)


def _display_report_popup(run_dir: Path, rep_files: dict[str, Path], succ_rate: float) -> None:
    try:
        from IPython.display import HTML, display
        is_winner = succ_rate >= 80.0
        header_color = "#1b5e20" if is_winner else "#0d47a1"
        border_color = "#2e7d32" if is_winner else "#1565c0"
        bg = "linear-gradient(135deg,#e8f5e9,#c8e6c9)" if is_winner else "linear-gradient(135deg,#e3f2fd,#bbdefb)"
        title = "🏆 OBIETTIVO CIRCUITO RAGGIUNTO (&ge; 80%)!" if is_winner else "📊 REPORT TECNICO CAR RACING PRONTO"
        display(HTML(f"""
        <div style="background:{bg}; border:2px solid {border_color}; border-radius:12px; padding:18px; margin:16px 0; font-family:sans-serif;">
            <h3 style="color:{header_color}; margin:0 0 8px 0;">{title}</h3>
            <div style="background:#fff; border-radius:8px; padding:10px 14px; font-size:13px;">
                <div>📁 <strong>Cartella:</strong> <code>{html.escape(str(run_dir))}</code></div>
                <div>📄 <strong>PDF:</strong> <code>{html.escape(Path(rep_files.get('pdf', 'scheda_esperimento.pdf')).name)}</code></div>
                <div>🌐 <strong>HTML:</strong> <code>{html.escape(Path(rep_files.get('html', 'report_esperimento.html')).name)}</code></div>
                <div>📝 <strong>Markdown:</strong> <code>{html.escape(Path(rep_files.get('md', 'report_esperimento.md')).name)}</code></div>
            </div>
        </div>
        """))
    except Exception:
        pass


class LabResult(dict):
    """Oggetto risultato restituito da `run_lab` (accesso sia dict che attributi)."""

    def __getattr__(self, name: str) -> Any:
        try:
            return self[name]
        except KeyError:
            raise AttributeError(f"'LabResult' object has no attribute '{name}'")

    def __setattr__(self, name: str, value: Any) -> None:
        self[name] = value

    def mostra_evoluzione(self) -> None:
        gif_path = self.get("gif_path")
        if gif_path is not None and Path(gif_path).exists():
            p = Path(gif_path)
            try:
                if p.suffix.lower() == ".mp4":
                    from IPython.display import HTML, display
                    b64 = base64.b64encode(p.read_bytes()).decode("ascii")
                    display(HTML(
                        f'<video width="460" controls autoplay loop muted playsinline style="border-radius:8px;">'
                        f'<source src="data:video/mp4;base64,{b64}" type="video/mp4"></video>'
                    ))
                else:
                    from IPython.display import Image, display
                    display(Image(filename=str(p)))
            except Exception:
                print(f"[play2learn] Timelapse salvato in: {p}")
        else:
            print("[play2learn] Nessun timelapse disponibile per questa run.")

    def mostra_corsa(self, indice: int = 0) -> None:
        videos = self.get("recorded_videos", []) or self.get("video_paths", []) or self.get("videos", [])
        if videos and 0 <= indice < len(videos):
            display_notebook_summary(plot_path=self.get("plot_path"), videos=[videos[indice]])
        else:
            print(f"[play2learn] Nessun video trovato all'indice {indice}.")

    def mostra_video(self, indice: int = 0) -> None:
        self.mostra_corsa(indice=indice)

    def mostra_report(self) -> None:
        bundle = self.get("report_bundle", {})
        rep_files = bundle.get("rep_files", {})
        html_p = rep_files.get("html") or rep_files.get("html_path")
        if html_p is None:
            cand = Path(self.get("dir_path", self.get("run_dir", "."))) / "report_esperimento.html"
            if cand.exists():
                html_p = cand
        if html_p and Path(html_p).exists():
            try:
                from IPython.display import HTML, display
                display(HTML(Path(html_p).read_text(encoding="utf-8")))
            except Exception as exc:
                print(f"[play2learn] Impossibile visualizzare il report HTML: {exc}")
        else:
            print("[play2learn] Nessun file HTML trovato.")

    def salva_preferito(self, nome_personalizzato: str = "Mio_Preferito", note: str = "", **kwargs: Any) -> dict[str, Any]:
        run_dir = Path(self.get("dir_path", self.get("run_dir", ".")))
        return salva_nei_preferiti(run_dir=run_dir, nome=nome_personalizzato, note=note)

    def genera_report(
        self,
        titolo: str = "Esperimento Car Racing (CNN Reward)",
        autore: str = "Studente Play2Learn",
        note: str = "",
        mostra_a_video: bool = True,
        **kwargs: Any,
    ) -> dict[str, Path]:
        run_dir = Path(self.get("dir_path", self.get("run_dir", ".")))
        rep = genera_report_esperimento(run_dir=run_dir, metadata=dict(self), titolo=titolo, autore=autore, note=note)
        self["report_bundle"] = {"rep_files": rep}
        metrics = self.get("eval_metrics", {})
        succ_rate = float(metrics.get("success_rate", metrics.get("eval_success_rate", 0.0)))
        if mostra_a_video:
            _display_report_popup(run_dir, rep, succ_rate)
        return rep


def run_lab(
    reward_fn: Optional[Callable] = None,
    reward_cnn: Optional[torch.nn.Module] = None,
    cnn_calibration: Optional[dict[str, Any]] = None,
    mission: str = "circuito_standard",
    total_timesteps: int = DEFAULT_TIMESTEPS,
    nome_run: Optional[str] = None,
    num_envs: int | str = "auto",
    learning_rate: float = 3e-4,
    crea_gif_evoluzione: bool = True,
    seed: int = 42,
    device: str | torch.device = "auto",
    output_dir: Optional[str | Path] = None,
    n_envs: Optional[int | str] = None,
    crea_gif: Optional[bool] = None,
    display_in_notebook: bool = True,
    use_reward_norm: bool = True,
    frame_skip: int = DEFAULT_FRAME_SKIP,
    eval_episodes: int = DEFAULT_EVAL_EPISODES,
    max_eval_steps: Optional[int] = None,
    tile_reward_scale: float = 1.0,
    include_original_time_penalty: bool = True,
    crop_hud: Optional[bool] = None,
    **kwargs: Any,
) -> LabResult:
    """
    Avvia l'esperimento didattico completo su CarRacing-v3 con CnnPolicy PPO,
    supporto automatico GPU (CUDA/Colab T4) con batching CNN e reward originale
    dei tasselli trasparente e scalabile (`tile_reward_scale`).
    """
    if n_envs is not None:
        num_envs = n_envs
    if crea_gif is not None:
        crea_gif_evoluzione = crea_gif

    mission_cfg = _validate_mission(mission)
    resolved_device = resolve_device(device)
    hw_info = stato_hardware(resolved_device, verbose=False)
    is_cuda = bool(hw_info["is_cuda"])

    if isinstance(num_envs, str) and num_envs.strip().lower() == "auto":
        if sys.platform.startswith("linux"):
            eff_num_envs = min(4, max(2, os.cpu_count() or 2))
        else:
            eff_num_envs = 2 if is_cuda else 1
    else:
        eff_num_envs = max(1, int(num_envs))

    eff_crop_hud = (
        bool(cnn_calibration.get("crop_hud", False))
        if (crop_hud is None and cnn_calibration)
        else bool(crop_hud or False)
    )
    eff_tile_scale = float(tile_reward_scale)
    eff_time_pen = bool(include_original_time_penalty)
    dev_label = f"CUDA: {hw_info['gpu_name']}" if is_cuda else f"CPU ({hw_info['cpu_count']} core)"

    tag_str = f" - {nome_run}" if nome_run else ""
    print("═════════════════════════════════════════════════════════════════════")
    print(f" 🏎️  AVVIO ESPERIMENTO DIDATTICO: CAR RACING ({mission}){tag_str}")
    print(f" • Hardware:         {dev_label}  |  Ambienti paralleli: {eff_num_envs}")
    print(f" • Timesteps Totali: {total_timesteps:,}  |  Frame Skip: {frame_skip}")
    print(f" • Learning Rate:    {learning_rate}  |  Seed: {seed}")
    print(
        f" • Reward nativa:    tile_reward_scale={eff_tile_scale} "
        f"| penalità tempo (-0.1/frame): {'ON' if eff_time_pen else 'OFF'}"
    )
    print("═════════════════════════════════════════════════════════════════════\n")

    prefix = nome_run or "run_carracing"
    if output_dir is not None:
        run_dir = Path(output_dir)
        run_dir.mkdir(parents=True, exist_ok=True)
    else:
        run_dir = create_run_directory(prefix=prefix)

    # 1. Estrazione info CNN, validazione, spostamento su dispositivo ottimale e salvataggio pesi
    cnn_info: dict[str, Any] = {}
    if cnn_calibration:
        for k in ("r2_score", "val_mse", "val_mae", "n_params", "crop_hud", "architecture", "epochs", "n_samples", "device"):
            if k in cnn_calibration:
                cnn_info[k] = cnn_calibration[k]
    if reward_cnn is not None:
        reward_cnn.to(resolved_device)
        reward_cnn.eval()
        valida_reward_cnn(reward_cnn, crop_hud=eff_crop_hud)
        if reward_fn is None:
            reward_fn = make_cnn_reward_fn(reward_cnn, crop_hud=eff_crop_hud)
            print("ℹ️ Nessuna custom_reward esplicita: creata automaticamente con make_cnn_reward_fn(reward_cnn).")
        cnn_info["architecture"] = descrivi_cnn(reward_cnn)
        cnn_info["n_params"] = conta_parametri_cnn(reward_cnn)
        cnn_info["crop_hud"] = eff_crop_hud
        cnn_info["device"] = str(resolved_device)
        try:
            torch.save(reward_cnn.state_dict(), str(run_dir / "reward_cnn_weights.pt"))
        except Exception:
            pass

    # 2. Ambiente vettoriale + agente PPO con CnnPolicy
    vec_env = make_parallel_envs(
        num_envs=eff_num_envs,
        mission=mission,
        reward_fn=reward_fn,
        reward_cnn=reward_cnn,
        crop_hud=eff_crop_hud,
        frame_skip=frame_skip,
        seed=seed,
        use_reward_norm=use_reward_norm,
        tile_reward_scale=eff_tile_scale,
        include_original_time_penalty=eff_time_pen,
    )
    model = create_ppo_agent(
        env=vec_env,
        learning_rate=learning_rate,
        total_timesteps=total_timesteps,
        seed=seed,
        device=resolved_device,
    )

    milestone_interval = max(2_000, total_timesteps // 4)
    cb = CarRacingRewardTrackerCallback(
        total_timesteps=total_timesteps,
        window_size=10,
        save_checkpoints=True,
        checkpoint_dir=run_dir,
        milestone_freq=milestone_interval,
    )

    # 3. Training
    try:
        model.learn(
            total_timesteps=total_timesteps,
            callback=cb,
            progress_bar=False,
        )
    except KeyboardInterrupt:
        print("\n[play2learn] Addestramento interrotto manualmente dall'utente: salvo checkpoint e valutazione...")
    finally:
        vec_env.close()

    completed_steps = max(1, int(getattr(model, "num_timesteps", total_timesteps)))

    # 4. Checkpoint finale e best
    final_model_path = run_dir / "final_model.zip"
    model.save(str(final_model_path))
    best_model_path = run_dir / "best_model.zip"
    if not best_model_path.exists():
        model.save(str(best_model_path))
    elif getattr(cb, "best_success_rate", -1.0) > getattr(cb, "current_moving_success_rate", 0.0) + 5.0:
        try:
            best_loaded = PPO.load(str(best_model_path), device=resolved_device)
            model.policy.load_state_dict(best_loaded.policy.state_dict())
            print(
                f"[play2learn] Ripristinato per la valutazione il miglior snapshot "
                f"(picco successo mobile: {cb.best_success_rate:.1f}%)."
            )
        except Exception:
            pass

    # 5. Valutazione e registrazione video
    n_eval = max(1, int(eval_episodes))
    seeds = EVAL_SEEDS[:n_eval] if n_eval <= len(EVAL_SEEDS) else [42 + i * 37 for i in range(n_eval)]
    print(f"\n🔍 Valutazione finale su {len(seeds)} circuiti di collaudo...")
    eval_metrics = evaluate_and_record(
        model=model,
        mission=mission,
        reward_fn=reward_fn,
        output_dir=run_dir,
        eval_seeds=seeds,
        max_steps=max_eval_steps,
        frame_skip=frame_skip,
        tile_reward_scale=eff_tile_scale,
        include_original_time_penalty=eff_time_pen,
    )

    # 6. Timelapse MP4 evoluzione
    gif_path = None
    snapshots = getattr(cb, "milestone_snapshots", [])
    if crea_gif_evoluzione and snapshots:
        timelapse_out = run_dir / "evoluzione_apprendimento.mp4"
        try:
            gif_path = crea_gif_evoluzione_apprendimento(
                milestones=snapshots,
                model=model,
                output_path=timelapse_out,
                mission=mission,
                seed=seed,
                frame_skip=frame_skip,
            )
            if gif_path:
                print(f"🎬 Timelapse evoluzione generato: {gif_path.name}")
        except Exception as exc:
            print(f"[play2learn] Avviso generazione timelapse: {exc}")

    # 7. Grafico telemetria e metadati
    target_pct = float(mission_cfg.get("lap_complete_percent", 0.80)) * 100.0
    telemetry_img = run_dir / "telemetria_esperimento.png"
    history = eval_metrics.get("history", [])
    if history:
        try:
            plot_carracing_telemetry(history, output_path=telemetry_img, target_progress=target_pct)
        except Exception as exc:
            print(f"[play2learn] Avviso plot telemetria: {exc}")

    reward_source_code = None
    if reward_fn is not None:
        try:
            import textwrap
            reward_source_code = textwrap.dedent(inspect.getsource(reward_fn))
            atomic_write_text(
                run_dir / "reward_function.py",
                f'"""\nFunzione di Reward per {run_dir.name}\n"""\n\n{reward_source_code}\n',
            )
        except Exception:
            pass

    mission_title = mission_cfg.get("nome", mission)
    metadata = {
        "timestamp": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "mission": {"key": mission, "title": mission_title},
        "mission_name": mission,
        "nome_run": nome_run,
        "tag": nome_run,
        "total_timesteps": completed_steps,
        "target_timesteps": total_timesteps,
        "learning_rate": learning_rate,
        "seed": seed,
        "frame_skip": frame_skip,
        "device": str(resolved_device),
        "num_envs": int(eff_num_envs),
        "tile_reward_scale": float(eff_tile_scale),
        "include_original_time_penalty": bool(eff_time_pen),
        "crop_hud": bool(eff_crop_hud),
        "cnn_info": cnn_info,
        "eval_metrics": eval_metrics,
        "history": history,
        "run_dir": str(run_dir),
        "dir_path": str(run_dir),
        "gif_path": str(gif_path) if gif_path else None,
        "telemetry_img": str(telemetry_img) if telemetry_img.exists() else None,
        "reward_source_code": reward_source_code,
    }
    save_run_metadata(run_dir, metadata)

    # 8. Report PDF, HTML, MD
    report_title = f"Esperimento Car Racing - {nome_run}" if nome_run else "Esperimento Car Racing (CNN Reward)"
    rep_files = genera_report_esperimento(run_dir, metadata=metadata, titolo=report_title)

    # 9. Archiviazione automatica in runs/successi/ se >= 80%
    succ_rate = float(eval_metrics.get("success_rate", eval_metrics.get("eval_success_rate", 0.0)))
    if succ_rate >= 80.0:
        try:
            succ_root = run_dir.parent / "successi"
            succ_root.mkdir(parents=True, exist_ok=True)
            succ_dest = unique_dir(succ_root, run_dir.name)
            shutil.copytree(run_dir, succ_dest, dirs_exist_ok=True)
            idx_file = succ_root / "index.json"
            succ_idx = json.loads(idx_file.read_text(encoding="utf-8")) if idx_file.exists() else []
            if not isinstance(succ_idx, list):
                succ_idx = []
            succ_idx.insert(0, {
                "run_id": run_dir.name,
                "nome": nome_run or mission,
                "mission": mission_title,
                "success_rate": succ_rate,
                "mean_progress": float(eval_metrics.get("mean_progress", 0.0)),
                "max_progress": float(eval_metrics.get("max_progress", 0.0)),
                "timestamp": metadata["timestamp"],
                "dir_path": str(succ_dest),
            })
            atomic_write_json(idx_file, succ_idx)
            print(f"🏆 Obiettivo >= 80% raggiunto! Esperimento archiviato in: {succ_dest}")
        except Exception as exc:
            print(f"[play2learn] Avviso archiviazione successi: {exc}")

    print(diagnose_car_racing_behavior(eval_metrics))

    if display_in_notebook:
        display_notebook_summary(
            plot_path=telemetry_img if telemetry_img.exists() else None,
            videos=eval_metrics.get("video_paths", []),
            success_videos=eval_metrics.get("success_videos", []),
            failure_videos=eval_metrics.get("failure_videos", []),
            gif_path=gif_path,
        )
        _display_report_popup(run_dir, rep_files, succ_rate)

    res = LabResult(metadata)
    res["model"] = model
    res["eval_metrics"] = eval_metrics
    res["dir_path"] = run_dir
    res["run_dir"] = run_dir
    res["plot_path"] = telemetry_img
    res["recorded_videos"] = eval_metrics.get("video_paths", [])
    res["videos"] = eval_metrics.get("video_paths", [])
    res["success_videos"] = eval_metrics.get("success_videos", [])
    res["failure_videos"] = eval_metrics.get("failure_videos", [])
    res["gif_path"] = gif_path
    res["report_bundle"] = {"rep_files": rep_files}
    return res


def collauda_missione(
    model: Any,
    mission: str = "pista_scivolosa",
    eval_episodes: int = 6,
    seed: int = 42,
    reward_fn: Optional[Callable] = None,
    output_dir: Optional[str | Path] = None,
    display_in_notebook: bool = False,
    frame_skip: int = DEFAULT_FRAME_SKIP,
    tile_reward_scale: float = 1.0,
    include_original_time_penalty: bool = True,
    **kwargs: Any,
) -> dict[str, Any]:
    """Collauda un modello Car Racing già addestrato su un circuito alternativo."""
    _validate_mission(mission)
    print(f"\n🏁 Collaudo Modello Car Racing sul circuito: '{mission}'...")
    out_p = Path(output_dir) if output_dir is not None else None
    if out_p is None and display_in_notebook:
        out_p = create_run_directory(prefix=f"collaudo_{mission}")

    results = evaluate_and_record(
        model=model,
        mission=mission,
        reward_fn=reward_fn,
        output_dir=out_p,
        eval_seeds=[seed + i * 29 for i in range(eval_episodes)],
        frame_skip=frame_skip,
        tile_reward_scale=tile_reward_scale,
        include_original_time_penalty=include_original_time_penalty,
    )
    print(diagnose_car_racing_behavior(results))
    if display_in_notebook:
        display_notebook_summary(
            videos=results.get("video_paths", []),
            success_videos=results.get("success_videos", []),
            failure_videos=results.get("failure_videos", []),
        )
    return results


def _load_carracing_model(run_dir: Path) -> Any:
    if not _SB3_AVAILABLE or not run_dir.exists():
        return None
    dev = resolve_device("auto")
    for fname in ("best_model.zip", "final_model.zip"):
        cand = run_dir / fname
        if cand.exists():
            return PPO.load(str(cand), device=dev)
    zips = [z for z in run_dir.glob("*.zip") if "reward_cnn" not in z.name]
    if zips:
        return PPO.load(str(zips[0]), device=dev)
    return None


def _resolve_mission_key(meta: dict[str, Any]) -> str:
    raw = meta.get("mission") or meta.get("mission_name") or "circuito_standard"
    key = str(raw.get("key", "circuito_standard")) if isinstance(raw, dict) else str(raw)
    return key if key in MISSIONS else "circuito_standard"


def _esegui_valutazione_comparativa_carracing(
    run_dir_a: Path,
    run_dir_b: Path,
    label_a: str,
    label_b: str,
    mission_a: str = "circuito_standard",
    mission_b: str = "circuito_standard",
    n_episodes: int = 4,
    video_seeds: Optional[list[int]] = None,
    output_dir: Optional[Path] = None,
    frame_skip: int = DEFAULT_FRAME_SKIP,
    frame_skip_a: Optional[int] = None,
    frame_skip_b: Optional[int] = None,
    max_steps: Optional[int] = None,
) -> dict[str, Any]:
    model_a = _load_carracing_model(run_dir_a)
    model_b = _load_carracing_model(run_dir_b)
    if model_a is None or model_b is None:
        return {}

    m_a = mission_a if mission_a in MISSIONS else "circuito_standard"
    m_b = mission_b if mission_b in MISSIONS else "circuito_standard"
    fs_a = max(1, int(frame_skip_a if frame_skip_a is not None else frame_skip))
    fs_b = max(1, int(frame_skip_b if frame_skip_b is not None else frame_skip))
    eff_max_steps_a = int(max_steps) if max_steps is not None else max(250, 1000 // fs_a)
    eff_max_steps_b = int(max_steps) if max_steps is not None else max(250, 1000 // fs_b)
    seeds = [100 + i * 29 for i in range(max(1, int(n_episodes)))]
    v_seeds = video_seeds if video_seeds is not None else [42]
    out_root = Path(output_dir) if output_dir is not None else get_default_runs_dir()
    out_root.mkdir(parents=True, exist_ok=True)

    pred_a = _make_predict_fn(model_a)
    pred_b = _make_predict_fn(model_b)

    def _run_eval_ep(env: gym.Env, pred_fn: Callable, s: int, ep_max_steps: int) -> tuple[bool, float]:
        obs, _ = env.reset(seed=s)
        steps = 0
        info: dict[str, Any] = {}
        while steps < ep_max_steps:
            obs, _, term, trunc, info = env.step(pred_fn(obs, True))
            steps += 1
            if term or trunc:
                break
        telem = info.get("telemetry", {})
        prog = float(telem.get("progress", info.get("track_progress", 0.0)))
        return bool(telem.get("is_success", info.get("is_success", False))), prog

    env_a = _make_single_env(mission=m_a, render_mode=None, frame_skip=fs_a)
    env_b = env_a if (m_a == m_b and fs_a == fs_b) else _make_single_env(mission=m_b, render_mode=None, frame_skip=fs_b)

    progs_a: list[float] = []
    progs_b: list[float] = []
    succ_a = succ_b = wins_a = wins_b = ties = 0

    try:
        for s in seeds:
            ok_a, p_a = _run_eval_ep(env_a, pred_a, s, eff_max_steps_a)
            ok_b, p_b = _run_eval_ep(env_b, pred_b, s, eff_max_steps_b)
            succ_a += int(ok_a)
            succ_b += int(ok_b)
            progs_a.append(p_a)
            progs_b.append(p_b)
            if ok_a and not ok_b:
                wins_a += 1
            elif ok_b and not ok_a:
                wins_b += 1
            elif p_a > p_b + 2.0:
                wins_a += 1
            elif p_b > p_a + 2.0:
                wins_b += 1
            else:
                ties += 1
    finally:
        env_a.close()
        if env_b is not env_a:
            env_b.close()

    video_paths: list[Path] = []
    try:
        def _record_frames(m_key: str, pred_fn: Callable, s: int, fs: int, ep_max_steps: int) -> tuple[list[np.ndarray], bool, float]:
            frames: list[np.ndarray] = []
            env_r = _make_single_env(mission=m_key, render_mode="rgb_array", frame_skip=fs)
            try:
                with RENDER_LOCK:
                    obs, _ = env_r.reset(seed=s)
                    f0 = env_r.render()
                    if f0 is not None:
                        frames.append(f0)
                    steps = 0
                    info: dict[str, Any] = {}
                    while steps < ep_max_steps:
                        obs, _, term, trunc, info = env_r.step(pred_fn(obs, True))
                        steps += 1
                        f = env_r.render()
                        if f is not None:
                            frames.append(f)
                        if term or trunc:
                            break
                telem = info.get("telemetry", {})
                prog = float(telem.get("progress", info.get("track_progress", 0.0)))
                ok = bool(telem.get("is_success", info.get("is_success", False)))
                return frames, ok, prog
            finally:
                env_r.close()

        for vs in v_seeds:
            frames_a, ok_va, p_va = _record_frames(m_a, pred_a, vs, fs_a, eff_max_steps_a)
            frames_b, ok_vb, p_vb = _record_frames(m_b, pred_b, vs, fs_b, eff_max_steps_b)
            tag_a = f"{label_a[:16]} ({'OK' if ok_va else 'FAIL'} | {p_va:.0f}%)"
            tag_b = f"{label_b[:16]} ({'OK' if ok_vb else 'FAIL'} | {p_vb:.0f}%)"
            out_v = out_root / f"confronto_corsa_seed{vs}.mp4"
            create_split_screen_comparison_mp4(
                frames_a=frames_a,
                frames_b=frames_b,
                label_a=tag_a,
                label_b=tag_b,
                output_path=out_v,
                fps=max(1, 50 // max(1, min(fs_a, fs_b))),
                target_height=240,
            )
            if out_v.exists():
                video_paths.append(out_v)
    except Exception as exc:
        print(f"[play2learn] Avviso split-screen Car Racing saltato: {exc}")

    return {
        "n_episodes": len(seeds),
        "rate_a": (succ_a / len(seeds)) * 100.0,
        "rate_b": (succ_b / len(seeds)) * 100.0,
        "mean_prog_a": float(np.mean(progs_a)) if progs_a else 0.0,
        "mean_prog_b": float(np.mean(progs_b)) if progs_b else 0.0,
        "wins_a": wins_a,
        "wins_b": wins_b,
        "ties": ties,
        "video_paths": video_paths,
    }


def confronta_run(
    lista_risultati: Sequence[LabResult | dict[str, Any]] | str,
    output_image_path: Optional[Path | str] = None,
    esegui_sfida_video: bool = True,
    n_episodi_sfida: int = 4,
    video_seeds: Optional[list[int]] = None,
    **kwargs: Any,
) -> dict[str, Any]:
    """Confronta due o più run Car Racing (tabella, grafico 2x2 e sfida split-screen)."""
    if not lista_risultati:
        print("[play2learn] Fornisci almeno un risultato da confrontare.")
        return {}

    eff_runs_dir = get_default_runs_dir()
    if isinstance(lista_risultati, str):
        raw_items: list[Any] = [x.strip() for x in lista_risultati.replace(";", ",").split(",") if x.strip()]
    elif isinstance(lista_risultati, (list, tuple)):
        raw_items = list(lista_risultati)
    else:
        raw_items = [lista_risultati]

    resolved_runs: list[dict[str, Any]] = []
    unresolved: list[str] = []

    for item in raw_items:
        if isinstance(item, LoadedFavorite):
            meta = dict(item.metadata)
            if not meta.get("nome_run"):
                meta["nome_run"] = item.entry.get("nome", item.dir_path.name)
            meta["dir_path"] = str(item.dir_path)
            meta["run_dir"] = str(item.dir_path)
            resolved_runs.append(meta)
        elif isinstance(item, (dict, LabResult)):
            resolved_runs.append(dict(item))
        elif isinstance(item, (str, Path)):
            p = Path(item)
            if p.exists() and p.is_dir() and (p / "run_metadata.json").exists():
                meta = load_run_metadata(p)
                meta.setdefault("dir_path", str(p))
                resolved_runs.append(meta)
            else:
                target_dir = find_run_by_timestamp(str(item), eff_runs_dir)
                if target_dir is None:
                    matches = [
                        m for m in eff_runs_dir.glob(f"*{item}*")
                        if m.is_dir() and (m / "run_metadata.json").exists()
                    ]
                    if matches:
                        target_dir = matches[0]
                if target_dir and target_dir.exists():
                    meta = load_run_metadata(target_dir)
                    meta.setdefault("dir_path", str(target_dir))
                    resolved_runs.append(meta)
                else:
                    unresolved.append(str(item))

    if unresolved:
        print(f"⚠️ Impossibile trovare le seguenti run: {', '.join(unresolved)}")
    if not resolved_runs:
        print("[play2learn] Nessun dato valido per il confronto.")
        return {}

    save_img = Path(output_image_path) if output_image_path else eff_runs_dir / "confronto_carracing.png"
    try:
        plot_comparison(resolved_runs, save_path=save_img)
    except Exception:
        pass

    print("══════════════════════════════════════════════════════════════════════════════════")
    print(f"{'TIMESTAMP':<18} | {'CIRCUITO':<22} | {'SUCC %':<8} | {'PROGR MED':<10} | {'PROGR MAX'}")
    print("──────────────────────────────────────────────────────────────────────────────────")
    for r in resolved_runs:
        metrics = r.get("eval_metrics", {})
        miss_data = r.get("mission", "circuito_standard")
        miss = (miss_data.get("title", miss_data.get("key", "")) if isinstance(miss_data, dict) else str(miss_data))[:20]
        run_path_str = str(r.get("dir_path", r.get("run_dir", "")))
        ts_m = re.search(r"(\d{8}_\d{6})", run_path_str)
        ts = ts_m.group(1) if ts_m else str(r.get("timestamp", ""))[:19]
        print(
            f"{ts:<18} | {miss:<22} | "
            f"{metrics.get('success_rate', metrics.get('eval_success_rate', 0.0)):>6.1f}%  | "
            f"{metrics.get('mean_progress', 0.0):>8.1f}%  | "
            f"{metrics.get('max_progress', 0.0):>6.1f}%"
        )
    print("══════════════════════════════════════════════════════════════════════════════════")

    extended_results: dict[str, Any] = {}
    if esegui_sfida_video and len(resolved_runs) >= 2:
        r_a, r_b = resolved_runs[0], resolved_runs[1]
        dir_a = Path(r_a.get("dir_path", r_a.get("run_dir", "")))
        dir_b = Path(r_b.get("dir_path", r_b.get("run_dir", "")))
        if dir_a.exists() and dir_b.exists():
            label_a = str(r_a.get("nome_run") or r_a.get("tag") or dir_a.name)
            label_b = str(r_b.get("nome_run") or r_b.get("tag") or dir_b.name)
            m_a = _resolve_mission_key(r_a)
            m_b = _resolve_mission_key(r_b)
            fs_a = int(r_a.get("frame_skip", DEFAULT_FRAME_SKIP))
            fs_b = int(r_b.get("frame_skip", DEFAULT_FRAME_SKIP))
            print(f"\n⚔️ Avvio sfida testa a testa Car Racing su {n_episodi_sfida} circuiti identici...")
            extended_results = _esegui_valutazione_comparativa_carracing(
                run_dir_a=dir_a,
                run_dir_b=dir_b,
                label_a=label_a,
                label_b=label_b,
                mission_a=m_a,
                mission_b=m_b,
                n_episodes=n_episodi_sfida,
                video_seeds=video_seeds,
                output_dir=save_img.parent,
                frame_skip_a=fs_a,
                frame_skip_b=fs_b,
            )
            if extended_results:
                print(
                    f"🏁 Esito sfida: {label_a} {extended_results['wins_a']} - {extended_results['wins_b']} {label_b} "
                    f"(pareggi: {extended_results['ties']}) | "
                    f"Progresso medio: {extended_results['mean_prog_a']:.1f}% vs {extended_results['mean_prog_b']:.1f}%"
                )

    try:
        from IPython.display import HTML, Image, display
        if save_img.exists():
            display(Image(filename=str(save_img)))
        if extended_results.get("video_paths"):
            cards = []
            for vp in extended_results["video_paths"]:
                if Path(vp).exists():
                    b64 = base64.b64encode(Path(vp).read_bytes()).decode("ascii")
                    cards.append(
                        f'<div style="margin:8px; text-align:center; background:#1e293b; padding:10px; border-radius:8px; border:1.5px solid #38bdf8;">'
                        f'<div style="color:#38bdf8; font-weight:bold; font-size:13px; margin-bottom:6px;">🎬 {html.escape(Path(vp).stem)}</div>'
                        f'<video width="520" controls autoplay loop muted playsinline style="border-radius:6px; max-width:100%;">'
                        f'<source src="data:video/mp4;base64,{b64}" type="video/mp4"></video></div>'
                    )
            if cards:
                display(HTML(f'<div style="display:flex; flex-wrap:wrap; justify-content:center;">{"".join(cards)}</div>'))
    except Exception:
        pass

    return {"runs": resolved_runs, "comparison_plot": save_img, "head_to_head": extended_results}


comprimi_runs = comprimi_archivio
mostra_cronologia_run = mostra_cronologia
