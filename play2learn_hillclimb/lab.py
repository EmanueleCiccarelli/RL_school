"""
Modulo Orchestratore Principale per Play2Learn Hill Climb Racing.
Fornisce l'interfaccia didattica unificata `run_lab()` e le funzioni di supporto
per gli esperimenti, la visualizzazione e il confronto nei notebook degli studenti.
"""

from __future__ import annotations

# Fix preventivo e definitivo per PyTorch / Sympy in Python 3.13 (Google Colab)
import sys
try:
    import sympy
    import sympy.logic
    import sympy.logic.boolalg
    sympy.logic = sympy.logic
    sympy.logic.boolalg = sympy.logic.boolalg
    sys.modules["sympy"].logic = sympy.logic
    sys.modules["sympy.logic"] = sympy.logic
    sys.modules["sympy.logic.boolalg"] = sympy.logic.boolalg
    import torch.utils._sympy.numbers
except Exception:
    pass

import copy
import datetime
from pathlib import Path
from typing import Any, Callable, Optional, Sequence
import numpy as np

import gymnasium as gym

try:
    from stable_baselines3 import PPO
    _SB3_AVAILABLE = True
except ImportError:
    PPO = Any  # type: ignore
    _SB3_AVAILABLE = False

try:
    import matplotlib.pyplot as plt
    _MPL_AVAILABLE = True
except ImportError:
    _MPL_AVAILABLE = False

from play2learn_hillclimb.config import (
    ENV_ID,
    MISSIONS,
    DEFAULT_TIMESTEPS,
    TARGET_DISTANCE_SUCCESS,
)
from play2learn_hillclimb.environment import (
    make_parallel_envs,
    _make_single_env,
    HillClimbRewardWrapper,
    classify_hill_climb_outcome,
    _validate_mission,
)
from play2learn_core.evaluator import (
    make_fast_predictor,
    create_split_screen_comparison_mp4,
    RENDER_LOCK,
)
from play2learn_hillclimb.agent import (
    create_ppo_agent,
    HillClimbRewardTrackerCallback,
)
from play2learn_hillclimb.evaluator import (
    evaluate_and_record,
    crea_gif_evoluzione_apprendimento,
)
from play2learn_hillclimb.diagnostics import diagnose_hill_climb_behavior
from play2learn_hillclimb.visualizer import (
    mostra_mappa_ambiente,
    plot_hill_telemetry,
    display_notebook_summary,
    plot_comparison,
)
from play2learn_hillclimb.storage import (
    BASE_RUNS_DIR,
    get_default_runs_dir,
    create_run_directory,
    comprimi_archivio,
    find_run_by_timestamp,
    load_run_metadata,
    save_run_metadata,
)
from play2learn_hillclimb.favorites import (
    salva_nei_preferiti,
    mostra_preferiti,
    carica_preferito,
    LoadedFavorite,
)
from play2learn_hillclimb.reporting import (
    genera_report_esperimento,
    genera_report_da_timestamp,
    mostra_cronologia,
)


def _display_report_popup(run_dir: Path, rep_files: dict[str, Path], succ_rate: float) -> None:
    """Mostra un box notifica interattivo nel Notebook per il report e i file generati."""
    try:
        from IPython.display import HTML, display
        import html
        pdf_f = rep_files.get("pdf") or rep_files.get("pdf_path") or (run_dir / "scheda_esperimento.pdf")
        html_f = rep_files.get("html") or rep_files.get("html_path") or (run_dir / "report_esperimento.html")
        md_f = rep_files.get("md") or rep_files.get("md_path") or (run_dir / "report_esperimento.md")

        pdf_name = html.escape(Path(pdf_f).name)
        html_name = html.escape(Path(html_f).name)
        md_name = html.escape(Path(md_f).name)
        run_name = html.escape(run_dir.name)

        is_winner = succ_rate >= 80.0
        header_color = "#1b5e20" if is_winner else "#0d47a1"
        border_color = "#2e7d32" if is_winner else "#1565c0"
        bg_gradient = (
            "linear-gradient(135deg, #e8f5e9 0%, #c8e6c9 100%)"
            if is_winner
            else "linear-gradient(135deg, #e3f2fd 0%, #bbdefb 100%)"
        )
        title_text = "🏆 OBIETTIVO SCALATA RAGGIUNTO (&ge; 80%)!" if is_winner else "📊 REPORT TECNICO DELL'ESPERIMENTO PRONTO"
        sub_text = (
            "Traguardo degli 800m superato con successo nella maggioranza delle prove."
            if is_winner
            else "Scheda tecnica completa generata e archiviata per l'analisi didattica."
        )

        box_html = f"""
        <div style="background: {bg_gradient};
                    border: 2px solid {border_color}; border-radius: 12px; padding: 20px;
                    margin: 18px 0; font-family: sans-serif; box-shadow: 0 4px 15px rgba(0,0,0,0.12);">
            <div style="display:flex; align-items:center; margin-bottom:10px;">
                <span style="font-size:32px; margin-right:12px;">{'🏆' if is_winner else '🏎️'}</span>
                <div>
                    <h3 style="color:{header_color}; margin:0; font-size:18px;">
                        {title_text}
                    </h3>
                    <p style="color:{'#2e7d32' if is_winner else '#1976d2'}; margin:2px 0 0 0; font-size:13.5px;">
                        {sub_text}
                    </p>
                </div>
            </div>
            <div style="background:#ffffff; border-radius:8px; padding:12px 16px; margin-top:10px; font-size:13px; color:#333;">
                <div>📁 <strong>Cartella Esperimento:</strong> <code>{html.escape(str(run_dir))}</code></div>
                <div style="margin-top:5px;">📄 <strong>Scheda Tecnica PDF:</strong> <code>{pdf_name}</code></div>
                <div style="margin-top:5px;">🌐 <strong>Report HTML Interattivo:</strong> <code>{html_name}</code></div>
                <div style="margin-top:5px;">📝 <strong>Riepilogo Markdown:</strong> <code>{md_name}</code></div>
                <div style="margin-top:5px;">🎬 <strong>Video di Valutazione:</strong> archiviati in <code>{html.escape(str(run_dir))}</code></div>
            </div>
            <div style="margin-top:12px; padding:10px 14px; background:#fff9c4; border-radius:8px; border-left:4px solid #fbc02d; font-size:12.8px; color:#5d4037;">
                ⭐ <strong>I Tuoi Preferiti:</strong> Puoi salvare questa run tra i tuoi preferiti con:<br>
                <code>risultati.salva_preferito("Mio_Assetto_Top", note="Ottima stabilità e scalata pulita")</code>
            </div>
        </div>
        """
        display(HTML(box_html))
    except Exception:
        pass


class LabResult(dict):
    """
    Oggetto risultato didattico restituito da `run_lab`.
    Permette l'accesso sia come dizionario che come attributi (es. res.eval_metrics).
    """

    def __getattr__(self, name: str) -> Any:
        try:
            return self[name]
        except KeyError:
            raise AttributeError(f"'LabResult' object has no attribute '{name}'")

    def __setattr__(self, name: str, value: Any) -> None:
        self[name] = value

    def mostra_evoluzione(self) -> None:
        """Visualizza la GIF animata dell'evoluzione dell'apprendimento su Colab o Jupyter."""
        gif_path = self.get("gif_path")
        if gif_path is not None and Path(gif_path).exists():
            try:
                from IPython.display import display, Image  # type: ignore
                display(Image(filename=str(gif_path)))
            except Exception:
                print(f"[play2learn] GIF salvata in: {gif_path}")
        else:
            print("[play2learn] Nessuna animazione GIF registrata per questa run.")

    def mostra_corsa(self, indice: int = 0) -> None:
        """Visualizza uno dei video di prova registrati."""
        videos = self.get("recorded_videos", []) or self.get("video_paths", []) or self.get("videos", [])
        if videos and 0 <= indice < len(videos):
            display_notebook_summary(plot_path=self.get("plot_path"), videos=[videos[indice]])
        else:
            print(f"[play2learn] Nessun video trovato all'indice {indice}.")

    def mostra_video(self, indice: int = 0) -> None:
        """Alias per mostra_corsa()."""
        self.mostra_corsa(indice=indice)

    def mostra_report(self) -> None:
        """Visualizza l'HTML del report direttamente nel notebook."""
        bundle = self.get("report_bundle", {})
        rep_files = bundle.get("rep_files", {})
        html_p = rep_files.get("html") or rep_files.get("html_path")
        if html_p is None:
            run_dir = Path(self.get("dir_path", self.get("run_dir", ".")))
            cand = run_dir / "report_esperimento.html"
            if cand.exists():
                html_p = cand
        if html_p and Path(html_p).exists():
            try:
                from IPython.display import HTML, display
                content = Path(html_p).read_text(encoding="utf-8")
                display(HTML(content))
            except Exception as e:
                print(f"[play2learn] Impossibile visualizzare il report HTML: {e}")
        else:
            print("[play2learn] Nessun file HTML di report trovato.")

    def salva_preferito(self, nome_personalizzato: str = "Mio_Preferito", note: str = "", **kwargs: Any) -> dict[str, Any]:
        """Salva la run nel catalogo dei preferiti personali."""
        run_dir = Path(self.get("dir_path", self.get("run_dir", ".")))
        return salva_nei_preferiti(run_dir=run_dir, nome=nome_personalizzato, note=note)

    def genera_report(
        self,
        titolo: str = "Esperimento Hill Climb Racing",
        autore: str = "Studente Play2Learn",
        note: str = "",
        mostra_a_video: bool = True,
        **kwargs: Any,
    ) -> dict[str, Path]:
        """Rigenera la scheda tecnica dell'esperimento."""
        run_dir = Path(self.get("dir_path", self.get("run_dir", ".")))
        rep = genera_report_esperimento(
            run_dir=run_dir,
            metadata=dict(self),
            titolo=titolo,
            autore=autore,
            note=note,
        )
        self["report_bundle"] = {"rep_files": rep}
        metrics = self.get("eval_metrics", {})
        succ_rate = float(metrics.get("success_rate", metrics.get("eval_success_rate", 0.0)))
        if mostra_a_video:
            _display_report_popup(run_dir, rep, succ_rate)
        return rep


def run_lab(
    reward_fn: Optional[Callable] = None,
    mission: str = "campagna_standard",
    total_timesteps: int = DEFAULT_TIMESTEPS,
    nome_run: Optional[str] = None,
    num_envs: int = 1,
    learning_rate: float = 3e-4,
    crea_gif_evoluzione: bool = True,
    seed: int = 42,
    device: str = "cpu",
    output_dir: Optional[str | Path] = None,
    n_envs: Optional[int] = None,
    crea_gif: Optional[bool] = None,
    display_in_notebook: bool = True,
    use_reward_norm: bool = True,
    **kwargs: Any,
) -> LabResult:
    """
    Avvia l'esperimento didattico completo:
      1. Configura l'ambiente vettoriale con la custom_reward dello studente.
      2. Allena l'agente PPO visualizzando la barra di avanzamento e la telemetria live.
      3. Valuta le prestazioni su 20 seed deterministici.
      4. Registra video MP4 in streaming per le migliori scalate e i fallimenti.
      5. Genera la Scheda Tecnica (PDF, HTML5, Markdown) e il timelapse GIF.
    """
    if n_envs is not None:
        num_envs = n_envs
    if crea_gif is not None:
        crea_gif_evoluzione = crea_gif

    mission_cfg = _validate_mission(mission)
    tag_str = f" - {nome_run}" if nome_run else ""
    print("═════════════════════════════════════════════════════════════════════")
    print(f" 🏎️  AVVIO ESPERIMENTO DIDATTICO: HILL CLIMB RACING ({mission}){tag_str}")
    print(f" • Timesteps Totali: {total_timesteps:,}")
    print(f" • Learning Rate:    {learning_rate}")
    print(f" • Seed Casuale:     {seed}")
    print("═════════════════════════════════════════════════════════════════════\n")

    prefix = nome_run or "run_hillclimb"
    if output_dir is not None:
        run_dir = Path(output_dir)
        run_dir.mkdir(parents=True, exist_ok=True)
    else:
        run_dir = create_run_directory(prefix=prefix)

    # 1. Creazione ambiente vettoriale
    vec_env = make_parallel_envs(
        num_envs=num_envs,
        mission=mission,
        reward_fn=reward_fn,
        target_distance=TARGET_DISTANCE_SUCCESS,
        seed=seed,
        use_reward_norm=use_reward_norm,
    )

    # 2. Inizializzazione agente PPO
    model = create_ppo_agent(
        env=vec_env,
        learning_rate=learning_rate,
        total_timesteps=total_timesteps,
        seed=seed,
        device=device,
    )

    # 3. Tracciamento pietre miliari per il timelapse GIF (usando gli snapshot in RAM del callback)
    checkpoint_interval = max(10_000, total_timesteps // 5)
    cb = HillClimbRewardTrackerCallback(
        total_timesteps=total_timesteps,
        window_size=20,
        save_checkpoints=True,
        checkpoint_dir=run_dir,
        milestone_freq=checkpoint_interval,
    )

    # 4. Addestramento
    try:
        model.learn(
            total_timesteps=total_timesteps,
            callback=cb,
            progress_bar=False,
        )
    finally:
        vec_env.close()

    # 5. Salvataggio checkpoint modello finale e best
    final_model_path = run_dir / "final_model.zip"
    model.save(str(final_model_path))

    best_model_path = run_dir / "best_model.zip"
    if not best_model_path.exists():
        model.save(str(best_model_path))
    elif getattr(cb, "best_success_rate", -1.0) > getattr(cb, "current_moving_success_rate", 0.0) + 5.0:
        try:
            best_loaded = PPO.load(str(best_model_path), device=device)
            model.policy.load_state_dict(best_loaded.policy.state_dict())
            print(
                f"[play2learn] Ripristinato per la valutazione il miglior snapshot "
                f"(picco successo mobile: {cb.best_success_rate:.1f}%)."
            )
        except Exception:
            pass

    # 6. Valutazione e Registrazione Video
    print("\n🔍 Valutazione finale su 20 scenari di collaudo...")
    eval_metrics = evaluate_and_record(
        model=model,
        mission=mission,
        reward_fn=reward_fn,
        output_dir=run_dir,
        max_steps=1600,
        frame_skip=3,
    )

    # 7. Generazione GIF Evoluzione
    gif_path = None
    snapshots = getattr(cb, "milestone_snapshots", [])
    if crea_gif_evoluzione and snapshots:
        gif_out = run_dir / "evoluzione_apprendimento.gif"
        try:
            gif_path = crea_gif_evoluzione_apprendimento(
                milestones=snapshots,
                model=model,
                output_path=gif_out,
                mission=mission,
                seed=seed,
            )
            if gif_path:
                print(f"🎬 Timelapse GIF generato con successo: {gif_out.name}")
        except Exception as e:
            print(f"[play2learn] Avviso generazione GIF: {e}")

    # 8. Generazione grafico telemetria e Salvataggio Metadati
    telemetry_img = run_dir / "telemetria_esperimento.png"
    history = eval_metrics.get("history", [])
    if history and _MPL_AVAILABLE:
        try:
            plot_hill_telemetry(history, output_path=telemetry_img)
        except Exception as e:
            print(f"[play2learn] Avviso plot telemetria: {e}")

    # Estrazione codice sorgente custom_reward per il report e salvataggio su reward_function.py
    reward_source_code = None
    if reward_fn is not None:
        try:
            import inspect
            reward_source_code = inspect.getsource(reward_fn)
            from play2learn_core.storage import atomic_write_text
            atomic_write_text(
                run_dir / "reward_function.py",
                f'"""\nFunzione di Reward per {run_dir.name}\n"""\n\n{reward_source_code}\n',
            )
        except Exception:
            pass

    mission_title = MISSIONS.get(mission, {}).get("nome", mission)
    metadata = {
        "timestamp": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "mission": {"key": mission, "title": mission_title},
        "mission_name": mission,
        "nome_run": nome_run,
        "tag": nome_run,
        "total_timesteps": total_timesteps,
        "learning_rate": learning_rate,
        "seed": seed,
        "eval_metrics": eval_metrics,
        "history": history,
        "run_dir": str(run_dir),
        "dir_path": str(run_dir),
        "gif_path": str(gif_path) if gif_path else None,
        "telemetry_img": str(telemetry_img) if telemetry_img.exists() else None,
        "reward_source_code": reward_source_code,
    }
    save_run_metadata(run_dir, metadata)

    # 9. Generazione Scheda Tecnica e Report Completo
    report_title = f"Esperimento Hill Climb Racing - {nome_run}" if nome_run else "Esperimento Hill Climb Racing"
    rep_files = genera_report_esperimento(run_dir, metadata=metadata, titolo=report_title)

    # 9b. Archiviazione automatica in 'runs/successi/' se successo >= 80%
    succ_rate = float(eval_metrics.get("success_rate", eval_metrics.get("eval_success_rate", 0.0)))
    if succ_rate >= 80.0:
        try:
            import shutil
            from play2learn_core.storage import atomic_write_json, unique_dir
            succ_root = run_dir.parent / "successi"
            succ_root.mkdir(parents=True, exist_ok=True)
            succ_dest = unique_dir(succ_root, run_dir.name)
            shutil.copytree(run_dir, succ_dest, dirs_exist_ok=True)
            idx_file = succ_root / "index.json"
            try:
                import json
                succ_idx = json.loads(idx_file.read_text(encoding="utf-8")) if idx_file.exists() else []
                if not isinstance(succ_idx, list):
                    succ_idx = []
            except Exception:
                succ_idx = []
            succ_idx.insert(0, {
                "run_id": run_dir.name,
                "nome": nome_run or mission,
                "mission": mission_title,
                "success_rate": succ_rate,
                "mean_distance": float(eval_metrics.get("mean_distance", 0.0)),
                "max_distance": float(eval_metrics.get("max_distance", 0.0)),
                "timestamp": metadata["timestamp"],
                "dir_path": str(succ_dest),
            })
            atomic_write_json(idx_file, succ_idx)
            print(f"🏆 Obiettivo >= 80% raggiunto! Esperimento archiviato in: {succ_dest}")
        except Exception as exc:
            print(f"[play2learn] Avviso archiviazione successi: {exc}")

    # 10. Stampa diagnosi finale
    print(diagnose_hill_climb_behavior(eval_metrics))

    # 11. Visualizzazione interattiva nel Notebook (Dashboard telemetrica, Video e Popup)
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
    mission: str = "deserto_dune",
    eval_episodes: int = 10,
    seed: int = 42,
    reward_fn: Optional[Callable] = None,
    output_dir: Optional[str | Path] = None,
    display_in_notebook: bool = False,
    **kwargs: Any,
) -> dict[str, Any]:
    """Collauda un modello già addestrato su una missione specifica estrema."""
    _validate_mission(mission)
    print(f"\n🚗 Collaudo Modello su Missione Sfida: '{mission}'...")
    out_p = Path(output_dir) if output_dir is not None else None
    if out_p is None and display_in_notebook:
        out_p = create_run_directory(prefix=f"collaudo_{mission}")

    results = evaluate_and_record(
        model=model,
        mission=mission,
        reward_fn=reward_fn,
        output_dir=out_p,
        eval_seeds=[seed + i * 17 for i in range(eval_episodes)],
        max_steps=1600,
        frame_skip=3,
    )
    print(diagnose_hill_climb_behavior(results))
    if display_in_notebook:
        display_notebook_summary(
            videos=results.get("video_paths", []),
            success_videos=results.get("success_videos", []),
            failure_videos=results.get("failure_videos", []),
        )
    return results


def _load_hillclimb_model_from_run(run_dir: Path) -> Any:
    """Carica il checkpoint PPO da una cartella di run Hill Climb."""
    if not _SB3_AVAILABLE or not run_dir.exists():
        return None
    for fname in ("best_model.zip", "final_model.zip"):
        cand = run_dir / fname
        if cand.exists():
            return PPO.load(str(cand), device="cpu")
    zips = list(run_dir.glob("*.zip"))
    if zips:
        return PPO.load(str(zips[0]), device="cpu")
    return None


def _resolve_hillclimb_mission_key(meta: dict[str, Any]) -> str:
    raw = meta.get("mission") or meta.get("mission_name") or "campagna_standard"
    key = str(raw.get("key", "campagna_standard")) if isinstance(raw, dict) else str(raw)
    return key if key in MISSIONS else "campagna_standard"


def _esegui_valutazione_comparativa_hillclimb(
    run_dir_a: Path,
    run_dir_b: Path,
    label_a: str,
    label_b: str,
    mission_a: str = "campagna_standard",
    mission_b: str = "campagna_standard",
    n_episodes: int = 10,
    video_seeds: list[int] | None = None,
    output_dir: Optional[Path] = None,
    frame_skip: int = 3,
    max_steps: int = 1600,
) -> dict[str, Any]:
    """Valuta due modelli Hill Climb su seed identici e registra video split-screen."""
    model_a = _load_hillclimb_model_from_run(run_dir_a)
    model_b = _load_hillclimb_model_from_run(run_dir_b)
    if model_a is None or model_b is None:
        return {}

    m_a = mission_a if mission_a in MISSIONS else "campagna_standard"
    m_b = mission_b if mission_b in MISSIONS else "campagna_standard"
    seeds = [1000 + i * 17 for i in range(max(1, int(n_episodes)))]
    v_seeds = video_seeds if video_seeds is not None else [42, 137]
    out_root = Path(output_dir) if output_dir is not None else get_default_runs_dir()
    out_root.mkdir(parents=True, exist_ok=True)

    pred_a = make_fast_predictor(model_a)
    pred_b = make_fast_predictor(model_b)

    def _run_eval_ep(env: gym.Env, pred_fn: Callable, s: int) -> tuple[bool, float]:
        obs, _ = env.reset(seed=s)
        steps = 0
        info: dict[str, Any] = {}
        while steps < max_steps:
            act = pred_fn(obs, True)
            obs, _, term, trunc, info = env.step(act)
            steps += 1
            if term or trunc:
                break
        telem = info.get("telemetry", {})
        if not telem:
            uw = getattr(env, "unwrapped", env)
            ag = getattr(uw, "agent", None)
            car = getattr(ag, "car", None) if ag is not None else None
            is_dead = bool(getattr(ag, "dead", False)) or bool(getattr(car, "dead", False))
            dist = float(getattr(car, "max_distance", obs[0])) if car is not None else float(obs[0])
            is_succ = (not is_dead) and (dist >= TARGET_DISTANCE_SUCCESS)
            return is_succ, dist
        return bool(telem.get("is_success", False)), float(telem.get("distance", telem.get("max_distance", obs[0])))

    env_a = _make_single_env(mission=m_a, render_mode=None, frame_skip=frame_skip)
    env_b = env_a if m_a == m_b else _make_single_env(mission=m_b, render_mode=None, frame_skip=frame_skip)

    dists_a: list[float] = []
    dists_b: list[float] = []
    succ_a_cnt = 0
    succ_b_cnt = 0
    wins_a = 0
    wins_b = 0
    ties = 0

    try:
        for s in seeds:
            ok_a, d_a = _run_eval_ep(env_a, pred_a, s)
            ok_b, d_b = _run_eval_ep(env_b, pred_b, s)
            if ok_a:
                succ_a_cnt += 1
            if ok_b:
                succ_b_cnt += 1
            dists_a.append(d_a)
            dists_b.append(d_b)

            if ok_a and not ok_b:
                wins_a += 1
            elif ok_b and not ok_a:
                wins_b += 1
            elif d_a > d_b + 5.0:
                wins_a += 1
            elif d_b > d_a + 5.0:
                wins_b += 1
            else:
                ties += 1
    finally:
        env_a.close()
        if env_b is not env_a:
            env_b.close()

    video_paths: list[Path] = []
    try:
        def _record_frames(m_key: str, pred_fn: Callable, s: int) -> tuple[list[np.ndarray], bool, float]:
            frames: list[np.ndarray] = []
            env_r = _make_single_env(mission=m_key, render_mode="rgb_array", frame_skip=frame_skip)
            try:
                with RENDER_LOCK:
                    obs, _ = env_r.reset(seed=s)
                    f0 = env_r.render()
                    if f0 is not None:
                        frames.append(f0)
                    steps = 0
                    info: dict[str, Any] = {}
                    while steps < max_steps:
                        act = pred_fn(obs, True)
                        obs, _, term, trunc, info = env_r.step(act)
                        steps += 1
                        done = bool(term or trunc)
                        if (steps % 1 == 0 and steps <= max_steps) or done:
                            f = env_r.render()
                            if f is not None:
                                frames.append(f)
                        if done:
                            break
                telem = info.get("telemetry", {})
                if not telem:
                    uw = getattr(env_r, "unwrapped", env_r)
                    ag = getattr(uw, "agent", None)
                    car = getattr(ag, "car", None) if ag is not None else None
                    is_dead = bool(getattr(ag, "dead", False)) or bool(getattr(car, "dead", False))
                    dist = float(getattr(car, "max_distance", obs[0])) if car is not None else float(obs[0])
                    ok = (not is_dead) and (dist >= TARGET_DISTANCE_SUCCESS)
                else:
                    ok = bool(telem.get("is_success", False))
                    dist = float(telem.get("distance", telem.get("max_distance", obs[0])))
                return frames, ok, dist
            finally:
                env_r.close()

        for vs in v_seeds:
            frames_a, ok_va, d_va = _record_frames(m_a, pred_a, vs)
            frames_b, ok_vb, d_vb = _record_frames(m_b, pred_b, vs)
            tag_a = f"{label_a[:16]} ({'OK' if ok_va else 'FAIL'} | {d_va:.0f}m)"
            tag_b = f"{label_b[:16]} ({'OK' if ok_vb else 'FAIL'} | {d_vb:.0f}m)"
            out_v = out_root / f"confronto_corsa_seed{vs}.mp4"
            create_split_screen_comparison_mp4(
                frames_a=frames_a,
                frames_b=frames_b,
                label_a=tag_a,
                label_b=tag_b,
                output_path=out_v,
                fps=max(1, 60 // max(1, frame_skip)),
                target_height=240,
            )
            if out_v.exists():
                video_paths.append(out_v)
    except Exception as exc:
        print(f"[play2learn] Avviso: registrazione video split-screen Hill Climb saltata: {exc}")

    return {
        "n_episodes": len(seeds),
        "rate_a": (succ_a_cnt / len(seeds)) * 100.0,
        "rate_b": (succ_b_cnt / len(seeds)) * 100.0,
        "mean_dist_a": float(np.mean(dists_a)) if dists_a else 0.0,
        "mean_dist_b": float(np.mean(dists_b)) if dists_b else 0.0,
        "wins_a": wins_a,
        "wins_b": wins_b,
        "ties": ties,
        "video_paths": video_paths,
    }


def _mostra_dashboard_testa_a_testa_hillclimb(r_a: dict[str, Any], r_b: dict[str, Any], ext: dict[str, Any]) -> None:
    """Mostra la dashboard HTML interattiva di confronto testa a testa con video split-screen."""
    try:
        import base64
        import html as _html
        from IPython.display import HTML, display

        wins_a, wins_b, ties = ext["wins_a"], ext["wins_b"], ext["ties"]
        rate_a, rate_b = ext["rate_a"], ext["rate_b"]
        d_a, d_b = ext["mean_dist_a"], ext["mean_dist_b"]
        n_ep = ext["n_episodes"]
        name_a = _html.escape(str(r_a.get("nome_run") or r_a.get("tag") or "Run A"))
        name_b = _html.escape(str(r_b.get("nome_run") or r_b.get("tag") or "Run B"))

        winner_banner = (
            f"🏆 Vincitore Generale: <strong>{name_a}</strong> ({wins_a} vs {wins_b})"
            if wins_a > wins_b else
            (f"🏆 Vincitore Generale: <strong>{name_b}</strong> ({wins_b} vs {wins_a})" if wins_b > wins_a
             else "🤝 Pareggio Perfetto tra le due configurazioni!")
        )

        video_cards = []
        for vpath in ext.get("video_paths", []):
            if vpath.exists():
                b64 = base64.b64encode(vpath.read_bytes()).decode("ascii")
                v_name = vpath.stem.replace("confronto_corsa_", "Tracciato ").capitalize()
                video_cards.append(
                    f'<div style="margin:8px; text-align:center; background:#1e293b; padding:10px; border-radius:8px; border:1.5px solid #38bdf8;">'
                    f'<div style="font-weight:bold; color:#38bdf8; font-size:13px; margin-bottom:6px;">🎬 Sfida Split-Screen: {v_name}</div>'
                    f'<video width="560" controls autoplay loop muted playsinline style="border-radius:6px; max-width:100%;">'
                    f'<source src="data:video/mp4;base64,{b64}" type="video/mp4">'
                    f'</video></div>'
                )
        videos_html = f'<div style="display:flex; flex-wrap:wrap; justify-content:center; gap:12px; margin-top:14px;">{"".join(video_cards)}</div>' if video_cards else ""

        card_html = f"""
        <div style="font-family:'Segoe UI',sans-serif; background:#0b1120; color:#f8fafc; padding:18px; border-radius:12px; margin:20px 0; border:2px solid #38bdf8;">
            <h3 style="margin-top:0; color:#38bdf8; border-bottom:1px solid #1e293b; padding-bottom:8px;">⚔️ Sfida Diretta Hill Climb su {n_ep} Tracciati Identici</h3>
            <div style="font-size:15px; margin-bottom:14px; background:#1e293b; padding:10px 14px; border-radius:8px; color:#fef08a;">{winner_banner}</div>
            <table style="width:100%; border-collapse:collapse; font-size:13.5px; text-align:center; background:#111827;">
                <thead style="background:#1e293b; color:#38bdf8;">
                    <tr>
                        <th style="padding:10px; text-align:left;">Metrica ({n_ep} Prove)</th>
                        <th style="padding:10px;">🔵 {name_a}</th>
                        <th style="padding:10px;">🟢 {name_b}</th>
                        <th style="padding:10px;">Esito</th>
                    </tr>
                </thead>
                <tbody>
                    <tr style="border-bottom:1px solid #1f2937;">
                        <td style="padding:10px; text-align:left;">Tasso di Successo (&ge; 800m)</td>
                        <td style="padding:10px; font-weight:bold;">{rate_a:.1f}%</td>
                        <td style="padding:10px; font-weight:bold;">{rate_b:.1f}%</td>
                        <td style="padding:10px;">{f"+{rate_a-rate_b:.1f}% ({name_a})" if rate_a > rate_b else (f"+{rate_b-rate_a:.1f}% ({name_b})" if rate_b > rate_a else "Parità")}</td>
                    </tr>
                    <tr style="border-bottom:1px solid #1f2937;">
                        <td style="padding:10px; text-align:left;">Distanza Media</td>
                        <td style="padding:10px;">{d_a:.1f} m</td>
                        <td style="padding:10px;">{d_b:.1f} m</td>
                        <td style="padding:10px;">{f"+{d_a-d_b:.1f} m ({name_a})" if d_a > d_b else (f"+{d_b-d_a:.1f} m ({name_b})" if d_b > d_a else "Parità")}</td>
                    </tr>
                    <tr>
                        <td style="padding:10px; text-align:left;">Round Vinti</td>
                        <td style="padding:10px; font-weight:bold; color:#38bdf8;">{wins_a} / {n_ep}</td>
                        <td style="padding:10px; font-weight:bold; color:#10b981;">{wins_b} / {n_ep}</td>
                        <td style="padding:10px; color:#94a3b8;">{ties} pareggi</td>
                    </tr>
                </tbody>
            </table>
            {videos_html}
        </div>
        """
        display(HTML(card_html))
    except Exception:
        pass


def confronta_run(
    lista_risultati: Sequence[LabResult | dict[str, Any]] | str,
    output_image_path: Optional[Path | str] = None,
    esegui_sfida_video: bool = True,
    n_episodi_sfida: int = 10,
    video_seeds: Optional[list[int]] = None,
    **kwargs: Any,
) -> dict[str, Any]:
    """Mette a confronto le metriche, la telemetria, il grafico comparativo e video split-screen di più sessioni."""
    if not lista_risultati:
        print("[play2learn] Fornisci almeno un risultato da confrontare.")
        return {}

    eff_runs_dir = get_default_runs_dir()
    raw_items: list[Any] = []
    if isinstance(lista_risultati, str):
        raw_items = [x.strip() for x in lista_risultati.replace(";", ",").split(",") if x.strip()]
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
            meta = dict(item)
            resolved_runs.append(meta)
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
        print(f"⚠️ Attenzione: impossibile trovare le seguenti run dal timestamp inserito: {', '.join(unresolved)}")

    if not resolved_runs:
        print("[play2learn] Nessun dato valido trovato per il confronto.")
        return {}

    import re
    save_img = Path(output_image_path) if output_image_path else eff_runs_dir / "confronto_hillclimb.png"
    try:
        plot_comparison(resolved_runs, save_path=save_img)
    except Exception:
        pass

    print("══════════════════════════════════════════════════════════════════════════════════")
    print(f"{'TIMESTAMP':<18} | {'RUN / MISSIONE':<24} | {'SUCCESSO %':<10} | {'DIST MEDIA':<12} | {'DIST MAX'}")
    print("──────────────────────────────────────────────────────────────────────────────────")
    for r in resolved_runs:
        metrics = r.get("eval_metrics", {})
        miss_data = r.get("mission", "standard")
        if isinstance(miss_data, dict):
            miss = miss_data.get("title", miss_data.get("key", "standard"))[:22]
        else:
            miss = str(miss_data)[:22]
        run_path_str = str(r.get("dir_path", r.get("run_dir", "")))
        ts_m = re.search(r"(\d{8}_\d{6})", run_path_str)
        ts = ts_m.group(1) if ts_m else str(r.get("timestamp", ""))[:19]
        succ = f"{metrics.get('success_rate', metrics.get('eval_success_rate', 0.0)):.1f}%"
        dmean = f"{metrics.get('mean_distance', 0.0):.1f}m"
        dmax = f"{metrics.get('max_distance', 0.0):.1f}m"
        print(f"{ts:<18} | {miss:<24} | {succ:<10} | {dmean:<12} | {dmax}")
    print("══════════════════════════════════════════════════════════════════════════════════")

    # Visualizzazione tabella HTML arricchita su notebook se disponibile IPython
    try:
        import html as _html
        from IPython.display import HTML, Image, display
        rows = []
        for r in resolved_runs:
            metrics = r.get("eval_metrics", {})
            succ_val = float(metrics.get("success_rate", metrics.get("eval_success_rate", 0.0)))
            badge_color = "#2e7d32" if succ_val >= 80.0 else ("#f57c00" if succ_val >= 50.0 else "#c62828")
            bg_badge = "#e8f5e9" if succ_val >= 80.0 else ("#fff3e0" if succ_val >= 50.0 else "#ffebee")
            miss_data = r.get("mission", "standard")
            m_title = miss_data.get("title", miss_data.get("key", "standard")) if isinstance(miss_data, dict) else str(miss_data)
            run_path_str = str(r.get("dir_path", r.get("run_dir", "")))
            ts_m = re.search(r"(\d{8}_\d{6})", run_path_str)
            ts = ts_m.group(1) if ts_m else str(r.get("timestamp", ""))
            dmean_val = float(metrics.get("mean_distance", 0.0))
            dmax_val = float(metrics.get("max_distance", 0.0))
            air_val = float(metrics.get("mean_airtime_pct", metrics.get("airtime_pct", 0.0)))
            rows.append(
                f"<tr>"
                f"<td style='padding:8px 12px; font-family:monospace; font-weight:bold; color:#1a237e; background:#f8f9fa;'>{_html.escape(ts)}</td>"
                f"<td style='padding:8px 12px; font-weight:bold;'>{_html.escape(m_title)}</td>"
                f"<td style='padding:8px 12px; text-align:center;'><span style='background:{bg_badge}; color:{badge_color}; padding:3px 8px; border-radius:12px; font-weight:bold;'>{succ_val:.1f}%</span></td>"
                f"<td style='padding:8px 12px; text-align:center;'>{dmean_val:.1f} m</td>"
                f"<td style='padding:8px 12px; text-align:center;'>{dmax_val:.1f} m</td>"
                f"<td style='padding:8px 12px; text-align:center;'>{air_val:.1f}%</td>"
                f"</tr>"
            )
        html_str = f"""
        <div style="font-family:'Segoe UI', sans-serif; margin:16px 0;">
            <h3 style="color:#0d47a1; margin-bottom:8px;">📊 Confronto Esperimenti Hill Climb Racing</h3>
            <table style="border-collapse:collapse; width:100%; border:1px solid #ccc; text-align:left; font-size:13.5px;">
                <thead style="background:#e3f2fd; color:#0d47a1;">
                    <tr>
                        <th style="padding:10px 12px;">Timestamp</th>
                        <th style="padding:10px 12px;">Missione / Scenario</th>
                        <th style="padding:10px 12px; text-align:center;">% Successo (&ge; 800m)</th>
                        <th style="padding:10px 12px; text-align:center;">Distanza Media</th>
                        <th style="padding:10px 12px; text-align:center;">Distanza Max</th>
                        <th style="padding:10px 12px; text-align:center;">Tempo in Volo</th>
                    </tr>
                </thead>
                <tbody>
                    {"".join(rows)}
                </tbody>
            </table>
        </div>
        """
        display(HTML(html_str))
        if save_img.exists():
            display(Image(filename=str(save_img)))
    except Exception:
        pass

    extended_results: dict[str, Any] = {}
    if esegui_sfida_video and len(resolved_runs) >= 2:
        r_a, r_b = resolved_runs[0], resolved_runs[1]
        dir_a = Path(r_a.get("dir_path", r_a.get("run_dir", "")))
        dir_b = Path(r_b.get("dir_path", r_b.get("run_dir", "")))
        if dir_a.exists() and dir_b.exists():
            label_a = str(r_a.get("nome_run") or r_a.get("tag") or dir_a.name)
            label_b = str(r_b.get("nome_run") or r_b.get("tag") or dir_b.name)
            m_a = _resolve_hillclimb_mission_key(r_a)
            m_b = _resolve_hillclimb_mission_key(r_b)
            print(f"\n⚔️ Avvio sfida testa a testa Hill Climb su {n_episodi_sfida} tracciati identici...")
            try:
                ext = _esegui_valutazione_comparativa_hillclimb(
                    run_dir_a=dir_a,
                    run_dir_b=dir_b,
                    label_a=label_a,
                    label_b=label_b,
                    mission_a=m_a,
                    mission_b=m_b,
                    n_episodes=n_episodi_sfida,
                    video_seeds=video_seeds,
                    output_dir=save_img.parent,
                )
                if ext:
                    extended_results = ext
                    _mostra_dashboard_testa_a_testa_hillclimb(r_a, r_b, ext)
            except Exception as exc:
                print(f"[play2learn] Nota: sfida testa a testa completata con avviso: {exc}")

    return {"runs": resolved_runs, "comparison_plot": save_img, "head_to_head": extended_results}


comprimi_runs = comprimi_archivio
mostra_cronologia_run = mostra_cronologia
