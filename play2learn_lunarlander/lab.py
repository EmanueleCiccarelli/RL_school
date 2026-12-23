"""
Modulo orchestratore di Play2Learn: coordina addestramento, salvataggio, telemetria,
diagnostica e valutazione finale.
Interfaccia pubblica 100% retrocompatibile con i notebook degli studenti.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Callable, Any

import torch

try:
    import gymnasium as gym
    from stable_baselines3 import PPO
    _LIBS_AVAILABLE = True
except ImportError:
    gym = Any  # type: ignore
    PPO = Any  # type: ignore
    _LIBS_AVAILABLE = False

from play2learn_lunarlander.config import (
    ENV_ID,
    MISSIONS,
    DEFAULT_TIMESTEPS,
    DEFAULT_PPO_PARAMS,
)
from play2learn_lunarlander.environment import (
    make_parallel_envs,
    wrap_vec_normalize,
    CustomRewardWrapper,
    classify_lunar_lander_outcome,
)
from play2learn_lunarlander.agent import (
    create_ppo_agent,
    RewardTrackerCallback,
    AdaptiveBatchSizeCallback,
    attach_jit_rollout_forward,
)
from play2learn_lunarlander.visualizer import plot_training_results, display_notebook_summary
from play2learn_lunarlander.evaluator import evaluate_and_record
from play2learn_lunarlander.storage import (
    create_run_directory,
    save_run_metadata,
    archivia_esperimento_successo,
)
from play2learn_lunarlander.favorites import salva_nei_preferiti, salva_video_preferito
from play2learn_lunarlander.reporting import genera_report_esperimento, genera_report_maturita


def _configure_cpu_threads() -> None:
    """
    Su MLP piccoli (64x64) in CPU, 1 thread PyTorch evita l'overhead di
    sincronizzazione OpenMP/futex e accelera forward+backward di 2-4x rispetto a 8-16 thread.
    Disattiva inoltre la validazione simplex di Categorical per +8-12% throughput CPU.
    """
    try:
        torch.set_num_threads(1)
    except Exception:
        pass
    try:
        torch.set_num_interop_threads(1)
    except Exception:
        pass
    try:
        torch.distributions.Distribution.set_default_validate_args(False)
    except Exception:
        pass


class LabResult(dict):
    """
    Oggetto risultato restituito da `run_lab`.
    Si comporta come un normale dizionario Python con supporto aggiuntivo all'accesso
    tramite attributi (es. res.run_dir o res["run_dir"]) e include metodi ausiliari
    per la reportistica, il debug e il confronto dei modelli.
    """

    def __getattr__(self, name: str) -> Any:
        try:
            return self[name]
        except KeyError:
            raise AttributeError(f"'LabResult' object has no attribute '{name}'")

    def __setattr__(self, name: str, value: Any) -> None:
        self[name] = value

    def wait_artifacts(self, timeout: float | None = None) -> None:
        """Attende il completamento della generazione in background di video, timelapse e report."""
        fut = self.get("_artifact_future")
        if fut is not None and not fut.done():
            try:
                fut.result(timeout=timeout)
            except Exception as e:
                print(f"[play2learn] Avviso completamento background: {e}")

    def salva_preferito(
        self,
        nome_personalizzato: str | None = None,
        note: str = "",
        tag: str = "Mio Preferito",
    ) -> dict[str, Any]:
        """Salva questo modello nell'archivio dei preferiti personali dell'utente."""
        self.wait_artifacts()
        return salva_nei_preferiti(
            self,
            nome_personalizzato=nome_personalizzato,
            note=note,
            tag=tag,
        )

    def salva_video_preferito(
        self,
        video: int | str | Path = 0,
        nome: str | None = None,
        note: str = "",
    ) -> dict[str, Any]:
        """Salva un video specifico nei preferiti personali dell'utente."""
        self.wait_artifacts()
        target_video = video
        if isinstance(video, int):
            v_list = self.get("success_videos", []) or self.get("recorded_videos", [])
            if v_list and 0 <= video < len(v_list):
                target_video = v_list[video]
            else:
                target_video = self
        return salva_video_preferito(
            video_ref=target_video,
            nome=nome,
            note=note,
        )

    def genera_report(
        self,
        autore: str = "Studente",
        titolo: str = "Report Esperimento Lunar Lander",
        note: str = "",
        force: bool = False,
    ) -> dict[str, Path]:
        """Genera la scheda tecnica riassuntiva in PDF, HTML e Markdown."""
        self.wait_artifacts()
        bundle = self.get("report_bundle")
        if not force and bundle and "rep_files" in bundle:
            if autore == "Studente" and not note and titolo == "Report Esperimento Lunar Lander":
                print("ℹ️ Scheda tecnica già pronta (generata durante l'archiviazione automatica).")
                return bundle["rep_files"]

        rep = genera_report_maturita(
            self,
            autore=autore,
            titolo=titolo,
            note=note,
        )
        self["report_bundle"] = {"rep_files": rep}
        return rep

    def mostra_volo(self, indice: int = 0) -> None:
        """Visualizza uno dei video di prova registrati."""
        self.wait_artifacts()
        videos = self.get("recorded_videos", [])
        if videos and 0 <= indice < len(videos):
            display_notebook_summary(self.get("plot_path"), [videos[indice]])
        else:
            print(f"[play2learn] Nessun video trovato all'indice {indice}.")

    def mostra_evoluzione(self) -> None:
        """Visualizza il timelapse (MP4 o GIF) dell'evoluzione dell'agente nel corso del training."""
        self.wait_artifacts()
        ckpt = Path(self.get("checkpoint_dir", ""))
        candidates = [
            self.get("gif_evoluzione_path"),
            ckpt / "evoluzione_apprendimento.mp4" if str(ckpt) else None,
            ckpt / "evoluzione_apprendimento.gif" if str(ckpt) else None,
        ]
        p = next((Path(c) for c in candidates if c and Path(c).exists()), None)
        if p is not None:
            try:
                if p.suffix.lower() == ".mp4":
                    import base64
                    from IPython.display import HTML, display
                    b64 = base64.b64encode(p.read_bytes()).decode("ascii")
                    print("🎞️ Evoluzione dell'Agente durante il Training (Milestone nel tempo):")
                    display(HTML(
                        f'<video width="460" controls autoplay loop muted playsinline '
                        f'style="border-radius:8px; box-shadow:0 4px 10px rgba(0,0,0,0.18);">'
                        f'<source src="data:video/mp4;base64,{b64}" type="video/mp4">'
                        f'</video>'
                    ))
                else:
                    from IPython.display import Image, display
                    print("🎞️ Evoluzione dell'Agente durante il Training (Milestone nel tempo):")
                    display(Image(filename=str(p)))
            except Exception:
                print(f"Timelapse evoluzione salvato in: {p}")
        else:
            print("[play2learn] Nessun timelapse di evoluzione disponibile per questa run.")

    def test_dal_vivo(self, n_episodi: int = 1, seed: int = 999) -> None:
        """Esegue una dimostrazione rapida dal vivo del modello."""
        dimostrazione_live(
            model=self.get("model"),
            env_id=self.get("env_id", ENV_ID),
            reward_fn=self.get("reward_fn"),
            n_episodi=n_episodi,
            seed=seed,
            env_kwargs=self.get("env_kwargs"),
        )


def run_lab(
    reward_fn: Callable,
    mission: str = "luna_standard",
    total_timesteps: int = DEFAULT_TIMESTEPS,
    n_envs: int | None = None,
    seed: int = 42,
    device: str = "cpu",
    env_id: str = ENV_ID,
    gravity: float | None = None,
    enable_wind: bool | None = None,
    wind_power: float | None = None,
    turbulence_power: float | None = None,
    output_dir: str | Path | None = None,
    nome_run: str | None = None,
    n_eval_episodes: int = 3,
    crea_gif: bool = True,
    crea_gif_evoluzione: bool = True,
    display_in_notebook: bool = True,
    use_reward_norm: bool = True,
) -> LabResult:
    """
    Avvia l'addestramento PPO con la funzione di reward personalizzata,
    salva automaticamente checkpoint, telemetria e grafici nella cartella 'runs/',
    e mostra la dashboard completa nel notebook.
    """
    if not _LIBS_AVAILABLE:
        raise ImportError(
            "❌ Librerie mancanti per l'addestramento!\n"
            "Assicurati di aver eseguito la Cella 3 in cima al notebook:\n"
            "!apt-get install -y -qq swig\n"
            "!pip install -q 'gymnasium[box2d]' stable-baselines3 imageio imageio-ffmpeg tqdm rich"
        )

    _configure_cpu_threads()

    # 1. Configurazione e validazione fisica della missione
    if mission not in MISSIONS:
        valid_keys = ", ".join(MISSIONS.keys())
        raise ValueError(
            f"Missione sconosciuta '{mission}'. Missioni disponibili: {valid_keys}"
        )
    mission_cfg = MISSIONS[mission]
    env_kwargs = dict(mission_cfg["env_kwargs"])
    if gravity is not None:
        env_kwargs["gravity"] = float(gravity)
    if not (-12.0 < float(env_kwargs["gravity"]) < 0.0):
        raise ValueError(
            f"Gravità non valida ({env_kwargs['gravity']}): deve essere strettamente "
            f"compresa tra -12.0 e 0.0 (es. -10.0)."
        )
    if enable_wind is not None:
        env_kwargs["enable_wind"] = bool(enable_wind)
    if wind_power is not None:
        env_kwargs["wind_power"] = float(wind_power)
    if turbulence_power is not None:
        env_kwargs["turbulence_power"] = float(turbulence_power)

    # 2. Creazione della directory della run in runs/
    run_dir = create_run_directory(
        mission=mission,
        base_dir=output_dir,
        custom_name=nome_run,
    )
    video_dir = run_dir / "videos"

    # 3. Creazione degli ambienti paralleli ottimizzati + VecNormalize solo reward
    raw_vec_env = make_parallel_envs(
        env_id=env_id,
        reward_fn=reward_fn,
        n_envs=n_envs,
        seed=seed,
        env_kwargs=env_kwargs,
        total_timesteps=total_timesteps,
    )
    vec_env = raw_vec_env
    t_start = time.perf_counter()
    model = None
    tracker = None

    try:
        actual_n_envs = raw_vec_env.num_envs
        vec_backend = raw_vec_env.__class__.__name__

        vec_env = (
            wrap_vec_normalize(raw_vec_env, gamma=DEFAULT_PPO_PARAMS["gamma"])
            if use_reward_norm
            else raw_vec_env
        )

        print("=" * 76)
        print(f"  🚀 MISSIONE: {mission_cfg['title'].upper()}")
        print(f"  📋 OBIETTIVO: {mission_cfg['description']}")
        print(
            f"  ⚙️  FISICA: Gravità={env_kwargs['gravity']} | Vento={env_kwargs['enable_wind']} "
            f"(Potenza={env_kwargs['wind_power']}, Turbolenza={env_kwargs['turbulence_power']})"
        )
        print(
            f"  ⚡ AMBIENTI: {actual_n_envs} ({vec_backend}) | STEP TOTALI: {total_timesteps:,} | "
            f"RewardNorm: {'ON' if use_reward_norm else 'OFF'}"
        )
        print(f"  📁 SALVATAGGIO RUN IN: {run_dir}")
        print("=" * 76)

        # 4. Callback con checkpoint in RAM e progress bar leggera throttled
        tracker = RewardTrackerCallback(
            best_model_save_dir=run_dir,
            total_timesteps=total_timesteps,
            show_progress=True,
            progress_interval_sec=1.0,
            capture_milestones=crea_gif_evoluzione,
        )

        # 5. Creazione modello PPO (verbose=0 per output pulito e veloce)
        model = create_ppo_agent(
            env=vec_env,
            seed=seed,
            device=device,
            verbose=0,
        )
        attach_jit_rollout_forward(model)

        adaptive_cb = AdaptiveBatchSizeCallback(
            total_timesteps=total_timesteps,
            switch_fraction=0.5,
            target_batch_size=256,
        )

        # 6. Addestramento (progress_bar=False per evitare overhead Rich su Colab)
        print("\n[play2learn] Inizio addestramento dell'agente...")
        t_start = time.perf_counter()
        model.learn(
            total_timesteps=total_timesteps,
            callback=[tracker, adaptive_cb],
            progress_bar=False,
        )
    except KeyboardInterrupt:
        print("\n[play2learn] Addestramento interrotto manualmente dall'utente.")
    finally:
        vec_env.close()

    if model is None:
        print("[play2learn] Nessun modello inizializzato prima dell'interruzione.")
        return LabResult({"run_dir": str(run_dir), "model": None, "eval_metrics": {}})

    elapsed_time = time.perf_counter() - t_start
    completed_steps = max(1, getattr(model, "num_timesteps", 0))
    fps_avg = int(completed_steps / max(0.1, elapsed_time))
    print(
        f"[play2learn] Addestramento concluso in {elapsed_time:.1f} secondi "
        f"({fps_avg:,} step/sec)!"
    )

    # 7. Salvataggio modello finale + flush su disco del miglior snapshot in RAM
    final_model_path = run_dir / "ppo_lunar_lander.zip"
    model.save(str(final_model_path))

    used_best_weights = tracker.flush_best_model_to_disk(
        keep_best_loaded_if_superior=True,
        superiority_margin=5.0,
    )
    if used_best_weights:
        print(
            f"[play2learn] Ripristinato per la valutazione il miglior checkpoint in corsa "
            f"(picco successo mobile: {tracker.best_moving_success_rate:.1f}%)."
        )

    # 8. Generazione grafico telemetria e diagnosi Flight Coach
    plot_path = run_dir / "reward_plot.png"
    diag_dict = plot_training_results(
        tracker=tracker,
        mission_title=mission_cfg["title"],
        save_path=plot_path,
    )

    # 9. Valutazione imparziale e registrazione video in 2 fasi
    eval_stats = evaluate_and_record(
        model=model,
        env_id=env_id,
        reward_fn=reward_fn,
        video_dir=video_dir,
        target_successes=max(1, n_eval_episodes),
        target_failures=max(1, n_eval_episodes),
        sweep_timeout_seconds=6.0,
        min_eval_episodes=20,
        max_eval_episodes=80,
        seed=seed + 1000,
        env_kwargs=env_kwargs,
        create_gif=crea_gif,
    )

    # 9b. Generazione del timelapse GIF dell'evoluzione dell'apprendimento nel tempo
    gif_evoluzione_path = None
    if crea_gif_evoluzione and tracker.milestone_snapshots:
        try:
            print("\n[play2learn] Generazione del timelapse GIF dell'evoluzione dell'apprendimento...")
            from play2learn_lunarlander.evaluator import crea_gif_evoluzione_apprendimento
            gif_ev_target = run_dir / "evoluzione_apprendimento.mp4"
            gif_evoluzione_path = crea_gif_evoluzione_apprendimento(
                model=model,
                milestones=tracker.milestone_snapshots,
                env_id=env_id,
                output_path=gif_ev_target,
                env_kwargs=env_kwargs,
                seed=seed,
            )
            if gif_evoluzione_path and gif_evoluzione_path.exists():
                print(f"🎬 Timelapse evoluzione salvato: {gif_evoluzione_path}")
        except Exception as e:
            print(f"[play2learn] Avviso generazione timelapse evoluzione: {e}")

    # 10. Salvataggio automatico metadati e codice sorgente
    meta_path = save_run_metadata(
        run_dir=run_dir,
        mission=mission,
        mission_cfg=mission_cfg,
        env_kwargs=env_kwargs,
        total_timesteps=completed_steps,
        elapsed_seconds=elapsed_time,
        reward_fn=reward_fn,
        eval_stats=eval_stats,
        diagnostics=diag_dict,
        tag=nome_run or mission,
    )

    # 11. Stampa riassuntiva dei risultati
    succ_rate = eval_stats.get("eval_success_rate", 0.0)
    n_succ = len(eval_stats.get("success_videos", []))
    n_fail = len(eval_stats.get("failure_videos", []))

    print("\n" + "=" * 76)
    print("  📊 RISULTATI DEI VOLI DI VERIFICA:")
    print(
        f"  • Tasso di Allunaggio Riuscito: {succ_rate:.1f}% "
        f"({eval_stats.get('eval_successes', 0)} su {eval_stats.get('total_evaluated_episodes', 0)} prove)"
    )
    print(f"  • Video registrati:            {n_succ} allunaggi riusciti 🟢 | {n_fail} fallimenti 🔴")
    print(
        f"  • Durata Media Volo:           {eval_stats['mean_length']:.0f} step "
        f"({eval_stats['mean_length'] / 50:.1f} s)"
    )
    print(
        f"  • Carburante Medio Speso:      {eval_stats['mean_fuel']:.1f} unità "
        f"(Riusciti: {eval_stats.get('mean_fuel_success', 0):.1f} un.)"
    )
    print(
        f"  • Custom Reward Media:         {eval_stats['mean_reward']:.1f} ± "
        f"{eval_stats['std_reward']:.1f}"
    )
    print(f"  💾 Tutti i checkpoint e i video sono archiviati in: {run_dir}")
    if mission == "eco_lander":
        mean_fuel_ok = float(eval_stats.get("mean_fuel_success", 0.0))
        eco_ok = succ_rate >= 80.0 and mean_fuel_ok > 0.0 and mean_fuel_ok < 60.0
        stato_eco = "SUPERATA ✅" if eco_ok else "NON ANCORA RAGGIUNTA ⏳"
        print(
            f"  ⛽ Sfida Eco-Lander (< 60 un. sui voli riusciti, succ >= 80%): {stato_eco} "
            f"(fuel ok: {mean_fuel_ok:.1f} un.)"
        )
    elif mission == "speedrun":
        mean_len_val = float(eval_stats.get("mean_length", 0.0))
        spd_ok = succ_rate >= 80.0 and mean_len_val < 160.0
        stato_spd = "SUPERATA ✅" if spd_ok else "NON ANCORA RAGGIUNTA ⏳"
        print(
            f"  ⚡ Sfida Speedrun (< 160 step medi, succ >= 80%): {stato_spd} "
            f"(durata media: {mean_len_val:.0f} step)"
        )
    print("=" * 76 + "\n")

    # 12. GESTIONE OBIETTIVO RAGGIUNTO (SUCCESSO >= 80%): Archiviazione in 'runs/successi/'
    report_bundle = None
    if succ_rate >= 80.0:
        from play2learn_lunarlander.storage import get_default_runs_dir
        succ_root = get_default_runs_dir() / "successi"
        print("🎉 " + "=" * 72)
        print("  🏆 OBIETTIVO ALLUNAGGIO RAGGIUNTO! (Tasso di successo >= 80%)")
        print(f"  Archiviazione automatica in '{succ_root}' e generazione Scheda Tecnica...")
        print("=" * 76)

        succ_info = archivia_esperimento_successo(
            run_dir=run_dir,
            nome_run=nome_run or mission,
            succ_rate=succ_rate,
            eval_stats=eval_stats,
        )
        succ_dir = succ_info["dest_dir"]
        rep_files = succ_info["rep_files"]
        report_bundle = {
            "succ_entry": succ_info["entry"],
            "rep_files": rep_files,
            "dir_path": succ_dir,
        }

        _display_success_popup(succ_info["entry"], rep_files)

    # 13. Mostra dashboard e video nel Notebook
    if display_in_notebook:
        display_notebook_summary(
            plot_path=plot_path,
            videos=eval_stats.get("videos"),
            success_videos=eval_stats.get("success_videos"),
            failure_videos=eval_stats.get("failure_videos"),
            gif_path=gif_evoluzione_path or eval_stats.get("gif_path"),
        )

    return LabResult({
        "run_id": run_dir.name,
        "run_dir": run_dir,
        "checkpoint_dir": run_dir,
        "mission": mission,
        "model_path": final_model_path,
        "best_model_path": tracker.best_model_path or final_model_path,
        "plot_path": plot_path,
        "recorded_videos": eval_stats.get("videos", []),
        "success_videos": eval_stats.get("success_videos", []),
        "failure_videos": eval_stats.get("failure_videos", []),
        "gif_path": eval_stats.get("gif_path"),
        "gif_evoluzione_path": gif_evoluzione_path,
        "eval_success_rate": eval_stats.get("eval_success_rate", 0.0),
        "eval_mean_length": eval_stats.get("mean_length", 0.0),
        "eval_mean_fuel": eval_stats.get("mean_fuel", 0.0),
        "eval_stats": eval_stats,
        "diagnosis": diag_dict.get("formatted_text", ""),
        "elapsed_seconds": elapsed_time,
        "total_timesteps": total_timesteps,
        "metadata_path": meta_path,
        "model": model,
        "reward_fn": reward_fn,
        "env_id": env_id,
        "env_kwargs": env_kwargs,
        "report_bundle": report_bundle,
        "maturita_bundle": report_bundle,
    })


def _display_success_popup(succ_entry: dict[str, Any], rep_files: dict[str, Path]) -> None:
    """Mostra un box notifica interattivo nel Notebook per il report e i file generati."""
    try:
        from IPython.display import HTML, display
        import html
        pdf_name = html.escape(rep_files.get("pdf_path", Path("scheda_esperimento.pdf")).name)
        succ_dir_name = html.escape(Path(succ_entry.get("dir_path", "")).name)

        box_html = f"""
        <div style="background: linear-gradient(135deg, #e8f5e9 0%, #c8e6c9 100%);
                    border: 2px solid #2e7d32; border-radius: 12px; padding: 20px;
                    margin: 18px 0; font-family: sans-serif; box-shadow: 0 4px 15px rgba(46,125,50,0.18);">
            <div style="display:flex; align-items:center; margin-bottom:10px;">
                <span style="font-size:32px; margin-right:12px;">🎯</span>
                <div>
                    <h3 style="color:#1b5e20; margin:0; font-size:18px;">
                        OBIETTIVO ALLUNAGGIO RAGGIUNTO (&ge; 80%)!
                    </h3>
                    <p style="color:#2e7d32; margin:2px 0 0 0; font-size:13.5px;">
                        Esperimento archiviato con successo in <code>runs/successi/</code> e Scheda Tecnica generata.
                    </p>
                </div>
            </div>
            <div style="background:#ffffff; border-radius:8px; padding:12px 16px; margin-top:10px; font-size:13px; color:#333;">
                <div>📁 <strong>Cartella Esperimento di Successo:</strong> <code>runs/successi/{succ_dir_name}</code></div>
                <div style="margin-top:5px;">📄 <strong>Scheda Tecnica PDF:</strong> <code>{pdf_name}</code> (con reward usata, metriche e grafici)</div>
                <div style="margin-top:5px;">🎬 <strong>Video di Valutazione:</strong> archiviati in <code>runs/successi/{succ_dir_name}/videos/</code></div>
            </div>
            <div style="margin-top:12px; padding:10px 14px; background:#fff9c4; border-radius:8px; border-left:4px solid #fbc02d; font-size:12.8px; color:#5d4037;">
                ⭐ <strong>I Tuoi Preferiti (Favorites):</strong> La sezione Preferiti è ora riservata esclusivamente ai modelli e video che salvi tu manualmente!<br>
                Se desideri aggiungere questo allunaggio tra i tuoi preferiti, esegui:
                <code>risultati.salva_preferito("Mio Nome", note="Note sul volo")</code>
            </div>
        </div>
        """
        display(HTML(box_html))
    except Exception:
        pass


def dimostrazione_live(
    model: PPO,
    env_id: str = ENV_ID,
    reward_fn: Callable | None = None,
    n_episodi: int = 1,
    seed: int = 999,
    env_kwargs: dict[str, Any] | None = None,
) -> None:
    """
    Esegue uno o più episodi dimostrativi stampando a video la telemetria
    in tempo reale per osservare il comportamento dinamico dell'agente.
    """
    if not _LIBS_AVAILABLE:
        raise ImportError(
            "❌ Librerie mancanti per la dimostrazione!\n"
            "Assicurati di aver eseguito la Cella 3 in cima al notebook:\n"
            "!apt-get install -y -qq swig\n"
            "!pip install -q 'gymnasium[box2d]' stable-baselines3 imageio imageio-ffmpeg tqdm rich"
        )

    env_kwargs = env_kwargs or {}
    env = gym.make(env_id, **env_kwargs)
    if reward_fn is not None:
        env = CustomRewardWrapper(env, reward_fn)

    print("\n" + "=" * 65)
    print("  🎬 DIMOSTRAZIONE DI ALLUNAGGIO IN DIRETTA")
    print("=" * 65)

    try:
        for ep in range(n_episodi):
            obs, _ = env.reset(seed=seed + ep)
            done = False
            step = 0
            tot_fuel = 0.0
            last_rew = 0.0
            last_term = False
            last_trunc = False

            while not done:
                action, _ = model.predict(obs, deterministic=True)
                obs, rew, term, trunc, info = env.step(action)
                step += 1
                done = term or trunc
                last_rew = float(rew)
                last_term = bool(term)
                last_trunc = bool(trunc)

                act_int = int(action)
                if act_int == 2:
                    tot_fuel += 1.0
                elif act_int in (1, 3):
                    tot_fuel += 0.3

                if step % 35 == 0 or done:
                    x, y, vx, vy, angle = obs[0], obs[1], obs[2], obs[3], obs[4]
                    print(
                        f"  Step {step:3d} | x={x:+.2f} | y={y:.2f} | vy={vy:+.2f} | "
                        f"angolo={angle:+.2f} rad | fuel={tot_fuel:.1f}"
                    )

            if reward_fn is not None and isinstance(info, dict):
                is_succ = bool(info.get("is_success", False))
                is_crash = bool(info.get("is_crashed", False))
                is_tout = bool(info.get("is_timeout", False))
                is_off = bool(info.get("is_off_target", False))
            else:
                un = getattr(env, "unwrapped", env)
                is_succ, is_crash, is_tout, is_off = classify_lunar_lander_outcome(
                    obs=obs,
                    original_reward=last_rew,
                    terminated=last_term,
                    truncated=last_trunc,
                    unwrapped=un,
                )

            if is_succ:
                esito_str = "🎯 ALLUNAGGIO RIUSCITO CON SUCCESSO!"
            elif is_tout:
                esito_str = "⏱️ TEMPO SCADUTO (TIMEOUT)"
            elif is_off:
                esito_str = "📍 ATTERRAGGIO FUORI PIAZZOLA"
            elif is_crash:
                esito_str = "💥 SCHIANTO / IMPATTO"
            else:
                esito_str = "💥 SCHIANTO / IMPATTO"
            print(f"\n  ESITO VOLO #{ep + 1}: {esito_str}")
            print(f"  Durata: {step} step ({step / 50:.1f} s) | Carburante totale speso: {tot_fuel:.1f} unità")
            print("-" * 65)
    finally:
        env.close()
