"""
Modulo di Visualizzazione Grafica, Telemetria e Dashboard per Play2Learn Car Racing.
"""

from __future__ import annotations

import base64
from pathlib import Path
from typing import Any, Optional

import numpy as np

try:
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    import matplotlib.pyplot as plt
    _MPL_AVAILABLE = True
except ImportError:
    _MPL_AVAILABLE = False

from play2learn_carracing.config import ENV_ID, SKIP_ZOOM_STEPS


def mostra_mappa_ambiente() -> None:
    """
    Visualizza la vista estesa della pista (600x400) affiancata all'input reale
    visto dalla CNN (96x96x3) e la scheda tecnica delle azioni e degli esiti.
    """
    if _MPL_AVAILABLE:
        try:
            import gymnasium as gym
            env = gym.make(ENV_ID, continuous=False, render_mode="rgb_array")
            try:
                obs, _ = env.reset(seed=42)
                for _ in range(SKIP_ZOOM_STEPS + 8):
                    obs, _, term, trunc, _ = env.step(3)
                    if term or trunc:
                        break
                render_frame = env.render()
            finally:
                env.close()

            if render_frame is not None:
                fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.4, 6.0), dpi=125, gridspec_kw={"width_ratios": [1.5, 1.0]})
                ax1.imshow(render_frame)
                ax1.set_title("Vista Pista (Rendering 600x400)", fontweight="bold", pad=10)
                ax1.annotate(
                    "ASFALTO (buona guida)\n+ cordoli bianco/rossi",
                    xy=(300, 260), xytext=(40, 120),
                    color="white", fontsize=8.8, fontweight="bold",
                    bbox=dict(boxstyle="round,pad=0.35", facecolor="#1b5e20", edgecolor="#00e676", alpha=0.9),
                    arrowprops=dict(arrowstyle="->", color="#00e676", lw=1.8),
                )
                ax1.annotate(
                    "ERBA (fuori pista)\npenalizzare!",
                    xy=(120, 250), xytext=(30, 320),
                    color="white", fontsize=8.8, fontweight="bold",
                    bbox=dict(boxstyle="round,pad=0.35", facecolor="#b71c1c", edgecolor="#ff5252", alpha=0.9),
                    arrowprops=dict(arrowstyle="->", color="#ff5252", lw=1.8),
                )
                ax1.axis("off")

                ax2.imshow(obs)
                ax2.set_title("Input Reale della CNN (96x96x3 RGB)\n(27.648 pixel grezzi!)", fontweight="bold", pad=10)
                ax2.axhline(84, color="#ffeb3b", linestyle="--", lw=1.5, label="Confine barra HUD (y=84)")
                ax2.legend(loc="lower center", fontsize=8.2, framealpha=0.9)
                ax2.set_xlabel("Larghezza (96 px)")
                ax2.set_ylabel("Altezza (96 px)")

                fig.suptitle("CarRacing-v3: Perché serve una CNN invece di formule scalari", fontsize=13.5, fontweight="bold", y=0.97)
                plt.tight_layout(rect=[0.0, 0.06, 1.0, 0.90])
                plt.show()
                plt.close(fig)
        except Exception as exc:
            print(f"[play2learn] Impossibile renderizzare l'anteprima: {exc}")

    print("""
════════════════════════════════════════════════════════════════════════════════════
 🏎️  SCHEDA TECNICA: CAR RACING (CarRacing-v3 + CNN Reward Function)
════════════════════════════════════════════════════════════════════════════════════

  🖼️ OSSERVAZIONE (obs): Immagine RGB grezza (96, 96, 3) uint8 [0..255]
  ──────────────────────────────────────────────────────────────────────────────────
    • NON ricevi x, y, velocità o angolo: devi dedurre la guida dai PIXEL!
    • Righe 0..83  : pista, erba, cordoli e posizione della vettura
    • Righe 84..95 : barra HUD inferiore (velocità, ABS, sterzo, giroscopio)
    • Puoi usare `crop_hud=True` per far concentrare la CNN solo sulla pista.

  🕹️ SPAZIO DELLE AZIONI DISCRETE (action in {0, 1, 2, 3, 4}):
  ──────────────────────────────────────────────────────────────────────────────────
    • 0: Nulla (inerzia)          • 3: Acceleratore (Gas)
    • 1: Sterza a Destra          • 4: Freno
    • 2: Sterza a Sinistra

  🏁 STATI SPECIALI DI FINE EPISODIO:
  ──────────────────────────────────────────────────────────────────────────────────
    • is_success : Giro completato (es. >= 80% del circuito, o 70%/95% nelle sfide)
    • is_crashed : Auto uscita fuori mappa o rimasta troppo sull'erba
    • is_timeout : Auto bloccata / nessun progresso per troppi step
════════════════════════════════════════════════════════════════════════════════════
""")


def plot_carracing_telemetry(
    history: list[dict[str, Any]],
    output_path: Optional[Path] = None,
    target_progress: float = 80.0,
) -> Optional[Path]:
    """Genera i grafici diagnostici 2x2 usando Figure/FigureCanvasAgg (zero leak pyplot)."""
    if not history or not _MPL_AVAILABLE:
        return None

    episodes = range(len(history))
    progresses = [float(h.get("progress", h.get("max_progress", 0.0))) for h in history]
    on_tracks = [float(h.get("on_track_pct", 0.0)) for h in history]
    speeds = [float(h.get("max_speed", 0.0)) for h in history]
    rewards = [float(h.get("reward", 0.0)) for h in history]

    fig = Figure(figsize=(13.5, 7.8), dpi=130)
    FigureCanvasAgg(fig)
    fig.suptitle("Telemetria e Prestazioni di Guida — Car Racing (CarRacing-v3)", fontsize=14, fontweight="bold")
    axes = fig.subplots(2, 2)

    colors = ["#2e7d32" if bool(h.get("is_success", False)) else "#1565c0" for h in history]
    axes[0, 0].bar(episodes, progresses, color=colors)
    axes[0, 0].axhline(float(target_progress), color="red", linestyle="--", lw=1.4, label=f"Target ({float(target_progress):.0f}%)")
    axes[0, 0].set_title("Progresso Pista per Episodio (%)")
    axes[0, 0].set_ylim(0, 105)
    axes[0, 0].set_ylabel("Progresso (%)")
    axes[0, 0].legend(loc="upper left")
    axes[0, 0].grid(axis="y", linestyle=":", alpha=0.6)

    axes[0, 1].plot(episodes, speeds, marker="o", color="#ef6c00", lw=2)
    axes[0, 1].set_title("Velocità di Punta (u/s)")
    axes[0, 1].set_ylabel("u/s")
    axes[0, 1].grid(True, linestyle=":", alpha=0.6)

    axes[1, 0].bar(episodes, on_tracks, color="#6a1b9a", alpha=0.85)
    axes[1, 0].set_title("Tempo Trascorso su Asfalto (%)")
    axes[1, 0].set_ylim(0, 105)
    axes[1, 0].set_xlabel("Episodio di Test")
    axes[1, 0].set_ylabel("Asfalto (%)")
    axes[1, 0].grid(axis="y", linestyle=":", alpha=0.6)

    axes[1, 1].plot(episodes, rewards, marker="s", color="#c62828", lw=2)
    axes[1, 1].set_title("Reward Totale (Custom Reward / CNN)")
    axes[1, 1].set_xlabel("Episodio di Test")
    axes[1, 1].set_ylabel("Reward Cumulativo")
    axes[1, 1].grid(True, linestyle=":", alpha=0.6)

    fig.tight_layout()
    if output_path is not None:
        out_p = Path(output_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(str(out_p), dpi=140)
        fig.clear()
        return out_p

    try:
        import io
        from IPython.display import Image, display
        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=130)
        display(Image(data=buf.getvalue()))
    except Exception:
        pass
    fig.clear()
    return None


def display_notebook_summary(
    plot_path: Path | str | None = None,
    videos: list[Path] | None = None,
    success_videos: list[Path] | None = None,
    failure_videos: list[Path] | None = None,
    max_videos: int = 3,
    gif_path: Path | str | None = None,
) -> None:
    """Mostra grafico telemetrico, timelapse e video MP4 inline nel notebook."""
    try:
        from IPython.display import HTML, Image, display

        p_plot = Path(plot_path) if plot_path else None
        if p_plot and p_plot.exists():
            display(Image(filename=str(p_plot)))

        has_split = (success_videos is not None) or (failure_videos is not None)
        succ_list = [Path(v) for v in success_videos] if success_videos is not None else []
        fail_list = [Path(v) for v in failure_videos] if failure_videos is not None else []

        if not has_split and videos:
            norm_videos = [Path(v) for v in videos]
            succ_list = [v for v in norm_videos if "successo" in v.name.lower()]
            fail_list = [v for v in norm_videos if "fallimento" in v.name.lower() or "crash" in v.name.lower()]
            if not succ_list and not fail_list:
                succ_list = norm_videos[:max_videos]

        sections: list[str] = []

        if gif_path:
            p_media = Path(gif_path)
            if p_media.exists():
                b64_media = base64.b64encode(p_media.read_bytes()).decode("ascii")
                if p_media.suffix.lower() == ".mp4":
                    media_tag = (
                        f'<video width="440" controls autoplay loop muted playsinline style="border-radius:6px; box-shadow:0 4px 8px rgba(0,0,0,0.15);">'
                        f'<source src="data:video/mp4;base64,{b64_media}" type="video/mp4">'
                        f'</video>'
                    )
                else:
                    media_tag = f'<img src="data:image/gif;base64,{b64_media}" style="max-width:460px; border-radius:6px;" />'
                sections.append(
                    f'<div style="margin-top:18px; text-align:center; background:#f3e5f5; padding:12px; border-radius:8px; border:1.5px solid #ab47bc;">'
                    f'<h4 style="color:#6a1b9a; margin:2px 0 6px 0;">🎞️ Evoluzione dell\'Apprendimento nel Tempo</h4>'
                    f'{media_tag}</div>'
                )

        if succ_list:
            cards = []
            for idx, v_path in enumerate(succ_list[:max_videos]):
                if not v_path.exists():
                    continue
                b64 = base64.b64encode(v_path.read_bytes()).decode("ascii")
                cards.append(
                    f'<div style="margin:8px; text-align:center; background:#e8f5e9; padding:10px; border-radius:8px; border:1.5px solid #4caf50;">'
                    f'<div style="font-weight:bold; margin-bottom:6px; color:#1b5e20;">🟢 Giro Riuscito #{idx + 1}</div>'
                    f'<video width="320" controls autoplay loop muted playsinline style="border-radius:6px;">'
                    f'<source src="data:video/mp4;base64,{b64}" type="video/mp4"></video></div>'
                )
            if cards:
                sections.append(
                    f'<div style="margin-top:14px;"><h4 style="color:#2e7d32;">🎯 Esempi di Successo:</h4>'
                    f'<div style="display:flex; flex-wrap:wrap; justify-content:center;">{"".join(cards)}</div></div>'
                )

        if fail_list:
            cards = []
            for idx, v_path in enumerate(fail_list[:max_videos]):
                if not v_path.exists():
                    continue
                b64 = base64.b64encode(v_path.read_bytes()).decode("ascii")
                cards.append(
                    f'<div style="margin:8px; text-align:center; background:#ffebee; padding:10px; border-radius:8px; border:1.5px solid #e53935;">'
                    f'<div style="font-weight:bold; margin-bottom:6px; color:#b71c1c;">🔴 Uscita / Fallimento #{idx + 1}</div>'
                    f'<video width="320" controls autoplay loop muted playsinline style="border-radius:6px;">'
                    f'<source src="data:video/mp4;base64,{b64}" type="video/mp4"></video></div>'
                )
            if cards:
                sections.append(
                    f'<div style="margin-top:14px;"><h4 style="color:#c62828;">💥 Esempi di Fallimento (Cosa migliorare nella CNN / reward):</h4>'
                    f'<div style="display:flex; flex-wrap:wrap; justify-content:center;">{"".join(cards)}</div></div>'
                )
        elif succ_list:
            sections.append(
                '<div style="margin-top:14px; background:#f1f8e9; padding:12px 16px; border-radius:8px; border-left:4px solid #4caf50;">'
                '<strong style="color:#2e7d32;">🛡️ Nessun fallimento registrato:</strong> '
                '<span style="color:#333;">Tutti gli episodi di collaudo hanno completato il circuito!</span></div>'
            )

        if sections:
            display(HTML("".join(sections)))
    except Exception as e:
        print(f"[play2learn] Impossibile mostrare i media inline: {e}")


def plot_comparison(runs_data: list[dict[str, Any]], save_path: Path | str | None = None) -> Optional[Path]:
    """Genera un grafico comparativo 2x2 tra più run Car Racing."""
    if not runs_data or not _MPL_AVAILABLE:
        return None

    labels: list[str] = []
    successes: list[float] = []
    progresses: list[float] = []
    on_tracks: list[float] = []
    speeds: list[float] = []

    for idx, r in enumerate(runs_data):
        meta = r.get("eval_metrics", r)
        nome = r.get("nome_run") or r.get("tag") or f"Run {idx + 1}"
        labels.append(str(nome))
        successes.append(float(meta.get("success_rate", meta.get("eval_success_rate", 0.0))))
        progresses.append(float(meta.get("mean_progress", 0.0)))
        on_tracks.append(float(meta.get("mean_on_track_pct", 0.0)))
        speeds.append(float(meta.get("mean_speed", 0.0)))

    x = np.arange(len(labels))
    fig = Figure(figsize=(12, 7), dpi=130)
    FigureCanvasAgg(fig)
    fig.suptitle("Confronto Sperimentale tra Run — Car Racing (CNN Reward)", fontsize=13, fontweight="bold")
    axes = fig.subplots(2, 2)

    for ax, vals, color, title, ylim in (
        (axes[0, 0], successes, "#2e7d32", "Tasso di Successo (%)", 105),
        (axes[0, 1], progresses, "#1565c0", "Progresso Medio Pista (%)", 105),
        (axes[1, 0], on_tracks, "#6a1b9a", "Tempo su Asfalto (%)", 105),
        (axes[1, 1], speeds, "#ef6c00", "Velocità Media di Punta (u/s)", None),
    ):
        ax.bar(x, vals, color=color)
        ax.set_title(title)
        if ylim is not None:
            ax.set_ylim(0, ylim)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=15, ha="right")

    fig.tight_layout()
    if save_path is not None:
        out_p = Path(save_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(str(out_p), dpi=140)
        fig.clear()
        return out_p
    fig.clear()
    return None
