"""
Modulo di Reportistica Tecnica e Diagnostica.
Genera schede riassuntive dell'esperimento in PDF, HTML e Markdown per analizzare,
fare debug e documentare i risultati delle diverse funzioni di reward.
"""

from __future__ import annotations

import json
import shutil
import base64
import datetime
import html
import math
from pathlib import Path
from typing import Any, Callable

import numpy as np
from matplotlib.figure import Figure
from matplotlib.backends.backend_agg import FigureCanvasAgg
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

from play2learn_lunarlander.visualizer import plot_comparison
from play2learn_lunarlander.storage import (
    get_default_runs_dir,
    atomic_write_text,
    atomic_write_json,
)
from play2learn_lunarlander.config import FUEL_MAIN_ENGINE, FUEL_SIDE_ENGINE
from play2learn_lunarlander.environment import classify_lunar_lander_outcome
from play2learn_core.evaluator import (
    make_fast_predictor,
    create_split_screen_comparison_mp4,
)
from play2learn_core.favorites import LoadedFavorite


def _serialize_eval_metrics(stats: dict[str, Any]) -> dict[str, Any]:
    """Isola solo le metriche scalari serializzabili in JSON, eliminando istanze di Path."""
    keys = (
        "eval_success_rate",
        "eval_successes",
        "eval_crashes",
        "eval_timeouts",
        "total_evaluated_episodes",
        "mean_reward",
        "std_reward",
        "mean_length",
        "mean_fuel",
        "mean_fuel_success",
        "mean_fuel_failure",
    )
    return {k: stats.get(k, 0.0) for k in keys}


def _load_reward_fn_from_source(source_code: str) -> Callable | None:
    """Ricostruisce in modo sicuro la custom_reward con i moduli numpy e math nello scope."""
    scope: dict[str, Any] = {"np": np, "numpy": np, "math": math}
    try:
        exec(source_code, scope)
    except Exception:
        return None
    if callable(scope.get("custom_reward")):
        return scope["custom_reward"]
    for name, obj in scope.items():
        if callable(obj) and name not in ("np", "numpy", "math") and not name.startswith("_"):
            return obj
    return None


def _genera_pdf_fast_fpdf2(
    pdf_path: Path,
    meta: dict[str, Any],
    plot_path: Path | None,
    autore: str,
    titolo_esperimento: str,
    note_studente: str,
) -> Path | None:
    """Genera la scheda tecnica A4 in ~40 ms con fpdf2 (30x più veloce di Matplotlib PdfPages)."""
    try:
        from fpdf import FPDF
    except ImportError:
        return None

    mission = meta.get("mission", {})
    env_kwargs = mission.get("env_kwargs", {})
    metrics = meta.get("eval_metrics", {})
    succ_rate = float(metrics.get("eval_success_rate", 0.0))
    fuel_succ = float(metrics.get("mean_fuel_success", metrics.get("mean_fuel", 0.0)))
    fuel_fail = float(metrics.get("mean_fuel_failure", 0.0))
    succ_cnt = int(metrics.get("eval_successes", 0))
    fail_cnt = int(metrics.get("eval_crashes", 0)) + int(metrics.get("eval_timeouts", 0))
    steps = float(metrics.get("mean_length", 0.0))
    code_src = meta.get("reward_source_code", "# Codice reward non disponibile.").strip()

    def _latin1(txt: str) -> str:
        return str(txt).encode("latin-1", "replace").decode("latin-1")

    try:
        pdf = FPDF(orientation="P", unit="mm", format="A4")
        pdf.set_auto_page_break(auto=True, margin=12)

        # Pagina 1: Header, KPI Table, 150-DPI Telemetry Plot
        pdf.add_page()
        pdf.set_font("Helvetica", "B", 14)
        pdf.set_text_color(26, 35, 126)
        pdf.cell(0, 8, _latin1("SCHEDA TECNICA ESPERIMENTO — REINFORCEMENT LEARNING"), ln=True, align="C")

        pdf.set_font("Helvetica", "", 9.5)
        pdf.set_text_color(51, 51, 51)
        now_str = datetime.datetime.now().strftime("%d/%m/%Y %H:%M")
        pdf.cell(0, 6, _latin1(f"{titolo_esperimento}   |   Autore: {autore}   |   Data: {now_str}"), ln=True, align="C")
        pdf.set_font("Helvetica", "I", 9)
        pdf.cell(
            0, 5,
            _latin1(f"Missione: {mission.get('title', 'Lunar Lander')} (Gravità: {env_kwargs.get('gravity', -10.0)}, Vento: {env_kwargs.get('enable_wind', False)})"),
            ln=True, align="C",
        )
        pdf.ln(4)

        # Tabella KPI
        pdf.set_font("Helvetica", "B", 11)
        pdf.set_text_color(40, 53, 147)
        pdf.cell(0, 7, "1. Risultati della Valutazione", ln=True)
        col_w = [62, 46, 44, 38]
        headers = ["Metrica Telemetrica", "Valore", "Riferimento", "Stato"]
        rows = [
            ["Tasso Allunaggio", f"{succ_rate:.1f}%", ">= 80.0%", "OK" if succ_rate >= 80 else "IN CORSO"],
            ["Prove Valutazione", f"{succ_cnt} ok / {fail_cnt} fail", "Campione misto", "CAMPIONATO"],
            [
                "Carburante Medio Voli Riusciti",
                f"{fuel_succ:.1f} un." if succ_cnt > 0 else "N/A (0 ok)",
                "< 60.0 un.",
                ("OTTIMO" if fuel_succ <= 60 else "STANDARD") if succ_cnt > 0 else "N/A",
            ],
            ["Carburante Medio Voli Falliti", f"{fuel_fail:.1f} un." if fail_cnt > 0 else "0 fallimenti", "N/A", "OTTIMO" if fail_cnt == 0 else "DIAGNOSI"],
            ["Durata Media Volo", f"{steps:.0f} step ({steps/50:.1f}s)", "150 - 350 step", "NOMINALE"],
        ]

        pdf.set_fill_color(232, 234, 246)
        pdf.set_font("Helvetica", "B", 8.5)
        for w, h_txt in zip(col_w, headers):
            pdf.cell(w, 7, h_txt, border=1, align="C", fill=True)
        pdf.ln()

        pdf.set_font("Helvetica", "", 8.5)
        pdf.set_text_color(30, 30, 30)
        for r in rows:
            for idx, (w, val) in enumerate(zip(col_w, r)):
                pdf.cell(w, 6.5, _latin1(val), border=1, align="L" if idx == 0 else "C")
            pdf.ln()

        if plot_path and Path(plot_path).exists():
            pdf.ln(5)
            pdf.set_font("Helvetica", "B", 11)
            pdf.set_text_color(40, 53, 147)
            pdf.cell(0, 7, "2. Curve di Apprendimento e Telemetria", ln=True)
            pdf.image(str(plot_path), x=10, w=190)

        # Pagina 2: Reward Function Source & Note
        pdf.add_page()
        pdf.set_font("Helvetica", "B", 12)
        pdf.set_text_color(26, 35, 126)
        pdf.cell(0, 8, "3. Codice Sorgente Funzione di Reward", ln=True)
        pdf.set_fill_color(248, 249, 250)
        pdf.set_font("Courier", "", 7.5)
        pdf.set_text_color(20, 20, 20)
        pdf.multi_cell(0, 3.8, _latin1(code_src), border=1, fill=True)

        pdf.ln(5)
        pdf.set_font("Helvetica", "B", 11)
        pdf.set_text_color(40, 53, 147)
        pdf.cell(0, 7, "4. Note di Debug e Osservazioni", ln=True)
        pdf.set_fill_color(255, 253, 231)
        pdf.set_font("Helvetica", "", 9)
        pdf.set_text_color(40, 40, 40)
        pdf.multi_cell(0, 5, _latin1(note_studente or "Nessuna annotazione inserita."), border=1, fill=True)

        pdf.output(str(pdf_path))
        return pdf_path
    except Exception:
        return None


def genera_pdf_report(
    pdf_path: Path | str,
    meta: dict[str, Any],
    plot_path: Path | str | None = None,
    autore: str = "Studente",
    titolo_esperimento: str = "Esperimento Reinforcement Learning",
    note_studente: str = "",
    dpi: int = 150,
) -> Path:
    """
    Genera una scheda tecnica PDF vettoriale (2 pagine A4)
    con telemetria di volo, confronto tra successi e fallimenti, codice sorgente
    integrale della custom reward e note di debug.
    """
    pdf_path = Path(pdf_path)
    pdf_path.parent.mkdir(parents=True, exist_ok=True)

    if not note_studente:
        note_studente = meta.get("notes") or meta.get("favorite_info", {}).get("notes") or "Nessuna annotazione inserita."

    # Fast-path con fpdf2 se disponibile (~40 ms vs ~1.5 s di PdfPages)
    fast_pdf = _genera_pdf_fast_fpdf2(
        pdf_path=pdf_path,
        meta=meta,
        plot_path=Path(plot_path) if plot_path else None,
        autore=autore,
        titolo_esperimento=titolo_esperimento,
        note_studente=note_studente,
    )
    if fast_pdf is not None and fast_pdf.exists():
        return fast_pdf

    mission = meta.get("mission", {})
    mission_title = mission.get("title", "Lunar Lander")
    env_kwargs = mission.get("env_kwargs", {})
    metrics = meta.get("eval_metrics", {})
    success_rate = metrics.get("eval_success_rate", 0.0)
    fuel_used = metrics.get("mean_fuel", 0.0)
    fuel_succ = metrics.get("mean_fuel_success", fuel_used)
    fuel_fail = metrics.get("mean_fuel_failure", 0.0)
    succ_count = metrics.get("eval_successes", 0)
    fail_count = metrics.get("eval_crashes", 0) + metrics.get("eval_timeouts", 0)
    flight_steps = metrics.get("mean_length", 0.0)
    code_source = meta.get("reward_source_code", "# Codice reward non disponibile.")

    if not note_studente:
        note_studente = meta.get("notes") or meta.get("favorite_info", {}).get("notes") or "Nessuna annotazione inserita."

    with PdfPages(str(pdf_path)) as pdf:
        # =========================================================================
        # PAGINA 1: Intestazione, Tabella Telemetrica e Grafico di Apprendimento 2x2
        # =========================================================================
        fig1 = Figure(figsize=(8.27, 11.69), dpi=dpi)
        FigureCanvasAgg(fig1)

        # Header
        fig1.text(0.5, 0.955, "SCHEDA TECNICA ESPERIMENTO — REINFORCEMENT LEARNING",
                  ha="center", va="top", fontsize=13.5, fontweight="bold", color="#1a237e")
        fig1.text(0.5, 0.932, f"{titolo_esperimento}   |   Autore: {autore}   |   Data: {datetime.datetime.now().strftime('%d/%m/%Y %H:%M')}",
                  ha="center", va="top", fontsize=10.0, color="#333333")
        fig1.text(0.5, 0.912, f"Missione: {mission_title}  (Gravità: {env_kwargs.get('gravity', -10.0)}, Vento: {env_kwargs.get('enable_wind', False)})",
                  ha="center", va="top", fontsize=9.2, style="italic", color="#555555")

        # Linea orizzontale
        ax_line = fig1.add_axes([0.06, 0.898, 0.88, 0.002])
        ax_line.axhline(0, color="#1a237e", lw=2)
        ax_line.axis("off")

        # 1. Tabella Telemetrica Valutazione
        fig1.text(0.06, 0.880, "1. Risultati della Valutazione (Analisi Successi e Fallimenti)",
                  fontsize=11.0, fontweight="bold", color="#283593")

        col_labels = ["Metrica Telemetrica", "Valore Sperimentale", "Riferimento Ideale", "Stato"]
        fuel_fail_val = f"{fuel_fail:.1f} unità" if fail_count > 0 else "0 fallimenti"
        fuel_fail_ref = "N/A"
        fuel_fail_stato = "OTTIMO" if fail_count == 0 else "DIAGNOSI"

        table_vals = [
            ["Tasso di Allunaggio Riuscito", f"{success_rate:.1f}%", ">= 80.0%", "OBIETTIVO RAGGIUNTO" if success_rate >= 80 else "IN OTTIMIZZAZIONE"],
            ["Prove di Valutazione", f"{succ_count} successi / {fail_count} fallimenti", "Campione misto", "CAMPIONATO"],
            [
                "Carburante Medio Voli Riusciti",
                f"{fuel_succ:.1f} unità" if succ_count > 0 else "N/A (0 successi)",
                "< 60.0 unità",
                ("OTTIMO" if fuel_succ <= 60 else "STANDARD") if succ_count > 0 else "N/A",
            ],
            ["Carburante Medio Voli Falliti", fuel_fail_val, fuel_fail_ref, fuel_fail_stato],
            ["Durata Media Volo", f"{flight_steps:.0f} step ({flight_steps/50:.1f} s)", "150 - 350 step", "NOMINALE"],
        ]

        ax_table = fig1.add_axes([0.06, 0.705, 0.88, 0.165])
        ax_table.axis("off")
        col_widths = [0.31, 0.24, 0.25, 0.20]
        tab = ax_table.table(
            cellText=table_vals,
            colLabels=col_labels,
            colWidths=col_widths,
            loc="center",
            cellLoc="center",
            colColours=["#e8eaf6"] * 4,
        )
        tab.auto_set_font_size(False)
        tab.set_fontsize(8.5)
        tab.scale(1.0, 1.45)

        for (row, col), cell in tab.get_celld().items():
            cell.set_edgecolor("#c5cae9")
            if row == 0:
                cell.set_text_props(weight="bold", color="#1a237e")
            if col == 0 and row > 0:
                cell.set_text_props(horizontalalignment="left")
            else:
                cell.set_text_props(horizontalalignment="center")

        # 2. Inserimento Immagine Grafico 2x2 ad alta definizione
        fig1.text(0.06, 0.675, "2. Curve di Apprendimento e Telemetria di Volo",
                  fontsize=11.0, fontweight="bold", color="#283593")

        if plot_path and Path(plot_path).exists():
            img = plt.imread(str(plot_path))
            ax_img = fig1.add_axes([0.06, 0.04, 0.88, 0.62])
            ax_img.imshow(img, interpolation="antialiased")
            ax_img.axis("off")

        pdf.savefig(fig1)
        fig1.clear()

        # =========================================================================
        # PAGINA 2: Codice Sorgente Integrale della Custom Reward e Note di Debug
        # =========================================================================
        fig2 = Figure(figsize=(8.27, 11.69), dpi=dpi)
        FigureCanvasAgg(fig2)

        fig2.text(0.5, 0.955, "FORMULAZIONE MATEMATICA E NOTE DI DEBUG",
                  ha="center", va="top", fontsize=13.5, fontweight="bold", color="#1a237e")

        fig2.text(0.06, 0.915, "3. Codice Sorgente Completo della Funzione di Reward (Reward Shaping):",
                  fontsize=11.0, fontweight="bold", color="#283593")

        # Pulizia righe e calcolo altezza
        clean_code = "\n".join(line.rstrip() for line in code_source.strip().splitlines())
        code_lines = clean_code.splitlines()
        n_lines = len(code_lines)

        # Dimensionamento dinamico del font per visualizzare tutto il codice senza troncamenti
        if n_lines <= 42:
            font_size = 7.8
            line_spacing = 0.0120
        elif n_lines <= 62:
            font_size = 7.1
            line_spacing = 0.0102
        elif n_lines <= 85:
            font_size = 6.4
            line_spacing = 0.0088
        else:
            font_size = 5.8
            line_spacing = 0.0075

        code_height = min(0.64, max(0.20, n_lines * line_spacing + 0.03))
        y_code_top = 0.895
        y_code_bottom = y_code_top - code_height

        fig2.text(
            0.06, y_code_top, clean_code,
            fontsize=font_size, family="monospace", va="top",
            bbox=dict(boxstyle="round,pad=0.6", facecolor="#f8f9fa", edgecolor="#90caf9", lw=1.2)
        )

        # Sezione Note e Osservazioni di Debug dello Studente
        y_notes = max(0.035, y_code_bottom - 0.035)
        fig2.text(0.06, y_notes, "4. Note di Debug e Considerazioni Sperimentali:",
                  fontsize=10.5, fontweight="bold", color="#283593")

        debug_box_content = (
            f"NOTE INSERITE DALL'AUTORE:\n{note_studente}\n\n"
            "SPAZIO PER ANNOTAZIONI MANUALI / MODIFICHE FUTURE:\n"
            "• Quali termini matematici hanno migliorato la stabilità?\n"
            "• Quali comportamenti indesiderati sono stati osservati nei fallimenti?\n"
            "• Prossimi tentativi da sperimentare (pesi, velocità, soglie quota):"
        )

        fig2.text(
            0.06, y_notes - 0.02, debug_box_content,
            fontsize=8.4, va="top", family="sans-serif",
            bbox=dict(boxstyle="round,pad=0.5", facecolor="#fffde7", edgecolor="#fbc02d", lw=1.3)
        )

        pdf.savefig(fig2)
        fig2.clear()

    return pdf_path


def genera_report_esperimento(
    run_or_fav: Any,
    autore: str = "Studente",
    titolo: str = "Report Esperimento Lunar Lander",
    note: str = "",
    output_dir: Path | str | None = None,
    embed_media: bool = False,
) -> dict[str, Path]:
    """
    Genera un report tecnico completo in formato PDF, HTML e Markdown.
    Ogni esportazione viene salvata in una cartella univoca e dedicata (nessuna sovrascrittura),
    in modo che lo studente possa archiviare, consultare e modificare il materiale prodotto.
    """
    # 1. Risoluzione della directory della run
    source_dir: Path | None = None
    if isinstance(run_or_fav, LoadedFavorite):
        source_dir = Path(run_or_fav.dir_path)
    elif isinstance(run_or_fav, dict):
        if "checkpoint_dir" in run_or_fav:
            source_dir = Path(run_or_fav["checkpoint_dir"])
        elif "path" in run_or_fav:
            source_dir = Path(run_or_fav["path"])
        elif "dir_path" in run_or_fav:
            source_dir = Path(run_or_fav["dir_path"])
        elif "run_dir" in run_or_fav:
            source_dir = Path(run_or_fav["run_dir"])
    elif isinstance(run_or_fav, (str, Path)):
        p = Path(run_or_fav)
        if p.exists() and p.is_dir():
            source_dir = p
        else:
            from play2learn_lunarlander.storage import find_run_by_timestamp
            source_dir = find_run_by_timestamp(str(run_or_fav))

    if not source_dir or not source_dir.exists():
        raise ValueError(f"[Play2Learn] Nessuna directory di run trovata per: {run_or_fav}")

    meta_file = source_dir / "run_metadata.json"
    if meta_file.exists():
        meta = json.loads(meta_file.read_text(encoding="utf-8"))
    else:
        meta = {}

    # Genera SEMPRE una cartella dedicata e univoca per evitare sovrascritture
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    if output_dir:
        target_dir = Path(output_dir)
        if target_dir.name in ("runs", "favorites"):
            target_dir = target_dir / f"report_{timestamp}"
    else:
        target_dir = source_dir / f"report_{timestamp}"

    target_dir.mkdir(parents=True, exist_ok=True)

    mission = meta.get("mission", {})
    mission_title = mission.get("title", "Lunar Lander")
    mission_desc = mission.get("description", "Condizioni lunari standard.")
    env_kwargs = mission.get("env_kwargs", {})

    metrics = meta.get("eval_metrics", {})
    success_rate = metrics.get("eval_success_rate", 0.0)
    fuel_used = metrics.get("mean_fuel", 0.0)
    fuel_succ = metrics.get("mean_fuel_success", fuel_used)
    fuel_fail = metrics.get("mean_fuel_failure", 0.0)
    succ_count = metrics.get("eval_successes", 0)
    fail_count = metrics.get("eval_crashes", 0) + metrics.get("eval_timeouts", 0)
    flight_steps = metrics.get("mean_length", 0.0)

    train_info = meta.get("training", {})
    timesteps = train_info.get("total_timesteps", 0)
    elapsed = train_info.get("elapsed_seconds", 0.0)
    fps = train_info.get("fps_average", 0)

    code_source = meta.get("reward_source_code", "# Codice reward non disponibile.")

    if not note:
        note = meta.get("notes") or meta.get("favorite_info", {}).get("notes") or ""

    # Trova il grafico plot 2x2
    plot_path = source_dir / "reward_plot.png"
    if not plot_path.exists() and "plot_path" in meta:
        plot_path = Path(meta["plot_path"])

    # 2. Generazione del PDF vettoriale
    pdf_path = target_dir / "scheda_esperimento.pdf"
    try:
        genera_pdf_report(
            pdf_path=pdf_path,
            meta=meta,
            plot_path=plot_path if plot_path.exists() else None,
            autore=autore,
            titolo_esperimento=titolo,
            note_studente=note,
        )
    except Exception as e:
        print(f"[play2learn] Avviso generazione PDF: {e}")

    # Gestione immagine grafico (percorso relativo di default per report leggeri, o base64 opzionale)
    target_plot_path = None
    plot_src = ""
    if plot_path.exists():
        target_plot_path = target_dir / "reward_plot.png"
        if plot_path.resolve() != target_plot_path.resolve():
            try:
                shutil.copy2(plot_path, target_plot_path)
            except Exception:
                pass
        if embed_media:
            try:
                plot_src = f"data:image/png;base64,{base64.b64encode(plot_path.read_bytes()).decode('ascii')}"
            except Exception:
                plot_src = target_plot_path.name
        else:
            plot_src = target_plot_path.name

    fail_fuel_val = f"{fuel_fail:.1f} unità" if fail_count > 0 else "0 fallimenti"
    fail_fuel_ref = "N/A"
    fail_fuel_esito = "🔍 Analisi criticità" if fail_count > 0 else "✅ Nessun fallimento"
    fail_fuel_badge = "Criticità" if fail_count > 0 else "Ottimo (0 fall.)"

    # Controllo eventuale timelapse (MP4 o GIF) evoluzione dell'apprendimento
    source_gif = source_dir / "evoluzione_apprendimento.mp4"
    if not source_gif.exists():
        source_gif = source_dir / "evoluzione_apprendimento.gif"
    if not source_gif.exists() and "gif_evoluzione_path" in meta:
        source_gif = Path(meta["gif_evoluzione_path"])

    target_gif_path = None
    gif_src = ""
    if source_gif.exists():
        target_gif_path = target_dir / source_gif.name
        if source_gif.resolve() != target_gif_path.resolve():
            try:
                shutil.copy2(source_gif, target_gif_path)
            except Exception:
                pass
        if embed_media:
            try:
                mime = "video/mp4" if source_gif.suffix.lower() == ".mp4" else "image/gif"
                gif_src = f"data:{mime};base64,{base64.b64encode(target_gif_path.read_bytes()).decode('ascii')}"
            except Exception:
                gif_src = target_gif_path.name
        else:
            gif_src = target_gif_path.name

    # 3. Generazione Markdown
    success_symbol = "\\ge"
    gif_md_section = ""
    if target_gif_path and target_gif_path.exists():
        gif_md_section = (
            "\n---\n\n"
            "## 4. Evoluzione dell'Apprendimento (Timelapse Fasi di Training)\n"
            f"![Timelapse Evoluzione]({target_gif_path.name})\n"
        )

    succ_fuel_md = f"**{fuel_succ:.1f} unità**" if succ_count > 0 else "**N/A (0 successi)**"
    succ_fuel_badge_md = ("✅ Ottimo" if fuel_succ <= 60 else "ℹ️ Standard") if succ_count > 0 else "⚠️ 0 successi"

    md_content = f"""# 📊 Scheda Tecnica Esperimento — Reinforcement Learning
**Titolo:** {titolo}  
**Autore:** {autore}  
**Ambiente:** Gymnasium `LunarLander-v3` | **Algoritmo:** PPO  
**Missione:** {mission_title}  
**Data:** {datetime.datetime.now().strftime("%d/%m/%Y %H:%M")}  

---

## 1. Configurazione e Parametri Fisici
* **Descrizione missione:** {mission_desc}
* **Fisica:** Gravità = `{env_kwargs.get('gravity', -10.0)}` | Vento = `{env_kwargs.get('enable_wind', False)}` (Potenza: `{env_kwargs.get('wind_power', 0.0)}`, Turbolenza: `{env_kwargs.get('turbulence_power', 0.0)}`)
* **Training:** {timesteps:,} step completati in {elapsed:.1f}s ({fps:,} step/s)

---

## 2. Telemetria di Valutazione (Successi e Fallimenti)
| Metrica di Valutazione | Risultato Sperimentale | Riferimento Nominale | Esito |
|---|---|---|---|
| **Percentuale Allunaggi Riusciti** | **{success_rate:.1f}%** | ${success_symbol} 80.0\\%$ | {'✅ Raggiunto' if success_rate >= 80 else '⚠️ In ottimizzazione'} |
| **Allunaggi Riusciti / Falliti** | **{succ_count} successi / {fail_count} fallimenti** | Campione misto | 🎯 Diagnostica completa |
| **Consumo Carburante (Voli Riusciti)** | {succ_fuel_md} | $< 60.0$ unità | {succ_fuel_badge_md} |
| **Consumo Carburante (Voli Falliti)** | **{fail_fuel_val}** | {fail_fuel_ref} | {fail_fuel_esito} |
| **Durata Media Volo** | **{flight_steps:.0f} step ({flight_steps/50:.1f} s)** | $150 - 350$ step | {'✅ Nominale' if 150 <= flight_steps <= 350 else 'ℹ️ Accettabile'} |

---

## 3. Codice Sorgente della Reward Function
```python
{code_source}
```{gif_md_section}
---

## {'5' if gif_md_section else '4'}. Note di Debug e Considerazioni Personali
{note if note else "*(Nessuna annotazione inserita. Puoi modificare questo file per aggiungere le tue osservazioni)*"}
"""

    img_tag = f'<div style="text-align:center; margin:20px 0;"><img src="{plot_src}" style="max-width:100%; border-radius:8px; box-shadow:0 2px 10px rgba(0,0,0,0.12);" alt="Dashboard Telemetrica"/></div>' if plot_src else ''
    if gif_src:
        if target_gif_path and target_gif_path.suffix.lower() == ".mp4":
            media_elem = f'<video src="{gif_src}" autoplay loop muted playsinline style="max-width:480px; border-radius:8px; box-shadow:0 3px 10px rgba(0,0,0,0.15);"></video>'
        else:
            media_elem = f'<img src="{gif_src}" style="max-width:480px; border-radius:8px; box-shadow:0 3px 10px rgba(0,0,0,0.15);" alt="Timelapse Evoluzione"/>'
        gif_html_tag = (
            f'<h2>3. Evoluzione dell\'Apprendimento nel Tempo (Timelapse Fasi di Training)</h2>'
            f'<div style="text-align:center; margin:16px 0;">'
            f'{media_elem}'
            f'</div>'
        )
    else:
        gif_html_tag = ''

    safe_titolo = html.escape(str(titolo))
    safe_autore = html.escape(str(autore))
    safe_mission_title = html.escape(str(mission_title))
    safe_code_source = html.escape(str(code_source))
    safe_note = html.escape(str(note)).replace("\n", "<br>") if note else "<em>Nessuna nota inserita. Modifica questo report per documentare i risultati dell'esperimento.</em>"

    html_content = f"""<!DOCTYPE html>
<html lang="it">
<head>
    <meta charset="UTF-8">
    <title>{safe_titolo}</title>
    <style>
        body {{
            font-family: 'Segoe UI', -apple-system, BlinkMacSystemFont, Roboto, sans-serif;
            line-height: 1.6;
            color: #222;
            max-width: 900px;
            margin: 30px auto;
            padding: 0 20px;
            background: #fafafa;
        }}
        .card {{
            background: #ffffff;
            padding: 30px;
            border-radius: 10px;
            box-shadow: 0 2px 8px rgba(0,0,0,0.08);
            margin-bottom: 20px;
        }}
        h1 {{ color: #1a237e; border-bottom: 2px solid #3f51b5; padding-bottom: 8px; margin-top: 0; font-size: 24px; }}
        h2 {{ color: #283593; margin-top: 24px; border-bottom: 1px solid #e0e0e0; padding-bottom: 4px; font-size: 18px; }}
        .header-meta {{
            display: flex;
            justify-content: space-between;
            background: #e8eaf6;
            padding: 12px 16px;
            border-radius: 6px;
            font-size: 13.5px;
            margin-bottom: 20px;
        }}
        table {{
            width: 100%;
            border-collapse: collapse;
            margin: 16px 0;
            font-size: 13.5px;
        }}
        th, td {{
            padding: 9px 12px;
            border: 1px solid #e0e0e0;
            text-align: left;
        }}
        th {{ background: #f5f5f5; color: #333; }}
        .highlight {{ font-weight: bold; color: #2e7d32; }}
        pre {{
            background: #272822;
            color: #f8f8f2;
            padding: 16px;
            border-radius: 6px;
            overflow-x: auto;
            font-size: 13px;
        }}
        .badge {{
            display: inline-block;
            padding: 2px 8px;
            border-radius: 10px;
            font-size: 11.5px;
            font-weight: bold;
            background: #c8e6c9;
            color: #1b5e20;
        }}
        .notes-box {{
            background: #fffde7;
            padding: 14px 18px;
            border-left: 4px solid #fbc02d;
            border-radius: 4px;
            margin-top: 16px;
            font-size: 13.5px;
        }}
        @media print {{
            body {{ margin: 0; padding: 0; background: #fff; }}
            .card {{ box-shadow: none; padding: 0; }}
        }}
    </style>
</head>
<body>
    <div class="card">
        <h1>📊 Scheda Tecnica Esperimento: Reinforcement Learning</h1>
        <div class="header-meta">
            <div><strong>Titolo:</strong> {safe_titolo} | <strong>Autore:</strong> {safe_autore}</div>
            <div><strong>Missione:</strong> {safe_mission_title} | <strong>Data:</strong> {datetime.datetime.now().strftime("%d/%m/%Y %H:%M")}</div>
        </div>

        <h2>1. Risultati della Valutazione (Successi e Fallimenti)</h2>
        <table>
            <thead>
                <tr>
                    <th>Parametro Telemetrico</th>
                    <th>Valore Misurato</th>
                    <th>Riferimento</th>
                    <th>Stato</th>
                </tr>
            </thead>
            <tbody>
                <tr>
                    <td><strong>Tasso di Allunaggio Riuscito</strong></td>
                    <td class="highlight">{success_rate:.1f}%</td>
                    <td>&ge; 80.0%</td>
                    <td><span class="badge">{'Obiettivo Raggiunto' if success_rate >= 80 else 'In Ottimizzazione'}</span></td>
                </tr>
                <tr>
                    <td><strong>Prove di Verifica</strong></td>
                    <td>{succ_count} successi / {fail_count} fallimenti</td>
                    <td>Mix bilanciato</td>
                    <td><span class="badge">Diagnostica</span></td>
                </tr>
                <tr>
                    <td><strong>Carburante Voli Riusciti</strong></td>
                    <td>{f"{fuel_succ:.1f} unità" if succ_count > 0 else "N/A (0 successi)"}</td>
                    <td>&lt; 60.0 unità</td>
                    <td><span class="badge">{("Ottimo" if fuel_succ <= 60 else "Standard") if succ_count > 0 else "N/A"}</span></td>
                </tr>
                <tr>
                    <td><strong>Carburante Voli Falliti</strong></td>
                    <td>{fail_fuel_val}</td>
                    <td>{fail_fuel_ref}</td>
                    <td><span class="badge">{fail_fuel_badge}</span></td>
                </tr>
                <tr>
                    <td><strong>Durata Media Volo</strong></td>
                    <td>{flight_steps:.0f} step ({flight_steps/50:.1f} s)</td>
                    <td>150 - 350 step</td>
                    <td><span class="badge">Nominale</span></td>
                </tr>
            </tbody>
        </table>

        {img_tag}

        {gif_html_tag}

        <h2>2. Codice Sorgente della Reward Function</h2>
        <pre><code>{safe_code_source}</code></pre>

        <h2>3. Note di Debug e Considerazioni Sperimentali</h2>
        <div class="notes-box">
            {safe_note}
        </div>
    </div>
</body>
</html>
"""

    md_path = target_dir / "report_esperimento.md"
    html_path = target_dir / "report_esperimento.html"

    atomic_write_text(md_path, md_content)
    atomic_write_text(html_path, html_content)

    print(f"✅ Report tecnico generato in: {target_dir.name}")
    print(f"   • PDF:      {pdf_path.name}")
    print(f"   • HTML:     {html_path.name}")
    print(f"   • Markdown: {md_path.name}")
    if target_gif_path and target_gif_path.exists():
        print(f"   • GIF:      {target_gif_path.name}")

    return {
        "pdf_path": pdf_path,
        "markdown_path": md_path,
        "md_path": md_path,
        "html_path": html_path,
        "gif_path": target_gif_path,
        "gif_evoluzione_path": target_gif_path,
        "export_dir": target_dir,
    }


# Alias retrocompatibile
genera_report_maturita = genera_report_esperimento


def _load_model_from_run(run_dir: Path) -> Any:
    """Carica il checkpoint del modello da una cartella di run."""
    for fname in ("best_model.zip", "ppo_lunar_lander.zip", "final_model.zip"):
        cand = run_dir / fname
        if cand.exists():
            from stable_baselines3 import PPO
            return PPO.load(str(cand))
    zips = list(run_dir.glob("*.zip"))
    if zips:
        from stable_baselines3 import PPO
        return PPO.load(str(zips[0]))
    return None


def _esegui_valutazione_comparativa_lunar(
    run_dir_a: Path,
    run_dir_b: Path,
    label_a: str,
    label_b: str,
    n_episodes: int = 20,
    video_seeds: list[int] | None = None,
    env_kwargs_a: dict[str, Any] | None = None,
    env_kwargs_b: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Esegue un confronto deterministico su 20 scenari identici ed estrae 2 video split-screen."""
    import gymnasium as gym

    model_a = _load_model_from_run(run_dir_a)
    model_b = _load_model_from_run(run_dir_b)
    if model_a is None or model_b is None:
        return {}

    kw_a = dict(env_kwargs_a or {})
    kw_b = dict(env_kwargs_b or {})

    seeds = [1000 + i for i in range(n_episodes)]
    v_seeds = video_seeds or [42, 999]

    env_a = gym.make("LunarLander-v3", **kw_a)
    env_b = env_a if kw_a == kw_b else gym.make("LunarLander-v3", **kw_b)
    pred_a = make_fast_predictor(model_a)
    pred_b = make_fast_predictor(model_b)

    results_a = {"successes": 0, "fuel": [], "steps": []}
    results_b = {"successes": 0, "fuel": [], "steps": []}
    wins_a = 0
    wins_b = 0
    ties = 0

    try:
        for s in seeds:
            # Run A
            obs, _ = env_a.reset(seed=s)
            done = False
            fuel_a = 0.0
            steps_a = 0
            rew = 0.0
            term = False
            trunc = False
            while not done and steps_a < 1000:
                act = pred_a(obs, True)
                if act == 2:
                    fuel_a += FUEL_MAIN_ENGINE
                elif act in (1, 3):
                    fuel_a += FUEL_SIDE_ENGINE
                obs, rew, term, trunc, _ = env_a.step(act)
                steps_a += 1
                done = bool(term or trunc)
            succ_a, _, _, _ = classify_lunar_lander_outcome(
                obs=obs, original_reward=float(rew), terminated=bool(term),
                truncated=bool(trunc), unwrapped=env_a.unwrapped
            )
            if succ_a:
                results_a["successes"] += 1
            results_a["fuel"].append(fuel_a)
            results_a["steps"].append(steps_a)

            # Run B
            obs, _ = env_b.reset(seed=s)
            done = False
            fuel_b = 0.0
            steps_b = 0
            rew = 0.0
            term = False
            trunc = False
            while not done and steps_b < 1000:
                act = pred_b(obs, True)
                if act == 2:
                    fuel_b += FUEL_MAIN_ENGINE
                elif act in (1, 3):
                    fuel_b += FUEL_SIDE_ENGINE
                obs, rew, term, trunc, _ = env_b.step(act)
                steps_b += 1
                done = bool(term or trunc)
            succ_b, _, _, _ = classify_lunar_lander_outcome(
                obs=obs, original_reward=float(rew), terminated=bool(term),
                truncated=bool(trunc), unwrapped=env_b.unwrapped
            )
            if succ_b:
                results_b["successes"] += 1
            results_b["fuel"].append(fuel_b)
            results_b["steps"].append(steps_b)

            # Assegnazione vincitore round
            if succ_a and not succ_b:
                wins_a += 1
            elif succ_b and not succ_a:
                wins_b += 1
            elif succ_a and succ_b:
                if fuel_a < fuel_b - 1.0:
                    wins_a += 1
                elif fuel_b < fuel_a - 1.0:
                    wins_b += 1
                else:
                    ties += 1
            else:
                ties += 1
    finally:
        env_a.close()
        if env_b is not env_a:
            env_b.close()

    # Generazione video split-screen su 2 scenari
    video_paths: list[Path] = []
    try:
        render_env_a = gym.make("LunarLander-v3", render_mode="rgb_array", **kw_a)
        render_env_b = render_env_a if kw_a == kw_b else gym.make("LunarLander-v3", render_mode="rgb_array", **kw_b)
        for idx, vs in enumerate(v_seeds):
            # Registra A
            obs, _ = render_env_a.reset(seed=vs)
            frames_a = []
            f = render_env_a.render()
            if f is not None:
                frames_a.append(f)
            done = False
            st_a = 0
            fuel_va = 0.0
            rew = 0.0
            term = False
            trunc = False
            while not done and st_a < 1000:
                act = pred_a(obs, True)
                if act == 2:
                    fuel_va += FUEL_MAIN_ENGINE
                elif act in (1, 3):
                    fuel_va += FUEL_SIDE_ENGINE
                obs, rew, term, trunc, _ = render_env_a.step(act)
                st_a += 1
                done = bool(term or trunc)
                if st_a % 2 == 0 or done:
                    f = render_env_a.render()
                    if f is not None:
                        frames_a.append(f)
            succ_va, _, _, _ = classify_lunar_lander_outcome(
                obs=obs, original_reward=float(rew), terminated=bool(term),
                truncated=bool(trunc), unwrapped=render_env_a.unwrapped
            )

            # Registra B
            obs, _ = render_env_b.reset(seed=vs)
            frames_b = []
            f = render_env_b.render()
            if f is not None:
                frames_b.append(f)
            done = False
            st_b = 0
            fuel_vb = 0.0
            rew = 0.0
            term = False
            trunc = False
            while not done and st_b < 1000:
                act = pred_b(obs, True)
                if act == 2:
                    fuel_vb += FUEL_MAIN_ENGINE
                elif act in (1, 3):
                    fuel_vb += FUEL_SIDE_ENGINE
                obs, rew, term, trunc, _ = render_env_b.step(act)
                st_b += 1
                done = bool(term or trunc)
                if st_b % 2 == 0 or done:
                    f = render_env_b.render()
                    if f is not None:
                        frames_b.append(f)
            succ_vb, _, _, _ = classify_lunar_lander_outcome(
                obs=obs, original_reward=float(rew), terminated=bool(term),
                truncated=bool(trunc), unwrapped=render_env_b.unwrapped
            )

            tag_a = f"{label_a[:16]} ({'OK' if succ_va else 'FAIL'} | {fuel_va:.1f} carb)"
            tag_b = f"{label_b[:16]} ({'OK' if succ_vb else 'FAIL'} | {fuel_vb:.1f} carb)"
            out_v = get_default_runs_dir() / f"confronto_volo_seed{vs}.mp4"
            create_split_screen_comparison_mp4(
                frames_a=frames_a,
                frames_b=frames_b,
                label_a=tag_a,
                label_b=tag_b,
                output_path=out_v,
                fps=25,
            )
            if out_v.exists():
                video_paths.append(out_v)
        render_env_a.close()
        if render_env_b is not render_env_a:
            render_env_b.close()
    except Exception as e:
        print(f"[play2learn] Avviso: registrazione video split-screen saltata: {e}")

    mean_fuel_a = float(np.mean(results_a["fuel"])) if results_a["fuel"] else 0.0
    mean_fuel_b = float(np.mean(results_b["fuel"])) if results_b["fuel"] else 0.0
    rate_a = (results_a["successes"] / n_episodes) * 100.0
    rate_b = (results_b["successes"] / n_episodes) * 100.0

    return {
        "n_episodes": n_episodes,
        "rate_a": rate_a,
        "rate_b": rate_b,
        "mean_fuel_a": mean_fuel_a,
        "mean_fuel_b": mean_fuel_b,
        "wins_a": wins_a,
        "wins_b": wins_b,
        "ties": ties,
        "video_paths": video_paths,
    }


def _mostra_dashboard_testa_a_testa_lunar(r_a: dict[str, Any], r_b: dict[str, Any], ext: dict[str, Any]) -> None:
    """Mostra la dashboard HTML interattiva con tabella di confronto a 20 episodi e video affiancati."""
    try:
        from IPython.display import HTML, display
        wins_a = ext["wins_a"]
        wins_b = ext["wins_b"]
        ties = ext["ties"]
        rate_a = ext["rate_a"]
        rate_b = ext["rate_b"]
        fuel_a = ext["mean_fuel_a"]
        fuel_b = ext["mean_fuel_b"]
        name_a = html.escape(str(r_a["name"]))
        name_b = html.escape(str(r_b["name"]))
        ts_a = html.escape(str(r_a["timestamp"]))
        ts_b = html.escape(str(r_b["timestamp"]))

        winner_banner = (
            f"🏆 Vincitore Generale: <strong>{name_a}</strong> ({wins_a} vittorie vs {wins_b})"
            if wins_a > wins_b else
            (f"🏆 Vincitore Generale: <strong>{name_b}</strong> ({wins_b} vittorie vs {wins_a})" if wins_b > wins_a
             else "🤝 Pareggio Perfetto tra le due versioni!")
        )

        video_cards = []
        for vpath in ext.get("video_paths", []):
            if vpath.exists():
                b64 = base64.b64encode(vpath.read_bytes()).decode("ascii")
                v_name = vpath.stem.replace("confronto_volo_", "Scenario ").capitalize()
                video_cards.append(
                    f'<div style="margin:8px; text-align:center; background:#1e293b; padding:10px; border-radius:8px; border:1.5px solid #38bdf8;">'
                    f'<div style="font-weight:bold; color:#38bdf8; font-size:13px; margin-bottom:6px;">🎬 Gara Simultanea: {v_name} (Sinistra: {ts_a} vs Destra: {ts_b})</div>'
                    f'<video width="560" controls autoplay loop muted style="border-radius:6px; max-width:100%;">'
                    f'<source src="data:video/mp4;base64,{b64}" type="video/mp4">'
                    f'</video></div>'
                )

        videos_html = f'<div style="display:flex; flex-wrap:wrap; justify-content:center; gap:12px; margin-top:14px;">{"".join(video_cards)}</div>' if video_cards else ''

        card_html = f"""
        <div style="font-family:'Segoe UI',sans-serif; background:#0b1120; color:#f8fafc; padding:18px; border-radius:12px; margin:20px 0; border:2px solid #38bdf8; box-shadow:0 6px 20px rgba(0,0,0,0.4);">
            <h3 style="margin-top:0; color:#38bdf8; border-bottom:1px solid #1e293b; padding-bottom:8px;">⚔️ Sfida Diretta Testa a Testa su 20 Scenari Identici</h3>
            <div style="font-size:15px; margin-bottom:14px; background:#1e293b; padding:10px 14px; border-radius:8px; color:#fef08a;">{winner_banner}</div>
            
            <table style="width:100%; border-collapse:collapse; font-size:13.5px; text-align:center; background:#111827; border-radius:8px; overflow:hidden;">
                <thead style="background:#1e293b; color:#38bdf8;">
                    <tr>
                        <th style="padding:10px; text-align:left;">Metrica Verificata (20 Prove)</th>
                        <th style="padding:10px;">🔵 {name_a} ({ts_a})</th>
                        <th style="padding:10px;">🟢 {name_b} ({ts_b})</th>
                        <th style="padding:10px;">Vantaggio</th>
                    </tr>
                </thead>
                <tbody>
                    <tr style="border-bottom:1px solid #1f2937;">
                        <td style="padding:10px; text-align:left; font-weight:bold;">Tasso di Allunaggio Riuscito</td>
                        <td style="padding:10px; font-weight:bold; color:{'#10b981' if rate_a>=rate_b else '#f87171'};">{rate_a:.1f}%</td>
                        <td style="padding:10px; font-weight:bold; color:{'#10b981' if rate_b>=rate_a else '#f87171'};">{rate_b:.1f}%</td>
                        <td style="padding:10px;">{f"+{rate_a-rate_b:.1f}% ({name_a})" if rate_a>rate_b else (f"+{rate_b-rate_a:.1f}% ({name_b})" if rate_b>rate_a else "Parità")}</td>
                    </tr>
                    <tr style="border-bottom:1px solid #1f2937;">
                        <td style="padding:10px; text-align:left; font-weight:bold;">Carburante Medio Consumato</td>
                        <td style="padding:10px; font-weight:bold; color:{'#10b981' if fuel_a<=fuel_b else '#f87171'};">{fuel_a:.1f} un.</td>
                        <td style="padding:10px; font-weight:bold; color:{'#10b981' if fuel_b<=fuel_a else '#f87171'};">{fuel_b:.1f} un.</td>
                        <td style="padding:10px;">{f"-{fuel_b-fuel_a:.1f} un. ({name_a})" if fuel_a<fuel_b else (f"-{fuel_a-fuel_b:.1f} un. ({name_b})" if fuel_b<fuel_a else "Parità")}</td>
                    </tr>
                    <tr>
                        <td style="padding:10px; text-align:left; font-weight:bold;">Round Vinti nello Scontro Diretto</td>
                        <td style="padding:10px; font-size:15px; font-weight:bold; color:#38bdf8;">{wins_a} / 20</td>
                        <td style="padding:10px; font-size:15px; font-weight:bold; color:#10b981;">{wins_b} / 20</td>
                        <td style="padding:10px; color:#94a3b8;">{ties} pareggi</td>
                    </tr>
                </tbody>
            </table>
            {videos_html}
        </div>
        """
        display(HTML(card_html))
    except Exception as e:
        print(f"[play2learn] Errore visualizzazione dashboard testa a testa: {e}")


def confronta_run(
    runs_or_favs: list[Any] | tuple[Any, ...] | str,
    output_image_path: Path | str | None = None
) -> dict[str, Any]:
    """
    Confronta 2 o più run generando un grafico comparativo e una tabella di sintesi a colonne.
    Funziona con:
      - Oggetti LabResult restituite da run_lab(...)
      - Stringhe o liste di timestamp (es. '20261115_210530, 20261115_212000')
      - Parole chiave come 'latest, previous' per confrontare al volo le ultime due run
      - Percorsi a cartelle di run
    """
    from play2learn_lunarlander.storage import find_run_by_timestamp, mostra_cronologia_run

    if not runs_or_favs:
        print("[play2learn] Nessuna run fornita per il confronto.")
        print("💡 Suggerimento: inserisci due timestamp separati da virgola (es. 'latest, previous').")
        return {}

    # Se passata come stringa separata da virgola o punto e virgola
    if isinstance(runs_or_favs, str):
        raw_items = [x.strip() for x in runs_or_favs.replace(";", ",").split(",") if x.strip()]
    elif isinstance(runs_or_favs, (list, tuple)):
        raw_items = list(runs_or_favs)
    else:
        raw_items = [runs_or_favs]

    runs_data = []
    unresolved = []

    for item in raw_items:
        source_dir = None
        if isinstance(item, LoadedFavorite):
            source_dir = Path(item.dir_path)
            if not source_dir.exists():
                item = item.metadata
        elif isinstance(item, tuple) and len(item) >= 2 and isinstance(item[1], dict):
            item = item[1]

        if source_dir is None and isinstance(item, dict):
            if "checkpoint_dir" in item:
                source_dir = Path(item["checkpoint_dir"])
            elif "dir_path" in item:
                source_dir = Path(item["dir_path"])
            elif "path" in item:
                source_dir = Path(item["path"])
            elif "run_dir" in item:
                source_dir = Path(item["run_dir"])
            elif "run_id" in item:
                resolved = find_run_by_timestamp(str(item["run_id"]))
                if resolved and resolved.exists():
                    source_dir = resolved
            if source_dir is None or not source_dir.exists():
                runs_data.append(item)
                continue
        elif isinstance(item, (str, Path)):
            p = Path(item)
            if p.exists() and p.is_dir() and (p / "run_metadata.json").exists():
                source_dir = p
            else:
                # Risoluzione automatica da timestamp o alias (es. "latest", "previous")
                resolved = find_run_by_timestamp(str(item))
                if resolved and resolved.exists():
                    source_dir = resolved
                else:
                    unresolved.append(str(item))

        if source_dir and source_dir.exists():
            meta_path = source_dir / "run_metadata.json"
            if meta_path.exists():
                try:
                    meta = json.loads(meta_path.read_text(encoding="utf-8"))
                    metrics = meta.get("eval_metrics", {})
                    mission = meta.get("mission", {})

                    import re
                    ts_m = re.search(r"(\d{8}_\d{6})", source_dir.name)
                    ts_display = ts_m.group(1) if ts_m else source_dir.name
                    run_name = meta.get("favorite_info", {}).get("display_name") or meta.get("tag") or mission.get("title") or source_dir.name

                    runs_data.append({
                        "name": run_name,
                        "timestamp": ts_display,
                        "display_label": f"{run_name}\n({ts_display})",
                        "eval_success_rate": float(metrics.get("eval_success_rate", 0.0)),
                        "eval_mean_fuel": float(metrics.get("mean_fuel", 0.0)),
                        "eval_mean_length": float(metrics.get("mean_length", 0.0)),
                        "mission": mission.get("title", ""),
                        "env_kwargs": mission.get("env_kwargs", {}),
                        "dir_name": source_dir.name,
                        "source_dir": str(source_dir),
                    })
                except Exception:
                    continue

    if unresolved:
        print(f"⚠️ Attenzione: impossibile trovare le seguenti run dal timestamp inserito: {', '.join(unresolved)}")
        print("💡 Ecco l'elenco delle run disponibili con i relativi timestamp da copiare:")
        mostra_cronologia_run()

    if not runs_data:
        print("[play2learn] Impossibile estrarre i dati per il confronto. Verifica i timestamp forniti.")
        return {}

    save_img = Path(output_image_path) if output_image_path else get_default_runs_dir() / "confronto_run.png"
    plot_comparison(runs_data, save_img)

    # Visualizzazione tabella comparativa arricchita con colonna Timestamp
    try:
        from IPython.display import HTML, Image, display
        rows = []
        for r in runs_data:
            succ = r.get("eval_success_rate", 0.0)
            badge_color = "#2e7d32" if succ >= 80.0 else ("#f57c00" if succ >= 50.0 else "#c62828")
            bg_badge = "#e8f5e9" if succ >= 80.0 else ("#fff3e0" if succ >= 50.0 else "#ffebee")
            safe_r_name = html.escape(str(r.get('name', '')))
            safe_r_mission = html.escape(str(r.get('mission', '')))
            safe_r_ts = html.escape(str(r.get('timestamp', '')))
            rows.append(
                f"<tr>"
                f"<td style='padding:8px 12px; font-family:monospace; font-weight:bold; color:#1a237e; background:#f8f9fa;'>{safe_r_ts}</td>"
                f"<td style='padding:8px 12px; font-weight:bold;'>{safe_r_name}</td>"
                f"<td style='padding:8px 12px;'>{safe_r_mission}</td>"
                f"<td style='padding:8px 12px; text-align:center;'><span style='background:{bg_badge}; color:{badge_color}; padding:3px 8px; border-radius:12px; font-weight:bold;'>{succ:.1f}%</span></td>"
                f"<td style='padding:8px 12px; text-align:center;'>{r.get('eval_mean_fuel', 0):.1f} un.</td>"
                f"<td style='padding:8px 12px; text-align:center;'>{r.get('eval_mean_length', 0):.0f} step</td>"
                f"</tr>"
            )

        html_str = f"""
        <div style="font-family:'Segoe UI', sans-serif; margin:16px 0;">
            <h3 style="color:#0d47a1; margin-bottom:8px;">📊 Confronto Esperimenti di Apprendimento (Analisi Comparativa)</h3>
            <table style="border-collapse:collapse; width:100%; border:1px solid #ccc; text-align:left; font-size:13.5px;">
                <thead style="background:#e3f2fd; color:#0d47a1;">
                    <tr>
                        <th style="padding:10px 12px;">Timestamp</th>
                        <th style="padding:10px 12px;">Esperimento / Versione</th>
                        <th style="padding:10px 12px;">Missione</th>
                        <th style="padding:10px 12px; text-align:center;">% Allunaggio</th>
                        <th style="padding:10px 12px; text-align:center;">Carburante Medio</th>
                        <th style="padding:10px 12px; text-align:center;">Durata Media</th>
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
        print("\n" + "=" * 78)
        print("  📊 CONFRONTO ESPERIMENTI (TABELLA COMPARATIVA)")
        print("=" * 78)
        print(f"{'TIMESTAMP':<18} | {'NOME RUN':<24} | {'SUCCESSO':<10} | {'CARBURANTE':<12} | {'DURATA':<10}")
        print("-" * 78)
        for r in runs_data:
            print(f"{r.get('timestamp', ''):<18} | {r.get('name', '')[:23]:<24} | {r.get('eval_success_rate', 0):<9.1f}% | {r.get('eval_mean_fuel', 0):<12.1f} | {r.get('eval_mean_length', 0):<10.0f}")
        print("=" * 78 + "\n")

    # Se sono disponibili almeno 2 run, avvia la sfida estesa testa a testa su 20 scenari identici
    extended_results = {}
    if len(runs_data) >= 2:
        try:
            r_a = runs_data[0]
            r_b = runs_data[1]
            dir_a = Path(r_a["source_dir"]) if r_a.get("source_dir") else Path(get_default_runs_dir()) / r_a.get("dir_name", "")
            dir_b = Path(r_b["source_dir"]) if r_b.get("source_dir") else Path(get_default_runs_dir()) / r_b.get("dir_name", "")
            print("\n⚔️ Avvio valutazione estesa testa a testa su 20 scenari identici...")
            ext = _esegui_valutazione_comparativa_lunar(
                run_dir_a=dir_a,
                run_dir_b=dir_b,
                label_a=r_a["name"],
                label_b=r_b["name"],
                n_episodes=20,
                video_seeds=[42, 999],
                env_kwargs_a=r_a.get("env_kwargs"),
                env_kwargs_b=r_b.get("env_kwargs"),
            )
            if ext:
                extended_results = ext
                _mostra_dashboard_testa_a_testa_lunar(r_a, r_b, ext)
        except Exception as e:
            print(f"[play2learn] Nota: valutazione estesa opzionale completata con avviso: {e}")

    return {"runs": runs_data, "comparison_plot": save_img, "head_to_head": extended_results}


def genera_report_da_timestamp(
    timestamp: str = "latest",
    tipo: str = "Base",
    autore: str = "Studente",
    titolo: str | None = None,
    note: str = "",
    n_extra_episodes: int = 35,
    target_success_videos: int = 4,
    target_failure_videos: int = 4,
    output_dir: Path | str | None = None,
) -> dict[str, Any]:
    """
    Genera la reportistica tecnica completa (Scheda Tecnica PDF 300 DPI, HTML, Markdown)
    a partire dal timestamp (es. '20261115_210530') o dal nome di una run passata.

    Parametri:
      - timestamp: stringa del timestamp (es. '20261115_210530') oppure 'latest' per la run più recente.
      - tipo: 'Base' (genera il report con i dati archiviati) oppure
              'Avanzata' (ricarica il modello, esegue nuove run di verifica e registra più video di test).
      - autore: nome dello studente o gruppo.
      - titolo: titolo personalizzato dell'esperimento (opzionale).
      - note: note personali e considerazioni di debug.
      - n_extra_episodes: numero di episodi di sweep per la valutazione avanzata (default 35).
      - target_success_videos: video di successo da registrare in modalità avanzata (default 4).
      - target_failure_videos: video di fallimento da registrare in modalità avanzata (default 4).
      - output_dir: cartella di salvataggio (opzionale, default sottocartella timestampata della run).
    """
    from play2learn_lunarlander.storage import find_run_by_timestamp, mostra_cronologia_run
    from play2learn_lunarlander.visualizer import display_notebook_summary

    print("\n" + "=" * 78)
    print("  🕒 GENERATORE DI REPORT DA TIMESTAMP — LUNAR LANDER")
    print("=" * 78)

    # 1. Ricerca della directory della run dal timestamp
    run_dir = find_run_by_timestamp(timestamp)
    if run_dir is None:
        print(f"❌ Nessuna run trovata corrispondente a: '{timestamp}'")
        print("💡 Ecco l'elenco delle run disponibili con i relativi timestamp da copiare:\n")
        mostra_cronologia_run()
        return {}

    print(f"🔍 Run individuata con successo: {run_dir}")

    meta_file = run_dir / "run_metadata.json"
    if meta_file.exists():
        try:
            meta = json.loads(meta_file.read_text(encoding="utf-8"))
        except Exception:
            meta = {}
    else:
        meta = {}

    mission = meta.get("mission", {})
    mission_title = mission.get("title", "Lunar Lander")
    env_kwargs = mission.get("env_kwargs", {})

    if not titolo:
        titolo = f"Esperimento {mission_title} — Reinforcement Learning"
    if not note:
        note = meta.get("notes") or meta.get("favorite_info", {}).get("notes") or ""

    is_avanzata = "avanzat" in str(tipo).lower()

    # 2. Se modalità Avanzata: esegui nuove run di test e registra più video
    if is_avanzata:
        print("\n🚀 [Modalità AVANZATA attiva] Avvio sessione di verifica estesa per registrare e salvare più video...")
        model_path = None
        for cand in ("best_model.zip", "ppo_lunar_lander.zip"):
            if (run_dir / cand).exists():
                model_path = run_dir / cand
                break
        if model_path is None:
            zips = list(run_dir.glob("*.zip"))
            if zips:
                model_path = zips[0]

        if model_path is not None:
            try:
                from stable_baselines3 import PPO
                from play2learn_lunarlander.evaluator import evaluate_and_record
                from play2learn_lunarlander.config import ENV_ID

                print(f"📦 Caricamento modello salvato da: {model_path.name}")
                model = PPO.load(str(model_path))

                # Ricostruzione della funzione custom_reward dalla run con i moduli necessari nello scope
                reward_fn = None
                reward_file = run_dir / "reward_function.py"
                if reward_file.exists():
                    try:
                        reward_fn = _load_reward_fn_from_source(reward_file.read_text(encoding="utf-8"))
                    except Exception:
                        reward_fn = None

                if reward_fn is None and "reward_source_code" in meta:
                    try:
                        reward_fn = _load_reward_fn_from_source(meta["reward_source_code"])
                    except Exception:
                        reward_fn = None

                if reward_fn is None:
                    reward_fn = lambda obs, act, s, c, t: 0.0

                env_id = meta.get("env_id") or ENV_ID
                videos_dir = run_dir / "videos"
                videos_dir.mkdir(parents=True, exist_ok=True)

                print(f"🎬 Registrazione di nuovi video di test in: {videos_dir}")
                adv_stats = evaluate_and_record(
                    model=model,
                    env_id=env_id,
                    reward_fn=reward_fn,
                    video_dir=videos_dir,
                    target_successes=target_success_videos,
                    target_failures=target_failure_videos,
                    sweep_timeout_seconds=8.0,
                    min_eval_episodes=n_extra_episodes,
                    max_eval_episodes=n_extra_episodes + 30,
                    seed=int(datetime.datetime.now().timestamp()) % 10000,
                    env_kwargs=env_kwargs,
                    create_gif=False,
                    filename_prefix="avanzato",
                )

                # Serializza solo dati scalari privi di oggetti Path non serializzabili in JSON
                clean_adv = _serialize_eval_metrics(adv_stats)
                meta["eval_metrics_avanzata"] = clean_adv
                meta["eval_metrics"] = clean_adv
                atomic_write_json(meta_file, meta)
                print(f"✅ Sessione avanzata completata: {adv_stats.get('eval_success_rate', 0.0):.1f}% di successo su {adv_stats.get('total_evaluated_episodes', 0)} voli!")
            except Exception as e:
                print(f"⚠️ Impossibile completare la sessione estesa ({e}). Utilizzo dati pregressi.")
        else:
            print(f"ℹ️ File pesi del modello (.zip) non trovato in '{run_dir.name}'. Verranno utilizzati i video e i dati esistenti.")
    else:
        print("📄 [Modalità Base] Generazione report dai dati e video archiviati per la run.")

    # 3. Generazione report (PDF 300 DPI, HTML, MD)
    rep_files = genera_report_esperimento(
        run_or_fav=run_dir,
        autore=autore,
        titolo=titolo,
        note=note,
        output_dir=output_dir,
    )

    # 4. Visualizzazione inline dei video e del grafico nel notebook
    plot_path = run_dir / "reward_plot.png"
    vids_dir = run_dir / "videos"
    all_videos = sorted(vids_dir.glob("*.mp4"), key=lambda p: p.stat().st_mtime, reverse=True) if vids_dir.exists() else []

    print("\n" + "=" * 78)
    print("  📊 TELEMETRIA DI VOLO E VIDEO SALVATI:")
    print("=" * 78)
    display_notebook_summary(
        plot_path=plot_path if plot_path.exists() else "",
        videos=all_videos,
        max_videos=6 if is_avanzata else 3,
    )

    print("\n" + "=" * 78)
    print(f"  ✨ REPORT ({tipo.upper()}) PRONTO E SALVATO CON SUCCESSO!")
    print(f"  • Scheda Tecnica PDF (300 DPI): {rep_files.get('pdf_path')}")
    print(f"  • Report HTML Interattivo:     {rep_files.get('html_path')}")
    print(f"  • Documento Markdown:          {rep_files.get('md_path')}")
    print("=" * 78 + "\n")

    return {
        "run_dir": run_dir,
        "meta": meta,
        "rep_files": rep_files,
        "videos": all_videos,
    }
