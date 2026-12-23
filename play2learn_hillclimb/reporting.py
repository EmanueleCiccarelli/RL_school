"""
Modulo di Reportistica Tecnica e Documentazione per Play2Learn Hill Climb Racing.
Genera Schede Tecniche in formato PDF (2 pagine A4), HTML5 standalone e Markdown per analisi e maturità.
"""

from __future__ import annotations

import datetime
import html
import re
from pathlib import Path
from typing import Any, Optional

try:
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.backends.backend_pdf import PdfPages
    from matplotlib.figure import Figure
    _MPL_AVAILABLE = True
except ImportError:
    _MPL_AVAILABLE = False

from play2learn_core.reporting import load_reward_fn_from_source, serialize_eval_metrics
from play2learn_core.storage import _extract_run_sort_key, atomic_write_json
from play2learn_hillclimb.config import MISSIONS
from play2learn_hillclimb.diagnostics import diagnose_hill_climb_behavior
from play2learn_hillclimb.storage import (
    BASE_RUNS_DIR,
    find_run_by_timestamp,
    get_default_runs_dir,
    load_run_metadata,
)
from play2learn_hillclimb.visualizer import display_notebook_summary, plot_hill_telemetry


def _extract_mission_info(metadata: dict[str, Any]) -> tuple[str, str]:
    """Estrae (mission_key, mission_title) dai metadati gestendo sia dict che str."""
    raw_mission = metadata.get("mission", metadata.get("mission_name", "campagna_standard"))
    if isinstance(raw_mission, dict):
        key = str(raw_mission.get("key", "campagna_standard"))
        default_title = MISSIONS.get(key, {}).get("nome", key)
        title = str(raw_mission.get("title", default_title))
        return key, title
    key = str(raw_mission or "campagna_standard")
    title = str(MISSIONS.get(key, {}).get("nome", key))
    return key, title


def _genera_pdf_hillclimb_fpdf2(
    pdf_path: Path,
    metadata: dict[str, Any],
    telemetry_img: Path | None,
    diag_text: str,
    titolo: str,
    autore: str,
    note: str,
) -> Path | None:
    """Genera scheda tecnica PDF 2 pagine A4 ad alte prestazioni con fpdf2."""
    try:
        from fpdf import FPDF
    except ImportError:
        return None

    _, mission_title = _extract_mission_info(metadata)
    metrics = metadata.get("eval_metrics", {})
    succ_rate = float(metrics.get("success_rate", metrics.get("eval_success_rate", 0.0)))
    crash_rate = float(metrics.get("crash_rate", 0.0))
    tout_rate = float(metrics.get("timeout_rate", 0.0))
    mean_dist = float(metrics.get("mean_distance", 0.0))
    max_dist = float(metrics.get("max_distance", 0.0))
    mean_spd = float(metrics.get("mean_speed", 0.0))
    airtime = float(metrics.get("mean_airtime_pct", 0.0))
    code_src = str(metadata.get("reward_source_code") or "# Codice reward non disponibile.").strip()

    def _latin1(txt: str) -> str:
        return str(txt).encode("latin-1", "replace").decode("latin-1")

    try:
        pdf = FPDF(orientation="P", unit="mm", format="A4")
        pdf.set_auto_page_break(auto=True, margin=12)

        # Pagina 1: Intestazione, KPI, Telemetria 2x2
        pdf.add_page()
        pdf.set_font("Helvetica", "B", 14)
        pdf.set_text_color(13, 71, 161)
        pdf.cell(0, 8, _latin1("SCHEDA TECNICA ESPERIMENTO - HILL CLIMB RACING"), ln=True, align="C")

        pdf.set_font("Helvetica", "", 9.5)
        pdf.set_text_color(51, 51, 51)
        ts_str = str(metadata.get("timestamp", datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")))
        pdf.cell(0, 6, _latin1(f"{titolo}   |   Autore: {autore}   |   Data: {ts_str}"), ln=True, align="C")
        pdf.set_font("Helvetica", "I", 9)
        pdf.cell(0, 5, _latin1(f"Missione: {mission_title}   |   Timesteps: {int(metadata.get('total_timesteps', 0)):,}"), ln=True, align="C")
        pdf.ln(4)

        pdf.set_font("Helvetica", "B", 11)
        pdf.set_text_color(21, 101, 192)
        pdf.cell(0, 7, "1. Prestazioni e Metriche di Guida", ln=True)
        col_w = [72, 46, 40, 32]
        headers = ["Parametro di Guida", "Valore Misurato", "Riferimento", "Stato"]
        rows = [
            ["Percentuale di Successo (>= 800m)", f"{succ_rate:.1f}%", ">= 80.0%", "OK" if succ_rate >= 80 else "IN CORSO"],
            ["Schianti / Ribaltamenti", f"{crash_rate:.1f}%", "Minimizzare", "OTTIMO" if crash_rate <= 10 else "ATTENZIONE"],
            ["Blocchi in Salita / Timeout", f"{tout_rate:.1f}%", "Minimizzare", "OTTIMO" if tout_rate <= 10 else "ATTENZIONE"],
            ["Distanza Media / Record", f"{mean_dist:.1f}m / {max_dist:.1f}m", ">= 800.0m", "OK" if mean_dist >= 800 else "IN CORSO"],
            ["Velocita Media di Punta", f"{mean_spd:.2f} m/s", "Dinamica", "NOMINALE"],
            ["Tempo in Volo (Airtime)", f"{airtime:.1f}%", "Equilibrato", "NOMINALE"],
        ]

        pdf.set_fill_color(227, 242, 253)
        pdf.set_font("Helvetica", "B", 8.5)
        for w, h_txt in zip(col_w, headers):
            pdf.cell(w, 7, _latin1(h_txt), border=1, align="C", fill=True)
        pdf.ln()

        pdf.set_font("Helvetica", "", 8.5)
        pdf.set_text_color(30, 30, 30)
        for r in rows:
            for idx, (w, val) in enumerate(zip(col_w, r)):
                pdf.cell(w, 6.5, _latin1(val), border=1, align="L" if idx == 0 else "C")
            pdf.ln()

        if telemetry_img and Path(telemetry_img).exists():
            pdf.ln(5)
            pdf.set_font("Helvetica", "B", 11)
            pdf.set_text_color(21, 101, 192)
            pdf.cell(0, 7, "2. Dashboard Telemetrica di Collaudo", ln=True)
            pdf.image(str(telemetry_img), x=10, w=190)

        # Pagina 2: Codice Custom Reward, Diagnostica e Note
        pdf.add_page()
        pdf.set_font("Helvetica", "B", 12)
        pdf.set_text_color(13, 71, 161)
        pdf.cell(0, 8, "3. Codice Sorgente Funzione di Reward", ln=True)
        pdf.set_fill_color(248, 249, 250)
        pdf.set_font("Courier", "", 7.5)
        pdf.set_text_color(20, 20, 20)
        pdf.multi_cell(0, 3.8, _latin1(code_src), border=1, fill=True)

        pdf.ln(4)
        pdf.set_font("Helvetica", "B", 11)
        pdf.set_text_color(21, 101, 192)
        pdf.cell(0, 7, "4. Diagnostica del Coach di Guida", ln=True)
        clean_diag = re.sub(r"[^\x20-\xFF\n]+", "", diag_text).strip()
        pdf.set_fill_color(241, 248, 233)
        pdf.set_font("Courier", "", 8)
        pdf.set_text_color(30, 30, 30)
        pdf.multi_cell(0, 4.2, _latin1(clean_diag), border=1, fill=True)

        pdf.ln(4)
        pdf.set_font("Helvetica", "B", 11)
        pdf.set_text_color(21, 101, 192)
        pdf.cell(0, 7, "5. Note di Debug e Osservazioni", ln=True)
        pdf.set_fill_color(255, 253, 231)
        pdf.set_font("Helvetica", "", 9)
        pdf.set_text_color(40, 40, 40)
        pdf.multi_cell(0, 5, _latin1(note or "Nessuna annotazione inserita."), border=1, fill=True)

        pdf.output(str(pdf_path))
        return pdf_path
    except Exception:
        return None


def _genera_pdf_hillclimb_mpl(
    pdf_path: Path,
    metadata: dict[str, Any],
    telemetry_img: Path | None,
    diag_text: str,
    titolo: str,
    autore: str,
    note: str,
) -> None:
    """Fallback PDF 2 pagine tramite Matplotlib Figure/FigureCanvasAgg (zero leak su pyplot)."""
    _, mission_title = _extract_mission_info(metadata)
    metrics = metadata.get("eval_metrics", {})
    succ_rate = float(metrics.get("success_rate", metrics.get("eval_success_rate", 0.0)))
    crash_rate = float(metrics.get("crash_rate", 0.0))
    tout_rate = float(metrics.get("timeout_rate", 0.0))
    mean_dist = float(metrics.get("mean_distance", 0.0))
    max_dist = float(metrics.get("max_distance", 0.0))
    mean_spd = float(metrics.get("mean_speed", 0.0))
    airtime = float(metrics.get("mean_airtime_pct", 0.0))
    code_src = str(metadata.get("reward_source_code") or "# Codice reward non disponibile.").strip()

    with PdfPages(str(pdf_path)) as pdf:
        fig1 = Figure(figsize=(8.27, 11.69), dpi=150)
        FigureCanvasAgg(fig1)

        fig1.text(0.5, 0.955, "SCHEDA TECNICA ESPERIMENTO — HILL CLIMB RACING",
                  ha="center", va="top", fontsize=13.5, fontweight="bold", color="#0d47a1")
        ts_str = str(metadata.get("timestamp", datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")))
        fig1.text(0.5, 0.932, f"{titolo}   |   Autore: {autore}   |   Data: {ts_str}",
                  ha="center", va="top", fontsize=10.0, color="#333333")
        fig1.text(0.5, 0.912, f"Missione: {mission_title}   |   Timesteps: {int(metadata.get('total_timesteps', 0)):,}",
                  ha="center", va="top", fontsize=9.2, style="italic", color="#555555")

        fig1.text(0.06, 0.880, "1. Prestazioni e Metriche di Guida",
                  fontsize=11.0, fontweight="bold", color="#1565c0")
        ax_table = fig1.add_axes([0.06, 0.695, 0.88, 0.175])
        ax_table.axis("off")
        table_vals = [
            ["Percentuale di Successo (>= 800m)", f"{succ_rate:.1f}%", ">= 80.0%", "OK" if succ_rate >= 80 else "IN CORSO"],
            ["Schianti / Ribaltamenti", f"{crash_rate:.1f}%", "Minimizzare", "OTTIMO" if crash_rate <= 10 else "ATTENZIONE"],
            ["Blocchi in Salita / Timeout", f"{tout_rate:.1f}%", "Minimizzare", "OTTIMO" if tout_rate <= 10 else "ATTENZIONE"],
            ["Distanza Media / Record", f"{mean_dist:.1f}m / {max_dist:.1f}m", ">= 800.0m", "OK" if mean_dist >= 800 else "IN CORSO"],
            ["Velocità Media di Punta", f"{mean_spd:.2f} m/s", "Dinamica", "NOMINALE"],
            ["Tempo in Volo (Airtime)", f"{airtime:.1f}%", "Equilibrato", "NOMINALE"],
        ]
        tab = ax_table.table(
            cellText=table_vals,
            colLabels=["Parametro di Guida", "Valore Misurato", "Riferimento", "Stato"],
            colWidths=[0.36, 0.24, 0.20, 0.20],
            loc="center",
            cellLoc="center",
            colColours=["#e3f2fd"] * 4,
        )
        tab.auto_set_font_size(False)
        tab.set_fontsize(8.3)
        tab.scale(1.0, 1.4)

        if telemetry_img and Path(telemetry_img).exists():
            fig1.text(0.06, 0.665, "2. Dashboard Telemetrica di Collaudo",
                      fontsize=11.0, fontweight="bold", color="#1565c0")
            img = plt.imread(str(telemetry_img))
            ax_img = fig1.add_axes([0.06, 0.05, 0.88, 0.60])
            ax_img.imshow(img, interpolation="antialiased")
            ax_img.axis("off")

        pdf.savefig(fig1)
        fig1.clear()

        fig2 = Figure(figsize=(8.27, 11.69), dpi=150)
        FigureCanvasAgg(fig2)
        fig2.text(0.5, 0.955, "CODICE SORGENTE, DIAGNOSTICA E NOTE",
                  ha="center", va="top", fontsize=13.5, fontweight="bold", color="#0d47a1")
        fig2.text(0.06, 0.915, "3. Codice Sorgente Funzione di Reward:",
                  fontsize=11.0, fontweight="bold", color="#1565c0")
        fig2.text(
            0.06, 0.895, code_src,
            fontsize=7.2, family="monospace", va="top",
            bbox=dict(boxstyle="round,pad=0.6", facecolor="#f8f9fa", edgecolor="#90caf9", lw=1.2),
        )
        clean_diag = re.sub(r"[^\x20-\xFF\n]+", "", diag_text).strip()
        fig2.text(0.06, 0.42, "4. Diagnostica del Coach:",
                  fontsize=10.5, fontweight="bold", color="#1565c0")
        fig2.text(
            0.06, 0.40, clean_diag,
            fontsize=7.6, family="monospace", va="top",
            bbox=dict(boxstyle="round,pad=0.5", facecolor="#f1f8e9", edgecolor="#81c784", lw=1.2),
        )
        fig2.text(0.06, 0.16, "5. Note dello Studente:",
                  fontsize=10.5, fontweight="bold", color="#1565c0")
        fig2.text(
            0.06, 0.14, note or "Nessuna annotazione inserita.",
            fontsize=8.5, family="sans-serif", va="top",
            bbox=dict(boxstyle="round,pad=0.5", facecolor="#fffde7", edgecolor="#fbc02d", lw=1.2),
        )
        pdf.savefig(fig2)
        fig2.clear()


def genera_report_esperimento(
    run_dir: Path | str,
    metadata: Optional[dict[str, Any]] = None,
    titolo: str = "Esperimento Hill Climb Racing",
    autore: str = "Studente Play2Learn",
    note: str = "",
    **kwargs: Any,
) -> dict[str, Path]:
    """Genera la suite completa di report (PDF, HTML5, Markdown) per una run completata."""
    run_dir = Path(run_dir)
    if metadata is None:
        metadata = load_run_metadata(run_dir)

    metrics = metadata.get("eval_metrics", {})
    history = metadata.get("history", metrics.get("history", []))
    _, mission_title = _extract_mission_info(metadata)

    # 1. Generazione grafico telemetria
    telemetry_img = run_dir / "telemetria_esperimento.png"
    if history and _MPL_AVAILABLE and not telemetry_img.exists():
        try:
            plot_hill_telemetry(history, output_path=telemetry_img)
        except Exception as e:
            print(f"[play2learn] Errore plot telemetria: {e}")

    # 2. Diagnostica testuale
    diag_text = diagnose_hill_climb_behavior(metrics)
    code_source = metadata.get("reward_source_code", "")
    succ_rate = float(metrics.get("success_rate", metrics.get("eval_success_rate", 0.0)))

    # 3. Report Markdown
    code_md_block = f"\n## 💻 Codice Sorgente Custom Reward\n```python\n{code_source}\n```\n" if code_source else ""
    md_path = run_dir / "report_esperimento.md"
    md_content = f"""# 🏎️ Scheda Tecnica: {titolo}

* **Data e Ora:** {metadata.get('timestamp', datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S'))}
* **Autore:** {autore}
* **Missione:** {mission_title}
* **Timesteps Addestramento:** {int(metadata.get('total_timesteps', 300_000)):,}

---

## 📊 Prestazioni e Metriche di Guida

| Metrica | Risultato |
| :--- | :--- |
| **Percentuale di Successo (>= 800m)** | **{succ_rate:.1f}%** |
| **Tasso di Schianto (Ribaltamento)** | {metrics.get('crash_rate', 0.0):.1f}% |
| **Tasso di Timeout (Blocco)** | {metrics.get('timeout_rate', 0.0):.1f}% |
| **Distanza Media Percorsa** | {metrics.get('mean_distance', 0.0):.1f} m |
| **Distanza Massima (Record)** | **{metrics.get('max_distance', 0.0):.1f} m** |
| **Velocità Media di Punta** | {metrics.get('mean_speed', 0.0):.2f} m/s |
| **Tempo Trascorso in Volo (Airtime)** | {metrics.get('mean_airtime_pct', 0.0):.1f}% |
{code_md_block}
---

## 📋 Diagnostica del Coach

```text
{diag_text}
```

---

## 💡 Note dello Studente
{note if note else "Nessuna nota aggiuntiva."}

---
*Generato automaticamente da Play2Learn Hill Climb Racing Engine.*
"""
    md_path.write_text(md_content, encoding="utf-8")

    # 4. Report HTML5 Standalone con telemetria incorporata
    plot_b64_tag = ""
    if telemetry_img.exists():
        try:
            import base64
            img_b64 = base64.b64encode(telemetry_img.read_bytes()).decode("ascii")
            plot_b64_tag = f'<div style="text-align:center; margin:22px 0;"><img src="data:image/png;base64,{img_b64}" style="max-width:100%; border-radius:8px; box-shadow:0 3px 12px rgba(0,0,0,0.12);" alt="Dashboard Telemetrica"/></div>'
        except Exception:
            plot_b64_tag = f'<div style="text-align:center; margin:22px 0;"><img src="{telemetry_img.name}" style="max-width:100%;" alt="Dashboard Telemetrica"/></div>'

    code_html_block = ""
    if code_source:
        code_html_block = f"""
  <h3>💻 Codice Sorgente Custom Reward</h3>
  <pre style="background:#1e1e1e; color:#d4d4d4; padding:14px; border-radius:6px; font-size:13px; overflow-x:auto;"><code>{html.escape(code_source)}</code></pre>
"""

    html_path = run_dir / "report_esperimento.html"
    html_content = f"""<!DOCTYPE html>
<html lang="it">
<head>
  <meta charset="UTF-8">
  <title>{html.escape(titolo)}</title>
  <style>
    body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif; margin: 30px; background: #f8f9fa; color: #212529; }}
    .container {{ max-width: 960px; margin: auto; background: #ffffff; padding: 32px; border-radius: 10px; box-shadow: 0 4px 15px rgba(0,0,0,0.08); }}
    h1 {{ color: #0d47a1; border-bottom: 2px solid #e9ecef; padding-bottom: 12px; margin-top: 0; }}
    .meta-box {{ background: #e3f2fd; padding: 12px 18px; border-radius: 6px; margin-bottom: 20px; font-size: 14px; }}
    table {{ width: 100%; border-collapse: collapse; margin: 20px 0; }}
    th, td {{ padding: 12px; text-align: left; border-bottom: 1px solid #dee2e6; }}
    th {{ background: #f1f3f5; font-weight: bold; }}
    .badge-success {{ color: #1b5e20; font-weight: bold; font-size: 15px; }}
    pre {{ background: #212529; color: #f8f9fa; padding: 15px; border-radius: 6px; overflow-x: auto; font-size: 13px; }}
    .notes-box {{ background: #fffde7; padding: 14px 18px; border-left: 4px solid #fbc02d; border-radius: 4px; margin-top: 16px; font-size: 13.5px; }}
  </style>
</head>
<body>
<div class="container">
  <h1>🏎️ Scheda Tecnica Esperimento: Hill Climb Racing</h1>
  <div class="meta-box">
    <div><strong>Titolo:</strong> {html.escape(titolo)} | <strong>Autore:</strong> {html.escape(autore)}</div>
    <div><strong>Missione:</strong> {html.escape(mission_title)} | <strong>Data:</strong> {html.escape(str(metadata.get('timestamp', '')))}</div>
  </div>

  <h2>1. Prestazioni e Metriche di Guida</h2>
  <table>
    <tr><th>Parametro di Guida</th><th>Valore Misurato</th><th>Riferimento Obiettivo</th></tr>
    <tr><td><strong>Percentuale di Successo (&ge; 800m)</strong></td><td class="badge-success">{succ_rate:.1f}%</td><td>&ge; 80.0%</td></tr>
    <tr><td>Schianti / Ribaltamenti</td><td>{metrics.get('crash_rate', 0.0):.1f}%</td><td>Minimizzare</td></tr>
    <tr><td>Blocchi in Salita / Timeout</td><td>{metrics.get('timeout_rate', 0.0):.1f}%</td><td>Minimizzare</td></tr>
    <tr><td>Distanza Media Percorsa</td><td>{metrics.get('mean_distance', 0.0):.1f} m</td><td>&ge; 800.0 m</td></tr>
    <tr><td>Distanza Massima (Record)</td><td><strong>{metrics.get('max_distance', 0.0):.1f} m</strong></td><td>&ge; 800.0 m</td></tr>
    <tr><td>Velocità Media di Punta</td><td>{metrics.get('mean_speed', 0.0):.2f} m/s</td><td>Dinamica sostenuta</td></tr>
    <tr><td>Tempo in Volo (Airtime)</td><td>{metrics.get('mean_airtime_pct', 0.0):.1f}%</td><td>Equilibrato</td></tr>
  </table>

  {plot_b64_tag}
  {code_html_block}

  <h2>2. Diagnostica del Coach</h2>
  <pre>{html.escape(diag_text)}</pre>

  <h2>3. Note di Debug e Considerazioni dello Studente</h2>
  <div class="notes-box">
    {html.escape(note) if note else "<em>Nessuna annotazione inserita. Puoi modificare questo report per aggiungere le tue osservazioni.</em>"}
  </div>
</div>
</body>
</html>
"""
    html_path.write_text(html_content, encoding="utf-8")

    # 5. Scheda Tecnica PDF (2 pagine A4: fpdf2 fast-path + fallback Matplotlib FigureCanvasAgg)
    pdf_path = run_dir / "scheda_esperimento.pdf"
    fast_pdf = _genera_pdf_hillclimb_fpdf2(
        pdf_path=pdf_path,
        metadata=metadata,
        telemetry_img=telemetry_img if telemetry_img.exists() else None,
        diag_text=diag_text,
        titolo=titolo,
        autore=autore,
        note=note,
    )
    if (fast_pdf is None or not fast_pdf.exists()) and _MPL_AVAILABLE:
        try:
            _genera_pdf_hillclimb_mpl(
                pdf_path=pdf_path,
                metadata=metadata,
                telemetry_img=telemetry_img if telemetry_img.exists() else None,
                diag_text=diag_text,
                titolo=titolo,
                autore=autore,
                note=note,
            )
        except Exception as e:
            print(f"[play2learn] Avviso generazione PDF: {e}")

    print(f"✅ Report tecnico generato in: {run_dir.name}")
    print(f"   • PDF:      {pdf_path.name}")
    print(f"   • HTML:     {html_path.name}")
    print(f"   • Markdown: {md_path.name}")

    return {
        "md": md_path,
        "html": html_path,
        "pdf": pdf_path,
        "md_path": md_path,
        "html_path": html_path,
        "pdf_path": pdf_path,
        "telemetry_img": telemetry_img,
    }


def genera_report_da_timestamp(
    timestamp: str = "latest",
    tipo: str = "Base",
    autore: str = "Studente",
    titolo: Optional[str] = None,
    note: str = "",
    base_dir: Optional[Path | str] = None,
    n_extra_episodes: int = 25,
    max_video_successes: int = 4,
    max_video_failures: int = 4,
    **kwargs: Any,
) -> dict[str, Any]:
    """
    Rigenera la scheda tecnica di una run passata cercando per timestamp o nome cartella.
    Supporta:
      - tipo='Base': genera report dai dati archiviati e mostra grafici/video nel notebook.
      - tipo='Avanzata': ricarica il modello salvato, esegue nuovi test estesi, salva più video e rigenera il report.
    """
    eff_base_dir = Path(base_dir) if base_dir is not None else get_default_runs_dir()
    target_dir = find_run_by_timestamp(timestamp, eff_base_dir)
    if target_dir is None:
        matches = [
            m for m in eff_base_dir.glob(f"*{timestamp}*")
            if m.is_dir() and (m / "run_metadata.json").exists()
        ]
        if not matches:
            print(f"❌ Nessuna run trovata corrispondente a: '{timestamp}'")
            mostra_cronologia(eff_base_dir)
            raise FileNotFoundError(f"Nessuna cartella trovata corrispondente al timestamp: {timestamp}")
        target_dir = matches[0]

    meta = load_run_metadata(target_dir)
    mission_key, mission_title = _extract_mission_info(meta)
    title_str = titolo if titolo is not None else f"Esperimento {mission_title}"
    is_avanzata = "avanzat" in str(tipo).lower()

    if is_avanzata:
        print("\n🚀 [Modalità AVANZATA attiva] Avvio sessione di verifica estesa per registrare più video...")
        model_path = None
        for cand in ("best_model.zip", "final_model.zip"):
            if (target_dir / cand).exists():
                model_path = target_dir / cand
                break
        if model_path is None:
            zips = list(target_dir.glob("*.zip"))
            if zips:
                model_path = zips[0]

        if model_path is not None:
            try:
                from stable_baselines3 import PPO
                from play2learn_hillclimb.evaluator import evaluate_and_record

                model = PPO.load(str(model_path), device="cpu")
                reward_fn = None
                reward_file = target_dir / "reward_function.py"
                if reward_file.exists():
                    reward_fn = load_reward_fn_from_source(reward_file.read_text(encoding="utf-8"))
                if reward_fn is None and meta.get("reward_source_code"):
                    reward_fn = load_reward_fn_from_source(str(meta["reward_source_code"]))

                base_seed = int(datetime.datetime.now().timestamp()) % 10000
                eval_seeds = [base_seed + i * 17 for i in range(max(1, int(n_extra_episodes)))]
                adv_stats = evaluate_and_record(
                    model=model,
                    mission=mission_key,
                    reward_fn=reward_fn,
                    output_dir=target_dir,
                    eval_seeds=eval_seeds,
                    max_steps=1600,
                    frame_skip=3,
                    max_video_successes=max_video_successes,
                    max_video_failures=max_video_failures,
                )
                history = adv_stats.get("history", [])
                telemetry_img = target_dir / "telemetria_esperimento.png"
                if history and _MPL_AVAILABLE:
                    plot_hill_telemetry(history, output_path=telemetry_img)

                clean_adv = serialize_eval_metrics(adv_stats)
                meta["eval_metrics_avanzata"] = clean_adv
                meta["eval_metrics"] = clean_adv
                meta["history"] = history
                atomic_write_json(target_dir / "run_metadata.json", meta)
                print(
                    f"✅ Sessione avanzata completata: "
                    f"{adv_stats.get('success_rate', 0.0):.1f}% su {adv_stats.get('total_episodes', 0)} prove!"
                )
            except Exception as exc:
                print(f"⚠️ Impossibile completare la sessione avanzata ({exc}). Utilizzo i dati archiviati.")
        else:
            print(f"ℹ️ Nessun modello (.zip) trovato in '{target_dir.name}'. Utilizzo i dati archiviati.")

    rep_files = genera_report_esperimento(
        run_dir=target_dir,
        metadata=meta,
        titolo=title_str,
        autore=autore,
        note=note,
    )

    telemetry_img = target_dir / "telemetria_esperimento.png"
    all_videos = sorted(target_dir.glob("*.mp4"), key=lambda p: p.stat().st_mtime, reverse=True)
    if not all_videos and (target_dir / "videos").exists():
        all_videos = sorted((target_dir / "videos").glob("*.mp4"), key=lambda p: p.stat().st_mtime, reverse=True)

    display_notebook_summary(
        plot_path=telemetry_img if telemetry_img.exists() else None,
        videos=all_videos,
        max_videos=6 if is_avanzata else 3,
    )

    return {
        **rep_files,
        "run_dir": target_dir,
        "meta": meta,
        "rep_files": rep_files,
        "videos": all_videos,
    }


def mostra_cronologia(base_dir: Optional[Path | str] = None) -> None:
    """Mostra la tabella di tutte le sessioni di addestramento eseguite."""
    eff_base_dir = Path(base_dir) if base_dir is not None else get_default_runs_dir()
    if not eff_base_dir.exists():
        print("[play2learn] Nessun esperimento registrato.")
        return

    runs = sorted(
        (
            d
            for d in eff_base_dir.iterdir()
            if d.is_dir()
            and d.name not in ("favorites", "preferiti", "successi")
            and (d / "run_metadata.json").exists()
        ),
        key=_extract_run_sort_key,
        reverse=True,
    )
    if not runs:
        print("[play2learn] Nessuna run trovata in runs/.")
        return

    print("══════════════════════════════════════════════════════════════════════════════════")
    print(f"{'TIMESTAMP / DIRECTORY':<35} | {'MISSIONE':<20} | {'SUCCESSO %':<10} | {'DIST MAX'}")
    print("──────────────────────────────────────────────────────────────────────────────────")
    for r in runs:
        meta = load_run_metadata(r)
        metrics = meta.get("eval_metrics", {})
        ts = r.name
        _, miss_title = _extract_mission_info(meta)
        succ = f"{metrics.get('success_rate', metrics.get('eval_success_rate', 0.0)):.1f}%"
        dmax = f"{metrics.get('max_distance', 0.0):.1f}m"
        print(f"{ts:<35} | {miss_title[:18]:<20} | {succ:<10} | {dmax}")
    print("══════════════════════════════════════════════════════════════════════════════════")


mostra_cronologia_run = mostra_cronologia
