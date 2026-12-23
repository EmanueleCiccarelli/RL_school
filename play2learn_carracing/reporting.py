"""
Modulo di Reportistica Tecnica per Play2Learn Car Racing.
Genera Schede Tecniche PDF (2 pagine A4), HTML5 standalone e Markdown
includendo la configurazione e calibrazione della CNN di reward.
"""

from __future__ import annotations

import base64
import datetime
import html
import re
from pathlib import Path
from typing import Any, Optional

try:
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.backends.backend_pdf import PdfPages
    from matplotlib.figure import Figure
    import matplotlib.pyplot as plt
    _MPL_AVAILABLE = True
except ImportError:
    _MPL_AVAILABLE = False

import numpy as np

from play2learn_core.base_env import build_reward_caller
from play2learn_core.reporting import load_reward_fn_from_source, serialize_eval_metrics
from play2learn_core.storage import _extract_run_sort_key, atomic_write_json, atomic_write_text
from play2learn_carracing.cnn_reward import resolve_device
from play2learn_carracing.config import DEFAULT_FRAME_SKIP, MISSIONS
from play2learn_carracing.diagnostics import diagnose_car_racing_behavior
from play2learn_carracing.storage import (
    find_run_by_timestamp,
    get_default_runs_dir,
    load_run_metadata,
)
from play2learn_carracing.visualizer import display_notebook_summary, plot_carracing_telemetry


def _extract_mission_info(metadata: dict[str, Any]) -> tuple[str, str]:
    raw_mission = metadata.get("mission", metadata.get("mission_name", "circuito_standard"))
    if isinstance(raw_mission, dict):
        key = str(raw_mission.get("key", "circuito_standard"))
        default_title = MISSIONS.get(key, {}).get("nome", key)
        title = str(raw_mission.get("title", default_title))
        return key, title
    key = str(raw_mission or "circuito_standard")
    title = str(MISSIONS.get(key, {}).get("nome", key))
    return key, title


def _format_reward_config_line(metadata: dict[str, Any]) -> str:
    dev = str(metadata.get("device", "auto"))
    n_envs = metadata.get("num_envs", 1)
    tile_scale = float(metadata.get("tile_reward_scale", 1.0))
    time_pen = bool(metadata.get("include_original_time_penalty", True))
    return (
        f"Device: {dev} | Env paralleli: {n_envs} | "
        f"tile_reward_scale: {tile_scale:.2f} | penalità tempo (-0.1/frame): {'ON' if time_pen else 'OFF'}"
    )


def _format_cnn_summary(metadata: dict[str, Any]) -> str:
    cnn_info = metadata.get("cnn_info") or {}
    if not cnn_info:
        return "Nessuna calibrazione CNN registrata per questa run."
    lines = [
        f"Architettura: {cnn_info.get('architecture', 'N/D')}",
    ]
    if "n_params" in cnn_info:
        lines.append(f"Parametri addestrabili: {int(cnn_info['n_params']):,}")
    if "r2_score" in cnn_info:
        lines.append(
            f"Calibrazione: R² = {float(cnn_info['r2_score']):.3f} | "
            f"Val MSE = {float(cnn_info.get('val_mse', 0.0)):.4f} | "
            f"Val MAE = {float(cnn_info.get('val_mae', 0.0)):.4f} | "
            f"crop_hud = {cnn_info.get('crop_hud', False)}"
        )
    if "device" in cnn_info:
        lines.append(f"Dispositivo calibrazione: {cnn_info['device']}")
    return "\n".join(lines)


def _genera_pdf_carracing_fpdf2(
    pdf_path: Path,
    metadata: dict[str, Any],
    telemetry_img: Path | None,
    diag_text: str,
    titolo: str,
    autore: str,
    note: str,
) -> Path | None:
    try:
        from fpdf import FPDF
    except ImportError:
        return None

    mission_key, mission_title = _extract_mission_info(metadata)
    target_pct = float(MISSIONS.get(mission_key, {}).get("lap_complete_percent", 0.80)) * 100.0
    metrics = metadata.get("eval_metrics", {})
    succ_rate = float(metrics.get("success_rate", metrics.get("eval_success_rate", 0.0)))
    crash_rate = float(metrics.get("crash_rate", 0.0))
    tout_rate = float(metrics.get("timeout_rate", 0.0))
    mean_prog = float(metrics.get("mean_progress", 0.0))
    max_prog = float(metrics.get("max_progress", 0.0))
    on_track = float(metrics.get("mean_on_track_pct", 0.0))
    mean_spd = float(metrics.get("mean_speed", 0.0))
    code_src = str(metadata.get("reward_source_code") or "# Codice reward non disponibile.").strip()
    cnn_summary = _format_cnn_summary(metadata)

    def _latin1(txt: str) -> str:
        return str(txt).encode("latin-1", "replace").decode("latin-1")

    def _clean_diag(txt: str) -> str:
        norm = txt.replace("•", "-").replace("═", "=").replace("─", "-")
        return re.sub(r"[^\x20-\xFF\n]+", "", norm).strip()

    try:
        pdf = FPDF(orientation="P", unit="mm", format="A4")
        pdf.set_auto_page_break(auto=True, margin=12)

        # Pagina 1
        pdf.add_page()
        pdf.set_font("Helvetica", "B", 14)
        pdf.set_text_color(13, 71, 161)
        pdf.cell(0, 8, _latin1("SCHEDA TECNICA ESPERIMENTO - CAR RACING (CNN REWARD)"), ln=True, align="C")

        pdf.set_font("Helvetica", "", 9.5)
        pdf.set_text_color(51, 51, 51)
        ts_str = str(metadata.get("timestamp", datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")))
        pdf.cell(0, 6, _latin1(f"{titolo}   |   Autore: {autore}   |   Data: {ts_str}"), ln=True, align="C")
        pdf.set_font("Helvetica", "I", 9)
        pdf.cell(0, 5, _latin1(f"Circuito: {mission_title}   |   Timesteps: {int(metadata.get('total_timesteps') or 0):,}"), ln=True, align="C")
        pdf.cell(0, 4.5, _latin1(_format_reward_config_line(metadata)), ln=True, align="C")
        pdf.ln(3.5)

        pdf.set_font("Helvetica", "B", 11)
        pdf.set_text_color(21, 101, 192)
        pdf.cell(0, 7, "1. Prestazioni e Metriche di Guida", ln=True)
        col_w = [72, 46, 40, 32]
        headers = ["Parametro di Guida", "Valore Misurato", "Riferimento", "Stato"]
        rows = [
            ["Percentuale di Successo", f"{succ_rate:.1f}%", ">= 80.0%", "OK" if succ_rate >= 80 else "IN CORSO"],
            ["Uscite di Pista / Crash", f"{crash_rate:.1f}%", "Minimizzare", "OTTIMO" if crash_rate <= 15 else "ATTENZIONE"],
            ["Stalli / Timeout", f"{tout_rate:.1f}%", "Minimizzare", "OTTIMO" if tout_rate <= 15 else "ATTENZIONE"],
            ["Progresso Medio / Record", f"{mean_prog:.1f}% / {max_prog:.1f}%", f">= {target_pct:.0f}%", "OK" if mean_prog >= target_pct else "IN CORSO"],
            ["Tempo su Asfalto", f"{on_track:.1f}%", ">= 85.0%", "OTTIMO" if on_track >= 85 else "NOMINALE"],
            ["Velocita Media di Punta", f"{mean_spd:.1f} u/s", "Dinamica", "NOMINALE"],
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

        # Pagina 2
        pdf.add_page()
        pdf.set_font("Helvetica", "B", 11)
        pdf.set_text_color(13, 71, 161)
        pdf.cell(0, 7, "3. Architettura e Calibrazione della CNN Reward", ln=True)
        pdf.set_fill_color(237, 231, 246)
        pdf.set_font("Courier", "", 7.5)
        pdf.set_text_color(25, 25, 25)
        pdf.multi_cell(0, 3.8, _latin1(cnn_summary), border=1, fill=True)

        pdf.ln(4)
        pdf.set_font("Helvetica", "B", 11)
        pdf.set_text_color(13, 71, 161)
        pdf.cell(0, 7, "4. Codice Sorgente Funzione di Reward", ln=True)
        pdf.set_fill_color(248, 249, 250)
        pdf.set_font("Courier", "", 7.3)
        pdf.set_text_color(20, 20, 20)
        pdf.multi_cell(0, 3.6, _latin1(code_src), border=1, fill=True)

        pdf.ln(4)
        pdf.set_font("Helvetica", "B", 11)
        pdf.set_text_color(21, 101, 192)
        pdf.cell(0, 7, "5. Diagnostica del Race Coach", ln=True)
        clean_diag = _clean_diag(diag_text)
        pdf.set_fill_color(241, 248, 233)
        pdf.set_font("Courier", "", 7.6)
        pdf.set_text_color(30, 30, 30)
        pdf.multi_cell(0, 4.0, _latin1(clean_diag), border=1, fill=True)

        pdf.ln(4)
        pdf.set_font("Helvetica", "B", 11)
        pdf.set_text_color(21, 101, 192)
        pdf.cell(0, 7, "6. Note di Debug e Osservazioni", ln=True)
        pdf.set_fill_color(255, 253, 231)
        pdf.set_font("Helvetica", "", 9)
        pdf.set_text_color(40, 40, 40)
        pdf.multi_cell(0, 5, _latin1(note or "Nessuna annotazione inserita."), border=1, fill=True)

        pdf.output(str(pdf_path))
        return pdf_path
    except Exception:
        return None


def _genera_pdf_carracing_mpl(
    pdf_path: Path,
    metadata: dict[str, Any],
    telemetry_img: Path | None,
    diag_text: str,
    titolo: str,
    autore: str,
    note: str,
) -> None:
    mission_key, mission_title = _extract_mission_info(metadata)
    target_pct = float(MISSIONS.get(mission_key, {}).get("lap_complete_percent", 0.80)) * 100.0
    metrics = metadata.get("eval_metrics", {})
    succ_rate = float(metrics.get("success_rate", metrics.get("eval_success_rate", 0.0)))
    crash_rate = float(metrics.get("crash_rate", 0.0))
    tout_rate = float(metrics.get("timeout_rate", 0.0))
    mean_prog = float(metrics.get("mean_progress", 0.0))
    max_prog = float(metrics.get("max_progress", 0.0))
    on_track = float(metrics.get("mean_on_track_pct", 0.0))
    mean_spd = float(metrics.get("mean_speed", 0.0))
    code_src = str(metadata.get("reward_source_code") or "# Codice reward non disponibile.").strip()
    cnn_summary = _format_cnn_summary(metadata)

    with PdfPages(str(pdf_path)) as pdf:
        fig1 = Figure(figsize=(8.27, 11.69), dpi=150)
        FigureCanvasAgg(fig1)
        fig1.text(0.5, 0.955, "SCHEDA TECNICA ESPERIMENTO — CAR RACING (CNN REWARD)",
                  ha="center", va="top", fontsize=13, fontweight="bold", color="#0d47a1")
        ts_str = str(metadata.get("timestamp", datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")))
        fig1.text(0.5, 0.932, f"{titolo}   |   Autore: {autore}   |   Data: {ts_str}",
                  ha="center", va="top", fontsize=9.8, color="#333333")
        fig1.text(0.5, 0.912, f"Circuito: {mission_title}   |   Timesteps: {int(metadata.get('total_timesteps') or 0):,}",
                  ha="center", va="top", fontsize=9.0, style="italic", color="#555555")
        fig1.text(0.5, 0.892, _format_reward_config_line(metadata),
                  ha="center", va="top", fontsize=8.0, color="#555555")

        ax_table = fig1.add_axes([0.06, 0.70, 0.88, 0.175])
        ax_table.axis("off")
        table_vals = [
            ["Percentuale di Successo", f"{succ_rate:.1f}%", ">= 80.0%", "OK" if succ_rate >= 80 else "IN CORSO"],
            ["Uscite di Pista / Crash", f"{crash_rate:.1f}%", "Minimizzare", "OTTIMO" if crash_rate <= 15 else "ATTENZIONE"],
            ["Stalli / Timeout", f"{tout_rate:.1f}%", "Minimizzare", "OTTIMO" if tout_rate <= 15 else "ATTENZIONE"],
            ["Progresso Medio / Record", f"{mean_prog:.1f}% / {max_prog:.1f}%", f">= {target_pct:.0f}%", "OK" if mean_prog >= target_pct else "IN CORSO"],
            ["Tempo su Asfalto", f"{on_track:.1f}%", ">= 85.0%", "OTTIMO" if on_track >= 85 else "NOMINALE"],
            ["Velocità Media di Punta", f"{mean_spd:.1f} u/s", "Dinamica", "NOMINALE"],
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
            img = plt.imread(str(telemetry_img))
            ax_img = fig1.add_axes([0.06, 0.06, 0.88, 0.60])
            ax_img.imshow(img, interpolation="antialiased")
            ax_img.axis("off")

        pdf.savefig(fig1)
        fig1.clear()

        fig2 = Figure(figsize=(8.27, 11.69), dpi=150)
        FigureCanvasAgg(fig2)
        fig2.text(0.5, 0.955, "CNN REWARD, CODICE SORGENTE E NOTE",
                  ha="center", va="top", fontsize=13, fontweight="bold", color="#0d47a1")
        cnn_lines = cnn_summary.splitlines()
        max_cnn_lines = 22
        if len(cnn_lines) > max_cnn_lines:
            cnn_display = "\n".join(cnn_lines[:max_cnn_lines] + ["... (troncato per layout PDF)"])
            n_cnn = max_cnn_lines + 1
        else:
            cnn_display = cnn_summary
            n_cnn = len(cnn_lines)
        code_y = max(0.45, min(0.84, 0.875 - n_cnn * 0.0135))
        diag_y = max(0.20, code_y - max(10, min(24, len(code_src.splitlines()))) * 0.0115 - 0.04)
        note_y = max(0.06, diag_y - 0.17)

        fig2.text(0.06, 0.90, f"CNN Reward:\n{cnn_display}", fontsize=6.6, family="monospace", va="top",
                  bbox=dict(boxstyle="round,pad=0.45", facecolor="#ede7f6", edgecolor="#9575cd"))
        fig2.text(0.06, code_y, code_src, fontsize=6.6, family="monospace", va="top",
                  bbox=dict(boxstyle="round,pad=0.45", facecolor="#f8f9fa", edgecolor="#90caf9"))
        clean_diag = re.sub(r"[^\x20-\xFF\n]+", "", diag_text.replace("•", "-").replace("═", "=").replace("─", "-")).strip()
        fig2.text(0.06, diag_y, clean_diag, fontsize=6.8, family="monospace", va="top",
                  bbox=dict(boxstyle="round,pad=0.45", facecolor="#f1f8e9", edgecolor="#81c784"))
        fig2.text(0.06, note_y, note or "Nessuna annotazione inserita.", fontsize=8.2, va="top",
                  bbox=dict(boxstyle="round,pad=0.45", facecolor="#fffde7", edgecolor="#fbc02d"))
        pdf.savefig(fig2)
        fig2.clear()


def genera_report_esperimento(
    run_dir: Path | str,
    metadata: Optional[dict[str, Any]] = None,
    titolo: str = "Esperimento Car Racing (CNN Reward)",
    autore: str = "Studente Play2Learn",
    note: str = "",
    **kwargs: Any,
) -> dict[str, Path]:
    """Genera i report completi (PDF, HTML5 e Markdown) per una run Car Racing."""
    run_dir = Path(run_dir)
    if metadata is None:
        metadata = load_run_metadata(run_dir)

    metrics = metadata.get("eval_metrics", {})
    history = metadata.get("history", metrics.get("history", []))
    mission_key, mission_title = _extract_mission_info(metadata)
    target_pct = float(MISSIONS.get(mission_key, {}).get("lap_complete_percent", 0.80)) * 100.0

    telemetry_img = run_dir / "telemetria_esperimento.png"
    if history and _MPL_AVAILABLE and not telemetry_img.exists():
        try:
            plot_carracing_telemetry(history, output_path=telemetry_img, target_progress=target_pct)
        except Exception as e:
            print(f"[play2learn] Errore plot telemetria: {e}")

    diag_text = diagnose_car_racing_behavior(metrics)
    code_source = metadata.get("reward_source_code", "")
    cnn_summary = _format_cnn_summary(metadata)
    succ_rate = float(metrics.get("success_rate", metrics.get("eval_success_rate", 0.0)))

    md_path = run_dir / "report_esperimento.md"
    code_md_block = f"\n## 💻 Codice Sorgente Custom Reward\n```python\n{code_source}\n```\n" if code_source else ""
    md_content = f"""# 🏎️ Scheda Tecnica: {titolo}

* **Data e Ora:** {metadata.get('timestamp', datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S'))}
* **Autore:** {autore}
* **Circuito:** {mission_title}
* **Timesteps Addestramento:** {int(metadata.get('total_timesteps') or 0):,}
* **Configurazione:** {_format_reward_config_line(metadata)}

---

## 📊 Prestazioni e Metriche di Guida

| Metrica | Risultato |
| :--- | :--- |
| **Percentuale di Successo** | **{succ_rate:.1f}%** |
| **Uscite di Pista / Crash** | {metrics.get('crash_rate', 0.0):.1f}% |
| **Stalli / Timeout** | {metrics.get('timeout_rate', 0.0):.1f}% |
| **Progresso Medio Pista** | {metrics.get('mean_progress', 0.0):.1f}% |
| **Progresso Massimo (Record)** | **{metrics.get('max_progress', 0.0):.1f}%** |
| **Tempo su Asfalto** | {metrics.get('mean_on_track_pct', 0.0):.1f}% |
| **Velocità Media di Punta** | {metrics.get('mean_speed', 0.0):.1f} u/s |

## 🧠 Architettura e Calibrazione CNN Reward

```text
{cnn_summary}
```
{code_md_block}
---

## 📋 Diagnostica del Race Coach

```text
{diag_text}
```

---

## 💡 Note dello Studente
{note if note else "Nessuna nota aggiuntiva."}
"""
    atomic_write_text(md_path, md_content)

    plot_b64_tag = ""
    if telemetry_img.exists():
        try:
            img_b64 = base64.b64encode(telemetry_img.read_bytes()).decode("ascii")
            plot_b64_tag = f'<div style="text-align:center; margin:20px 0;"><img src="data:image/png;base64,{img_b64}" style="max-width:100%; border-radius:8px;" alt="Dashboard Telemetrica"/></div>'
        except Exception:
            plot_b64_tag = f'<img src="{telemetry_img.name}" style="max-width:100%;"/>'

    code_html = f"<h3>💻 Codice Sorgente Custom Reward</h3><pre><code>{html.escape(code_source)}</code></pre>" if code_source else ""
    html_path = run_dir / "report_esperimento.html"
    html_content = f"""<!DOCTYPE html>
<html lang="it">
<head>
  <meta charset="UTF-8">
  <title>{html.escape(titolo)}</title>
  <style>
    body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; margin: 28px; background: #f8f9fa; color: #212529; }}
    .container {{ max-width: 960px; margin: auto; background: #fff; padding: 30px; border-radius: 10px; box-shadow: 0 4px 15px rgba(0,0,0,0.08); }}
    h1 {{ color: #0d47a1; border-bottom: 2px solid #e9ecef; padding-bottom: 10px; margin-top: 0; }}
    .meta-box {{ background: #e3f2fd; padding: 12px 18px; border-radius: 6px; margin-bottom: 18px; }}
    .cnn-box {{ background: #ede7f6; padding: 14px; border-left: 4px solid #7e57c2; border-radius: 4px; margin: 16px 0; }}
    table {{ width: 100%; border-collapse: collapse; margin: 18px 0; }}
    th, td {{ padding: 10px 12px; text-align: left; border-bottom: 1px solid #dee2e6; }}
    th {{ background: #f1f3f5; }}
    pre {{ background: #212529; color: #f8f9fa; padding: 14px; border-radius: 6px; overflow-x: auto; font-size: 12.5px; }}
    .notes-box {{ background: #fffde7; padding: 14px; border-left: 4px solid #fbc02d; border-radius: 4px; margin-top: 14px; }}
  </style>
</head>
<body>
<div class="container">
  <h1>🏎️ Scheda Tecnica Esperimento: Car Racing (CNN Reward)</h1>
  <div class="meta-box">
    <div><strong>Titolo:</strong> {html.escape(titolo)} | <strong>Autore:</strong> {html.escape(autore)}</div>
    <div><strong>Circuito:</strong> {html.escape(mission_title)} | <strong>Data:</strong> {html.escape(str(metadata.get('timestamp', '')))}</div>
    <div><strong>Configurazione:</strong> {html.escape(_format_reward_config_line(metadata))}</div>
  </div>
  <h2>1. Metriche di Guida</h2>
  <table>
    <tr><th>Parametro</th><th>Valore</th></tr>
    <tr><td>Percentuale di Successo</td><td><strong>{succ_rate:.1f}%</strong></td></tr>
    <tr><td>Uscite di Pista / Crash</td><td>{metrics.get('crash_rate', 0.0):.1f}%</td></tr>
    <tr><td>Stalli / Timeout</td><td>{metrics.get('timeout_rate', 0.0):.1f}%</td></tr>
    <tr><td>Progresso Medio / Record</td><td>{metrics.get('mean_progress', 0.0):.1f}% / <strong>{metrics.get('max_progress', 0.0):.1f}%</strong></td></tr>
    <tr><td>Tempo su Asfalto</td><td>{metrics.get('mean_on_track_pct', 0.0):.1f}%</td></tr>
    <tr><td>Velocità Media di Punta</td><td>{metrics.get('mean_speed', 0.0):.1f} u/s</td></tr>
  </table>
  {plot_b64_tag}
  <h2>2. Architettura e Calibrazione CNN Reward</h2>
  <div class="cnn-box"><pre style="background:transparent; color:#212529; padding:0; margin:0;">{html.escape(cnn_summary)}</pre></div>
  {code_html}
  <h2>3. Diagnostica del Race Coach</h2>
  <pre>{html.escape(diag_text)}</pre>
  <h2>4. Note dello Studente</h2>
  <div class="notes-box">{html.escape(note) if note else "<em>Nessuna annotazione inserita.</em>"}</div>
</div>
</body>
</html>
"""
    atomic_write_text(html_path, html_content)

    pdf_path = run_dir / "scheda_esperimento.pdf"
    fast_pdf = _genera_pdf_carracing_fpdf2(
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
            _genera_pdf_carracing_mpl(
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

    print(f"✅ Report tecnico Car Racing generato in: {run_dir.name}")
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
    n_extra_episodes: int = 8,
    max_video_successes: int = 3,
    max_video_failures: int = 3,
    **kwargs: Any,
) -> dict[str, Any]:
    """Rigenera la scheda tecnica di una run passata (supporta Base e Avanzata)."""
    eff_base_dir = Path(base_dir) if base_dir is not None else get_default_runs_dir()
    target_dir = find_run_by_timestamp(timestamp, eff_base_dir)
    if target_dir is None:
        matches = [
            m for m in eff_base_dir.glob(f"*{timestamp}*")
            if m.is_dir() and (m / "run_metadata.json").exists()
        ]
        if not matches:
            print(f"❌ Nessuna run Car Racing trovata per: '{timestamp}'")
            mostra_cronologia(eff_base_dir)
            raise FileNotFoundError(f"Nessuna cartella trovata corrispondente al timestamp: {timestamp}")
        target_dir = matches[0]

    meta = load_run_metadata(target_dir)
    mission_key, mission_title = _extract_mission_info(meta)
    title_str = titolo if titolo is not None else f"Esperimento {mission_title}"
    is_avanzata = "avanzat" in str(tipo).lower()

    if is_avanzata:
        print("\n🚀 [Modalità AVANZATA attiva] Avvio valutazione estesa Car Racing...")
        model_path = None
        for cand in ("best_model.zip", "final_model.zip"):
            if (target_dir / cand).exists():
                model_path = target_dir / cand
                break
        if model_path is None:
            zips = [z for z in target_dir.glob("*.zip") if "reward_cnn" not in z.name]
            if zips:
                model_path = zips[0]

        if model_path is not None:
            try:
                from stable_baselines3 import PPO
                from play2learn_carracing.evaluator import evaluate_and_record

                model = PPO.load(str(model_path), device=resolve_device("auto"))
                reward_fn = None
                reward_file = target_dir / "reward_function.py"
                if reward_file.exists():
                    reward_fn = load_reward_fn_from_source(reward_file.read_text(encoding="utf-8"))
                if reward_fn is None and meta.get("reward_source_code"):
                    reward_fn = load_reward_fn_from_source(str(meta["reward_source_code"]))

                # Smoke test: se la funzione salvata è una closure (es. su `mia_cnn`)
                # non rieseguibile in autonomia, fallback pulito alla sola reward nativa.
                if reward_fn is not None:
                    try:
                        dummy_obs = np.zeros((96, 96, 3), dtype=np.uint8)
                        dummy_obs.setflags(write=False)
                        _caller = build_reward_caller(reward_fn)
                        _ = _caller(dummy_obs, 0, False, False, False)
                    except Exception:
                        print("ℹ️ Closure custom_reward non ricostruibile da file: uso la reward nativa scalata per la valutazione avanzata.")
                        reward_fn = None

                tile_scale = float(meta.get("tile_reward_scale", 1.0))
                time_pen = bool(meta.get("include_original_time_penalty", True))
                run_frame_skip = int(meta.get("frame_skip", DEFAULT_FRAME_SKIP))
                target_pct = float(MISSIONS.get(mission_key, {}).get("lap_complete_percent", 0.80)) * 100.0
                base_seed = int(datetime.datetime.now().timestamp()) % 10000
                eval_seeds = [base_seed + i * 17 for i in range(max(1, int(n_extra_episodes)))]
                adv_stats = evaluate_and_record(
                    model=model,
                    mission=mission_key,
                    reward_fn=reward_fn,
                    output_dir=target_dir,
                    eval_seeds=eval_seeds,
                    frame_skip=run_frame_skip,
                    max_video_successes=max_video_successes,
                    max_video_failures=max_video_failures,
                    tile_reward_scale=tile_scale,
                    include_original_time_penalty=time_pen,
                )
                history = adv_stats.get("history", [])
                telemetry_img = target_dir / "telemetria_esperimento.png"
                if history and _MPL_AVAILABLE:
                    plot_carracing_telemetry(history, output_path=telemetry_img, target_progress=target_pct)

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
    timelapse_mp4 = target_dir / "evoluzione_apprendimento.mp4"
    all_mp4s = sorted(target_dir.glob("*.mp4"), key=lambda p: p.stat().st_mtime, reverse=True)
    episode_videos = [p for p in all_mp4s if p.name.startswith("episodio_")]
    if not episode_videos:
        episode_videos = [
            p for p in all_mp4s
            if p.name != "evoluzione_apprendimento.mp4" and not p.name.startswith("confronto_")
        ]
    display_notebook_summary(
        plot_path=telemetry_img if telemetry_img.exists() else None,
        videos=episode_videos,
        max_videos=6 if is_avanzata else 3,
        gif_path=timelapse_mp4 if timelapse_mp4.exists() else None,
    )

    return {
        **rep_files,
        "run_dir": target_dir,
        "meta": meta,
        "rep_files": rep_files,
        "videos": episode_videos,
    }


def mostra_cronologia(base_dir: Optional[Path | str] = None) -> None:
    """Mostra la tabella cronologica di tutte le run Car Racing eseguite."""
    eff_base_dir = Path(base_dir) if base_dir is not None else get_default_runs_dir()
    if not eff_base_dir.exists():
        print("[play2learn] Nessun esperimento Car Racing registrato.")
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
    print(f"{'TIMESTAMP / DIRECTORY':<35} | {'CIRCUITO':<22} | {'SUCC %':<8} | {'PROGR MAX'}")
    print("──────────────────────────────────────────────────────────────────────────────────")
    for r in runs:
        meta = load_run_metadata(r)
        metrics = meta.get("eval_metrics", {})
        _, miss_title = _extract_mission_info(meta)
        succ = f"{metrics.get('success_rate', metrics.get('eval_success_rate', 0.0)):.1f}%"
        pmax = f"{metrics.get('max_progress', 0.0):.1f}%"
        print(f"{r.name:<35} | {miss_title[:20]:<22} | {succ:<8} | {pmax}")
    print("══════════════════════════════════════════════════════════════════════════════════")


mostra_cronologia_run = mostra_cronologia
