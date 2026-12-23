"""
Modulo Diagnostica di Guida ("Race Coach") per Play2Learn Car Racing.
"""

from __future__ import annotations

from typing import Any


def diagnose_car_racing_behavior(eval_metrics: dict[str, Any]) -> str:
    """Genera una diagnosi pedagogica italiana sulle prestazioni di guida e sulla CNN."""
    succ = float(eval_metrics.get("success_rate", eval_metrics.get("eval_success_rate", 0.0)))
    crash = float(eval_metrics.get("crash_rate", 0.0))
    tout = float(eval_metrics.get("timeout_rate", 0.0))
    mean_prog = float(eval_metrics.get("mean_progress", 0.0))
    max_prog = float(eval_metrics.get("max_progress", 0.0))
    mean_spd = float(eval_metrics.get("mean_speed", 0.0))
    on_track = float(eval_metrics.get("mean_on_track_pct", 0.0))

    lines: list[str] = [
        "═════════════════════════════════════════════════════════════════════",
        " 🏎️  DIAGNOSTICA DEL RACE COACH (CAR RACING + CNN REWARD)",
        "═════════════════════════════════════════════════════════════════════",
        f" • Percentuale di Successo: {succ:.1f}%",
        f" • Uscite di Pista / Crash: {crash:.1f}%",
        f" • Stalli / Tempo Scaduto:  {tout:.1f}%",
        f" • Progresso Medio Pista:   {mean_prog:.1f}%  (Record: {max_prog:.1f}%)",
        f" • Tempo su Asfalto:        {on_track:.1f}%",
        f" • Velocità Media Massima:  {mean_spd:.1f} u/s",
        "─────────────────────────────────────────────────────────────────────",
        " 📋 ANALISI E SUGGERIMENTI PEDAGOGICI:",
    ]

    if succ >= 80.0:
        lines.append(
            " 🌟 ECCELLENTE! L'agente interpreta correttamente i frame visivi e completa\n"
            "    il circuito restando sull'asfalto. Prova ora 'pista_scivolosa' o 'colori_variabili'!"
        )
    elif crash > 50.0 and on_track < 55.0:
        lines.append(
            " ⚠️ TROPPE USCITE SULL'ERBA (Fuori Pista Frequenti):\n"
            "    La reward visiva potrebbe non separare abbastanza bene asfalto ed erba.\n"
            "    💡 SUGGERIMENTO: Controlla R² in `allena_reward_cnn()`, ispeziona le feature map\n"
            "       con `visualizza_feature_maps()` e prova ad aggiungere un blocco Conv2d o BatchNorm2d."
        )
    elif tout > 45.0 or mean_spd < 10.0:
        lines.append(
            " ⚠️ AUTO TROPPO LENTA O FERMA (Stallo / Timeout):\n"
            "    Il pilota esita o ruota sul posto senza avanzare lungo il tracciato.\n"
            "    💡 SUGGERIMENTO: Aumenta il peso dello score CNN quando guida dritto e aggiungi una\n"
            "       leggera spinta su action == 3 (gas) oppure una penalità più severa per is_timeout."
        )
    elif mean_prog < 35.0:
        lines.append(
            " 📈 PROGRESSO INIZIALE MODESTO:\n"
            "    CarRacing è più difficile dei laboratori Box2D scalari perché la rete lavora sui pixel.\n"
            "    💡 SUGGERIMENTO: Verifica che la CNN sia calibrata (R² > 0.5) e prova ad aumentare\n"
            "       i `total_timesteps` o ad attivare `crop_hud=True` per concentrarti sulla strada."
        )
    else:
        lines.append(
            " 👍 BUONA BASE DI GUIDA:\n"
            "    L'auto percorre una buona fetta di circuito ma fatica nei tornanti stretti.\n"
            "    💡 SUGGERIMENTO: Prova a raffinare kernel_size/filtri della CNN o a bilanciare\n"
            "       il peso tra score visivo CNN e bonus/penalità di fine episodio."
        )

    lines.append("═════════════════════════════════════════════════════════════════════")
    return "\n".join(lines)
