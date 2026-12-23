"""
Play2Learn Car Racing: Laboratorio Didattico Avanzato di Reinforcement Learning
costruito su Gymnasium CarRacing-v3 con progettazione guidata di una CNN Reward Function.
"""

from __future__ import annotations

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

from play2learn_carracing.config import (
    ACTION_NAMES,
    DEFAULT_FRAME_SKIP,
    ENV_ID,
    MISSIONS,
    OBS_SHAPE,
    TARGET_PROGRESS_SUCCESS,
)
from play2learn_carracing.cnn_reward import (
    BaseRewardCNN,
    allena_reward_cnn,
    conta_parametri_cnn,
    descrivi_cnn,
    genera_dataset_visivo_pista,
    make_cnn_reward_fn,
    preprocess_frame,
    resolve_device,
    stato_hardware,
    valida_reward_cnn,
    valuta_batch_con_cnn,
    valuta_frame_con_cnn,
    visualizza_feature_maps,
)
from play2learn_carracing.environment import (
    CarRacingRewardWrapper,
    CarRacingVecRewardWrapper,
    classify_car_racing_outcome,
)
from play2learn_carracing.favorites import LoadedFavorite, salva_nei_preferiti
from play2learn_carracing.visualizer import (
    display_notebook_summary,
    mostra_mappa_ambiente,
    plot_carracing_telemetry,
    plot_comparison,
)
from play2learn_carracing.lab import (
    LabResult,
    carica_preferito,
    collauda_missione,
    comprimi_archivio,
    comprimi_runs,
    confronta_run,
    genera_report_da_timestamp,
    mostra_cronologia,
    mostra_cronologia_run,
    mostra_preferiti,
    run_lab,
)

__version__ = "0.1.0"

__all__ = [
    "ENV_ID",
    "MISSIONS",
    "ACTION_NAMES",
    "OBS_SHAPE",
    "DEFAULT_FRAME_SKIP",
    "TARGET_PROGRESS_SUCCESS",
    "BaseRewardCNN",
    "preprocess_frame",
    "resolve_device",
    "stato_hardware",
    "conta_parametri_cnn",
    "descrivi_cnn",
    "valida_reward_cnn",
    "valuta_batch_con_cnn",
    "valuta_frame_con_cnn",
    "genera_dataset_visivo_pista",
    "allena_reward_cnn",
    "visualizza_feature_maps",
    "make_cnn_reward_fn",
    "CarRacingRewardWrapper",
    "CarRacingVecRewardWrapper",
    "classify_car_racing_outcome",
    "run_lab",
    "LabResult",
    "collauda_missione",
    "confronta_run",
    "mostra_mappa_ambiente",
    "plot_carracing_telemetry",
    "display_notebook_summary",
    "plot_comparison",
    "salva_nei_preferiti",
    "carica_preferito",
    "mostra_preferiti",
    "LoadedFavorite",
    "mostra_cronologia",
    "mostra_cronologia_run",
    "genera_report_da_timestamp",
    "comprimi_archivio",
    "comprimi_runs",
]
