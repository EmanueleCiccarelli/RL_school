"""
Configurazione e parametri di default per Play2Learn Car Racing (CarRacing-v3).
"""

from __future__ import annotations

from typing import Any

ENV_ID = "CarRacing-v3"

SIMULATION_FPS = 50
DEFAULT_FRAME_SKIP = 4
SKIP_ZOOM_STEPS = 45
OBS_SHAPE = (96, 96, 3)

TARGET_PROGRESS_SUCCESS = 80.0  # Percentuale di pista completata (default) per considerare la corsa riuscita

DEFAULT_TIMESTEPS = 40_000
DEFAULT_EVAL_EPISODES = 10

# Azioni discrete ufficiali di CarRacing-v3 (continuous=False)
ACTION_NAMES: dict[int, str] = {
    0: "Nulla (inerzia)",
    1: "Sterza a Destra",
    2: "Sterza a Sinistra",
    3: "Acceleratore (Gas)",
    4: "Freno",
}

# Scenari / Missioni didattiche con difficoltà progressiva
MISSIONS: dict[str, dict[str, Any]] = {
    "circuito_standard": {
        "nome": "Circuito Asfalto Standard",
        "lap_complete_percent": 0.80,
        "domain_randomize": False,
        "friction_scale": 1.0,
        "max_off_track_steps": 40,
        "max_stagnation_steps": 60,
        "descrizione": (
            "Circuito classico su asfalto asciutto con buona aderenza. "
            "Obiettivo: completare almeno l'80% del tracciato restando in pista."
        ),
    },
    "sprint_veloce": {
        "nome": "Sfida 1: Sprint Veloce",
        "lap_complete_percent": 0.70,
        "domain_randomize": False,
        "friction_scale": 1.0,
        "max_off_track_steps": 30,
        "max_stagnation_steps": 35,
        "descrizione": (
            "Giro più corto (70%) ma tolleranza stretta sulle pause e sulle uscite di pista: "
            "l'auto deve mantenere ritmo costante senza rallentare."
        ),
    },
    "pista_scivolosa": {
        "nome": "Sfida 2: Asfalto Bagnato (Bassa Aderenza)",
        "lap_complete_percent": 0.80,
        "domain_randomize": False,
        "friction_scale": 0.60,
        "max_off_track_steps": 35,
        "max_stagnation_steps": 60,
        "descrizione": (
            "Aderenza ridotta al 60% su ogni segmento del circuito: frenare e sterzare "
            "in ritardo porta facilmente in sovrasterzo e fuori strada!"
        ),
    },
    "colori_variabili": {
        "nome": "Sfida 3: Colori Variabili (Domain Randomization)",
        "lap_complete_percent": 0.80,
        "domain_randomize": True,
        "friction_scale": 1.0,
        "max_off_track_steps": 40,
        "max_stagnation_steps": 60,
        "descrizione": (
            "I colori di asfalto, erba e cordoli cambiano ad ogni episodio! "
            "Ottimo stress-test per capire quanto la tua CNN generalizza davvero la forma della pista."
        ),
    },
    "gran_premio": {
        "nome": "Sfida 4: Gran Premio (Giro Completo 95%)",
        "lap_complete_percent": 0.95,
        "domain_randomize": False,
        "friction_scale": 0.85,
        "max_off_track_steps": 25,
        "max_stagnation_steps": 55,
        "descrizione": (
            "La sfida finale: completare il 95% del tracciato con asfalto leggermente umido (85% aderenza) "
            "e margine minimo per uscire sull'erba."
        ),
    },
}

DEFAULT_PPO_PARAMS: dict[str, Any] = {
    "learning_rate": 3e-4,
    "n_steps": 512,
    "batch_size": 64,
    "n_epochs": 4,
    "gamma": 0.99,
    "gae_lambda": 0.95,
    "clip_range": 0.2,
    "ent_coef": 0.01,
    "vf_coef": 0.5,
    "max_grad_norm": 0.5,
}

VECNORM_PARAMS: dict[str, Any] = {
    "norm_obs": False,
    "norm_reward": True,
    "clip_obs": 10.0,
    "clip_reward": 10.0,
    "gamma": 0.99,
}
