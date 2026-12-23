"""
Modulo di Gestione Storage e Persistenza per Play2Learn Hill Climb Racing.
"""

from __future__ import annotations

import datetime
import json
import os
from pathlib import Path
from typing import Any, Optional

from play2learn_core.storage import (
    atomic_write_json,
    atomic_write_text,
    unique_dir,
    find_run_by_timestamp,
    elenca_cronologia_run,
    comprimi_runs,
)

BASE_RUNS_DIR = Path(__file__).resolve().parent / "runs"


def get_default_runs_dir() -> Path:
    """
    Restituisce il percorso della cartella 'runs/' specifica per Hill Climb Racing
    ('play2learn_hillclimb/runs/' o override via PLAY2LEARN_HILLCLIMB_RUNS_DIR / PLAY2LEARN_RUNS_DIR).
    """
    env_override = os.environ.get("PLAY2LEARN_HILLCLIMB_RUNS_DIR") or os.environ.get("PLAY2LEARN_RUNS_DIR")
    if env_override:
        runs_dir = Path(env_override).resolve()
    else:
        runs_dir = BASE_RUNS_DIR

    runs_dir.mkdir(parents=True, exist_ok=True)
    (runs_dir / "favorites").mkdir(parents=True, exist_ok=True)
    (runs_dir / "successi").mkdir(parents=True, exist_ok=True)
    return runs_dir


def get_default_success_dir() -> Path:
    """Restituisce il percorso della cartella 'runs/successi/' con index.json inizializzato."""
    succ_dir = get_default_runs_dir() / "successi"
    succ_dir.mkdir(parents=True, exist_ok=True)
    idx_file = succ_dir / "index.json"
    if not idx_file.exists():
        atomic_write_text(idx_file, "[]\n")
    return succ_dir


def create_run_directory(prefix: str = "run_hillclimb", base_dir: Optional[Path | str] = None) -> Path:
    """Crea una cartella di esecuzione univoca con timestamp."""
    if base_dir is None or str(base_dir) in ("runs", "runs_hillclimb"):
        target_base = get_default_runs_dir()
    else:
        target_base = Path(base_dir)
    target_base.mkdir(parents=True, exist_ok=True)
    ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    clean_prefix = "".join(c if c.isalnum() or c in ("-", "_") else "_" for c in str(prefix)).strip("_") or "run_hillclimb"
    run_dir = unique_dir(target_base, f"{clean_prefix}_{ts}")
    run_dir.mkdir(parents=True, exist_ok=True)
    return run_dir


def save_run_metadata(run_dir: Path, metadata: dict[str, Any]) -> Path:
    """Salva i metadati della sessione di addestramento in formato JSON atomico."""
    run_dir = Path(run_dir)
    meta_path = run_dir / "run_metadata.json"
    atomic_write_json(meta_path, metadata)
    return meta_path


def load_run_metadata(run_dir: Path) -> dict[str, Any]:
    """Carica i metadati di una sessione."""
    meta_path = Path(run_dir) / "run_metadata.json"
    if not meta_path.exists():
        return {}
    try:
        return json.loads(meta_path.read_text(encoding="utf-8"))
    except Exception:
        return {}


def comprimi_archivio(
    source_dir: Optional[Path | str] = None,
    output_zip: Optional[Path | str] = None,
    nome_zip: Optional[str] = None,
    scarica_su_colab: bool = True,
) -> Optional[Path]:
    """Comprime la cartella delle run in formato ZIP per il download immediato su Google Colab."""
    eff_source = Path(source_dir) if source_dir is not None else get_default_runs_dir()
    eff_name = nome_zip or (str(output_zip) if output_zip is not None else "runs_hillclimb.zip")
    return comprimi_runs(runs_dir=eff_source, nome_zip=eff_name, scarica_su_colab=scarica_su_colab)


comprimi_runs_hillclimb = comprimi_archivio
