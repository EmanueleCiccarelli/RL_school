"""
Gestione Preferiti Personali per Play2Learn Car Racing (con LoadedFavorite condiviso).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Optional

try:
    from stable_baselines3 import PPO
    _SB3_AVAILABLE = True
except ImportError:
    PPO = Any  # type: ignore
    _SB3_AVAILABLE = False

from play2learn_core.favorites import BaseFavoritesManager, LoadedFavorite
from play2learn_carracing.cnn_reward import resolve_device
from play2learn_carracing.storage import BASE_RUNS_DIR, get_default_runs_dir

_DEFAULT_FAVORITES_DIR = BASE_RUNS_DIR / "favorites"
FAVORITES_DIR = _DEFAULT_FAVORITES_DIR
_DEFAULT_MGR = BaseFavoritesManager(_DEFAULT_FAVORITES_DIR)
_mgr = _DEFAULT_MGR


def _get_manager() -> BaseFavoritesManager:
    if _mgr is not _DEFAULT_MGR:
        return _mgr
    if FAVORITES_DIR != _DEFAULT_FAVORITES_DIR:
        return BaseFavoritesManager(FAVORITES_DIR)
    return BaseFavoritesManager(get_default_runs_dir() / "favorites")


def salva_nei_preferiti(
    run_dir: Path | str | dict[str, Any] | LoadedFavorite,
    nome: Optional[str] = None,
    note: str = "",
    tag: str = "didattico",
    nome_personalizzato: Optional[str] = None,
) -> dict[str, Any]:
    if isinstance(run_dir, LoadedFavorite):
        target_dir = Path(run_dir.dir_path)
    elif isinstance(run_dir, dict):
        resolved = run_dir.get("dir_path") or run_dir.get("run_dir") or run_dir.get("checkpoint_dir")
        if resolved is None:
            raise ValueError("[Play2Learn] Dizionario risultato privo di percorso 'run_dir'/'dir_path'.")
        target_dir = Path(resolved)
    else:
        target_dir = Path(run_dir)
    final_name = nome or nome_personalizzato or target_dir.name
    return _get_manager().salva_preferito(target_dir, nome=final_name, note=note, tag=tag)


salva_preferito = salva_nei_preferiti


def mostra_preferiti() -> None:
    entries = _get_manager().read_index()
    if not entries:
        print("[play2learn] Nessun esperimento Car Racing salvato nei preferiti.")
        return
    print("=" * 84)
    print(f"{'ID':<4} | {'NOME':<26} | {'CIRCUITO':<22} | {'SUCC %':<8} | {'PROGR %'}")
    print("-" * 84)
    for e in entries:
        prog = float(e.get("max_progress", e.get("max_distance", 0.0)))
        print(
            f"{str(e.get('id', '')):<4} | "
            f"{str(e.get('nome', ''))[:25]:<26} | "
            f"{str(e.get('mission', ''))[:21]:<22} | "
            f"{float(e.get('success_rate', 0.0)):>6.1f}%  | "
            f"{prog:>6.1f}%"
        )
    print("=" * 84)


def carica_preferito(identificatore: int | str) -> Optional[LoadedFavorite]:
    try:
        loaded = _get_manager().carica_preferito(identificatore)
    except ValueError as exc:
        print(str(exc))
        return None

    dir_path: Path = loaded["dir_path"]
    model_path = dir_path / "best_model.zip"
    if not model_path.exists():
        model_path = dir_path / "final_model.zip"
    if not model_path.exists():
        zips = [z for z in dir_path.glob("*.zip") if "reward_cnn" not in z.name]
        if zips:
            model_path = zips[0]

    model = None
    if model_path.exists() and _SB3_AVAILABLE:
        try:
            model = PPO.load(str(model_path), device=resolve_device("auto"))
        except Exception as exc:
            print(f"[play2learn] Avviso caricamento modello: {exc}")

    return LoadedFavorite(
        model=model,
        metadata=loaded["metadata"],
        dir_path=dir_path,
        entry=loaded["entry"],
    )
