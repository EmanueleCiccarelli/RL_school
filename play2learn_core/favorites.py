"""
Modulo Core di Gestione Esperimenti Preferiti (Play2Learn).
Archiviazione, indicizzazione, sanitizzazione HTML e caricamento portabile tra Colab e Windows.
"""

from __future__ import annotations

import datetime
import html
import json
import shutil
from pathlib import Path
from typing import Any

from play2learn_core.storage import atomic_write_json, unique_dir


class LoadedFavorite:
    """Contenitore ibrido (tupla + dict + attributi) per i preferiti ricaricati."""

    def __init__(self, model: Any, metadata: dict[str, Any], dir_path: Path, entry: dict[str, Any]):
        self.model = model
        self.metadata = metadata
        self.dir_path = Path(dir_path)
        self.entry = entry

    def __iter__(self):
        return iter((self.model, self.metadata))

    def __len__(self) -> int:
        return 2

    def __getitem__(self, item: str | int) -> Any:
        if isinstance(item, int):
            if item == 0:
                return self.model
            if item == 1:
                return self.metadata
            raise IndexError(f"LoadedFavorite index out of range: {item}")
        if item == "model":
            return self.model
        if item == "metadata":
            return self.metadata
        if item == "dir_path":
            return self.dir_path
        if item == "entry":
            return self.entry
        if item in self.metadata:
            return self.metadata[item]
        if item in self.entry:
            return self.entry[item]
        raise KeyError(item)

    def get(self, item: str, default: Any = None) -> Any:
        try:
            return self[item]
        except KeyError:
            return default


class BaseFavoritesManager:
    """Gestore degli esperimenti salvati tra i preferiti."""

    def __init__(self, favorites_dir: Path | str):
        self.favorites_dir = Path(favorites_dir)
        self.favorites_dir.mkdir(parents=True, exist_ok=True)
        self.index_file = self.favorites_dir / "index.json"

    def read_index(self) -> list[dict[str, Any]]:
        if not self.index_file.exists():
            return []
        try:
            return json.loads(self.index_file.read_text(encoding="utf-8"))
        except Exception:
            return []

    def write_index(self, entries: list[dict[str, Any]]) -> None:
        atomic_write_json(self.index_file, entries)

    def salva_preferito(
        self,
        source_dir: Path,
        nome: str,
        note: str = "",
        tag: str = "didattico",
    ) -> dict[str, Any]:
        """Salva una run nei preferiti copiando i file necessari e aggiornando index.json."""
        entries = self.read_index()
        # Genera ID progressivo sicuro senza collisioni anche se sono state rimosse entry precedenti
        existing_ids = [
            int(e.get("id"))
            for e in entries
            if isinstance(e.get("id"), (int, str)) and str(e.get("id")).isdigit()
        ]
        new_id = (max(existing_ids) + 1) if existing_ids else 1

        safe_name = "".join(c if c.isalnum() or c in ("-", "_") else "_" for c in nome)[:40]
        timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        dest_dir_name = f"fav_{new_id:03d}_{safe_name}_{timestamp}"
        dest_dir = unique_dir(self.favorites_dir, dest_dir_name)
        dest_dir.mkdir(parents=True, exist_ok=True)

        # Copia i file salienti
        for item in source_dir.iterdir():
            if item.is_file():
                try:
                    shutil.copy2(item, dest_dir / item.name)
                except Exception:
                    pass
            elif item.is_dir() and item.name in ("videos", "checkpoints"):
                try:
                    shutil.copytree(item, dest_dir / item.name, dirs_exist_ok=True)
                except Exception:
                    pass

        # Lettura metadati esistenti per arricchire l'entry
        meta = {}
        meta_file = source_dir / "run_metadata.json"
        if meta_file.exists():
            try:
                meta = json.loads(meta_file.read_text(encoding="utf-8"))
            except Exception:
                pass

        raw_mission = meta.get("mission", "Missione")
        if isinstance(raw_mission, dict):
            mission_title = raw_mission.get("title", raw_mission.get("key", "Missione"))
        else:
            mission_title = str(raw_mission) if raw_mission else "Missione"

        eval_metrics = meta.get("eval_metrics", {})
        succ_rate = eval_metrics.get("eval_success_rate", eval_metrics.get("success_rate", 0.0))

        fav_entry = {
            "id": new_id,
            "dir_name": dest_dir.name,
            "nome": nome,
            "timestamp": timestamp,
            "note": note,
            "tag": tag,
            "mission": mission_title,
            "success_rate": succ_rate,
            "mean_reward": eval_metrics.get("mean_reward", 0.0),
            "max_distance": eval_metrics.get("max_distance", 0.0),
            "max_progress": float(eval_metrics.get("max_progress", 0.0)),
            "mean_progress": float(eval_metrics.get("mean_progress", 0.0)),
        }

        entries.append(fav_entry)
        self.write_index(entries)
        return fav_entry

    def carica_preferito(self, fav_id_or_name: int | str) -> dict[str, Any]:
        """Risolve un preferito e restituisce il percorso della sua cartella e i metadati."""
        entries = self.read_index()
        if not entries:
            raise ValueError("[Play2Learn] Nessun esperimento preferito salvato.")

        selected = None
        if isinstance(fav_id_or_name, int) or str(fav_id_or_name).isdigit():
            fid = int(fav_id_or_name)
            for e in entries:
                if e.get("id") == fid:
                    selected = e
                    break
        else:
            name_lower = str(fav_id_or_name).lower()
            for e in entries:
                if name_lower in str(e.get("nome", "")).lower() or name_lower in str(e.get("dir_name", "")).lower():
                    selected = e
                    break

        if not selected:
            raise ValueError(f"[Play2Learn] Nessun preferito trovato per: {fav_id_or_name}")

        dest_dir = self.favorites_dir / selected["dir_name"]
        if not dest_dir.exists():
            # Fallback ricerca per prefisso id
            for d in self.favorites_dir.iterdir():
                if d.is_dir() and d.name.startswith(f"fav_{selected.get('id', 0):03d}"):
                    dest_dir = d
                    break

        meta = {}
        meta_file = dest_dir / "run_metadata.json"
        if meta_file.exists():
            try:
                meta = json.loads(meta_file.read_text(encoding="utf-8"))
            except Exception:
                pass

        return {
            "entry": selected,
            "dir_path": dest_dir,
            "metadata": meta,
        }
