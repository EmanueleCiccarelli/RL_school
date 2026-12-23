"""
Script di Reset per il Laboratorio di Reinforcement Learning (Car Racing + CNN Reward).
"""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path


def get_root_dir() -> Path:
    current_dir = Path(__file__).resolve().parent
    if current_dir.name == "play2learn_carracing":
        return current_dir.parent
    return current_dir


def pulisci_notebook(nb_path: Path) -> int:
    if not nb_path.exists():
        print(f"⚠️  Notebook non trovato in: {nb_path.name}")
        return 0
    try:
        nb = json.loads(nb_path.read_text(encoding="utf-8"))
        cleared_count = 0
        for cell in nb.get("cells", []):
            if cell.get("cell_type") == "code":
                if cell.get("outputs") or cell.get("execution_count") is not None:
                    cell["outputs"] = []
                    cell["execution_count"] = None
                    cleared_count += 1
        nb_path.write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"✅ Notebook ripulito: {nb_path.name} (azzerate {cleared_count} celle di output)")
        return cleared_count
    except Exception as e:
        print(f"❌ Errore durante la pulizia del notebook: {e}")
        return 0


def pulisci_runs(runs_dir: Path) -> None:
    if runs_dir.name != "runs":
        raise ValueError(f"❌ Errore di sicurezza: la cartella target non è 'runs' ma '{runs_dir.name}'.")
    if runs_dir.exists():
        for item in runs_dir.iterdir():
            if item.is_dir():
                shutil.rmtree(item, ignore_errors=True)
            elif item.is_file():
                item.unlink(missing_ok=True)
    else:
        runs_dir.mkdir(parents=True, exist_ok=True)

    fav_dir = runs_dir / "favorites"
    fav_dir.mkdir(parents=True, exist_ok=True)
    (fav_dir / "index.json").write_text("[]\n", encoding="utf-8")
    (fav_dir / "videos").mkdir(parents=True, exist_ok=True)

    succ_dir = runs_dir / "successi"
    succ_dir.mkdir(parents=True, exist_ok=True)
    (succ_dir / "index.json").write_text("[]\n", encoding="utf-8")
    print(f"✅ Cartella {runs_dir} ripristinata allo stato iniziale.")


def pulisci_cache(root_dir: Path) -> None:
    rimossi = 0
    for pattern in ("__pycache__", ".ipynb_checkpoints"):
        for p in root_dir.rglob(pattern):
            if p.is_dir():
                shutil.rmtree(p, ignore_errors=True)
                rimossi += 1
    for p in root_dir.rglob("*.pyc"):
        if p.is_file():
            p.unlink(missing_ok=True)
            rimossi += 1
    if rimossi > 0:
        print(f"✅ Cache Python rimossa ({rimossi} elementi).")


def verifica_integrita_progetto(root_dir: Path) -> bool:
    file_critici = [
        root_dir / "laboratorio_car_racing.ipynb",
        root_dir / "play2learn_carracing" / "laboratorio_car_racing_locale.ipynb",
        root_dir / "play2learn_carracing" / "__init__.py",
        root_dir / "play2learn_carracing" / "config.py",
        root_dir / "play2learn_carracing" / "cnn_reward.py",
        root_dir / "play2learn_carracing" / "environment.py",
        root_dir / "play2learn_carracing" / "agent.py",
        root_dir / "play2learn_carracing" / "diagnostics.py",
        root_dir / "play2learn_carracing" / "visualizer.py",
        root_dir / "play2learn_carracing" / "evaluator.py",
        root_dir / "play2learn_carracing" / "storage.py",
        root_dir / "play2learn_carracing" / "favorites.py",
        root_dir / "play2learn_carracing" / "reporting.py",
        root_dir / "play2learn_carracing" / "lab.py",
        root_dir / "play2learn_carracing" / "reset.py",
        root_dir / "README.md",
        root_dir / "requirements.txt",
        root_dir / "pyproject.toml",
        root_dir / ".gitignore",
    ]
    mancanti = [f.relative_to(root_dir) for f in file_critici if not f.exists()]
    if mancanti:
        print("🚨 ALLARME INTEGRITÀ: file critici mancanti:")
        for m in mancanti:
            print(f"   ❌ {m}")
        return False
    print("🛡️  Verifica di sicurezza superata: tutti i file sorgente, moduli e notebook Car Racing sono intatti al 100%!")
    return True


def reset_laboratorio(chiedi_conferma: bool = False) -> None:
    root_dir = get_root_dir()
    print("\n" + "=" * 70)
    print("  🧹 RESET DEL LABORATORIO: CAR RACING (CNN REWARD)")
    print("=" * 70)
    if chiedi_conferma:
        risposta = input("Sei sicuro di voler cancellare tutte le run e azzerare i notebook? [s/N]: ").strip().lower()
        if risposta not in ("s", "si", "y", "yes"):
            print("❌ Operazione annullata.")
            return

    pulisci_runs(root_dir / "play2learn_carracing" / "runs")
    pulisci_notebook(root_dir / "laboratorio_car_racing.ipynb")
    pulisci_notebook(root_dir / "play2learn_carracing" / "laboratorio_car_racing_locale.ipynb")
    pulisci_cache(root_dir)
    verifica_integrita_progetto(root_dir)


if __name__ == "__main__":
    if "--check" in sys.argv or "--dry-run" in sys.argv:
        ok = verifica_integrita_progetto(get_root_dir())
        sys.exit(0 if ok else 1)
    force = ("--force" in sys.argv) or ("-y" in sys.argv)
    reset_laboratorio(chiedi_conferma=not force)
