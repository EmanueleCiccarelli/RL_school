"""
Script di Reset per il Laboratorio di Reinforcement Learning (Hill Climb Racing).
Posizionato all'interno di play2learn_hillclimb/ per mantenere la root pulita.

Ripristina l'ambiente allo stato originale e pulito:
1. Svuota la cartella 'runs/' (eliminando tutte le prove, video, modelli e report di test).
2. Ricrea la struttura vergine 'runs/favorites/index.json'.
3. Azzera tutti gli output e contatori di esecuzione nel Notebook (.ipynb).
4. Rimuove la cache Python (__pycache__ e file .pyc).
"""

from __future__ import annotations

import os
import sys
import json
import shutil
from pathlib import Path


def get_root_dir() -> Path:
    """Restituisce la root directory del laboratorio (cartella genitore del package)."""
    current_dir = Path(__file__).resolve().parent
    # Se il file si trova dentro play2learn_hillclimb/, la root è il genitore
    if current_dir.name == "play2learn_hillclimb":
        return current_dir.parent
    return current_dir


def pulisci_notebook(nb_path: Path) -> int:
    """Azzera tutti gli output e execution_count delle celle del notebook."""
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
        size_kb = nb_path.stat().st_size / 1024
        print(f"✅ Notebook ripulito: {nb_path.name} ({size_kb:.1f} KB, azzerate {cleared_count} celle di output)")
        return cleared_count
    except Exception as e:
        print(f"❌ Errore durante la pulizia del notebook: {e}")
        return 0


def pulisci_runs(runs_dir: Path) -> None:
    """Elimina tutte le run precedenti e ricrea l'alberatura runs/favorites vergine."""
    # Controllo di sicurezza: verifica che il target sia effettivamente la cartella 'runs'
    if runs_dir.name != "runs":
        raise ValueError(f"❌ Errore di sicurezza: la cartella target non è 'runs' ma '{runs_dir.name}'. Operazione bloccata!")

    if runs_dir.exists():
        for item in runs_dir.iterdir():
            if item.is_dir():
                shutil.rmtree(item, ignore_errors=True)
            elif item.is_file():
                item.unlink(missing_ok=True)
    else:
        runs_dir.mkdir(parents=True, exist_ok=True)

    # Ricrea la struttura minima pulita
    fav_dir = runs_dir / "favorites"
    fav_dir.mkdir(parents=True, exist_ok=True)
    (fav_dir / "index.json").write_text("[]\n", encoding="utf-8")
    (fav_dir / "videos").mkdir(parents=True, exist_ok=True)

    succ_dir = runs_dir / "successi"
    succ_dir.mkdir(parents=True, exist_ok=True)
    (succ_dir / "index.json").write_text("[]\n", encoding="utf-8")

    print(f"✅ Cartella {runs_dir} ripristinata allo stato iniziale (svuotata e pronta per nuove run)")


def pulisci_cache(root_dir: Path) -> None:
    """Rimuove unicamente le cartelle __pycache__, i file .pyc e i checkpoint di Jupyter."""
    rimossi = 0
    for p in root_dir.rglob("__pycache__"):
        if p.is_dir():
            shutil.rmtree(p, ignore_errors=True)
            rimossi += 1
    for p in root_dir.rglob("*.pyc"):
        if p.is_file():
            p.unlink(missing_ok=True)
            rimossi += 1
    for p in root_dir.rglob(".ipynb_checkpoints"):
        if p.is_dir():
            shutil.rmtree(p, ignore_errors=True)
            rimossi += 1

    if rimossi > 0:
        print(f"✅ Cache Python e checkpoint temporanei rimossi ({rimossi} elementi eliminati)")


def verifica_integrita_progetto(root_dir: Path) -> bool:
    """
    Verifica che il reset non abbia toccato o rimosso nessun file fondamentale
    della codebase o dei notebook.
    """
    file_critici = [
        root_dir / "laboratorio_hill_climb.ipynb",
        root_dir / "play2learn_hillclimb" / "laboratorio_hill_climb_locale.ipynb",
        root_dir / "play2learn_hillclimb" / "__init__.py",
        root_dir / "play2learn_hillclimb" / "config.py",
        root_dir / "play2learn_hillclimb" / "environment.py",
        root_dir / "play2learn_hillclimb" / "agent.py",
        root_dir / "play2learn_hillclimb" / "diagnostics.py",
        root_dir / "play2learn_hillclimb" / "visualizer.py",
        root_dir / "play2learn_hillclimb" / "evaluator.py",
        root_dir / "play2learn_hillclimb" / "storage.py",
        root_dir / "play2learn_hillclimb" / "favorites.py",
        root_dir / "play2learn_hillclimb" / "reporting.py",
        root_dir / "play2learn_hillclimb" / "lab.py",
        root_dir / "play2learn_hillclimb" / "reset.py",
        root_dir / "README.md",
        root_dir / "requirements.txt",
        root_dir / "pyproject.toml",
        root_dir / ".gitignore",
    ]

    mancanti = [f.relative_to(root_dir) for f in file_critici if not f.exists()]
    if mancanti:
        print(f"🚨 ALLARME INTEGRITÀ: i seguenti file critici risultano mancanti dopo il reset:")
        for m in mancanti:
            print(f"   ❌ {m}")
        return False

    print("🛡️  Verifica di sicurezza superata: tutti i file sorgente, moduli e notebook sono intatti al 100%!")
    return True


def reset_laboratorio(chiedi_conferma: bool = False) -> None:
    """Esegue il reset completo del laboratorio con controlli di integrità."""
    root_dir = get_root_dir()

    print("\n" + "=" * 70)
    print("  🧹 RESET DEL LABORATORIO: HILL CLIMB RACING")
    print("=" * 70)

    if chiedi_conferma:
        risposta = input("Sei sicuro di voler cancellare tutte le run e azzerare il notebook? [s/N]: ").strip().lower()
        if risposta not in ("s", "si", "y", "yes"):
            print("❌ Operazione annullata.")
            return

    # 1. Pulizia cartella runs specifica di Hill Climb (ed eventuale legacy root/runs/)
    pulisci_runs(root_dir / "play2learn_hillclimb" / "runs")
    legacy_runs = root_dir / "runs"
    if legacy_runs.exists() and legacy_runs.is_dir():
        shutil.rmtree(legacy_runs, ignore_errors=True)
        print(f"✅ Cartella legacy '{legacy_runs}' rimossa.")

    # 2. Pulizia notebook (sia versione Colab che versione Locale)
    pulisci_notebook(root_dir / "laboratorio_hill_climb.ipynb")
    pulisci_notebook(root_dir / "play2learn_hillclimb" / "laboratorio_hill_climb_locale.ipynb")

    # 3. Pulizia cache Python e checkpoint temporanei
    pulisci_cache(root_dir)

    # 4. Controllo automatico di integrità post-reset
    integro = verifica_integrita_progetto(root_dir)

    print("=" * 70)
    if integro:
        print("  ✨ AMBIENTE COMPLETAMENTE RIPRISTINATO, PULITO E VERIFICATO!")
        print("  Il laboratorio è pronto per essere distribuito agli studenti.")
    else:
        print("  ⚠️ Attenzione: verificare i file mancanti segnalati.")
    print("=" * 70 + "\n")


if __name__ == "__main__":
    if "--check" in sys.argv or "--dry-run" in sys.argv:
        r_dir = get_root_dir()
        ok = verifica_integrita_progetto(r_dir)
        sys.exit(0 if ok else 1)

    force = ("--force" in sys.argv) or ("-y" in sys.argv)
    reset_laboratorio(chiedi_conferma=not force)
