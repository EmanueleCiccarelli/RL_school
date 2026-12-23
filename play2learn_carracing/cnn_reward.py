"""
Modulo CNN Reward Function per Play2Learn Car Racing.

A differenza di Lunar Lander e Hill Climb Racing (che espongono vettori di stato
compatti 7D/8D direttamente da Box2D), CarRacing-v3 osserva il mondo tramite
immagini RGB grezze (96x96x3 = 27.648 pixel). Per questo motivo questo modulo
fornisce:
  - Preprocessing sicuro delle immagini per PyTorch
  - Una piccola CNN di base (`BaseRewardCNN`) costruita con blocchi standard
  - Validazione e inferenza scalare veloce (`valida_reward_cnn`, `valuta_frame_con_cnn`)
  - Raccolta dati visivi e calibrazione didattica (`genera_dataset_visivo_pista`, `allena_reward_cnn`)
  - Visualizzazione delle feature map (`visualizza_feature_maps`)
"""

from __future__ import annotations

import math
import os
from pathlib import Path
from typing import Any, Callable, Optional

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn

try:
    from tqdm.auto import tqdm as _tqdm
except ImportError:
    _tqdm = None

try:
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    import matplotlib.pyplot as plt
    _MPL_AVAILABLE = True
except ImportError:
    _MPL_AVAILABLE = False

from play2learn_carracing.config import ENV_ID, MISSIONS, SKIP_ZOOM_STEPS

# Cache temporanea nel processo principale popolata da CarRacingVecRewardWrapper
# con un unico forward batch GPU, così custom_reward può continuare a chiamare
# `valuta_frame_con_cnn(mia_cnn, obs)` senza ping-pong CPU<->GPU.
_PRECOMPUTED_CNN_SCORES: dict[tuple[int, bool, int], float] = {}


def resolve_device(device: str | torch.device = "auto") -> torch.device:
    """
    Risolve il dispositivo PyTorch ottimale.
    - `"auto"`: seleziona `cuda` se disponibile (es. GPU T4 su Google Colab), altrimenti `cpu`.
    - Se CUDA è attivo abilita `cudnn.benchmark` e `float32_matmul_precision("high")`.
    """
    if isinstance(device, torch.device):
        dev = device
    else:
        raw = str(device or "auto").strip().lower()
        if raw == "auto":
            dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        elif raw.startswith("cuda") and not torch.cuda.is_available():
            print("[play2learn] GPU CUDA richiesta ma non disponibile: fallback automatico su CPU.")
            dev = torch.device("cpu")
        else:
            dev = torch.device(raw)

    if dev.type == "cuda":
        try:
            torch.backends.cudnn.benchmark = True
        except Exception:
            pass
        try:
            torch.set_float32_matmul_precision("high")
        except Exception:
            pass
    return dev


def stato_hardware(device: str | torch.device = "auto", verbose: bool = True) -> dict[str, Any]:
    """Restituisce (e opzionalmente stampa) lo stato di GPU/CPU rilevato."""
    dev = resolve_device(device)
    is_cuda = dev.type == "cuda"
    gpu_name: Optional[str] = None
    if is_cuda:
        try:
            gpu_name = torch.cuda.get_device_name(dev.index or 0)
        except Exception:
            gpu_name = "CUDA GPU"
    cpu_count = os.cpu_count() or 1
    in_colab = "google.colab" in str(os.environ.get("COLAB_RELEASE_TAG", "")) or "COLAB_GPU" in os.environ or "COLAB_BACKEND_VERSION" in os.environ

    info: dict[str, Any] = {
        "device": str(dev),
        "is_cuda": is_cuda,
        "gpu_name": gpu_name,
        "cpu_count": int(cpu_count),
        "in_colab": bool(in_colab),
    }
    if verbose:
        if is_cuda:
            print(f"⚡ Hardware attivo: GPU {gpu_name} ({dev}) | CPU core: {cpu_count}")
        elif in_colab:
            print(
                f"⚠️ Hardware attivo: CPU ({cpu_count} core) — su Google Colab attiva la GPU T4 gratuita "
                f"(freccia in alto a destra → Change runtime type → T4 GPU → Save) per un training molto più rapido!"
            )
        else:
            print(f"💻 Hardware attivo: CPU ({cpu_count} core) | Nessuna GPU CUDA rilevata.")
    return info


def _set_precomputed_cnn_scores(
    cnn_model: nn.Module,
    crop_hud: bool,
    obs_list: list[np.ndarray],
    scores: np.ndarray,
) -> None:
    model_id = id(cnn_model)
    crop_key = bool(crop_hud)
    for obs_arr, sc in zip(obs_list, scores):
        _PRECOMPUTED_CNN_SCORES[(model_id, crop_key, int(obs_arr.ctypes.data))] = float(sc)


def _clear_precomputed_cnn_scores(
    cnn_model: Optional[nn.Module] = None,
    crop_hud: Optional[bool] = None,
    obs_list: Optional[list[np.ndarray]] = None,
) -> None:
    if cnn_model is None or obs_list is None:
        _PRECOMPUTED_CNN_SCORES.clear()
        return
    model_id = id(cnn_model)
    crop_key = bool(crop_hud)
    for obs_arr in obs_list:
        _PRECOMPUTED_CNN_SCORES.pop((model_id, crop_key, int(obs_arr.ctypes.data)), None)


def preprocess_frame(
    obs: np.ndarray | torch.Tensor,
    crop_hud: bool = False,
    device: str | torch.device = "cpu",
) -> torch.Tensor:
    """
    Converte un frame (o batch di frame) RGB di CarRacing-v3 in tensore float32
    di forma (B, 3, 96, 96) normalizzato in [0.0, 1.0].

    Ottimizzazione GPU: quando l'input è `uint8`, trasferisce prima i byte `uint8`
    sul dispositivo (4x più leggero rispetto a float32) e divide per 255.0 su GPU
    evitando qualsiasi sincronizzazione `max().item()`.

    Supporta sia channel-last (H, W, 3) / (B, H, W, 3) sia channel-first (3, H, W) / (B, 3, H, W).
    Se `crop_hud=True`, azzera la barra telemetrica inferiore (righe 84:96) così che
    la CNN impari a giudicare la guida solo guardando strada, erba e posizione dell'auto.
    """
    target_device = torch.device(device)
    is_cuda = target_device.type == "cuda"

    if isinstance(obs, torch.Tensor):
        t = obs.detach()
        if t.ndim == 3:
            t = t.unsqueeze(0)
        if t.ndim != 4:
            raise ValueError(f"Forma tensore non valida per preprocess_frame: {tuple(t.shape)}")
        if t.shape[-1] in (1, 3) and t.shape[1] not in (1, 3):
            t = t.permute(0, 3, 1, 2)
        if t.dtype == torch.uint8:
            t = t.to(device=target_device, non_blocking=is_cuda).to(dtype=torch.float32) * (1.0 / 255.0)
        else:
            t = t.to(device=target_device, dtype=torch.float32, non_blocking=is_cuda)
            if t.numel() > 0 and float(t.max().item()) > 1.5:
                t = t * (1.0 / 255.0)
    else:
        arr = np.asarray(obs)
        if arr.ndim == 3:
            arr = arr[np.newaxis, ...]
        if arr.ndim != 4:
            raise ValueError(f"Forma immagine non valida per preprocess_frame: {arr.shape}")
        if arr.shape[-1] in (1, 3) and arr.shape[1] not in (1, 3):
            arr = np.transpose(arr, (0, 3, 1, 2))
        is_uint8 = arr.dtype == np.uint8
        t = torch.from_numpy(np.ascontiguousarray(arr))
        if is_uint8:
            t = t.to(device=target_device, non_blocking=is_cuda).to(dtype=torch.float32) * (1.0 / 255.0)
        else:
            t = t.to(device=target_device, dtype=torch.float32, non_blocking=is_cuda)
            if t.numel() > 0 and float(t.max().item()) > 1.5:
                t = t * (1.0 / 255.0)

    if crop_hud and t.shape[2] >= 84:
        t = t.clone()
        t[:, :, 84:, :] = 0.0

    return t


class BaseRewardCNN(nn.Module):
    """
    Piccola CNN didattica di riferimento per stimare la qualità di guida da un frame 96x96x3.

    Architettura:
      - Blocco 1: Conv2d(3 -> 16, k=5, s=2, p=2) + ReLU + MaxPool2d(2)
      - Blocco 2: Conv2d(16 -> 32, k=3, s=2, p=1) + ReLU + AdaptiveAvgPool2d((4, 4))
      - Testa:    Flatten -> Linear(512 -> 32) + ReLU -> Linear(32 -> 1) + Tanh
    Output: un punteggio scalare in [-1.0, +1.0] (+1 = guida ideale su asfalto, -1 = fuori pista).
    """

    def __init__(self, in_channels: int = 3, hidden_dim: int = 32):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, 16, kernel_size=5, stride=2, padding=2)
        self.act1 = nn.ReLU()
        self.pool1 = nn.MaxPool2d(2)

        self.conv2 = nn.Conv2d(16, 32, kernel_size=3, stride=2, padding=1)
        self.act2 = nn.ReLU()
        self.pool2 = nn.AdaptiveAvgPool2d((4, 4))

        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(32 * 4 * 4, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
            nn.Tanh(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.pool1(self.act1(self.conv1(x)))
        x = self.pool2(self.act2(self.conv2(x)))
        return self.head(x)


def conta_parametri_cnn(model: nn.Module) -> int:
    """Restituisce il numero totale di parametri addestrabili della CNN."""
    return int(sum(p.numel() for p in model.parameters() if p.requires_grad))


def descrivi_cnn(model: nn.Module) -> str:
    """Restituisce una descrizione testuale leggibile dell'architettura e del numero di parametri."""
    n_params = conta_parametri_cnn(model)
    cls_name = model.__class__.__name__
    return f"{cls_name} ({n_params:,} parametri addestrabili)\n{model}"


def _get_module_device(module: nn.Module) -> torch.device:
    """Rileva in sicurezza il device di un nn.Module (parametri, buffer o fallback CPU)."""
    first_param = next(module.parameters(), None)
    if first_param is not None:
        return first_param.device
    first_buf = next(module.buffers(), None)
    if first_buf is not None:
        return first_buf.device
    return torch.device("cpu")


def valida_reward_cnn(cnn_model: nn.Module, crop_hud: bool = False) -> None:
    """Verifica che la CNN accetti (B, 3, 96, 96) e restituisca uno scalare finito per frame."""
    if not isinstance(cnn_model, nn.Module):
        raise ValueError(
            f"reward_cnn deve essere una sottoclasse di torch.nn.Module, ricevuto: {type(cnn_model).__name__}"
        )

    was_training = cnn_model.training
    device = _get_module_device(cnn_model)
    cnn_model.eval()
    try:
        dummy = torch.zeros((2, 3, 96, 96), dtype=torch.float32, device=device)
        if crop_hud:
            dummy[:, :, 84:, :] = 0.0
        with torch.inference_mode():
            out = cnn_model(dummy)
        if not isinstance(out, torch.Tensor):
            raise ValueError(
                f"La forward() della CNN deve restituire un torch.Tensor, ricevuto: {type(out).__name__}"
            )
        if out.shape not in ((2, 1), (2,)):
            raise ValueError(
                f"Forma output CNN non valida: attesa (B, 1) oppure (B,), ricevuta {tuple(out.shape)} "
                f"(per batch size 2). Controlla gli strati finali Linear/Flatten!"
            )
        if not torch.isfinite(out).all():
            raise ValueError("La CNN ha prodotto valori non finiti (NaN o Inf) su un frame di prova.")
    finally:
        cnn_model.train(was_training)


@torch.inference_mode()
def valuta_batch_con_cnn(
    cnn_model: nn.Module,
    obs_batch: np.ndarray | torch.Tensor,
    crop_hud: bool = False,
) -> np.ndarray:
    """
    Valuta un batch (B, 96, 96, 3) di frame RGB in un unico trasferimento uint8->device,
    un unico forward pass della CNN e una sola copia (B,) device->CPU.
    """
    was_training = cnn_model.training
    device = _get_module_device(cnn_model)
    cnn_model.eval()
    try:
        x = preprocess_frame(obs_batch, crop_hud=crop_hud, device=device)
        out = cnn_model(x).reshape(-1)
        expected = int(x.shape[0])
        if int(out.numel()) != expected:
            raise ValueError(
                f"La CNN deve produrre un punteggio per ogni frame del batch ({expected}), "
                f"ma ha restituito shape {tuple(out.shape)}."
            )
        scores = out.detach().cpu().numpy().astype(np.float32, copy=False)
        if not np.all(np.isfinite(scores)):
            raise ValueError("La CNN ha restituito valori non finiti (NaN o Inf) su un batch di frame.")
        return scores
    finally:
        if was_training:
            cnn_model.train(True)


@torch.inference_mode()
def valuta_frame_con_cnn(
    cnn_model: nn.Module,
    obs: np.ndarray | torch.Tensor,
    crop_hud: bool = False,
) -> float:
    """
    Valuta un singolo frame RGB (96, 96, 3) con la CNN e restituisce un float finito.
    Progettata per essere richiamata direttamente dentro `custom_reward(obs, ...)`.

    Se il frame è già stato valutato in batch dal `CarRacingVecRewardWrapper`
    su GPU nel processo principale, restituisce il punteggio dalla cache in O(1)
    senza trasferimenti GPU aggiuntivi.
    """
    if isinstance(obs, np.ndarray) and _PRECOMPUTED_CNN_SCORES:
        cached = _PRECOMPUTED_CNN_SCORES.get((id(cnn_model), bool(crop_hud), int(obs.ctypes.data)))
        if cached is not None:
            return cached

    was_training = cnn_model.training
    device = _get_module_device(cnn_model)
    cnn_model.eval()
    try:
        x = preprocess_frame(obs, crop_hud=crop_hud, device=device)
        out = cnn_model(x)
        if out.numel() != 1:
            raise ValueError(
                f"La CNN deve produrre un singolo punteggio per frame, ma ha restituito shape {tuple(out.shape)}."
            )
        val = float(out.detach().cpu().item())
        if not math.isfinite(val):
            raise ValueError(f"La CNN ha restituito un valore non finito: {val}")
        return val
    finally:
        if was_training:
            cnn_model.train(True)


def genera_dataset_visivo_pista(
    n_samples: int = 600,
    mission: str = "circuito_standard",
    seed: int = 42,
    domain_randomize: Optional[bool] = None,
    show_progress: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Raccoglie un dataset bilanciato di frame (N, 96, 96, 3) uint8 e relative label
    continue `y` in [-1.0, +1.0] usando la fisica interna di Box2D come supervisore.

    Nota: questa funzione è una utility didattica di Play2Learn (NON fa parte della
    reward nativa di `CarRacing-v3`). Le etichette `y` sono calcolate così:
      - `wheels_on_road >= 0.75`: `0.35 + 0.45 * min(1, speed/35) + 0.20 * made_progress`  ([+0.35, +1.00])
      - `0.25 <= wheels_on_road < 0.75`: `-0.25 + 0.40 * wheels_on_road + 0.15 * min(1, speed/35)` ([-0.15, +0.20])
      - `wheels_on_road < 0.25`: `-0.85 - 0.15 * (1 - min(1, speed/20))` ([-1.00, -0.85])
    """
    if mission not in MISSIONS:
        raise ValueError(f"Missione sconosciuta '{mission}'. Disponibili: {', '.join(MISSIONS.keys())}")
    m_cfg = MISSIONS[mission]
    use_dr = bool(m_cfg.get("domain_randomize", False)) if domain_randomize is None else bool(domain_randomize)
    friction_scale = float(m_cfg.get("friction_scale", 1.0))
    n_samples = max(1, int(n_samples))

    rng = np.random.default_rng(seed)
    frames: list[np.ndarray] = []
    targets: list[float] = []

    pbar = _tqdm(total=n_samples, desc="🏎️ Raccolta frame pista", unit="frame") if (show_progress and _tqdm is not None) else None

    env = gym.make(
        ENV_ID,
        continuous=False,
        render_mode=None,
        lap_complete_percent=float(m_cfg.get("lap_complete_percent", 0.80)),
        domain_randomize=use_dr,
    )
    try:
        ep = 0
        while len(frames) < n_samples:
            obs, _ = env.reset(seed=int(seed + ep * 31))
            uw = env.unwrapped
            if abs(friction_scale - 1.0) >= 1e-6:
                road = getattr(uw, "road", None)
                if road:
                    for tile in road:
                        if hasattr(tile, "road_friction"):
                            tile.road_friction = float(tile.road_friction) * friction_scale
            for _ in range(SKIP_ZOOM_STEPS):
                obs, _, term, trunc, _ = env.step(0)
                if term or trunc:
                    break

            last_tiles = int(getattr(uw, "tile_visited_count", 0))
            ep_steps = 0
            # Alterna episodi "puliti" (gas + sterzo) e "sporchi" (fuori pista) per bilanciare il dataset
            mode = ep % 3
            ep += 1

            while len(frames) < n_samples and ep_steps < 180:
                if mode == 0:
                    # Guida su strada: prevalentemente gas e leggere sterzate
                    act = int(rng.choice([3, 3, 3, 1, 2, 0], p=[0.45, 0.15, 0.10, 0.12, 0.12, 0.06]))
                elif mode == 1:
                    # Curve marcate per generare casi misti (cordoli / mezze ruote fuori)
                    act = int(rng.choice([1, 2, 3, 4], p=[0.30, 0.30, 0.30, 0.10]))
                else:
                    # Escursioni deliberate sull'erba a destra/sinistra
                    steer_act = 1 if (ep % 2 == 0) else 2
                    act = int(rng.choice([steer_act, 3], p=[0.65, 0.35]))

                # Ripeti leggermente l'azione per creare stati realistici
                term = False
                trunc = False
                for _ in range(3):
                    obs, _, term, trunc, _ = env.step(act)
                    if term or trunc:
                        break

                ep_steps += 1
                car = getattr(uw, "car", None)
                if car is not None:
                    wheels_on_road = sum(1 for w in car.wheels if len(w.tiles) > 0) / max(1, len(car.wheels))
                    speed = float(np.linalg.norm(car.hull.linearVelocity))
                else:
                    wheels_on_road = 0.0
                    speed = 0.0

                cur_tiles = int(getattr(uw, "tile_visited_count", 0))
                made_progress = 1.0 if cur_tiles > last_tiles else 0.0
                last_tiles = cur_tiles

                # Etichetta continua in [-1.0, +1.0]
                if wheels_on_road >= 0.75:
                    score = 0.35 + 0.45 * min(1.0, speed / 35.0) + 0.20 * made_progress
                elif wheels_on_road >= 0.25:
                    score = -0.25 + 0.40 * wheels_on_road + 0.15 * min(1.0, speed / 35.0)
                else:
                    score = -0.85 - 0.15 * (1.0 - min(1.0, speed / 20.0))
                score = float(np.clip(score, -1.0, 1.0))

                frames.append(obs.copy())
                targets.append(score)
                if pbar is not None:
                    pbar.update(1)

                if term or trunc:
                    break
    finally:
        if pbar is not None:
            pbar.close()
        env.close()

    X = np.stack(frames[:n_samples], axis=0).astype(np.uint8)
    y = np.asarray(targets[:n_samples], dtype=np.float32)
    return X, y


def allena_reward_cnn(
    cnn_model: nn.Module,
    mission: str = "circuito_standard",
    n_samples: int = 600,
    epochs: int = 12,
    batch_size: int = 32,
    lr: float = 1e-3,
    seed: int = 42,
    crop_hud: bool = False,
    show_plot: bool = True,
    dataset: Optional[tuple[np.ndarray, np.ndarray]] = None,
    save_plot_path: Optional[Path | str] = None,
    device: str | torch.device = "auto",
    show_progress: bool = True,
) -> dict[str, Any]:
    """
    Calibra (addestra in modalità supervisionata) la CNN di reward dello studente
    affinché assegni punteggi alti alla guida veloce su asfalto e bassi al fuori pista.

    Nota: NON è una funzione nativa di `CarRacing-v3`, ma una fase di preparazione
    didattica che usa Box2D come oracolo visivo per generare etichette `y in [-1, +1]`:
      - >= 3 ruote su asfalto: `0.35 + 0.45 * min(1, speed/35) + 0.20 * made_progress`
      - a cavallo / cordoli: `-0.25 + 0.40 * wheels_on_road + 0.15 * min(1, speed/35)`
      - fuori pista / erba: `-0.85 - 0.15 * (1 - min(1, speed/20))`

    Durante il successivo training PPO questa CNN resta congelata e fornisce il segnale
    visivo di reward, mentre PPO aggiorna internamente la propria rete Critico (V) e Attore (pi).
    """
    resolved_device = resolve_device(device)
    cnn_model.to(resolved_device)
    valida_reward_cnn(cnn_model, crop_hud=crop_hud)

    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed)

    if dataset is None:
        X, y = genera_dataset_visivo_pista(
            n_samples=n_samples,
            mission=mission,
            seed=seed,
            show_progress=show_progress,
        )
    else:
        X, y = dataset

    X = np.asarray(X)
    y = np.asarray(y, dtype=np.float32).reshape(-1)
    if len(X) == 0 or len(X) != len(y):
        raise ValueError(
            f"Dataset non valido per allena_reward_cnn: X ha {len(X)} frame e y ha {len(y)} etichette."
        )

    n = len(X)
    perm = rng.permutation(n)
    split = max(1, int(0.8 * n))
    tr_idx, va_idx = perm[:split], perm[split:]
    if len(va_idx) == 0:
        va_idx = tr_idx

    optimizer = torch.optim.Adam(cnn_model.parameters(), lr=lr)
    criterion = nn.MSELoss()

    train_losses: list[float] = []
    val_losses: list[float] = []

    # Pre-caricamento unico sul dispositivo (zero copie host->device ad ogni epoca!)
    X_tr_t = preprocess_frame(X[tr_idx], crop_hud=crop_hud, device=resolved_device)
    y_tr_t = torch.from_numpy(y[tr_idx]).to(dtype=torch.float32, device=resolved_device).unsqueeze(1)
    X_va_t = preprocess_frame(X[va_idx], crop_hud=crop_hud, device=resolved_device)
    y_va_t = torch.from_numpy(y[va_idx]).to(dtype=torch.float32, device=resolved_device).unsqueeze(1)

    n_tr = int(X_tr_t.shape[0])
    n_va = int(X_va_t.shape[0])
    n_epochs = max(1, int(epochs))
    eff_bs = max(1, int(batch_size))
    val_bs = max(64, eff_bs)

    ep_iter = range(n_epochs)
    pbar = (
        _tqdm(ep_iter, desc=f"🧠 Calibrazione CNN ({resolved_device})", unit="ep")
        if (show_progress and _tqdm is not None)
        else ep_iter
    )

    for _ in pbar:
        cnn_model.train()
        ep_perm = torch.randperm(n_tr, device=resolved_device)
        loss_sum = torch.zeros((), dtype=torch.float32, device=resolved_device)
        n_batches = 0
        for start in range(0, n_tr, eff_bs):
            b_idx = ep_perm[start : start + eff_bs]
            if len(b_idx) == 1 and n_tr > 1:
                continue
            xb = X_tr_t[b_idx]
            yb = y_tr_t[b_idx]
            optimizer.zero_grad(set_to_none=True)
            pred = cnn_model(xb)
            if pred.ndim == 1:
                pred = pred.unsqueeze(1)
            loss = criterion(pred, yb)
            loss.backward()
            optimizer.step()
            loss_sum = loss_sum + loss.detach()
            n_batches += 1

        t_loss = float((loss_sum / max(1, n_batches)).item())
        train_losses.append(t_loss)

        cnn_model.eval()
        with torch.inference_mode():
            val_loss_sum = 0.0
            for v_start in range(0, n_va, val_bs):
                vx = X_va_t[v_start : v_start + val_bs]
                vy = y_va_t[v_start : v_start + val_bs]
                val_pred = cnn_model(vx)
                if val_pred.ndim == 1:
                    val_pred = val_pred.unsqueeze(1)
                val_loss_sum += float(criterion(val_pred, vy).item()) * len(vy)
            v_loss = val_loss_sum / max(1, n_va)
            val_losses.append(v_loss)

        if show_progress and _tqdm is not None and hasattr(pbar, "set_postfix"):
            pbar.set_postfix(train_mse=f"{t_loss:.4f}", val_mse=f"{v_loss:.4f}", dev=str(resolved_device))

    cnn_model.eval()
    val_preds: list[np.ndarray] = []
    with torch.inference_mode():
        for v_start in range(0, n_va, val_bs):
            vx = X_va_t[v_start : v_start + val_bs]
            vp = cnn_model(vx).detach().cpu().numpy().reshape(-1)
            val_preds.append(vp)
    val_pred_np = np.concatenate(val_preds, axis=0) if val_preds else np.empty((0,), dtype=np.float32)
    y_va_np = y[va_idx].reshape(-1)
    err = val_pred_np - y_va_np
    val_mse = float(np.mean(err ** 2))
    val_mae = float(np.mean(np.abs(err)))
    ss_res = float(np.sum(err ** 2))
    ss_tot = float(np.sum((y_va_np - np.mean(y_va_np)) ** 2))
    r2_score = float(1.0 - ss_res / ss_tot) if ss_tot > 1e-8 else 0.0
    n_params = conta_parametri_cnn(cnn_model)

    plot_saved: Optional[Path] = None
    if _MPL_AVAILABLE and (show_plot or save_plot_path is not None):
        fig = Figure(figsize=(11.5, 5.2), dpi=120)
        FigureCanvasAgg(fig)
        gs = fig.add_gridspec(2, 3, width_ratios=[1.9, 1.0, 1.0], hspace=0.42, wspace=0.18)

        ax_loss = fig.add_subplot(gs[:, 0])
        ep_axis = range(1, len(train_losses) + 1)
        ax_loss.plot(ep_axis, train_losses, marker="o", label="Train MSE", color="#1565c0")
        ax_loss.plot(ep_axis, val_losses, marker="s", label="Val MSE", color="#e65100")
        ax_loss.set_title(f"Calibrazione CNN Reward (R²={r2_score:.2f} | {resolved_device})", fontweight="bold")
        ax_loss.set_xlabel("Epoca")
        ax_loss.set_ylabel("Errore Quadratico Medio (MSE)")
        ax_loss.grid(True, linestyle="--", alpha=0.5)
        ax_loss.legend()

        # Mostra fino a 4 esempi dal validation set (reale vs predetto dalla CNN)
        n_show = min(4, len(va_idx))
        for k in range(n_show):
            r_i, c_i = divmod(k, 2)
            ax_img = fig.add_subplot(gs[r_i, c_i + 1])
            ax_img.imshow(X[va_idx[k]])
            ax_img.set_title(
                f"Reale: {y_va_np[k]:+.2f} | CNN: {val_pred_np[k]:+.2f}",
                fontsize=8.6,
                pad=4,
                color="#1b5e20" if abs(err[k]) < 0.35 else "#c62828",
            )
            ax_img.axis("off")

        fig.subplots_adjust(left=0.08, right=0.98, top=0.88, bottom=0.12)
        if save_plot_path is not None:
            plot_saved = Path(save_plot_path)
            plot_saved.parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(str(plot_saved), dpi=130)
        if show_plot:
            try:
                import io
                from IPython.display import Image, display
                buf = io.BytesIO()
                fig.savefig(buf, format="png", dpi=120)
                display(Image(data=buf.getvalue()))
            except Exception:
                pass
        fig.clear()

    return {
        "model": cnn_model,
        "train_losses": train_losses,
        "val_losses": val_losses,
        "val_mse": val_mse,
        "val_mae": val_mae,
        "r2_score": r2_score,
        "n_params": n_params,
        "n_samples": n,
        "epochs": epochs,
        "crop_hud": crop_hud,
        "mission": mission,
        "device": str(resolved_device),
        "dataset": (X, y),
        "architecture": descrivi_cnn(cnn_model),
        "plot_path": str(plot_saved) if plot_saved else None,
    }


def visualizza_feature_maps(
    cnn_model: nn.Module,
    frame: Optional[np.ndarray] = None,
    mission: str = "circuito_standard",
    seed: int = 42,
    max_channels: int = 8,
    crop_hud: bool = False,
    save_path: Optional[Path | str] = None,
) -> Optional[Path]:
    """
    Visualizza cosa "vede" il primo strato convoluzionale (`nn.Conv2d`) della CNN
    su un frame reale di CarRacing-v3.
    """
    valida_reward_cnn(cnn_model, crop_hud=crop_hud)

    first_conv = next((m for m in cnn_model.modules() if isinstance(m, nn.Conv2d)), None)
    if first_conv is None:
        raise ValueError("Nessuno strato nn.Conv2d trovato nella CNN fornita.")

    if frame is None:
        m_cfg = MISSIONS.get(mission, MISSIONS["circuito_standard"])
        env = gym.make(
            ENV_ID,
            continuous=False,
            render_mode=None,
            lap_complete_percent=float(m_cfg.get("lap_complete_percent", 0.80)),
            domain_randomize=bool(m_cfg.get("domain_randomize", False)),
        )
        try:
            obs, _ = env.reset(seed=seed)
            for _ in range(SKIP_ZOOM_STEPS + 10):
                obs, _, term, trunc, _ = env.step(3)
                if term or trunc:
                    break
            frame = obs.copy()
        finally:
            env.close()

    captured: dict[str, torch.Tensor] = {}

    def _hook(_mod, _inp, out):
        captured["fmap"] = out.detach().cpu()

    handle = first_conv.register_forward_hook(_hook)
    was_training = cnn_model.training
    device = _get_module_device(cnn_model)
    cnn_model.eval()
    try:
        x = preprocess_frame(frame, crop_hud=crop_hud, device=device)
        with torch.inference_mode():
            score = float(cnn_model(x).detach().cpu().reshape(-1)[0].item())
    finally:
        handle.remove()
        cnn_model.train(was_training)

    fmap = captured.get("fmap")
    if fmap is None or not _MPL_AVAILABLE:
        return None

    n_ch = max(1, min(int(max_channels), int(fmap.shape[1])))
    cols = min(5, 1 + n_ch)
    rows = int(math.ceil((1 + n_ch) / cols))

    fig = Figure(figsize=(2.8 * cols, 2.8 * rows), dpi=120)
    FigureCanvasAgg(fig)
    fig.suptitle(
        f"Feature Maps del 1° Strato Conv2d ({first_conv.in_channels}->{first_conv.out_channels}) "
        f"| Punteggio CNN: {score:+.2f}",
        fontsize=12,
        fontweight="bold",
    )

    display_frame = frame.detach().cpu().numpy() if isinstance(frame, torch.Tensor) else np.asarray(frame)
    if display_frame.ndim == 4:
        display_frame = display_frame[0]
    if display_frame.ndim == 3 and display_frame.shape[0] in (1, 3) and display_frame.shape[-1] not in (1, 3):
        display_frame = np.transpose(display_frame, (1, 2, 0))
    if np.issubdtype(display_frame.dtype, np.floating) and display_frame.size > 0 and float(np.max(display_frame)) > 1.5:
        display_frame = np.clip(display_frame, 0.0, 255.0).astype(np.uint8)

    ax0 = fig.add_subplot(rows, cols, 1)
    ax0.imshow(display_frame)
    ax0.set_title("Frame RGB Originale\n(96x96x3)", fontsize=9)
    ax0.axis("off")

    for i in range(n_ch):
        ax = fig.add_subplot(rows, cols, i + 2)
        ax.imshow(fmap[0, i].numpy(), cmap="viridis")
        ax.set_title(f"Filtro #{i + 1}", fontsize=9)
        ax.axis("off")

    fig.tight_layout(rect=[0, 0, 1, 0.94])

    out_path: Optional[Path] = None
    if save_path is not None:
        out_path = Path(save_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(str(out_path), dpi=130)
    else:
        try:
            import io
            from IPython.display import Image, display
            buf = io.BytesIO()
            fig.savefig(buf, format="png", dpi=120)
            display(Image(data=buf.getvalue()))
        except Exception:
            pass
    fig.clear()
    return out_path


def make_cnn_reward_fn(
    cnn_model: nn.Module,
    crop_hud: bool = False,
    visual_weight: float = 1.0,
    success_bonus: float = 150.0,
    crash_penalty: float = -100.0,
    timeout_penalty: float = -40.0,
) -> Callable[[np.ndarray, int, bool, bool, bool], float]:
    """
    Crea una funzione `custom_reward(obs, action, is_success, is_crashed, is_timeout)`
    pronta all'uso a partire da una CNN addestrata.
    """
    valida_reward_cnn(cnn_model, crop_hud=crop_hud)

    def _cnn_reward(
        obs: np.ndarray,
        action: int,
        is_success: bool,
        is_crashed: bool,
        is_timeout: bool,
    ) -> float:
        score = valuta_frame_con_cnn(cnn_model, obs, crop_hud=crop_hud)
        reward = float(visual_weight) * score
        if action == 3:
            reward += 0.05
        elif action == 4:
            reward -= 0.05
        if is_success:
            reward += float(success_bonus)
        elif is_crashed:
            reward += float(crash_penalty)
        elif is_timeout:
            reward += float(timeout_penalty)
        return float(reward)

    return _cnn_reward
