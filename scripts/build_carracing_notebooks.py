"""
Generatore deterministico dei due notebook didattici per Play2Learn Car Racing:
  1. laboratorio_car_racing.ipynb (Google Colab)
  2. play2learn_carracing/laboratorio_car_racing_locale.ipynb (Esecuzione Locale)
"""

from __future__ import annotations

import base64
import json
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
COLAB_GPU_GUIDE_IMG = REPO_ROOT / "play2learn_carracing" / "assets" / "colab_gpu_guide.png"


def _build_notebook(is_colab: bool) -> dict:
    cells: list[dict] = []

    def add_md(text: str) -> None:
        lines = text.strip().split("\n")
        cells.append({
            "cell_type": "markdown",
            "metadata": {},
            "source": [l + "\n" for l in lines[:-1]] + ([lines[-1]] if lines else []),
        })

    def add_code(text: str) -> None:
        lines = text.strip().split("\n")
        cells.append({
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [l + "\n" for l in lines[:-1]] + ([lines[-1]] if lines else []),
        })

    # --- INTESTAZIONE ---
    if is_colab:
        badge_line = (
            "[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)]"
            "(https://colab.research.google.com/github/EmanueleCiccarelli/RL_school/blob/main/laboratorio_car_racing.ipynb)"
        )
    else:
        badge_line = "**Versione Locale** — esecuzione sul tuo PC senza installazione automatica"

    add_md(f"""# 🏎️ Laboratorio Avanzato di RL: Car Racing con CNN Reward Function
{badge_line}
[![Gymnasium](https://img.shields.io/badge/Gymnasium-CarRacing--v3-green.svg)](https://gymnasium.farama.org/environments/box2d/car_racing/)
[![PyTorch](https://img.shields.io/badge/PyTorch-CNN-red.svg)](https://pytorch.org/)
[![Stable Baselines3](https://img.shields.io/badge/Algorithm-PPO%20CnnPolicy-orange.svg)](https://stable-baselines3.readthedocs.io/)

Benvenuto nella sfida più avanzata di **Play2Learn**! In questo laboratorio guiderai un'auto da corsa su circuiti generati proceduralmente (**CarRacing-v3**), imparando a progettare una **Rete Neurale Convoluzionale (CNN)** in PyTorch che funge da **funzione di reward visiva**.""")

    add_md("""## 1. Perché questo laboratorio è diverso (e più difficile)?

Nei laboratori precedenti lavoravamo con **vettori di stato compatti** estratti direttamente dal motore fisico Box2D:
* **Lunar Lander**: 8 numeri (`x, y, vx, vy, angle, vangle, left_leg, right_leg`)
* **Hill Climb Racing**: 7 numeri (`dist_x, quota_y, angle, r_spd, f_spd, rear_on, front_on`)

In quel caso bastava scrivere una formula algebrica (`if abs(angle) > 0.4: reward -= ...`).

In **CarRacing-v3** invece l'osservazione `obs` **non è una lista di coordinate**, ma un'**immagine RGB grezza** di dimensione **`96 × 96 × 3`** (**27.648 pixel** ad ogni frame!).
Un singolo pixel non ti dice dov'è la curva, se stai andando sull'erba o se stai affrontando un tornante: **serve un modello capace di riconoscere pattern visivi (strada, cordoli, erba, posizione dell'auto)** — esattamente il lavoro di una **CNN (Convolutional Neural Network)**!

> 🎯 **Obiettivo del laboratorio:**
> 1. Capire i *building block* di una CNN costruendoli **passo dopo passo**.
> 2. Assemblare e calibrare la tua `MiaRewardCNN(nn.Module)` che assegna `+1` alla guida veloce sull'asfalto e `-1` al fuori pista.
> 3. Usare la CNN dentro `custom_reward(...)` per addestrare un pilota PPO (`CnnPolicy`) e metterlo alla prova su circuiti sempre più difficili!""")

    # --- SETUP ---
    if is_colab:
        gpu_img_html = ""
        if COLAB_GPU_GUIDE_IMG.exists():
            b64_gpu = base64.b64encode(COLAB_GPU_GUIDE_IMG.read_bytes()).decode("ascii")
            gpu_img_html = (
                f'\n\n<p align="center">\n'
                f'  <img src="data:image/png;base64,{b64_gpu}" alt="Guida attivazione GPU T4 su Google Colab" '
                f'style="max-width:100%; border-radius:8px; border:1px solid #cbd5e1;" />\n'
                f'</p>'
            )
        add_md(f"""---
## ⚡ Prima di iniziare: attiva la GPU gratuita (T4) su Google Colab

Poiché **CarRacing-v3** utilizza due reti convoluzionali (la tua **CNN di reward** e la **CNN pilota di PPO**), attivare la **GPU T4 gratuita** velocizza sensibilmente l'addestramento rispetto alla sola CPU!

1. In alto a destra clicca la **freccetta** accanto a `RAM / Disk`.
2. Nel menu a tendina seleziona **`Change runtime type`**.
3. Scegli **`T4 GPU`** come *Hardware accelerator*.
4. Clicca il pulsante blu **`Save`** (Colab riavvierà il runtime: poi esegui le celle dall'alto).{gpu_img_html}""")

        add_md("### 🛠️ Installazione e preparazione del motore di simulazione su Google Colab")
        add_code("""# 1. Installazione librerie di sistema e pacchetti Python su Colab
!apt-get update -qq
!apt-get install -y -qq swig ffmpeg
!pip install -q "gymnasium[box2d]" stable-baselines3 pygame imageio imageio-ffmpeg tqdm rich fpdf2 matplotlib

# 2. Download o aggiornamento automatico del pacchetto dalla repo GitHub ufficiale
import os, sys
if not os.path.exists("play2learn_carracing"):
    if not os.path.exists("RL_school"):
        !git clone -q https://github.com/EmanueleCiccarelli/RL_school.git
    if os.path.exists("RL_school"):
        %cd RL_school

# Sincronizzazione automatica (cambia branch se stai testando un branch di sviluppo)
if os.path.exists(".git"):
    !git pull -q origin main

if os.getcwd() not in sys.path:
    sys.path.insert(0, os.getcwd())""")
    else:
        add_md("### 🛠️ Preparazione del motore di simulazione locale")
        add_code("""# 1. Preparazione ambiente locale: individua la root della repository
import os
import sys
from pathlib import Path

REPO_ROOT = Path(os.getcwd()).resolve()
while not (REPO_ROOT / "play2learn_carracing" / "__init__.py").exists() and REPO_ROOT.parent != REPO_ROOT:
    REPO_ROOT = REPO_ROOT.parent

if not (REPO_ROOT / "play2learn_carracing" / "__init__.py").exists():
    raise FileNotFoundError(
        "Cartella 'play2learn_carracing' non trovata: apri questo notebook dall'interno della repository RL_school."
    )

if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

print(f"✅ Root della repository impostata su: {REPO_ROOT}")""")

    add_code("""# Ricarica automatica dei moduli per applicare gli aggiornamenti senza riavviare il runtime
import sys
for mod_name in list(sys.modules.keys()):
    if mod_name.startswith(("play2learn_carracing", "play2learn_core")):
        del sys.modules[mod_name]

import torch
import torch.nn as nn
import gymnasium as gym
import play2learn_carracing

print(f"✅ Modulo play2learn_carracing v{play2learn_carracing.__version__} pronto! (PyTorch {torch.__version__})")
play2learn_carracing.stato_hardware()""")

    # --- ESPLORAZIONE ---
    add_md("---\n## 2. 🔍 Esplorazione dell'Ambiente: Vista Pista vs Input della CNN")
    add_code("play2learn_carracing.mostra_mappa_ambiente()")

    add_md("### Guardiamo dentro una singola osservazione `obs`")
    add_code("""env = gym.make(play2learn_carracing.ENV_ID, continuous=False, render_mode=None)
obs, info = env.reset(seed=42)
# Saltiamo i primi 45 frame di zoom iniziale
for _ in range(45):
    obs, _, _, _, _ = env.step(0)
env.close()

print(f"Forma obs (H, W, C): {obs.shape}")
print(f"Tipo dati:           {obs.dtype} (valori da {obs.min()} a {obs.max()})")
print(f"Totale numeri/frame: {obs.size:,} pixel!")

# PyTorch vuole (Batch, Canali, Altezza, Larghezza) normalizzati in [0.0, 1.0]
x_demo = play2learn_carracing.preprocess_frame(obs, crop_hud=False)
print(f"Forma tensore PyTorch: {tuple(x_demo.shape)} | range [{x_demo.min():.2f}, {x_demo.max():.2f}]")""")

    # --- SEZIONE GUIDATA CNN ---
    add_md("""---
## 3. 🧠 Costruiamo una CNN da Zero (Step by Step)

Una **Convolutional Neural Network (CNN)** elabora un'immagine attraverso 3 *building block* fondamentali. Li proveremo uno per uno sul frame `x_demo` che abbiamo appena preparato, osservando come cambiano le dimensioni del tensore!""")

    add_md("""### Building Block 1 — `nn.Conv2d`: i "filtri" che cercano bordi, curve e colori
Un layer `nn.Conv2d(in_channels=3, out_channels=16, kernel_size=5, stride=2, padding=2)` fa scorrere **16 piccoli filtri 5×5** sopra l'immagine RGB:
* Alcuni impareranno a reagire al **contrasto verde/grigio** (erba vs asfalto).
* Altri riconosceranno **bordi bianchi/rossi** (cordoli) e **linee oblique** (curve).
* `stride=2` dimezza larghezza e altezza (da `96×96` a `48×48`), riducendo i calcoli!""")

    add_code("""# Passo 1: applichiamo il primo strato convoluzionale al frame reale
conv1 = nn.Conv2d(in_channels=3, out_channels=16, kernel_size=5, stride=2, padding=2)
out_conv1 = conv1(x_demo)
print(f"Ingresso: {tuple(x_demo.shape)}  -->  Dopo Conv2d: {tuple(out_conv1.shape)}")""")

    add_md("""### Building Block 2 — `nn.ReLU` e `Pooling`: non-linearità e compressione spaziale
* **`nn.ReLU()`** azzera i valori negativi: permette alla rete di apprendere relazioni non lineari (es. *"c'è asfalto sotto l'auto E una curva a destra davanti"*).
* **`nn.MaxPool2d(2)`** tiene solo il segnale più forte in ogni blocco 2×2 (da `48×48` a `24×24`).
* **`nn.AdaptiveAvgPool2d((4, 4))`** garantisce una griglia finale fissa **`4×4`** anche se cambi `kernel_size` o `stride` negli esperimenti!""")

    add_code("""# Passo 2: ReLU + MaxPool2d + secondo blocco Conv2d + AdaptiveAvgPool2d
relu = nn.ReLU()
pool1 = nn.MaxPool2d(kernel_size=2)
conv2 = nn.Conv2d(in_channels=16, out_channels=32, kernel_size=3, stride=2, padding=1)
pool2 = nn.AdaptiveAvgPool2d((4, 4))

h = pool1(relu(out_conv1))
print(f"Dopo ReLU + MaxPool2d(2):       {tuple(h.shape)}")
h = pool2(relu(conv2(h)))
print(f"Dopo Conv2d(16->32) + AdaptPool: {tuple(h.shape)}")""")

    add_md("""### Building Block 3 — `nn.Flatten` + `nn.Linear` + `nn.Tanh`: la testa decisionale
Per ottenere **un solo numero scalare** da usare come reward:
1. **`nn.Flatten()`** trasforma la griglia `(1, 32, 4, 4)` in un vettore lungo `32 × 4 × 4 = 512`.
2. **`nn.Linear(512, 32) -> ReLU -> nn.Linear(32, 1)`** combina le feature visive in un punteggio unico.
3. **`nn.Tanh()`** schiaccia l'output nell'intervallo **`[-1.0, +1.0]`** (così i valori restano sempre stabili per PPO!).""")

    add_code("""# Passo 3: testa di regressione che trasforma le feature map in uno score [-1, +1]
head = nn.Sequential(
    nn.Flatten(),
    nn.Linear(32 * 4 * 4, 32),
    nn.ReLU(),
    nn.Linear(32, 1),
    nn.Tanh(),
)
score_demo = head(h)
print(f"Output finale CNN: shape={tuple(score_demo.shape)}, valore={score_demo.item():+.3f} (sempre in [-1, +1]!)")""")

    # --- ASSEMBLAGGIO CNN EDITABILE ---
    add_md("""---
## 4. 🛠️ Assembla e Personalizza la Tua Reward CNN

Ora uniamo i 3 building block in una vera classe PyTorch **`MiaRewardCNN(nn.Module)`**.
Prima falla girare così com'è come *baseline*, poi **sperimenta liberamente** modificando l'architettura!

### 💡 Piccoli hint per sperimentare sulla CNN:
1. **Numero di filtri**: prova `16 -> 32` vs `8 -> 16` (più veloce) o `32 -> 64` (più espressiva).
2. **`kernel_size` e `stride`**: un filtro `7×7` vede porzioni di curva più ampie; un `3×3` cattura dettagli fini sui cordoli.
3. **Normalizzazione e regolarizzazione**: inserisci `nn.BatchNorm2d(16)` dopo `conv1` o `nn.Dropout(0.1)` nella `head` per migliorare la generalizzazione su `colori_variabili`.
4. **Funzioni di attivazione**: sostituisci `nn.ReLU()` con `nn.LeakyReLU(0.1)` o `nn.GELU()`.
5. **Profondità**: aggiungi un 3° blocco `Conv2d(32, 64, kernel_size=3, padding=1)` prima di `AdaptiveAvgPool2d((4, 4))`!
6. **Input senza HUD**: prova `CROP_HUD = True` per coprire la barra nera in basso e obbligare la CNN a guardare solo l'asfalto.""")

    add_code("""# ✏️ MODIFICA QUESTA CLASSE PER SPERIMENTARE CON LA TUA CNN DI REWARD!
CROP_HUD = False  # Prova anche True per oscurare la barra HUD inferiore (righe 84:96)

class MiaRewardCNN(nn.Module):
    def __init__(self):
        super().__init__()
        # Blocco convoluzionale 1
        self.conv1 = nn.Conv2d(3, 16, kernel_size=5, stride=2, padding=2)
        self.act1 = nn.ReLU()
        self.pool1 = nn.MaxPool2d(2)

        # Blocco convoluzionale 2
        self.conv2 = nn.Conv2d(16, 32, kernel_size=3, stride=2, padding=1)
        self.act2 = nn.ReLU()
        self.pool2 = nn.AdaptiveAvgPool2d((4, 4))

        # Esempio (opzionale): aggiungi un 3° blocco Conv2d o nn.BatchNorm2d!

        # Testa finale: produce uno scalare in [-1.0, +1.0]
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(32 * 4 * 4, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
            nn.Tanh(),
        )

    def forward(self, x):
        x = self.pool1(self.act1(self.conv1(x)))
        x = self.pool2(self.act2(self.conv2(x)))
        return self.head(x)

mia_cnn = MiaRewardCNN()
play2learn_carracing.valida_reward_cnn(mia_cnn, crop_hud=CROP_HUD)
print("✅ Architettura valida!")
print(play2learn_carracing.descrivi_cnn(mia_cnn))""")

    add_md(r"""### Calibrazione supervisionata della CNN sui frame della pista

> 🔎 **Cos'è `allena_reward_cnn(...)`?**
> **NON** fa parte dell'ambiente nativo `CarRacing-v3`: è una utility didattica di *Play2Learn* che usa la fisica interna di Box2D come "insegnante" per generare un piccolo dataset etichettato di frame RGB `96×96×3` (alternando guida pulita su asfalto, curve marcate/cordoli e uscite sull'erba).
>
> Per ogni frame calcola una **label continua** $y \in [-1.0, +1.0]$ (allenata poi in regressione con `MSELoss`):
> * **≥ 3 ruote sull'asfalto**: $y = 0.35 + 0.45 \cdot \min(1, \text{speed}/35) + 0.20 \cdot \text{nuovo\_tassello}$ (`+0.35` … `+1.00`)
> * **A cavallo / cordoli**: $y = -0.25 + 0.40 \cdot \text{ruote\_su\_strada} + 0.15 \cdot \min(1, \text{speed}/35)$ (`-0.15` … `+0.20`)
> * **Fuori pista (erba)**: $y = -0.85 - 0.15 \cdot (1 - \min(1, \text{speed}/20))$ (`-1.00` … `-0.85`)
>
> 💡 Il parametro **`R²`** misura quanto la CNN riesce a prevedere bene la qualità di guida (più vicino a `1.0`, meglio è!).""")

    add_code("""# Raccoglie frame di CarRacing-v3 e calibra la tua MiaRewardCNN (con progress bar e GPU automatica!)
calibrazione = play2learn_carracing.allena_reward_cnn(
    mia_cnn,
    mission="circuito_standard",
    n_samples=600,
    epochs=12,
    lr=1e-3,
    crop_hud=CROP_HUD,
    device="auto",
    show_progress=True,
    show_plot=True,
)
print(f"📊 Risultato calibrazione CNN ({calibrazione['device']}): R²={calibrazione['r2_score']:.3f} | "
      f"Val MSE={calibrazione['val_mse']:.4f} | Parametri={calibrazione['n_params']:,}")""")

    add_md("### 👁️ Cosa sta vedendo il primo strato `Conv2d` della tua CNN?")
    add_code("""# Ispeziona le feature map del primo strato convoluzionale su un frame reale
play2learn_carracing.visualizza_feature_maps(mia_cnn, mission="circuito_standard", seed=42, crop_hud=CROP_HUD)""")

    # --- CUSTOM REWARD ---
    add_md(r"""---
## 5. ✍️ Combina la CNN nella tua `custom_reward`

> 🔍 **Trasparenza sulla reward nativa di `CarRacing-v3` (attiva *under the hood*):**
> Una CNN che osserva un **singolo frame statico** sa valutare bene *"sono sull'asfalto o sull'erba?"*, ma **non sa ricordare quali tasselli del circuito ha già visitato**!
> Per questo Play2Learn mantiene esplicita e scalabile la **reward originale di avanzamento di `CarRacing-v3`**:
> * **`+1000 / N_tiles`** una tantum per ogni **nuovo tassello** di pista raggiunto;
> * **`-0.1`** per ogni frame fisico (`50 Hz`) per scoraggiare soste infinite;
> * **`-100`** nativi se l'auto esce dai bordi del mondo (gestiti qui anche tramite `is_crashed`).
>
> La reward totale ricevuta da PPO ad ogni step è esattamente:
> $$R_{\text{totale}} = \text{tile\_reward\_scale} \cdot \left(\frac{1000}{N_{\text{tiles}}} \cdot \text{nuovi\_tasselli}\right) + (-0.1 \cdot \text{frame\_fisici}) + \text{custom\_reward}(obs, action, \dots)$$
>
> Puoi scalare il bonus per tassello in `run_lab(...)` con **`tile_reward_scale`**:
> * `tile_reward_scale=1.0` → premio nativo completo (consigliato).
> * `tile_reward_scale=0.5` → dai più peso relativo alla tua CNN rispetto al progresso nativo.
> * `tile_reward_scale=2.0` → incentiva molto l'avanzamento veloce su nuove porzioni di pista.
> * `tile_reward_scale=0.0` → modalità *Hardcore*: solo la tua `custom_reward`!
> *(Puoi anche disattivare il `-0.1/frame` con `include_original_time_penalty=False`.)*

Ora usiamo `play2learn_carracing.valuta_frame_con_cnn(mia_cnn, obs, crop_hud=CROP_HUD)` per dare all'agente un feedback visivo continuo ad ogni frame. Quando passi anche `reward_cnn=mia_cnn` a `run_lab(...)`, il motore valuta automaticamente tutti gli ambienti paralleli in **un unico batch GPU**, evitando inutili trasferimenti CPU↔GPU!""")

    add_code("""def custom_reward(obs, action, is_success, is_crashed, is_timeout):
    \"\"\"
    obs: immagine RGB (96, 96, 3) uint8
    action: 0=Nulla, 1=Destra, 2=Sinistra, 3=Gas, 4=Freno
    \"\"\"
    # 1. Segnale visivo calcolato dalla tua CNN in [-1.0, +1.0]
    punteggio_visivo = play2learn_carracing.valuta_frame_con_cnn(
        mia_cnn, obs, crop_hud=CROP_HUD
    )
    reward = 1.0 * punteggio_visivo

    # 2. Piccolo incentivo dinamico sulle azioni (puoi modificarlo!)
    if action == 3:      # gas
        reward += 0.05
    elif action == 4:    # freno
        reward -= 0.05

    # 3. Premi/penalità di fine episodio
    if is_success:
        reward += 150.0
    elif is_crashed:
        reward -= 100.0
    elif is_timeout:
        reward -= 40.0

    return float(reward)""")

    # --- TRAINING ---
    add_md("""---
## 6. 🚀 Avvia l'Addestramento PPO (`CnnPolicy`)

> ⏱️ Poiché CarRacing elabora immagini `96×96×3`, l'addestramento è **più impegnativo** dei laboratori precedenti: parti con `total_timesteps=25_000` o `40_000` per osservare i primi progressi e poi sali a `80_000+` per circuiti complessi (su Colab con GPU T4 è ancora più rapido!).""")

    add_code("""risultati = play2learn_carracing.run_lab(
    reward_fn=custom_reward,
    reward_cnn=mia_cnn,
    cnn_calibration=calibrazione,
    crop_hud=CROP_HUD,
    mission="circuito_standard",
    total_timesteps=40_000,
    nome_run="cnn_base_v1",
    tile_reward_scale=1.0,              # Scala il bonus nativo +1000/N_tiles per ogni nuovo tassello (prova 0.5, 2.0 o 0.0!)
    include_original_time_penalty=True, # Mantiene la penalità nativa -0.1 per frame fisico
    device="auto",                      # Usa automaticamente GPU T4 / CUDA se disponibile
    num_envs="auto",                    # Paralleli su Colab/Linux o con GPU
    crea_gif_evoluzione=True,
    eval_episodes=6,
    seed=42,
)""")

    # --- SFIDE ALTERNATIVE ---
    add_md("""---
## 7. 🏁 Sfide Avanzate: Metti alla Prova la tua CNN su Altri Circuiti

Puoi scegliere tra:
* `"sprint_veloce"`: giro al 70% ma pochissima tolleranza alle soste.
* `"pista_scivolosa"`: asfalto bagnato (aderenza ridotta al 60%).
* `"colori_variabili"`: *Domain Randomization* — i colori di pista ed erba cambiano ad ogni episodio! (La tua CNN saprà ancora riconoscere la strada?)
* `"gran_premio"`: giro quasi completo (95%) con aderenza 85% e margine minimo per uscire di pista.""")

    add_code("""# Prova prima un collaudo rapido senza riaddestrare, oppure lancia run_lab(...) su un nuovo circuito!
risultati_sfida = play2learn_carracing.run_lab(
    reward_fn=custom_reward,
    reward_cnn=mia_cnn,
    cnn_calibration=calibrazione,
    crop_hud=CROP_HUD,
    mission="pista_scivolosa",  # Prova anche "sprint_veloce", "colori_variabili", "gran_premio"
    total_timesteps=40_000,
    nome_run="cnn_bagnato_v1",
    tile_reward_scale=1.0,
    include_original_time_penalty=True,
    device="auto",
    num_envs="auto",
    crea_gif_evoluzione=True,
    eval_episodes=6,
    seed=42,
)""")

    # --- REPORT, PREFERITI E CONFRONTO ---
    add_md("""---
## 8. 📊 Reportistica, Timelapse, Preferiti e Confronto Split-Screen

* 🎯 **Archivio Esperimenti di Successo (`play2learn_carracing/runs/successi/`)**: salva automaticamente le run che raggiungono almeno l'80% di successo.
* ⭐ **I Tuoi Preferiti (`play2learn_carracing/runs/favorites/`)**: modelli che scegli di archiviare manualmente con `risultati.salva_preferito(...)`.""")

    add_code("risultati.mostra_evoluzione()")
    add_code("""risultati.salva_preferito(
    nome_personalizzato="CNN_Asfalto_1",
    note="Prima CNN 2 blocchi con pooling adattivo."
)""")
    add_code("play2learn_carracing.mostra_preferiti()")
    add_code("""report = risultati.genera_report(
    titolo="Esperimento Car Racing con CNN Reward",
    autore="Studente Play2Learn",
    note="Confronto tra guida su asfalto e uscite sull'erba."
)""")
    add_code("""# Confronto grafico + video split-screen testa a testa tra due run
play2learn_carracing.confronta_run([risultati, risultati_sfida], n_episodi_sfida=4)""")

    # --- CRONOLOGIA E RECUPERO ---
    add_md("---\n## 9. 🕒 Cronologia e Recupero Esperimenti Passati")
    add_code("play2learn_carracing.mostra_cronologia()")

    if is_colab:
        add_code("""# @title 📊 Generatore di Report da Timestamp { run: "auto" }
timestamp_run = "latest"  # @param {type:"string"}
tipo_report = "Base"  # @param ["Base", "Avanzata (genera e salva più video)"]
autore = "Studente"  # @param {type:"string"}
note = ""  # @param {type:"string"}

report = play2learn_carracing.genera_report_da_timestamp(
    timestamp=timestamp_run,
    tipo=tipo_report,
    autore=autore,
    note=note,
)""")
        add_md("### 📈 Confronto Diretto tra Run Passate (tramite Timestamp)")
        add_code("""# @title 🕒 1. Timestamp Run A { run: "auto" }
timestamp_1 = "latest"  # @param {type:"string"}
print(f"✅ Primo esperimento impostato: {timestamp_1}")""")
        add_code("""# @title 📊 2. Timestamp Run B e Confronto { run: "auto" }
timestamp_2 = "previous"  # @param {type:"string"}
play2learn_carracing.confronta_run(f"{timestamp_1.strip()}, {timestamp_2.strip()}")""")
        add_md("### 📦 Scarica l'Archivio degli Esperimenti (ZIP per Google Colab)")
        add_code('play2learn_carracing.comprimi_runs(nome_zip="runs_carracing.zip")')
    else:
        add_code("""timestamp_run = "latest"
tipo_report = "Base"  # oppure "Avanzata"
autore = "Studente"
note = ""

report = play2learn_carracing.genera_report_da_timestamp(
    timestamp=timestamp_run,
    tipo=tipo_report,
    autore=autore,
    note=note,
)""")
        add_md("### 📈 Confronto Diretto tra Run Passate (tramite Timestamp)")
        add_code("""timestamp_1 = "latest"
print(f"✅ Primo esperimento impostato: {timestamp_1}")""")
        add_code("""timestamp_2 = "previous"
play2learn_carracing.confronta_run(f"{timestamp_1.strip()}, {timestamp_2.strip()}")""")
        add_md("### 📦 Esporta l'Archivio degli Esperimenti (ZIP)")
        add_code('play2learn_carracing.comprimi_runs(nome_zip="runs_carracing.zip", scarica_su_colab=False)')

    return {
        "cells": cells,
        "metadata": {
            "language_info": {"name": "python"},
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }


def main() -> None:
    colab_nb = REPO_ROOT / "laboratorio_car_racing.ipynb"
    local_nb = REPO_ROOT / "play2learn_carracing" / "laboratorio_car_racing_locale.ipynb"

    nb_colab = _build_notebook(is_colab=True)
    nb_local = _build_notebook(is_colab=False)

    colab_nb.write_text(json.dumps(nb_colab, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    local_nb.write_text(json.dumps(nb_local, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")

    print(f"✅ Generato {colab_nb.name} ({len(nb_colab['cells'])} celle)")
    print(f"✅ Generato {local_nb} ({len(nb_local['cells'])} celle)")


if __name__ == "__main__":
    main()
