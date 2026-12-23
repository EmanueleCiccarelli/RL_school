# 🚀 RL_school - Laboratorio di Reinforcement Learning: Lunar Lander, Hill Climb Racing & Car Racing

[![Open In Colab (Lunar Lander)](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/EmanueleCiccarelli/RL_school/blob/main/laboratorio_lunar_lander.ipynb)
[![Open In Colab (Hill Climb Racing)](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/EmanueleCiccarelli/RL_school/blob/main/laboratorio_hill_climb.ipynb)
[![Open In Colab (Car Racing - CNN)](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/EmanueleCiccarelli/RL_school/blob/main/laboratorio_car_racing.ipynb)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![Gymnasium](https://img.shields.io/badge/Gymnasium-Box2D-green.svg)](https://gymnasium.farama.org/environments/box2d/lunar_lander/)
[![Stable Baselines3](https://img.shields.io/badge/Algorithm-PPO-orange.svg)](https://stable-baselines3.readthedocs.io/)
[![Unit Tests](https://img.shields.io/badge/tests-68%20passed-brightgreen.svg)](https://github.com/EmanueleCiccarelli/RL_school)

Laboratorio didattico avanzato di **Reinforcement Learning** per studenti di scuola secondaria di secondo grado (quinta superiore) e corsi introduttivi universitari. L'obiettivo formativo è padroneggiare i principi dell'apprendimento per rinforzo attraverso il **Reward Shaping** su tre scenari di simulazione fisica Box2D:
1. 🚀 **Lunar Lander (`LunarLander-v3`)**: pilotaggio e atterraggio morbido tra le bandierine della piazzola lunare.
2. 🏎️ **Hill Climb Racing (`HillClimbRacing-v0`)**: controllo di trazione, velocità e stabilità di un veicolo su colline procedurali generate con Perlin Noise (ispirato al repository `alexzh3/hillclimbracing`).
3. 🏁 **Car Racing (`CarRacing-v3` + CNN Reward — Livello Avanzato)**: guida su circuiti procedurali a partire da pixel RGB grezzi (`96×96×3`), con costruzione guidata step-by-step di una **CNN** in PyTorch come funzione di reward visiva.

Tutto il codice di orchestrazione, calcolo numerico, parallelizzazione dei processi, streaming video H.264 e rendering interattivo è strutturato con **design pattern riutilizzabili** nel core unificato `play2learn_core` e specializzato nei pacchetti `play2learn_lunarlander`, `play2learn_hillclimb` e `play2learn_carracing`.

---

## 📂 Architettura del Progetto

```text
RL_school/
│
├── pyproject.toml                          # 📦 Metadata packaging PEP 517 / PEP 621 & tool config
├── requirements.txt                        # 📋 Dipendenze pip del laboratorio (incluso Pygame)
├── laboratorio_lunar_lander.ipynb          # 🚀 Notebook didattico: Lunar Lander (Colab & Locale)
├── laboratorio_hill_climb.ipynb            # 🏎️ Notebook didattico: Hill Climb Racing (Colab & Locale)
├── laboratorio_car_racing.ipynb            # 🏁 Notebook didattico: Car Racing + CNN (Colab)
├── README.md                               # 📖 Documentazione completa del laboratorio
├── .gitignore                              # 🙈 Esclusioni Git per artefatti pesanti e checkpoint
│
├── hill_racing_env/                        # 🏎️ Motore fisico Gymnasium Box2D + Pygame (alexzh3/hillclimbracing)
│   ├── envs/                               # Ambiente HillRacing-v0, telaio, ruote, pilota e terreno
│   └── pictures/                           # Sprite originali vettura, ruote, pilota ed erba
│
├── play2learn_core/                        # 🧠 Core comune (Design Pattern & Orchestrazione)
│   ├── base_env.py                         # BaseRewardWrapper con ispezione firma & guardie NaN/Inf
│   ├── agent.py                            # PPO orchestrator, scheduler LR & sliding window O(1)
│   ├── evaluator.py                        # Streaming video recording H.264 (<1 MB RAM) & GIF generator
│   ├── storage.py                          # Scritture atomiche, cartelle univoche & timestamp resolution
│   ├── favorites.py                        # BaseFavoritesManager per cataloghi persistenti
│   └── reporting.py                        # Base report engine: PDF vettoriale, HTML5, Markdown
│
├── play2learn_lunarlander/                 # 🚀 Pacchetto specializzato Lunar Lander
│   ├── config.py                           # Missioni lunari, costanti fisiche
│   ├── environment.py                      # LunarLanderWrapper & classificazione atterraggi
│   ├── diagnostics.py                      # Flight Coach: diagnostica atterraggi
│   ├── visualizer.py                       # Mappe fisiche e telemetria radar
│   ├── evaluator.py                        # Valutazione 20 seed deterministici & video
│   ├── reporting.py                        # Schede tecniche (PDF, HTML5, Markdown)
│   └── lab.py                              # run_lab() didattico
│
├── play2learn_hillclimb/                   # 🏎️ Pacchetto specializzato Hill Climb Racing
│   ├── config.py                           # Missioni: Campagna, Deserto, Montagna, Colline, Autostrada
│   ├── environment.py                      # HillClimbRewardWrapper & adattatore Box 7D
│   ├── agent.py                            # HillClimbFeaturesExtractor & PPO
│   ├── diagnostics.py                      # Flight Coach: distanza, velocità, assetto, ribaltamenti
│   ├── visualizer.py                       # Mappa sensori e dashboard telemetrica colline
│   ├── evaluator.py                        # Streaming video H.264 & GIF evoluzione
│   ├── reporting.py                        # Scheda tecnica (PDF vettoriale, HTML5, Markdown)
│   └── lab.py                              # run_lab() didattico per Hill Climb
│
├── play2learn_carracing/                   # 🏁 Pacchetto specializzato Car Racing (CNN Reward)
│   ├── assets/                             # Guida visiva GPU T4 su Google Colab (step1/step2/guide)
│   ├── config.py                           # 5 circuiti: standard, sprint, bagnato, colori variabili, GP
│   ├── cnn_reward.py                       # BaseRewardCNN, calibrazione GPU, batching e feature maps
│   ├── environment.py                      # CarRacingRewardWrapper & CarRacingVecRewardWrapper
│   ├── agent.py                            # CarRacingCnnExtractor & PPO (CnnPolicy GPU/CPU)
│   ├── diagnostics.py                      # Race Coach: progresso %, asfalto, stalli e uscite
│   ├── visualizer.py                       # Anteprima pista vs 96x96x3 RGB & dashboard telemetrica
│   ├── evaluator.py                        # Valutazione deterministica, video H.264 & timelapse MP4
│   ├── reporting.py                        # Scheda tecnica con architettura/calibrazione CNN
│   ├── lab.py                              # run_lab(), collauda_missione(), confronta_run()
│   └── laboratorio_car_racing_locale.ipynb # Notebook locale per Car Racing
│
└── tests/                                  # 🧪 Suite di test unitari automatizzati
    ├── test_carracing.py                   # Test suite Car Racing, CNN batching, VecWrapper & notebook
    ├── test_audit_regressions.py           # Test di regressione audit (esiti, varianti, determinismo)
    ├── test_hillclimb.py                   # Test suite Hill Climb Racing
    ├── test_environment.py                 # Test wrapper reward e guardie NaN
    ├── test_agent.py                       # Test callback scorrimento O(1)
    ├── test_reporting.py                   # Test PDF, HTML escape e serializzazione
    ├── test_storage_favorites.py           # Test persistenza atomica
    └── test_config.py                      # Test configurazioni e iperparametri
```

---

## ⚡ Come Avviare il Laboratorio

Il laboratorio è fruibile in **due modalità sincronizzate**:

---

### 🌐 Modalità 1: Google Colab (Consigliata per la Classe - Zero Installazione)

La repository mette a disposizione **tre percorsi didattici completamente separati ed indipendenti su Google Colab**, ciascuno ottimizzato per eseguire addestramento PPO, telemetria in tempo reale, streaming video H.264 headless e mini-giochi interattivi tramite browser in ambiente cloud gratuito:

#### 🚀 Percorso 1: Lunar Lander (`LunarLander-v3`)

* **Obiettivo**: Pilotare il modulo lunare verso un atterraggio morbido e controllato tra le bandierine della piazzola, coordinando spinta del motore principale e dei motori laterali e minimizzando il consumo di carburante.
* **Avvia subito su Google Colab:**  
  [![Open Lunar Lander In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/EmanueleCiccarelli/RL_school/blob/main/laboratorio_lunar_lander.ipynb)
* **File notebook nel repository:** [`laboratorio_lunar_lander.ipynb`](laboratorio_lunar_lander.ipynb)
* **Cosa include:**
  - Setup automatico (~30 secondi): clone repository, dipendenze Gymnasium Box2D e Stable-Baselines3.
  - Simulatore fisico con radar di telemetria (quota, velocità di discesa, assetto).
  - Video streaming H.264 (fino a 3 allunaggi riusciti 🟢 e 3 schianti 🔴) e GIF evolutive dei checkpoint.
  - 6 Missioni speciali di collaudo estremo (vento laterale, gravità ridotta o gioviana, tempesta lunare).
  - Sistema di diagnostica intelligente, cataloghi successi (≥80%) e reportistica esportabile.

---

#### 🏎️ Percorso 2: Hill Climb Racing (`HillClimbRacing-v0`)

* **Obiettivo**: Progettare la funzione di reward per un veicolo fuoristrada su colline procedurali infinite generate con Perlin Noise, massimizzando la distanza percorsa e la velocità senza capovolgersi o incastrarsi nei fossi.
* **Avvia subito su Google Colab:**  
  [![Open Hill Climb Racing In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/EmanueleCiccarelli/RL_school/blob/main/laboratorio_hill_climb.ipynb)
* **File notebook nel repository:** [`laboratorio_hill_climb.ipynb`](laboratorio_hill_climb.ipynb)
* **Cosa include:**
  - Setup automatico (~30 secondi): installazione Box2D, Pygame headless e pacchetto `play2learn_hillclimb`.
  - Motore fisico Box2D con carrozzeria, ruote a sospensione dinamica e pilota su colline Perlin Noise.
  - `HillClimbFeaturesExtractor`: architettura neurale invariante alla coordinata orizzontale e scalata per evitare la saturazione delle attivazioni.
  - 5 Tracciati speciali con profili altimetrici e difficoltà calibrate: *Campagna standard*, *Deserto dune*, *Montagna estrema*, *Colline ripide*, *Autostrada veloce*.
  - Telemetria live su 20 scenari di collaudo, streaming video H.264 e catalogazione corse.

---

#### 🏁 Percorso 3: Car Racing (`CarRacing-v3` + CNN Reward — Livello Avanzato)

* **Obiettivo**: Affrontare un problema di controllo visivo da **pixel RGB grezzi (`96×96×3`)**, progettando step-by-step una piccola **Rete Neurale Convoluzionale (CNN)** in PyTorch che funge da funzione di reward e guidando un agente PPO (`CnnPolicy`) su circuiti procedurali.
* **Avvia subito su Google Colab:**  
  [![Open Car Racing In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/EmanueleCiccarelli/RL_school/blob/main/laboratorio_car_racing.ipynb)
* **File notebook nel repository:** [`laboratorio_car_racing.ipynb`](laboratorio_car_racing.ipynb) *(versione locale: [`play2learn_carracing/laboratorio_car_racing_locale.ipynb`](play2learn_carracing/laboratorio_car_racing_locale.ipynb))*
* **Cosa include:**
  - **Guida illustrata integrata per attivare la GPU T4 gratuita su Google Colab** + inferenza CNN in batch su GPU con trasferimenti ottimizzati CPU↔GPU.
  - Introduzione guidata ai *building block* CNN (`nn.Conv2d`, `nn.ReLU`, `Pooling`, `nn.Flatten` + `nn.Linear` + `nn.Tanh`) e ispezione delle feature map del primo strato.
  - Calibrazione supervisionata con progress bar `tqdm` (`allena_reward_cnn`) e formula delle etichette esplicitata.
  - Reward nativa sui nuovi tasselli **trasparente e scalabile** tramite `tile_reward_scale` e `include_original_time_penalty`.
  - 5 Circuiti a difficoltà progressiva (*Circuito Standard*, *Sprint Veloce*, *Asfalto Bagnato*, *Colori Variabili / Domain Randomization*, *Gran Premio 95%*).
  - Reportistica PDF/HTML/MD con architettura e metriche di calibrazione CNN, preferiti, timelapse MP4 e confronto split-screen.

---

### 💻 Modalità 2: Ambiente Locale (per Docenti o Sviluppo Offline)

1. **Clona la repository sul tuo computer:**
   ```bash
   git clone https://github.com/EmanueleCiccarelli/RL_school.git
   cd RL_school
   ```

2. **Crea e attiva un ambiente virtuale (consigliato):**
   * **Windows (PowerShell):**
     ```powershell
     python -m venv venv
     .\venv\Scripts\Activate.ps1
     ```
   * **Linux / macOS:**
     ```bash
     python3 -m venv venv
     source venv/bin/activate
     ```

3. **Installa le dipendenze:**
   Puoi installare le dipendenze classiche o installare il pacchetto in modalità sviluppatore editable:
   ```bash
   pip install --upgrade pip
   pip install -r requirements.txt
   # oppure con il nuovo standard pyproject.toml:
   pip install -e .
   ```
   > 💡 **Nota per utenti Windows:** Se `gymnasium[box2d]` segnala la mancanza di SWIG durante la compilazione, è sufficiente installare il compilatore precompilato con:
   > ```bash
   > pip install swig
   > pip install "gymnasium[box2d]"
   > ```

4. **Avvia Jupyter Lab o VS Code:**
   ```bash
   jupyter lab
   # oppure: jupyter notebook
   ```

5. **Apri il notebook dedicato al laboratorio desiderato:**  
   * 🚀 **Per Lunar Lander:** apri `laboratorio_lunar_lander.ipynb` (oppure `play2learn_lunarlander/laboratorio_lunar_lander_locale.ipynb`).
   * 🏎️ **Per Hill Climb Racing:** apri `laboratorio_hill_climb.ipynb` (oppure `play2learn_hillclimb/laboratorio_hill_climb_locale.ipynb`).
   * 🏁 **Per Car Racing (CNN):** apri `laboratorio_car_racing.ipynb` (oppure `play2learn_carracing/laboratorio_car_racing_locale.ipynb`).

---

## 🧭 Struttura del Percorso Didattico

I notebook di **Lunar Lander**, **Hill Climb Racing** e **Car Racing** seguono un percorso pedagogico progressivo e coerente:

| Sezione | 🚀 Modulo 1: Lunar Lander (`LunarLander-v3`) | 🏎️ Modulo 2: Hill Climb Racing (`HillClimbRacing-v0`) | 🏁 Modulo 3: Car Racing (`CarRacing-v3` + CNN) |
| :--- | :--- | :--- | :--- |
| **1. Setup & Import** | Hardware check, config thread, import `play2learn_lunarlander` | Setup Box2D/Pygame headless, import `play2learn_hillclimb` | Guida GPU T4 Colab, `stato_hardware()`, import `play2learn_carracing` |
| **2. Esplorazione** | Stato 8D (coordinate, velocità, angolo, sensori zampette) & 4 azioni | Stato 7D/8D (distanza, quota, velocità, assetto, ruote) & 3 azioni | Vista pista vs immagine RGB `96×96×3` (`27.648` pixel) & 5 azioni |
| **3. Reward / CNN** | Reward algebrica: allunaggio morbido vs crash/timeout | Reward algebrica: avanzamento colline vs ribaltamento/fossi | Building block CNN step-by-step, `MiaRewardCNN`, calibrazione e feature map |
| **4. Addestramento PPO** | Training PPO (300k step), barra live, GIF evolutiva | Training PPO con `HillClimbFeaturesExtractor`, barra live e GIF | Training PPO (`CnnPolicy`) su GPU/CPU con `tile_reward_scale` scalabile |
| **5. Valutazione & Video** | Test su 20 seed fissi, dashboard 2x2, video H.264 Top 3 🟢/🔴 | Test su 20 semi procedurali, video H.264 | Valutazione su circuiti di collaudo, timelapse MP4 e video H.264 |
| **6. Sfide Speciali** | 6 Scenari: vento, gravità variabile, tempesta lunare, motore debole | 5 Tracciati: Campagna, Deserto, Montagna, Colline, Autostrada | 5 Circuiti: Standard, Sprint, Bagnato, Colori Variabili, Gran Premio |
| **7. Report, Preferiti & ZIP** | Cataloghi `successi/`/`preferiti/`, report PDF/HTML/MD, ZIP | Cataloghi `successi/`/`preferiti/`, report PDF/HTML/MD, confronta run, ZIP | Report PDF/HTML/MD (con info CNN), confronta split-screen, cronologia, ZIP |

---

## 🧠 L'Obiettivo Didattico: La Funzione di Reward

Ad ogni step ($0{,}02\text{ secondi}$ di simulazione fisica Box2D), l'agente riceve il vettore di stato normalizzato (`obs`), l'azione eseguita (`action`) e i flag booleani di esito terminale.

### 1. Reward Shaping per Lunar Lander
```python
def custom_reward(obs, action, is_success, is_crashed, is_timeout):
    x, y, vx, vy, angle, vangle, left_leg, right_leg = obs
    reward = 0.0

    # =========================================================================
    # FORMULA DI REWARD PER LUNAR LANDER
    # =========================================================================
    # - Posizione orizzontale: incentivare l'avvicinamento al centro (x = 0.0)
    # - Discesa controllata: frenare la velocità verticale negativa quando vicini al suolo
    # - Assetto angolare: penalizzare inclinazioni eccessive (angle != 0)
    # - Risparmio propellente: penalizzare l'accensione prolungata dei motori
    # - Condizioni terminali:
    if is_success:
        reward += 100.0
    if is_crashed:
        reward -= 100.0

    return float(reward)
```

### 2. Reward Shaping per Hill Climb Racing
```python
def custom_reward(obs, action, is_success, is_crashed, is_timeout):
    dist_x, quota_y, angle, rear_wheel_speed, front_wheel_speed, rear_on, front_on = obs
    reward = 0.0

    # =========================================================================
    # FORMULA DI REWARD PER HILL CLIMB RACING
    # =========================================================================
    # - Avanzamento: premiare la velocità di rotazione in avanti (rear_wheel_speed > 0)
    # - Stabilità: penalizzare angoli di rollio accentuati per evitare il ribaltamento
    # - Trazione: incentivare il contatto costante con il terreno (rear_on / front_on)
    # - Condizioni terminali:
    if is_success:
        reward += 100.0  # Traguardo degli 800m superato con successo
    if is_crashed:
        reward -= 100.0  # Impatto della testa del pilota (cappottamento)

    return float(reward)
```

### 3. Reward Shaping Visivo per Car Racing (CNN)
```python
def custom_reward(obs, action, is_success, is_crashed, is_timeout):
    # obs è un'immagine RGB (96, 96, 3) uint8
    punteggio_visivo = play2learn_carracing.valuta_frame_con_cnn(
        mia_cnn, obs, crop_hud=CROP_HUD
    )
    reward = 1.0 * punteggio_visivo
    if action == 3:    # acceleratore
        reward += 0.05
    elif action == 4:  # freno
        reward -= 0.05
    if is_success:
        reward += 150.0
    elif is_crashed:
        reward -= 100.0
    elif is_timeout:
        reward -= 40.0
    return float(reward)
```
*(In `run_lab(...)` la reward nativa per i nuovi tasselli di pista $+1000/N_{\text{tiles}}$ e la penalità temporale $-0.1$/frame restano esplicite e configurabili con `tile_reward_scale` e `include_original_time_penalty`.)*

---

## 🧪 Suite di Test Unitari

Il progetto include una suite completa di test unitari automatizzati, eseguibili sia tramite il modulo standard Python `unittest` (zero dipendenze esterne richieste), sia tramite `pytest`:

```bash
# Esecuzione con il modulo standard di Python:
python -m unittest discover tests

# Oppure con pytest:
pytest
```

I test verificano:
- Costanti fisiche, 6 configurazioni di missioni speciali e parametri PPO/VecNormalize.
- Flessibilità della signature di `custom_reward` (compatibilità con 1, 2, 5 argomenti o `**kwargs`).
- Calcolo in tempo reale a complessità $O(1)$ della finestra mobile del tracker di reward e telemetria.
- Persistenza e indicizzazione corretta delle cartelle di run e dei preferiti.
- Integrità dei file sorgente del progetto tramite `reset.py --check`.

---

## 🧹 Manutenzione e Reset dell'Ambiente

Per ripulire l'ambiente dalle cartelle di training, azzerare le celle di output dei notebook e ripristinare il laboratorio allo stato iniziale:

```bash
# Verifica non-distruttiva (Dry-run) su ciascun laboratorio:
python -m play2learn_lunarlander.reset --check
python -m play2learn_hillclimb.reset --check
python -m play2learn_carracing.reset --check

# Reset interattivo o forzato (es. Lunar Lander):
python play2learn_lunarlander/reset.py
python play2learn_lunarlander/reset.py --force
```

---

## 📜 Licenza e Crediti

Progetto didattico e scientifico sviluppato per la formazione nelle scuole secondarie di secondo grado e università.  
Repository ufficiale: [https://github.com/EmanueleCiccarelli/RL_school](https://github.com/EmanueleCiccarelli/RL_school)
