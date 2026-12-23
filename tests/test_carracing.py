"""
Test Suite completa e End-to-End per Play2Learn Car Racing (CarRacing-v3 + CNN Reward).
"""

from __future__ import annotations

import ast
import json
import os
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

import gymnasium as gym
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn

import play2learn_carracing
from play2learn_core.favorites import LoadedFavorite
from play2learn_carracing import favorites as cr_favorites
from play2learn_carracing import reset as cr_reset
from play2learn_carracing.agent import CarRacingCnnExtractor, create_ppo_agent
from play2learn_carracing.cnn_reward import (
    BaseRewardCNN,
    _clear_precomputed_cnn_scores,
    allena_reward_cnn,
    conta_parametri_cnn,
    make_cnn_reward_fn,
    preprocess_frame,
    resolve_device,
    stato_hardware,
    valida_reward_cnn,
    valuta_batch_con_cnn,
    valuta_frame_con_cnn,
    visualizza_feature_maps,
)
from play2learn_carracing.config import ENV_ID, MISSIONS
from play2learn_carracing.environment import (
    CarRacingRewardWrapper,
    CarRacingVecRewardWrapper,
    classify_car_racing_outcome,
    make_parallel_envs,
)
from play2learn_carracing.evaluator import evaluate_and_record
from play2learn_carracing.lab import confronta_run, run_lab
from play2learn_carracing.reporting import genera_report_da_timestamp
from play2learn_carracing.storage import comprimi_archivio, create_run_directory, get_default_runs_dir


class TestCarRacing(unittest.TestCase):
    # =========================================================================
    # 1. CONFIGURAZIONE E DIFFERENZE FISICHE TRA LE 5 MISSIONI
    # =========================================================================

    def test_missions_distinct_physics_and_invalid_raises(self):
        expected = {
            "circuito_standard",
            "sprint_veloce",
            "pista_scivolosa",
            "colori_variabili",
            "gran_premio",
        }
        self.assertEqual(set(MISSIONS.keys()), expected)

        # Verifica road_friction effettivamente ridotta su pista_scivolosa
        env_std = CarRacingRewardWrapper(
            gym.make(ENV_ID, continuous=False), mission="circuito_standard", skip_zoom_steps=5
        )
        env_wet = CarRacingRewardWrapper(
            gym.make(ENV_ID, continuous=False), mission="pista_scivolosa", skip_zoom_steps=5
        )
        try:
            env_std.reset(seed=42)
            env_wet.reset(seed=42)
            f_std = float(env_std.env.unwrapped.road[0].road_friction)
            f_wet = float(env_wet.env.unwrapped.road[0].road_friction)
            self.assertAlmostEqual(f_wet, f_std * 0.60, places=4)
        finally:
            env_std.close()
            env_wet.close()

        # Verifica differenza visiva su colori_variabili (domain_randomize=True)
        e_norm = CarRacingRewardWrapper(
            gym.make(ENV_ID, continuous=False, domain_randomize=False),
            mission="circuito_standard",
            skip_zoom_steps=10,
        )
        e_dr = CarRacingRewardWrapper(
            gym.make(ENV_ID, continuous=False, domain_randomize=True),
            mission="colori_variabili",
            skip_zoom_steps=10,
        )
        try:
            o_norm, _ = e_norm.reset(seed=42)
            o_dr, _ = e_dr.reset(seed=42)
            self.assertGreater(float(np.mean(np.abs(o_norm.astype(float) - o_dr.astype(float)))), 10.0)
        finally:
            e_norm.close()
            e_dr.close()

        # Verifica soglia gran_premio = 95%
        self.assertAlmostEqual(MISSIONS["gran_premio"]["lap_complete_percent"], 0.95)

        # Missione sconosciuta deve sollevare ValueError esplicito
        with self.assertRaises(ValueError):
            run_lab(mission="circuito_inesistente", total_timesteps=100, display_in_notebook=False)

    # =========================================================================
    # 2. CLASSIFICATORE ESITO (NO FALSI POSITIVI) E WRAPPER
    # =========================================================================

    def test_classify_outcome_matrix_no_false_positives(self):
        # Successo valido
        self.assertEqual(
            classify_car_racing_outcome(85.0, False, False, False, False, False, False, 80.0),
            (True, False, False, False),
        )
        # Giro completato nativo
        self.assertEqual(
            classify_car_racing_outcome(79.0, True, False, False, False, True, False, 80.0),
            (True, False, False, False),
        )
        # Falso positivo bloccato: fuori pista / crash oltre 80% -> crash, MAI successo!
        self.assertEqual(
            classify_car_racing_outcome(85.0, False, False, True, False, True, False, 80.0),
            (False, True, False, True),
        )
        self.assertEqual(
            classify_car_racing_outcome(90.0, True, True, False, False, True, False, 80.0),
            (False, True, False, True),
        )
        # Timeout / stallo
        self.assertEqual(
            classify_car_racing_outcome(35.0, False, False, False, True, False, True, 80.0),
            (False, False, True, False),
        )
        # Episodio in corso
        self.assertEqual(
            classify_car_racing_outcome(35.0, False, False, False, False, False, False, 80.0),
            (False, False, False, False),
        )

    def test_wrapper_obs_readonly_nan_and_telemetry(self):
        raw = gym.make(ENV_ID, continuous=False)
        try:
            def mutating_rew(obs, act, s, c, t):
                obs[0, 0, 0] = 0
                return 1.0

            w_mut = CarRacingRewardWrapper(raw, reward_fn=mutating_rew, skip_zoom_steps=5, frame_skip=2)
            w_mut.reset(seed=42)
            with self.assertRaises((RuntimeError, ValueError)):
                w_mut.step(3)

            w_nan = CarRacingRewardWrapper(raw, reward_fn=lambda o, a: float("nan"), skip_zoom_steps=5, frame_skip=2)
            w_nan.reset(seed=42)
            with self.assertRaises((RuntimeError, ValueError)):
                w_nan.step(3)

            w_ok = CarRacingRewardWrapper(
                raw,
                reward_fn=lambda o, a: 0.5,
                skip_zoom_steps=5,
                frame_skip=2,
                tile_reward_scale=1.0,
                include_original_time_penalty=True,
            )
            obs, _ = w_ok.reset(seed=42)
            self.assertEqual(obs.shape, (96, 96, 3))
            self.assertEqual(obs.dtype, np.uint8)
            _, rew, _, _, info = w_ok.step(3)
            expected_rew = 0.5 + info["tile_reward_scaled"] + info["time_penalty_reward"]
            self.assertAlmostEqual(rew, expected_rew, places=5)
            self.assertAlmostEqual(info["student_reward"], 0.5, places=5)
            self.assertAlmostEqual(info["time_penalty_reward"], -0.2, places=5)
            self.assertIn("new_tiles", info)
            self.assertIn("track_progress", info)
            self.assertIn("is_crashed", info)

            # Verifica tile_reward_scale=0.0 e include_original_time_penalty=False (modalità Hardcore)
            w_hard = CarRacingRewardWrapper(
                raw,
                reward_fn=lambda o, a: 0.5,
                skip_zoom_steps=5,
                frame_skip=2,
                tile_reward_scale=0.0,
                include_original_time_penalty=False,
            )
            w_hard.reset(seed=42)
            _, rew_h, _, _, info_h = w_hard.step(3)
            self.assertAlmostEqual(info_h["tile_reward_scaled"], 0.0, places=5)
            self.assertAlmostEqual(info_h["time_penalty_reward"], 0.0, places=5)
            self.assertAlmostEqual(rew_h, 0.5, places=5)

            # Verifica scalatura tile_reward_scale=2.0
            w_2x = CarRacingRewardWrapper(
                raw,
                reward_fn=lambda o, a: 0.0,
                skip_zoom_steps=5,
                frame_skip=2,
                tile_reward_scale=2.0,
                include_original_time_penalty=True,
            )
            w_2x.reset(seed=42)
            _, rew_2x, _, _, info_2x = w_2x.step(3)
            self.assertAlmostEqual(info_2x["tile_reward_scaled"], 2.0 * info_2x["tile_reward_raw"], places=5)
            self.assertAlmostEqual(rew_2x, info_2x["tile_reward_scaled"] + info_2x["time_penalty_reward"], places=5)
        finally:
            raw.close()

    def test_gpu_helpers_batch_cnn_and_vec_wrapper(self):
        dev = resolve_device("auto")
        self.assertIn(dev.type, ("cpu", "cuda"))
        hw = stato_hardware("auto", verbose=False)
        self.assertIn("is_cuda", hw)
        self.assertIn("cpu_count", hw)

        cnn = BaseRewardCNN().to(dev)
        rng = np.random.default_rng(7)
        batch = rng.integers(0, 256, size=(3, 96, 96, 3), dtype=np.uint8)
        b_scores = valuta_batch_con_cnn(cnn, batch, crop_hud=True)
        self.assertEqual(b_scores.shape, (3,))
        for i in range(3):
            s_i = valuta_frame_con_cnn(cnn, batch[i], crop_hud=True)
            self.assertAlmostEqual(float(b_scores[i]), s_i, places=5)

        # Verifica CarRacingVecRewardWrapper con 2 ambienti e inferenza batch + cache
        seen_calls = []

        def my_rew(obs, act, succ, crash, tout):
            sc = valuta_frame_con_cnn(cnn, obs, crop_hud=True)
            seen_calls.append((bool(obs.flags.writeable), int(act), sc))
            return 0.25 + sc

        vec = make_parallel_envs(
            num_envs=2,
            mission="circuito_standard",
            reward_fn=my_rew,
            reward_cnn=cnn,
            crop_hud=True,
            frame_skip=2,
            seed=42,
            use_reward_norm=False,
            prefer_subproc=False,
            tile_reward_scale=1.5,
            include_original_time_penalty=True,
        )
        try:
            obs0 = vec.reset()
            self.assertEqual(obs0.shape, (2, 96, 96, 3))
            _obs1, rews, _dones, infos = vec.step(np.array([3, 1]))
            self.assertEqual(rews.shape, (2,))
            self.assertEqual(len(seen_calls), 2)
            # Osservazioni passate alla callback devono essere read-only
            self.assertFalse(seen_calls[0][0])
            self.assertFalse(seen_calls[1][0])
            for i in range(2):
                expected = (
                    infos[i]["tile_reward_scaled"]
                    + infos[i]["time_penalty_reward"]
                    + infos[i]["student_reward"]
                )
                self.assertAlmostEqual(float(rews[i]), float(expected), places=4)
                self.assertAlmostEqual(
                    infos[i]["tile_reward_scaled"], 1.5 * infos[i]["tile_reward_raw"], places=5
                )
        finally:
            _clear_precomputed_cnn_scores()
            vec.close()

        # Verifica gestione terminal_observation in CarRacingVecRewardWrapper
        class _DummyTerminalVec:
            def __init__(self):
                self.num_envs = 2
                self.observation_space = gym.spaces.Box(0, 255, (96, 96, 3), dtype=np.uint8)
                self.action_space = gym.spaces.Discrete(5)
                self.render_mode = None
                self.metadata = {}

            def reset(self):
                return np.zeros((2, 96, 96, 3), dtype=np.uint8)

            def step_async(self, actions):
                self._a = actions

            def step_wait(self):
                obs = np.zeros((2, 96, 96, 3), dtype=np.uint8)  # frame post-reset = 0
                term_frame = np.full((96, 96, 3), 200, dtype=np.uint8)  # frame terminale = 200
                infos = [
                    {"tile_reward_scaled": 10.0, "time_penalty_reward": -0.4, "is_success": True, "terminal_observation": term_frame},
                    {"tile_reward_scaled": 0.0, "time_penalty_reward": -0.4, "is_success": False},
                ]
                return obs, np.zeros((2,), dtype=np.float32), np.array([True, False]), infos

            def close(self):
                pass

        seen_means = []

        def check_term_rew(obs, act, succ, crash, tout):
            seen_means.append((float(obs.mean()), bool(succ)))
            return 1.0

        tw = CarRacingVecRewardWrapper(_DummyTerminalVec(), reward_fn=check_term_rew, reward_cnn=None)
        tw.step_async(np.array([3, 3]))
        _, r_tw, _, _ = tw.step_wait()
        self.assertAlmostEqual(seen_means[0][0], 200.0, places=3)
        self.assertTrue(seen_means[0][1])
        self.assertAlmostEqual(seen_means[1][0], 0.0, places=3)
        self.assertAlmostEqual(float(r_tw[0]), 10.6, places=4)
        self.assertAlmostEqual(float(r_tw[1]), 0.6, places=4)

    # =========================================================================
    # 3. CNN REWARD FUNCTION: Preprocessing, Validazione, Training & Feature Maps
    # =========================================================================

    def test_cnn_reward_pipeline_and_no_figure_leaks(self):
        # preprocess_frame con crop_hud
        dummy_img = np.full((96, 96, 3), 255, dtype=np.uint8)
        t_full = preprocess_frame(dummy_img, crop_hud=False)
        t_crop = preprocess_frame(dummy_img, crop_hud=True)
        self.assertEqual(tuple(t_full.shape), (1, 3, 96, 96))
        self.assertAlmostEqual(float(t_full[:, :, 84:, :].mean().item()), 1.0, places=5)
        self.assertAlmostEqual(float(t_crop[:, :, 84:, :].mean().item()), 0.0, places=5)

        # BaseRewardCNN valida
        cnn = BaseRewardCNN()
        self.assertGreater(conta_parametri_cnn(cnn), 1000)
        valida_reward_cnn(cnn, crop_hud=True)
        score = valuta_frame_con_cnn(cnn, dummy_img, crop_hud=True)
        self.assertGreaterEqual(score, -1.0)
        self.assertLessEqual(score, 1.0)

        # CNN invalida (output shape sbagliata) deve sollevare ValueError didattico
        class BadCNN(nn.Module):
            def __init__(self):
                super().__init__()
                self.fc = nn.Linear(3, 5)
            def forward(self, x):
                return self.fc(x.mean(dim=(2, 3)))

        with self.assertRaises(ValueError):
            valida_reward_cnn(BadCNN())

        # Calibrazione rapida su dataset piccolo + salvataggio plot senza leak pyplot
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            cal = allena_reward_cnn(
                cnn,
                n_samples=32,
                epochs=2,
                batch_size=8,
                seed=42,
                crop_hud=True,
                show_plot=False,
                show_progress=False,
                device="auto",
                save_plot_path=td_p / "cnn_cal.png",
            )
            self.assertEqual(len(cal["train_losses"]), 2)
            self.assertIn("device", cal)
            self.assertTrue((td_p / "cnn_cal.png").exists())
            self.assertEqual(len(plt.get_fignums()), 0)

            fmap_png = visualizza_feature_maps(
                cnn,
                frame=dummy_img,
                max_channels=4,
                crop_hud=True,
                save_path=td_p / "fmaps.png",
            )
            self.assertIsNotNone(fmap_png)
            self.assertTrue(fmap_png.exists())
            self.assertEqual(len(plt.get_fignums()), 0)

            # Helper make_cnn_reward_fn
            r_fn = make_cnn_reward_fn(cnn, crop_hud=True)
            val = r_fn(dummy_img, 3, False, False, False)
            self.assertIsInstance(val, float)

    # =========================================================================
    # 4. END-TO-END: run_lab + PPO CnnPolicy + Report + Preferiti + Confronto + ZIP
    # =========================================================================

    def test_end_to_end_run_lab_report_favorites_duel_and_zip(self):
        with tempfile.TemporaryDirectory() as td:
            custom_runs = Path(td) / "runs"
            with patch.dict(os.environ, {"PLAY2LEARN_CARRACING_RUNS_DIR": str(custom_runs)}):
                self.assertEqual(get_default_runs_dir(), custom_runs.resolve())

                cnn = BaseRewardCNN()
                r_fn = make_cnn_reward_fn(cnn, crop_hud=True)
                fake_cal = {"r2_score": 0.72, "val_mse": 0.08, "val_mae": 0.21, "n_params": conta_parametri_cnn(cnn), "crop_hud": True}

                res = run_lab(
                    reward_fn=r_fn,
                    reward_cnn=cnn,
                    cnn_calibration=fake_cal,
                    mission="circuito_standard",
                    total_timesteps=512,
                    nome_run="cr_smoke_1",
                    crea_gif_evoluzione=True,
                    eval_episodes=1,
                    max_eval_steps=12,
                    display_in_notebook=False,
                    seed=42,
                )
                run_dir = Path(res["run_dir"])
                self.assertTrue((run_dir / "best_model.zip").exists())
                self.assertTrue((run_dir / "reward_cnn_weights.pt").exists())
                self.assertTrue((run_dir / "report_esperimento.md").exists())
                self.assertTrue((run_dir / "report_esperimento.html").exists())
                self.assertTrue((run_dir / "scheda_esperimento.pdf").exists())
                self.assertIn("R² = 0.720", (run_dir / "report_esperimento.md").read_text(encoding="utf-8"))

                # Preferiti round-trip con LoadedFavorite
                fav_entry = res.salva_preferito("CR_Fav", note="Test E2E")
                fav = cr_favorites.carica_preferito(fav_entry["id"])
                self.assertIsInstance(fav, LoadedFavorite)
                m_loaded, meta_loaded = fav
                self.assertIsNotNone(m_loaded)
                self.assertEqual(meta_loaded["mission"]["key"], "circuito_standard")

                # Report Avanzata su timestamp 'latest'
                rep_adv = genera_report_da_timestamp(timestamp="latest", tipo="Avanzata", n_extra_episodes=1, max_video_successes=1, max_video_failures=1)
                self.assertTrue(rep_adv["pdf"].exists())

                # Confronto con grafico + split-screen MP4 reale
                cmp_res = confronta_run(
                    [res, fav],
                    output_image_path=custom_runs / "cmp_cr.png",
                    esegui_sfida_video=True,
                    n_episodi_sfida=1,
                    video_seeds=[42],
                )
                self.assertTrue((custom_runs / "cmp_cr.png").exists())
                self.assertEqual(len(cmp_res["head_to_head"]["video_paths"]), 1)
                self.assertTrue(Path(cmp_res["head_to_head"]["video_paths"][0]).exists())

                # Compressione ZIP dentro runs/ senza ricorsione
                zip_path = comprimi_archivio(source_dir=custom_runs, nome_zip=str(custom_runs / "cr_backup.zip"), scarica_su_colab=False)
                self.assertTrue(zip_path.exists())
                self.assertTrue(zipfile.is_zipfile(zip_path))

                # evaluate_and_record su max_steps=5 preserva telemetria non nulla e su eval_seeds=[] non crasha
                empty_res = evaluate_and_record(model=None, eval_seeds=[])
                self.assertEqual(empty_res["total_episodes"], 0)

    def test_reset_check_and_both_notebooks_valid(self):
        repo_root = Path(__file__).resolve().parent.parent
        self.assertTrue(cr_reset.verifica_integrita_progetto(repo_root))
        self.assertTrue((repo_root / "play2learn_carracing" / "assets" / "colab_gpu_guide.png").exists())

        for rel in ("laboratorio_car_racing.ipynb", "play2learn_carracing/laboratorio_car_racing_locale.ipynb"):
            nb_path = repo_root / rel
            self.assertTrue(nb_path.exists(), f"Notebook mancante: {rel}")
            nb = json.loads(nb_path.read_text(encoding="utf-8"))
            self.assertEqual(nb["nbformat"], 4)
            full_text = "\n".join("".join(c.get("source", [])) for c in nb["cells"])
            self.assertIn("Building Block 1", full_text)
            self.assertIn("Building Block 2", full_text)
            self.assertIn("Building Block 3", full_text)
            self.assertIn("MiaRewardCNN", full_text)
            self.assertIn("allena_reward_cnn", full_text)
            self.assertIn("visualizza_feature_maps", full_text)
            self.assertIn("tile_reward_scale", full_text)
            self.assertIn("include_original_time_penalty", full_text)
            self.assertIn("stato_hardware", full_text)
            self.assertNotIn("GPI", full_text)
            if rel == "laboratorio_car_racing.ipynb":
                self.assertIn("data:image/png;base64,", full_text)
                self.assertIn("T4 GPU", full_text)

            for idx, cell in enumerate(nb["cells"]):
                if cell["cell_type"] != "code":
                    continue
                src = "".join(cell.get("source", []))
                clean_lines = [
                    (l[:len(l) - len(l.lstrip())] + "pass") if l.lstrip().startswith(("!", "%")) else l
                    for l in src.splitlines()
                ]
                ast.parse("\n".join(clean_lines), filename=f"{rel}:cell_{idx}")

    # =========================================================================
    # 5. REGRESSION TESTS POST-AUDIT
    # =========================================================================

    def test_create_ppo_agent_rollout_divisibility_and_small_timesteps(self):
        from stable_baselines3.common.vec_env import DummyVecEnv

        def _make_dummy_env():
            class _TinyImgEnv(gym.Env):
                def __init__(self):
                    super().__init__()
                    self.observation_space = gym.spaces.Box(0, 255, (96, 96, 3), dtype=np.uint8)
                    self.action_space = gym.spaces.Discrete(5)

                def reset(self, *, seed=None, options=None):
                    return np.zeros((96, 96, 3), dtype=np.uint8), {}

                def step(self, action):
                    return np.zeros((96, 96, 3), dtype=np.uint8), 0.0, True, False, {}

            return _TinyImgEnv()

        devices = ["cpu"]
        if torch.cuda.is_available():
            devices.append("cuda")

        for dev in devices:
            for n_envs in (1, 2, 3, 4, 5):
                venv = DummyVecEnv([_make_dummy_env for _ in range(n_envs)])
                try:
                    agent = create_ppo_agent(venv, total_timesteps=256, seed=42, device=dev)
                    rollout_size = int(agent.n_steps) * int(agent.n_envs)
                    self.assertEqual(
                        rollout_size % int(agent.batch_size),
                        0,
                        f"Rollout non divisibile su device={dev}, n_envs={n_envs}: "
                        f"{agent.n_steps}*{agent.n_envs}={rollout_size}, batch_size={agent.batch_size}",
                    )
                    self.assertGreaterEqual(int(agent.batch_size), 16)
                finally:
                    venv.close()

    def test_vec_wrapper_didactic_validation_errors(self):
        class _DummyVec:
            def __init__(self):
                self.num_envs = 1
                self.observation_space = gym.spaces.Box(0, 255, (96, 96, 3), dtype=np.uint8)
                self.action_space = gym.spaces.Discrete(5)
                self.render_mode = None
                self.metadata = {}

            def reset(self):
                return np.zeros((1, 96, 96, 3), dtype=np.uint8)

            def step_async(self, actions):
                pass

            def step_wait(self):
                return (
                    np.zeros((1, 96, 96, 3), dtype=np.uint8),
                    np.zeros((1,), dtype=np.float32),
                    np.array([False]),
                    [{"tile_reward_scaled": 0.0, "time_penalty_reward": 0.0}],
                )

            def close(self):
                pass

        for bad_fn in (
            lambda obs, a: torch.tensor([1.0, 2.0]),
            lambda obs, a: np.array([1.0, 2.0], dtype=np.float32),
            lambda obs, a: None,
            lambda obs, a: float("nan"),
        ):
            tw = CarRacingVecRewardWrapper(_DummyVec(), reward_fn=bad_fn, reward_cnn=None)
            tw.step_async(np.array([3]))
            with self.assertRaises(RuntimeError) as ctx:
                tw.step_wait()
            self.assertIn("[Play2Learn Error]", str(ctx.exception))

    def test_allena_reward_cnn_batchnorm_remainder_one_and_2d_targets(self):
        class BatchNormCNN(nn.Module):
            def __init__(self):
                super().__init__()
                self.net = nn.Sequential(
                    nn.Conv2d(3, 8, kernel_size=3, stride=2, padding=1),
                    nn.BatchNorm2d(8),
                    nn.ReLU(),
                    nn.AdaptiveAvgPool2d((2, 2)),
                    nn.Flatten(),
                    nn.Linear(8 * 4, 1),
                    nn.Tanh(),
                )

            def forward(self, x):
                return self.net(x)

        rng = np.random.default_rng(123)
        X = rng.integers(0, 256, size=(12, 96, 96, 3), dtype=np.uint8)
        # 12 * 0.8 = 9 training samples -> con batch_size=8 resta un batch finale da 1 elemento!
        y_2d = rng.uniform(-1.0, 1.0, size=(12, 1)).astype(np.float32)

        cnn = BatchNormCNN()
        res = allena_reward_cnn(
            cnn,
            dataset=(X, y_2d),
            epochs=2,
            batch_size=8,
            show_plot=False,
            show_progress=False,
            device="cpu",
        )
        self.assertEqual(len(res["train_losses"]), 2)
        self.assertTrue(np.isfinite(res["val_mse"]))

    def test_visualizza_feature_maps_tensor_and_chw_input(self):
        cnn = BaseRewardCNN()
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            t_chw = torch.rand((3, 96, 96), dtype=torch.float32)
            t_hwc = torch.rand((96, 96, 3), dtype=torch.float32)
            p1 = visualizza_feature_maps(cnn, frame=t_chw, max_channels=4, save_path=td_p / "chw.png")
            p2 = visualizza_feature_maps(cnn, frame=t_hwc, max_channels=4, save_path=td_p / "hwc.png")
            self.assertTrue(p1 is not None and p1.exists())
            self.assertTrue(p2 is not None and p2.exists())
            self.assertEqual(len(plt.get_fignums()), 0)

    def test_run_lab_auto_reward_fn_from_cnn_and_invalid_cnn_rejected(self):
        class BadCNN(nn.Module):
            def __init__(self):
                super().__init__()
                self.fc = nn.Linear(3, 5)

            def forward(self, x):
                return self.fc(x.mean(dim=(2, 3)))

        with self.assertRaises(ValueError):
            run_lab(reward_fn=None, reward_cnn=BadCNN(), total_timesteps=64, display_in_notebook=False)

        cnn = BaseRewardCNN()
        vec = make_parallel_envs(
            num_envs=1,
            mission="circuito_standard",
            reward_fn=None,
            reward_cnn=cnn,
            crop_hud=True,
            frame_skip=2,
            seed=42,
            use_reward_norm=False,
            prefer_subproc=False,
        )
        try:
            # VecMonitor wraps CarRacingVecRewardWrapper
            self.assertIsInstance(vec.venv, CarRacingVecRewardWrapper)
            vec.reset()
            _, rews, _, infos = vec.step(np.array([3]))
            self.assertEqual(rews.shape, (1,))
            self.assertIn("student_reward", infos[0])
        finally:
            _clear_precomputed_cnn_scores()
            vec.close()

    def test_favorites_preserves_max_progress_and_sanitized_run_dir(self):
        with tempfile.TemporaryDirectory() as td:
            custom_runs = Path(td) / "runs"
            with patch.dict(os.environ, {"PLAY2LEARN_CARRACING_RUNS_DIR": str(custom_runs)}):
                rd = create_run_directory(prefix="Test 1: CNN / v2*")
                self.assertTrue(rd.exists())
                self.assertEqual(rd.parent, custom_runs.resolve())
                (rd / "run_metadata.json").write_text(
                    json.dumps({
                        "timestamp": "2026-12-23 12:00:00",
                        "mission": {"key": "circuito_standard", "title": "Circuito Asfalto Standard"},
                        "eval_metrics": {"success_rate": 80.0, "mean_progress": 72.5, "max_progress": 91.2},
                    }),
                    encoding="utf-8",
                )
                entry = cr_favorites.salva_nei_preferiti(rd, nome="FavProg")
                self.assertAlmostEqual(entry["max_progress"], 91.2, places=3)
                self.assertAlmostEqual(entry["mean_progress"], 72.5, places=3)
                loaded = cr_favorites.carica_preferito(entry["id"])
                self.assertIsNotNone(loaded)
                self.assertAlmostEqual(loaded.entry["max_progress"], 91.2, places=3)

    def test_report_da_timestamp_ignores_non_run_files_and_separates_timelapse(self):
        with tempfile.TemporaryDirectory() as td:
            custom_runs = Path(td) / "runs"
            custom_runs.mkdir(parents=True, exist_ok=True)
            # File non-run con nome matching la query
            (custom_runs / "foo_bar.png").write_bytes(b"not_a_run")
            run_dir = custom_runs / "foo_run_20261223_120000"
            run_dir.mkdir(parents=True, exist_ok=True)
            (run_dir / "run_metadata.json").write_text(
                json.dumps({
                    "timestamp": "2026-12-23 12:00:00",
                    "mission": {"key": "circuito_standard", "title": "Circuito Asfalto Standard"},
                    "total_timesteps": 1000,
                    "eval_metrics": {"success_rate": 50.0, "mean_progress": 40.0, "max_progress": 60.0},
                }),
                encoding="utf-8",
            )
            (run_dir / "evoluzione_apprendimento.mp4").write_bytes(b"fake_tl")
            (run_dir / "episodio_01_fallimento_seed_42.mp4").write_bytes(b"fake_ep")
            (run_dir / "confronto_corsa_seed42.mp4").write_bytes(b"fake_cmp")

            captured_kwargs = {}

            def _fake_display(**kw):
                captured_kwargs.update(kw)

            with patch("play2learn_carracing.reporting.display_notebook_summary", side_effect=_fake_display):
                rep = genera_report_da_timestamp(timestamp="foo", tipo="Base", base_dir=custom_runs)
            self.assertEqual(rep["run_dir"], run_dir)
            self.assertEqual([p.name for p in rep["videos"]], ["episodio_01_fallimento_seed_42.mp4"])
            self.assertEqual(captured_kwargs["gif_path"], run_dir / "evoluzione_apprendimento.mp4")
            self.assertEqual([p.name for p in captured_kwargs["videos"]], ["episodio_01_fallimento_seed_42.mp4"])


if __name__ == "__main__":
    unittest.main()
