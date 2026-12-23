"""
Test di regressione e verifica ad-hoc dell'audit completo su Play2Learn
(Lunar Lander, Hill Climb Racing e moduli Core).
"""

from __future__ import annotations

import inspect
import json
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import gymnasium as gym
import matplotlib.pyplot as plt
import numpy as np

import play2learn_hillclimb
import play2learn_lunarlander
from play2learn_core.favorites import LoadedFavorite
from play2learn_core.storage import find_run_by_timestamp as core_find_run
from play2learn_hillclimb import favorites as hc_favorites
from play2learn_hillclimb import reset as hc_reset
from play2learn_hillclimb.config import ENV_ID as HC_ENV_ID, MISSIONS as HC_MISSIONS
from play2learn_hillclimb.environment import (
    HillClimbRewardWrapper,
    classify_hill_climb_outcome,
)
from play2learn_hillclimb.evaluator import evaluate_and_record as hc_evaluate_and_record
from play2learn_hillclimb.lab import confronta_run as hc_confronta_run
from play2learn_hillclimb.storage import (
    create_run_directory as hc_create_run_dir,
    get_default_runs_dir as hc_get_default_runs_dir,
    save_run_metadata as hc_save_metadata,
)
from play2learn_hillclimb.visualizer import plot_comparison as hc_plot_comparison
from play2learn_lunarlander import favorites as ll_favorites
from play2learn_lunarlander.config import ENV_ID as LL_ENV_ID, MISSIONS as LL_MISSIONS
from play2learn_lunarlander.environment import (
    CustomRewardWrapper,
    classify_lunar_lander_outcome,
)
from play2learn_lunarlander.evaluator import evaluate_and_record as ll_evaluate_and_record
from play2learn_lunarlander.lab import run_lab as ll_run_lab
from play2learn_lunarlander.reporting import (
    confronta_run as ll_confronta_run,
    genera_pdf_report as ll_genera_pdf_report,
    genera_report_esperimento as ll_genera_report_esperimento,
)
from play2learn_lunarlander.storage import save_run_metadata as ll_save_metadata
from play2learn_lunarlander.visualizer import display_notebook_summary as ll_display_summary


class TestAuditRegressions(unittest.TestCase):
    # =========================================================================
    # 1. LUNAR LANDER: Scenari alternativi, validazione e determinismo vento
    # =========================================================================

    def test_lunarlander_alternative_scenarios_have_real_physics_differences(self):
        expected_keys = {
            "luna_standard",
            "eco_lander",
            "speedrun",
            "tempesta_solare",
            "pianeta_pesante",
            "marte_leggero",
        }
        self.assertEqual(set(LL_MISSIONS.keys()), expected_keys)

        actions = [2, 0, 1, 2, 3, 0, 2, 2, 0, 1] * 8
        trajs: dict[str, np.ndarray] = {}
        for m_key in ("luna_standard", "tempesta_solare", "pianeta_pesante", "marte_leggero"):
            kw = LL_MISSIONS[m_key]["env_kwargs"]
            env = gym.make(LL_ENV_ID, **kw)
            try:
                uw = env.unwrapped
                self.assertAlmostEqual(uw.gravity, kw["gravity"], places=5)
                self.assertEqual(bool(uw.enable_wind), bool(kw["enable_wind"]))
                self.assertAlmostEqual(uw.wind_power, kw["wind_power"], places=5)
                self.assertAlmostEqual(uw.turbulence_power, kw["turbulence_power"], places=5)

                obs, _ = env.reset(seed=42)
                frames = [obs.copy()]
                for a in actions:
                    obs, _, term, trunc, _ = env.step(a)
                    frames.append(obs.copy())
                    if term or trunc:
                        break
                trajs[m_key] = np.asarray(frames, dtype=np.float32)
            finally:
                env.close()

        base = trajs["luna_standard"]
        for alt in ("tempesta_solare", "pianeta_pesante", "marte_leggero"):
            n = min(len(base), len(trajs[alt]))
            max_diff = float(np.max(np.abs(trajs[alt][:n] - base[:n])))
            self.assertGreater(
                max_diff,
                0.2,
                f"Lo scenario '{alt}' non diverge abbastanza da 'luna_standard' (max_diff={max_diff})",
            )

    def test_lunarlander_wind_replay_determinism(self):
        kw = LL_MISSIONS["tempesta_solare"]["env_kwargs"]
        env_sweep = CustomRewardWrapper(
            gym.make(LL_ENV_ID, render_mode=None, disable_env_checker=True, **kw),
            lambda o, a, s, c, t: 0.0,
        )
        env_render = gym.make(LL_ENV_ID, render_mode="rgb_array", disable_env_checker=True, **kw)
        try:
            o1, _ = env_sweep.reset(seed=100)
            o2, _ = env_render.reset(seed=100)
            self.assertTrue(np.allclose(o1, o2, atol=1e-6))
            for a in ([2, 1, 0, 3, 2] * 8):
                o1, _, t1, tr1, _ = env_sweep.step(a)
                o2, _, t2, tr2, _ = env_render.step(a)
                self.assertTrue(np.allclose(o1, o2, atol=1e-6))
                self.assertEqual((t1, tr1), (t2, tr2))
                if t1 or tr1:
                    break
        finally:
            env_sweep.close()
            env_render.close()

    def test_invalid_mission_and_gravity_validation(self):
        with self.assertRaises(ValueError):
            ll_run_lab(reward_fn=lambda o: 0.0, mission="missione_inesistente", total_timesteps=100, display_in_notebook=False)
        with self.assertRaises(ValueError):
            ll_run_lab(reward_fn=lambda o: 0.0, mission="luna_standard", gravity=-12.0, total_timesteps=100, display_in_notebook=False)
        with self.assertRaises(ValueError):
            ll_run_lab(reward_fn=lambda o: 0.0, mission="luna_standard", gravity=5.0, total_timesteps=100, display_in_notebook=False)
        with self.assertRaises(ValueError):
            play2learn_hillclimb.run_lab(reward_fn=lambda o: 0.0, mission="pianeta_fantasma", total_timesteps=100, display_in_notebook=False)

    # =========================================================================
    # 2. CLASSIFICATORI ESITO: Matrice falsi positivi / falsi negativi
    # =========================================================================

    def test_lunarlander_outcome_matrix_no_false_positives(self):
        sleeping = SimpleNamespace(game_over=False, lander=SimpleNamespace(awake=False))
        awake = SimpleNamespace(game_over=False, lander=SimpleNamespace(awake=True))
        crashed_uw = SimpleNamespace(game_over=True, lander=SimpleNamespace(awake=False))

        # 1. Vero allunaggio morbido
        obs_ok = np.array([0.05, 0.02, 0.01, -0.02, 0.02, 0.0, 1.0, 1.0], dtype=np.float32)
        self.assertEqual(
            classify_lunar_lander_outcome(obs_ok, 100.0, True, False, sleeping),
            (True, False, False, False),
        )
        # 2. Falso positivo bloccato: awake=False ma original_reward=-100
        self.assertEqual(
            classify_lunar_lander_outcome(obs_ok, -100.0, True, False, sleeping),
            (False, True, False, False),
        )
        # 3. Falso positivo bloccato: awake=False ma velocità residua eccessiva
        obs_fast = np.array([0.05, 0.02, 0.01, -0.60, 0.02, 0.0, 1.0, 1.0], dtype=np.float32)
        self.assertEqual(
            classify_lunar_lander_outcome(obs_fast, 100.0, True, False, sleeping),
            (False, True, False, False),
        )
        # 4. Atterraggio fuori piazzola (|x| = 0.25) anche con sleep e +100
        obs_off = np.array([0.25, 0.02, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0], dtype=np.float32)
        self.assertEqual(
            classify_lunar_lander_outcome(obs_off, 100.0, True, False, sleeping),
            (False, True, False, True),
        )
        # 5. Inclinato eccessivamente (|angle| = 0.35)
        obs_tilt = np.array([0.0, 0.02, 0.0, 0.0, 0.35, 0.0, 1.0, 1.0], dtype=np.float32)
        self.assertEqual(
            classify_lunar_lander_outcome(obs_tilt, 100.0, True, False, sleeping),
            (False, True, False, False),
        )
        # 6. Una sola zampa a terra
        obs_1leg = np.array([0.0, 0.02, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0], dtype=np.float32)
        self.assertEqual(
            classify_lunar_lander_outcome(obs_1leg, 100.0, True, False, awake),
            (False, True, False, False),
        )
        # 7. Fuori schermo (|x| >= 1.0) e game_over
        obs_oob = np.array([1.05, 0.2, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)
        self.assertEqual(
            classify_lunar_lander_outcome(obs_oob, -100.0, True, False, crashed_uw),
            (False, True, False, True),
        )
        # 8. Timeout puro (truncated=True, terminated=False)
        self.assertEqual(
            classify_lunar_lander_outcome(obs_ok, 0.0, False, True, awake),
            (False, False, True, False),
        )
        # 9. Simultaneo terminated=True, truncated=True con atterraggio valido
        self.assertEqual(
            classify_lunar_lander_outcome(obs_ok, 100.0, True, True, sleeping),
            (True, False, False, False),
        )

    def test_hillclimb_dead_past_goal_is_crash_and_timeout_keeps_telemetry(self):
        # Falso positivo bloccato: pilota morto oltre 800m -> crash, MAI successo!
        obs_dead_past_800 = np.array([815.0, 10.0, 2.8, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)
        dead_uw = SimpleNamespace(agent=SimpleNamespace(dead=True, car=SimpleNamespace(dead=True)))
        succ, crash, tout, flipped = classify_hill_climb_outcome(
            obs=obs_dead_past_800,
            original_reward=-100.0,
            terminated=True,
            truncated=False,
            unwrapped=dead_uw,
            target_distance=800.0,
        )
        self.assertFalse(succ)
        self.assertTrue(crash)
        self.assertFalse(tout)
        self.assertTrue(flipped)

        # Wrapper frame_skip=3 interrompe subito al superamento del target da vivo
        raw = gym.make(HC_ENV_ID, render_mode=None)
        wrapped = HillClimbRewardWrapper(raw, reward_fn=None, target_distance=5.0, frame_skip=3)
        try:
            wrapped.reset(seed=42)
            _, _, term, _, info = wrapped.step(1)
            self.assertTrue(term)
            self.assertTrue(info["is_success"])
            self.assertFalse(info["is_crashed"])
            self.assertIn("telemetry", info)
        finally:
            wrapped.close()

        # evaluate_and_record con max_steps=5 senza term/trunc deve preservare max_distance e max_speed
        res = hc_evaluate_and_record(
            model=None,
            mission="campagna_standard",
            eval_seeds=[42],
            max_steps=5,
            frame_skip=3,
            max_video_successes=0,
            max_video_failures=0,
        )
        self.assertEqual(res["total_episodes"], 1)
        self.assertGreater(res["mean_distance"], 0.0)
        self.assertGreater(res["mean_speed"], 0.0)
        self.assertEqual(res["timeout_rate"], 100.0)
        self.assertFalse(res["history"][0]["is_success"])

    # =========================================================================
    # 3. LUNAR LANDER: Video FPS, PDF fallback 0 successi, display vuoto, LoadedFavorite
    # =========================================================================

    def test_lunarlander_evaluator_fps_matches_stride_and_pdf_zero_success(self):
        src = inspect.getsource(ll_evaluate_and_record)
        self.assertIn("fps=25", src)
        self.assertIn("render_stride=2", src)

        # Test fallback Matplotlib PDF (senza fpdf2) con 0 successi -> "N/A (0 successi)"
        with tempfile.TemporaryDirectory() as td:
            pdf_out = Path(td) / "fallback.pdf"
            meta = {
                "mission": {"title": "Test", "env_kwargs": {"gravity": -10.0, "enable_wind": False}},
                "eval_metrics": {
                    "eval_success_rate": 0.0,
                    "eval_successes": 0,
                    "eval_crashes": 20,
                    "eval_timeouts": 0,
                    "mean_fuel_success": 0.0,
                    "mean_fuel_failure": 50.0,
                    "mean_length": 100.0,
                },
                "reward_source_code": "def custom_reward(obs): return 0.0",
            }
            with patch("play2learn_lunarlander.reporting._genera_pdf_fast_fpdf2", return_value=None):
                out = ll_genera_pdf_report(pdf_out, meta)
            self.assertTrue(out.exists())
            self.assertGreater(out.stat().st_size, 1000)

        # Verifica che display_notebook_summary con videos=[] non emetta il banner di vittoria
        captured_html: list[str] = []

        class _FakeHTML:
            def __init__(self, s):
                self.s = s

        def _fake_display(obj):
            if hasattr(obj, "s"):
                captured_html.append(obj.s)

        import types, sys
        fake_ipd = types.SimpleNamespace(Image=lambda **kw: kw, HTML=_FakeHTML, display=_fake_display)
        with patch.dict(sys.modules, {"IPython.display": fake_ipd}):
            ll_display_summary(plot_path="", videos=[])
        self.assertEqual(captured_html, [])

    def test_lunarlander_loaded_favorite_roundtrip_and_reporting(self):
        from stable_baselines3 import PPO

        with tempfile.TemporaryDirectory() as td:
            runs_dir = Path(td) / "runs"
            run_dir = runs_dir / "run_20261201_120000_favtest"
            run_dir.mkdir(parents=True, exist_ok=True)
            (run_dir / "videos").mkdir(exist_ok=True)

            env = gym.make(LL_ENV_ID)
            try:
                model = PPO("MlpPolicy", env, n_steps=16, batch_size=16, n_epochs=1, verbose=0)
                model.save(str(run_dir / "best_model.zip"))
            finally:
                env.close()

            ll_save_metadata(
                run_dir=run_dir,
                mission="luna_standard",
                mission_cfg=LL_MISSIONS["luna_standard"],
                env_kwargs=LL_MISSIONS["luna_standard"]["env_kwargs"],
                total_timesteps=1000,
                elapsed_seconds=1.0,
                reward_fn=lambda o: 0.0,
                eval_stats={"eval_success_rate": 50.0, "eval_successes": 1, "eval_crashes": 1, "total_evaluated_episodes": 2, "mean_fuel": 40.0, "mean_fuel_success": 40.0, "mean_fuel_failure": 30.0, "mean_length": 150.0},
                diagnostics={"status": "test", "title": "t", "suggestion": "s"},
                tag="favtest",
            )

            with patch.dict(os.environ, {"PLAY2LEARN_LUNARLANDER_RUNS_DIR": str(runs_dir)}):
                entry = ll_favorites.salva_nei_preferiti(run_dir, nome_personalizzato="LL_Fav_1", note="Test")
                fav = ll_favorites.carica_preferito(entry["id"])
                self.assertIsInstance(fav, LoadedFavorite)
                self.assertIsInstance(fav, play2learn_lunarlander.LoadedFavorite)
                m, meta = fav
                self.assertIsNotNone(m)
                self.assertIs(fav[0], m)
                self.assertEqual(fav[1], meta)
                self.assertEqual(fav.dir_path, Path(entry["dir_path"]))
                self.assertEqual(fav.get("missing_key", "fallback"), "fallback")

                # Deve funzionare direttamente sia con genera_report_esperimento che con confronta_run
                rep = ll_genera_report_esperimento(fav, output_dir=Path(td) / "rep_out")
                self.assertTrue(rep["pdf_path"].exists())

                cmp_out = ll_confronta_run([fav], output_image_path=Path(td) / "cmp.png")
                self.assertEqual(len(cmp_out["runs"]), 1)
                self.assertTrue((Path(td) / "cmp.png").exists())

    # =========================================================================
    # 4. CORE & HILL CLIMB: Chronological latest, unified runs/, split-screen MP4, notebook builder
    # =========================================================================

    def test_chronological_latest_and_archive_lookup(self):
        with tempfile.TemporaryDirectory() as td:
            runs_dir = Path(td) / "runs"
            older = runs_dir / "v_montagna_20261130_184935"
            newer = runs_dir / "v_colline_20261130_185120"
            archived = runs_dir / "successi" / "v_archiviata_20261130_180000"
            for d, ts in ((older, "2026-11-30T18:49:35"), (newer, "2026-11-30T18:51:20"), (archived, "2026-11-30T18:00:00")):
                d.mkdir(parents=True, exist_ok=True)
                (d / "run_metadata.json").write_text(json.dumps({"timestamp": ts}), encoding="utf-8")

            # Anche con nomi che alfabeticamente darebbero ordine inverso ('v_montagna' > 'v_colline')
            self.assertEqual(core_find_run("latest", runs_dir), newer)
            self.assertEqual(core_find_run("previous", runs_dir), older)
            # Ricerca dentro successi/
            self.assertEqual(core_find_run("v_archiviata", runs_dir), archived)

    def test_hillclimb_env_override_runs_dir_and_favorites(self):
        with tempfile.TemporaryDirectory() as td:
            custom_runs = Path(td) / "hc_custom_runs"
            with patch.dict(os.environ, {"PLAY2LEARN_HILLCLIMB_RUNS_DIR": str(custom_runs)}):
                self.assertEqual(hc_get_default_runs_dir(), custom_runs.resolve())
                rd = hc_create_run_dir(prefix="test_env")
                self.assertEqual(rd.parent, custom_runs.resolve())
                hc_save_metadata(rd, {"mission": "campagna_standard", "eval_metrics": {"success_rate": 90.0}})
                entry = hc_favorites.salva_nei_preferiti(rd, nome="EnvFav")
                fav_dir = custom_runs.resolve() / "favorites" / entry["dir_name"]
                self.assertTrue(fav_dir.exists())

    def test_hillclimb_reset_recreates_successi_dir(self):
        with tempfile.TemporaryDirectory() as td:
            rdir = Path(td) / "runs"
            rdir.mkdir()
            (rdir / "stale.txt").write_text("x", encoding="utf-8")
            hc_reset.pulisci_runs(rdir)
            self.assertFalse((rdir / "stale.txt").exists())
            self.assertTrue((rdir / "favorites" / "index.json").exists())
            self.assertTrue((rdir / "successi" / "index.json").exists())

    def test_hillclimb_plot_comparison_duplicate_names_and_splitscreen_mp4(self):
        from stable_baselines3 import PPO
        from play2learn_hillclimb.environment import make_parallel_envs

        with tempfile.TemporaryDirectory() as td:
            out_dir = Path(td) / "hc_cmp"
            out_dir.mkdir(parents=True, exist_ok=True)
            run_a = out_dir / "run_a_20261201_100000"
            run_b = out_dir / "run_b_20261201_100500"
            run_a.mkdir()
            run_b.mkdir()

            vec = make_parallel_envs(num_envs=1, mission="campagna_standard", use_reward_norm=False)
            try:
                model = PPO("MlpPolicy", vec, n_steps=16, batch_size=16, n_epochs=1, verbose=0)
                model.save(str(run_a / "best_model.zip"))
                model.save(str(run_b / "best_model.zip"))
            finally:
                vec.close()

            meta_common = {
                "timestamp": "2026-12-01 10:00:00",
                "mission": {"key": "campagna_standard", "title": "Campagna Standard"},
                "nome_run": "StessoNome",
                "eval_metrics": {"success_rate": 50.0, "mean_distance": 300.0, "max_distance": 400.0, "mean_speed": 15.0, "mean_airtime_pct": 10.0},
            }
            hc_save_metadata(run_a, {**meta_common, "dir_path": str(run_a)})
            hc_save_metadata(run_b, {**meta_common, "dir_path": str(run_b), "mission": {"key": "autostrada_veloce", "title": "Autostrada Veloce"}})

            # Verifica plot_comparison con nomi duplicati senza collisione su asse X
            cmp_png = out_dir / "cmp_dup.png"
            saved_png = hc_plot_comparison([meta_common, meta_common], save_path=cmp_png)
            self.assertTrue(saved_png.exists())
            self.assertEqual(len(plt.get_fignums()), 0)

            # Verifica sfida testa a testa + split-screen MP4 reale
            res = hc_confronta_run(
                [run_a, run_b],
                output_image_path=out_dir / "cmp.png",
                esegui_sfida_video=True,
                n_episodi_sfida=2,
                video_seeds=[42],
            )
            self.assertIn("head_to_head", res)
            h2h = res["head_to_head"]
            self.assertEqual(h2h["n_episodes"], 2)
            self.assertEqual(len(h2h["video_paths"]), 1)
            mp4 = Path(h2h["video_paths"][0])
            self.assertTrue(mp4.exists())
            self.assertGreater(mp4.stat().st_size, 1000)

    def test_build_hillclimb_notebook_uses_7d_obs(self):
        script_path = Path(__file__).resolve().parent.parent / "scripts" / "build_hillclimb_notebook.py"
        txt = script_path.read_text(encoding="utf-8")
        self.assertIn("vettore 7D", txt)
        self.assertNotIn("vettore 8D", txt)
        self.assertNotIn("obs[7]", txt)
        self.assertIn('timestamp_run = "latest"', txt)

    def test_core_tracker_calls_extract_metric_and_preserves_30000_freq(self):
        from play2learn_core.agent import BaseRewardTrackerCallback

        class _CustomMetricCallback(BaseRewardTrackerCallback):
            def _extract_metric_from_info(self, info):
                return float(info.get("custom_progress", 0.0))

        cb = _CustomMetricCallback(total_timesteps=50_000, show_progress=False, milestone_freq=30_000, window_size=5)
        self.assertEqual(cb.milestone_freq, 30_000)

        cb.locals = {
            "infos": [
                {"episode": {"r": 10.0, "l": 50}, "is_success": False, "custom_progress": 42.5},
                {"episode": {"r": 20.0, "l": 60}, "is_success": True, "custom_progress": 87.5},
            ]
        }
        cb._on_step()
        self.assertAlmostEqual(cb.current_moving_secondary, 65.0, places=4)

        cb_default = BaseRewardTrackerCallback(total_timesteps=100_000, show_progress=False)
        self.assertEqual(cb_default.milestone_freq, 20_000)

    def test_serialize_eval_metrics_numpy_scalars(self):
        from play2learn_core.reporting import serialize_eval_metrics

        raw = {
            "f32": np.float32(1.5),
            "i64": np.int64(7),
            "b": np.bool_(True),
            "lst": [np.float64(2.5), np.int32(3), "ok"],
            "skip_path": Path("dummy/file.mp4"),
            "nested": {"x": np.float32(9.0)},
        }
        clean = serialize_eval_metrics(raw)
        self.assertIsInstance(clean["f32"], float)
        self.assertIsInstance(clean["i64"], int)
        self.assertIsInstance(clean["b"], bool)
        self.assertEqual(clean["lst"], [2.5, 3, "ok"])
        self.assertNotIn("skip_path", clean)
        self.assertEqual(clean["nested"], {"x": 9.0})


if __name__ == "__main__":
    unittest.main()
