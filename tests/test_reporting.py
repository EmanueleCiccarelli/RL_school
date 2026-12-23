import unittest
import math
import numpy as np
from pathlib import Path

from play2learn_lunarlander.reporting import (
    _serialize_eval_metrics,
    _load_reward_fn_from_source,
    genera_report_esperimento,
)


class TestReporting(unittest.TestCase):
    def test_serialize_eval_metrics_strips_paths(self):
        raw_stats = {
            "eval_success_rate": 80.0,
            "mean_reward": 150.5,
            "mean_fuel": 42.0,
            "videos": [Path("a/b/c.mp4"), Path("x/y/z.mp4")],
            "gif_path": Path("runs/milestones.gif"),
            "nested": {"val": 10, "path": Path("dummy")},
        }
        serialized = _serialize_eval_metrics(raw_stats)
        self.assertIn("eval_success_rate", serialized)
        self.assertEqual(serialized["eval_success_rate"], 80.0)
        self.assertNotIn("videos", serialized)
        self.assertNotIn("gif_path", serialized)
        self.assertNotIn("nested", serialized)

    def test_load_reward_fn_with_numpy_and_math(self):
        source = """
def custom_reward(obs, action, is_success, is_crashed, is_timeout):
    dist = np.linalg.norm(obs[:2])
    decay = math.exp(-dist)
    return float(decay)
"""
        fn = _load_reward_fn_from_source(source)
        self.assertIsNotNone(fn)
        obs = np.array([0.1, 0.2, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
        val = fn(obs, 0, False, False, False)
        self.assertIsInstance(val, float)
        self.assertGreater(val, 0.0)

    def test_html_escaping_in_report(self):
        import tempfile
        import shutil
        import json

        tmp_dir = Path(tempfile.mkdtemp())
        try:
            meta = {
                "mission": {"title": "Test <Danger>"},
                "reward_source_code": "if x < 0.5 and y > 0.2:\n    return True <script>alert(1)</script>",
                "eval_metrics": {"eval_success_rate": 80.0, "mean_fuel": 40.0},
                "notes": "Note con <bold>tag</bold>",
            }
            (tmp_dir / "run_metadata.json").write_text(json.dumps(meta), encoding="utf-8")

            res = genera_report_esperimento(
                run_or_fav=tmp_dir,
                autore="Studente <script>",
                titolo="Titolo <Escape>",
            )
            html_content = res["html_path"].read_text(encoding="utf-8")
            self.assertNotIn("<script>", html_content)
            self.assertIn("&lt;script&gt;", html_content)
            self.assertIn("&lt;Danger&gt;", html_content)
        finally:
            shutil.rmtree(tmp_dir, ignore_errors=True)

    def test_report_zero_successes_and_mp4_timelapse_link(self):
        import tempfile
        import shutil
        import json

        tmp_dir = Path(tempfile.mkdtemp())
        try:
            meta = {
                "mission": {"title": "Test Zero Successi"},
                "reward_source_code": "def custom_reward(obs): return 0.0",
                "eval_metrics": {
                    "eval_success_rate": 0.0,
                    "eval_successes": 0,
                    "eval_crashes": 20,
                    "mean_fuel": 12.0,
                    "mean_fuel_success": 0.0,
                    "mean_fuel_failure": 12.0,
                },
            }
            (tmp_dir / "run_metadata.json").write_text(json.dumps(meta), encoding="utf-8")
            (tmp_dir / "evoluzione_apprendimento.mp4").write_bytes(b"fake_mp4")

            res = genera_report_esperimento(run_or_fav=tmp_dir, autore="Studente")
            md_content = res["md_path"].read_text(encoding="utf-8")
            html_content = res["html_path"].read_text(encoding="utf-8")
            self.assertIn("N/A (0 successi)", md_content)
            self.assertIn("N/A (0 successi)", html_content)
            self.assertIn("evoluzione_apprendimento.mp4", md_content)
            self.assertNotIn("evoluzione_apprendimento.gif", md_content)
        finally:
            shutil.rmtree(tmp_dir, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()
