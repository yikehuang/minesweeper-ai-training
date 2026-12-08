"""Regression tests for the evaluation command-line interface."""
import ast
from pathlib import Path
import subprocess
import sys
import unittest


ROOT = Path(__file__).resolve().parents[1]


class EvaluationCliTests(unittest.TestCase):
    def evaluate(self, games):
        return subprocess.run(
            [
                sys.executable, "scripts/evaluate.py",
                "--games", str(games), "--width", "9", "--height", "9",
                "--mines", "10", "--seed", "123",
            ],
            cwd=ROOT,
            capture_output=True,
            text=True,
            timeout=30,
        )

    def test_rejects_non_positive_game_counts(self):
        for games in (0, -1):
            with self.subTest(games=games):
                result = self.evaluate(games)
                self.assertEqual(result.returncode, 2, result.stderr)
                self.assertIn("--games must be at least 1", result.stderr)
                self.assertNotIn("Traceback", result.stderr)

    def test_reports_consistent_metrics_for_positive_game_count(self):
        result = self.evaluate(3)
        self.assertEqual(result.returncode, 0, result.stderr)
        metrics = ast.literal_eval(result.stdout.strip())
        self.assertEqual(metrics["games"], 3)
        self.assertGreaterEqual(metrics["wins"], 0)
        self.assertLessEqual(metrics["wins"], metrics["games"])
        self.assertAlmostEqual(metrics["win_rate"], metrics["wins"] / metrics["games"])
        self.assertGreaterEqual(metrics["avg_steps"], 0)
        self.assertGreaterEqual(metrics["avg_guesses"], 0)
        self.assertEqual(metrics["model"], "none")
