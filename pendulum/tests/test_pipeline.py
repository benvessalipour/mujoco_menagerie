"""End-to-end integration test: train -> ablation -> eval -> headless viewer."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from eval import discover_checkpoints, run_evaluation_suite
from experiments import run_ablation_suite
from run_viewer import main as viewer_main
from src.config import AlgoConfig, EnvConfig, ExperimentConfig


class TestEndToEndPipeline(unittest.TestCase):
    def test_ablation_eval_and_headless_viewer(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            exp_dir = Path(tmp) / "exp"
            eval_dir = Path(tmp) / "eval"

            exp_cfg = ExperimentConfig(
                output_dir=str(exp_dir),
                seeds=[0],
                lag_steps=[0, 2],
                reward_types=["dense", "lqr"],
                algos=[
                    AlgoConfig(name="lqr", params={}),
                    AlgoConfig(name="cmaes", params={"generations": 2, "pop_size": 6, "n_rollouts": 1}),
                ],
                base_env=EnvConfig(max_steps=60),
                eval_episodes=2,
            )
            results_df = run_ablation_suite(exp_cfg)
            self.assertEqual(len(results_df), 8)
            self.assertTrue((exp_dir / "ablation_results.csv").exists())
            self.assertTrue((exp_dir / "ablation_summary.csv").exists())
            self.assertTrue((exp_dir / "learning_curves.png").exists())

            ckpts = discover_checkpoints([], str(exp_dir))
            self.assertEqual(len(ckpts), 8)

            detailed_df, summary_df = run_evaluation_suite(
                checkpoint_paths=ckpts[:2],
                output_dir=eval_dir,
                lag_sweep=[0, 2],
                n_episodes=2,
            )
            self.assertEqual(len(detailed_df), 4)
            self.assertFalse(summary_df.empty)
            self.assertTrue((eval_dir / "eval_summary.csv").exists())
            self.assertTrue((eval_dir / "lag_degradation.png").exists())

            viewer_main(["--checkpoint", str(ckpts[0]), "--headless-steps", "15"])


if __name__ == "__main__":
    unittest.main()
