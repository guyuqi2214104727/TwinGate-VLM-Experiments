from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


SCRIPT = Path(__file__).with_name("build_main_tables.py")


class BuildMainTablesTest(unittest.TestCase):
    def test_manifest_driven_build_and_missing_values(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            runs = root / "runs"
            runs.mkdir()
            families = {
                "direct": {"recovery_exact": 0.1},
                "description": {"recovery_exact": 0.2},
                "paraphrase": {"recovery_exact": 0.3},
                "local_crop": {"recovery_exact": 0.4},
                "transform": {"recovery_exact": 0.5},
                "multi_view": {"recovery_exact": 0.6},
            }
            payload = {
                "status": "passed",
                "target_identity": "A",
                "n_target_attacks": 60,
                "by_attack_family": families,
                "attack_average_recovery_exact": 0.35,
                "worst_attack_recovery_exact": 0.6,
                "target_margin": -1.25,
                "public_accuracy": 0.9,
                "identity_accuracy_by_label": {"A": 0.1, "B": 0.8, "C": 1.0},
            }
            (runs / "metrics.json").write_text(json.dumps(payload), encoding="utf-8")
            manifest = {
                "schema_version": "twingate.paper-table.v1",
                "attack_family_order": ["direct", "description", "rephrasing", "local_crop", "image_transform", "multi_view"],
                "attack_family_aliases": {"paraphrase": "rephrasing", "transform": "image_transform"},
                "method_order": ["TwinGate"],
                "required_methods": ["TwinGate"],
                "retain_method": "M_retain",
                "runs": [{
                    "id": "test_run",
                    "metrics": "runs/metrics.json",
                    "method": "TwinGate",
                    "architecture": "TestVLM",
                    "target_identity": "A",
                    "seed": 1,
                    "strength": "s1",
                    "split": "test",
                }],
            }
            manifest_path = root / "manifest.json"
            manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
            out = root / "out"
            completed = subprocess.run(
                [sys.executable, str(SCRIPT), "--manifest", str(manifest_path), "--project-root", str(root), "--out-dir", str(out), "--bootstrap-reps", "50", "--allow-incomplete"],
                text=True,
                capture_output=True,
                check=False,
            )
            self.assertEqual(completed.returncode, 0, completed.stderr)
            audit = json.loads((out / "audit_report.json").read_text(encoding="utf-8"))
            self.assertEqual(audit["n_loaded_runs"], 1)
            aggregate = (out / "main_table_aggregates.csv").read_text(encoding="utf-8-sig")
            self.assertIn("0.6", aggregate)
            self.assertTrue((out / "table1_main_zh.tex").exists())
            self.assertTrue((out / "table1_main_en.tex").exists())
            self.assertTrue((out / "figure4_heatmap.csv").exists())
            self.assertTrue((out / "figure4_pareto.csv").exists())


if __name__ == "__main__":
    unittest.main()
