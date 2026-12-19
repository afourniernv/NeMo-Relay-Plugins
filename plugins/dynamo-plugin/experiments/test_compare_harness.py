# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Protect the cohort and holdout checks used before reporting an ablation."""

import copy
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

from compare_harness import compare_summaries, main, validate_inputs, validate_output_paths


class ComparisonTests(unittest.TestCase):
    def inputs(self):
        rows = []
        for label in ["codex", "mini-swe"]:
            for root, start in [("training", 0), ("held-out", 10_000)]:
                for turn in range(2):
                    rows.append(
                        {
                            "session_id": f"{root}-{label}",
                            "harness": label,
                            "request_received_ms": start + turn * 1000,
                            "total_time_ms": 100,
                        }
                    )
        return rows, ["held-out-codex", "held-out-mini-swe"], ["codex", "mini-swe"]

    def summary(self, enabled):
        return {
            "common_cohort_request_indices": [2, 7],
            "common_cohort_modes": ["linear"],
            "common_cohort_index_basis": "input request index",
            "observed_gaps": 2,
            "feature_schema": "same",
            "feature_names": ["bias", "harness_0"],
            "configuration": {"harness_feature": enabled, "alpha": 0.2},
            "evaluation": {"score_sessions": ["a", "b"]},
            "comparisons": {
                "linear": {
                    "same_eligible_cohort": {"count": 2, "mae_ms": 10.0},
                    "delivered_hint_all_valid_gaps": {"count": 4, "mae_ms": 15.0},
                    "coverage": 1.0,
                }
            },
        }

    def test_two_harnesses_need_separate_earlier_training_roots(self):
        rows, selected, vocabulary = self.inputs()
        split = validate_inputs(rows, selected, vocabulary)
        self.assertEqual(len(split["training_session_ids_before_scoring"]), 2)
        with self.assertRaisesRegex(ValueError, "training session"):
            validate_inputs(
                [row for row in rows if row["session_id"] in selected], selected, vocabulary
            )
        with self.assertRaisesRegex(ValueError, "at least two"):
            validate_inputs(rows, selected[:1], vocabulary)

    def test_scoring_does_not_infer_missing_harness_from_a_later_turn(self):
        rows, selected, vocabulary = self.inputs()
        rows[-1].pop("harness")
        with self.assertRaisesRegex(ValueError, "explicitly recognized"):
            validate_inputs(rows, selected, vocabulary)

    def test_training_does_not_infer_producing_request_harness_from_the_next_turn(self):
        rows, selected, vocabulary = self.inputs()
        rows[0].pop("harness")
        with self.assertRaisesRegex(ValueError, "training session"):
            validate_inputs(rows, selected, vocabulary)

    def test_overlapping_aborted_or_single_request_roots_do_not_qualify_as_training(self):
        rows, selected, vocabulary = self.inputs()
        overlap = copy.deepcopy(rows)
        overlap[0]["total_time_ms"] = 2000
        with self.assertRaisesRegex(ValueError, "training session"):
            validate_inputs(overlap, selected, vocabulary)
        for error_marker in [
            {"status": "aborted"},
            {"error": "failed"},
            {"http_status": 500},
            {"finish_reason_metadata": {"finish_reason": "abort"}},
        ]:
            failed = copy.deepcopy(rows)
            failed[0].update(error_marker)
            with self.assertRaisesRegex(ValueError, "training session"):
                validate_inputs(failed, selected, vocabulary)
        with self.assertRaisesRegex(ValueError, "training session"):
            validate_inputs(rows[1:], selected, vocabulary)

    def test_fractional_timing_cannot_hide_overlap_after_replay_rounding(self):
        rows, selected, vocabulary = self.inputs()
        rows[0].update(request_received_ms=0.5, total_time_ms=0.5)
        rows[1].update(request_received_ms=1.4, total_time_ms=100)
        with self.assertRaisesRegex(ValueError, "training session"):
            validate_inputs(rows, selected, vocabulary)

    def test_training_must_finish_strictly_before_the_first_scored_arrival(self):
        rows, selected, vocabulary = self.inputs()
        rows[1].update(request_received_ms=9900, total_time_ms=100)
        with self.assertRaisesRegex(ValueError, "training session"):
            validate_inputs(rows, selected, vocabulary)

    def test_known_session_aliases_invalid_timing_and_empty_roots_are_rejected(self):
        rows, selected, vocabulary = self.inputs()
        for bad in [float("nan"), float("inf"), -1, True]:
            changed = copy.deepcopy(rows)
            changed[0]["total_time_ms"] = bad
            with self.assertRaisesRegex(ValueError, "timing"):
                validate_inputs(changed, selected, vocabulary)
        changed = copy.deepcopy(rows)
        changed[1]["harness"] = "mini-swe"
        with self.assertRaisesRegex(ValueError, "multiple known"):
            validate_inputs(changed, selected, vocabulary)
        with self.assertRaises(ValueError):
            validate_inputs(rows, [], vocabulary)

    def test_comparison_refuses_same_size_but_different_forecasts(self):
        left, right = self.summary(False), self.summary(True)
        right["common_cohort_request_indices"] = [3, 7]
        with self.assertRaisesRegex(ValueError, "same nonempty"):
            compare_summaries(left, right)
        right["common_cohort_request_indices"] = []
        with self.assertRaises(ValueError):
            compare_summaries(left, right)

    def test_only_feature_flag_may_change_and_error_direction_is_explicit(self):
        left, right = self.summary(False), self.summary(True)
        right["comparisons"]["linear"]["same_eligible_cohort"]["mae_ms"] = 5.0
        result = compare_summaries(left, right)["comparisons"]["linear"]
        self.assertEqual(result["mae_change_ms"], -5.0)
        self.assertEqual(result["without_harness_all_valid_gaps"]["count"], 4)
        self.assertEqual(result["with_harness_all_valid_gaps"]["mae_ms"], 15.0)
        right["configuration"]["alpha"] = 0.9
        with self.assertRaisesRegex(ValueError, "changed settings"):
            compare_summaries(left, right)

    def test_cli_rejects_hard_linked_report_before_running_replay(self):
        rows, selected, vocabulary = self.inputs()
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            trace, sessions, binary = (
                root / name for name in ("trace.json", "sessions.json", "replay")
            )
            trace.write_text(json.dumps(rows))
            sessions.write_text(json.dumps(selected))
            binary.write_text("not executed")
            original = trace.read_bytes()
            output = root / "reports"
            output.mkdir()
            (output / "harness-ablation.json").hardlink_to(trace)
            argv = [
                "compare_harness",
                "--replay-bin",
                str(binary),
                "--input",
                str(trace),
                "--score-sessions",
                str(sessions),
                "--harnesses",
                ",".join(vocabulary),
                "--output-dir",
                str(output),
            ]
            with (
                patch.object(sys, "argv", argv),
                patch("compare_harness.subprocess.run") as replay,
                patch.object(sys, "stderr", new_callable=io.StringIO) as errors,
            ):
                with self.assertRaises(SystemExit) as stopped:
                    main()
            self.assertEqual(stopped.exception.code, 1)
            self.assertIn("must not replace an experiment input", errors.getvalue())
            replay.assert_not_called()
            self.assertEqual(trace.read_bytes(), original)

    def test_reports_cannot_alias_each_other(self):
        with tempfile.TemporaryDirectory() as temporary:
            first, second = (Path(temporary) / name for name in ("first.json", "second.json"))
            first.write_text("previous report")
            second.hardlink_to(first)
            with self.assertRaisesRegex(ValueError, "or each other"):
                validate_output_paths([], [first, second])
            self.assertEqual(first.read_text(), "previous report")


if __name__ == "__main__":
    unittest.main()
