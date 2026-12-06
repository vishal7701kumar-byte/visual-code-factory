"""Unit tests for Visual Task Factory."""

from __future__ import annotations

import copy
import os
import tempfile
import unittest

from vtf import checks, pipeline, pixel_verify, scorer
from vtf.chart_gen import random_style, render
from vtf.data_gen import CHART_TYPES, DIFFICULTIES, generate_data, make_rng
from vtf.question_gen import available_question_types, generate_question


class TestVisualTaskFactory(unittest.TestCase):
    def test_recompute_answers_many_seeds(self) -> None:
        checked = 0
        for seed in range(200, 210):
            for chart in CHART_TYPES:
                for diff in DIFFICULTIES:
                    for qtype in available_question_types(chart):
                        rng = make_rng(chart, diff, qtype, seed)
                        data = generate_data(chart, diff, qtype, rng)
                        qu = generate_question(data, chart, diff, qtype, rng)
                        task = {
                            "chart_type": chart,
                            "difficulty": diff,
                            "data": data,
                            **qu,
                        }
                        self.assertEqual(checks.recompute_answer(task), task["answer"])
                        checked += 1
        self.assertGreater(checked, 1000)

    def test_repeatability_and_seed_variation(self) -> None:
        with tempfile.TemporaryDirectory() as td1, tempfile.TemporaryDirectory() as td2:
            for chart in CHART_TYPES:
                qtype = available_question_types(chart)[0]
                t1 = pipeline._build(
                    chart, "medium", qtype, 777,
                    img_path=os.path.join(td1, f"{chart}_a.png"),
                    image_rel_path=f"{chart}.png",
                )
                t2 = pipeline._build(
                    chart, "medium", qtype, 777,
                    img_path=os.path.join(td2, f"{chart}_a.png"),
                    image_rel_path=f"{chart}.png",
                )
                t3 = pipeline._build(
                    chart, "medium", qtype, 778,
                    img_path=os.path.join(td2, f"{chart}_b.png"),
                    image_rel_path=f"{chart}_b.png",
                )
                self.assertEqual(t1["data"], t2["data"])
                self.assertEqual(t1["answer"], t2["answer"])
                self.assertEqual(t1["image_hash"], t2["image_hash"])
                self.assertNotEqual(t1["image_hash"], t3["image_hash"])
                self.assertNotEqual(t1["data"]["values"], t3["data"]["values"])

    def test_pixel_verification_sensitivity_negative_control(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            for chart in CHART_TYPES:
                qtype = available_question_types(chart)[0]
                img_path = os.path.join(td, f"{chart}.png")
                task = pipeline._build(
                    chart, "medium", qtype, 901,
                    img_path=img_path,
                    image_rel_path=f"{chart}.png",
                )
                ok_res = pixel_verify.verify(task, img_path, task["pixel_cal"])
                self.assertTrue(ok_res["ok"], f"Clean task failed pixel verify: {ok_res}")

                corrupted = copy.deepcopy(task["data"])
                delta = 8 if chart == "pie" else int(round(0.20 * corrupted["axis_max"]))
                v0 = corrupted["values"][0]
                corrupted["values"][0] = v0 + delta if v0 + delta <= corrupted["axis_max"] else v0 - delta
                bad_res = pixel_verify.verify(task, img_path, task["pixel_cal"], data_override=corrupted)
                self.assertFalse(bad_res["ok"], f"Corrupted {chart} was NOT caught: {bad_res}")
                self.assertFalse(bad_res["values_ok"])

    def test_parser_and_scoring_cases(self) -> None:
        self.assertEqual(scorer.parse_number("$1,200"), 1200.0)
        self.assertEqual(scorer.parse_number("45%"), 45.0)
        self.assertEqual(scorer.parse_number("The answer is $1,234.50."), 1234.5)
        self.assertEqual(scorer.parse_number("-15"), -15.0)
        self.assertIsNone(scorer.parse_number("Unable to tell from image"))

        labels = ["Laptops", "Tablets", "Phones", "Monitors"]
        self.assertEqual(scorer.parse_label("laptops.", labels), "Laptops")
        self.assertEqual(scorer.parse_label("The highest category is Monitors!", labels), "Monitors")
        self.assertIsNone(scorer.parse_label("UnknownCategory", labels))

        self.assertEqual(scorer.parse_choice("Yes.", ["Yes", "No"]), "Yes")
        self.assertEqual(scorer.parse_choice("no", ["Yes", "No"]), "No")
        self.assertEqual(
            scorer.parse_choice("Overall the trend is increasing.", ["increasing", "decreasing"]),
            "increasing",
        )
        self.assertEqual(scorer.parse_choice("DECREASING", ["increasing", "decreasing"]), "decreasing")
        self.assertIsNone(scorer.parse_choice("maybe", ["Yes", "No"]))

        num_task = {
            "chart_type": "bar",
            "difficulty": "medium",
            "question_type": "value_at",
            "answer": 100,
            "answer_type": "number",
            "tolerance": 4.5,
            "data": {"labels": labels, "values": [20, 40, 60, 100], "axis_max": 100},
        }
        self.assertTrue(scorer.is_correct(104.0, num_task))
        self.assertFalse(scorer.is_correct(106.0, num_task))
        self.assertEqual(scorer.classify_failure(num_task, 108.0), "numeric_small_error")
        self.assertEqual(scorer.classify_failure(num_task, 140.0), "numeric_large_error")
        self.assertEqual(scorer.classify_failure(num_task, None), "format_failure")

        cnt_task = {
            "chart_type": "bar",
            "difficulty": "medium",
            "question_type": "count_above_threshold",
            "answer": 2,
            "answer_type": "number",
            "tolerance": 4.5,
            "data": {"labels": labels, "values": [20, 40, 60, 100], "axis_max": 100},
        }
        self.assertEqual(scorer.classify_failure(cnt_task, 3.0), "count_off_by_one")

    def test_readability_rejections_and_plan_coverage(self) -> None:
        self.assertEqual(len(pipeline.valid_cells()), 111)
        planned = pipeline.plan(111, base_seed=1000)
        covered = {(c, d, q) for c, d, q, _ in planned}
        self.assertEqual(len(covered), 111)

        ok, reasons = checks.readability(
            {
                "chart_type": "bar",
                "difficulty": "easy",
                "question_type": "max_category",
                "args": {},
                "data": {"labels": ["A", "A", "B", "C"], "values": [10, 35, 60, 90], "axis_max": 100},
            }
        )
        self.assertFalse(ok)
        self.assertIn("duplicate_labels", reasons)

        ok_t, reasons_t = checks.readability(
            {
                "chart_type": "line",
                "difficulty": "easy",
                "question_type": "trend_direction",
                "args": {},
                "data": {"labels": ["Jan", "Feb", "Mar", "Apr"], "values": [40, 80, 20, 42], "axis_max": 100},
            }
        )
        self.assertFalse(ok_t)
        self.assertIn("weak_trend", reasons_t)


if __name__ == "__main__":
    unittest.main()
