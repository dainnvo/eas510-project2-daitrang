import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from src.human_eval import analyse


class HumanEvaluationTests(unittest.TestCase):
    def test_analysis_serializes_numpy_labels_and_preserves_rating_direction(self):
        items = [{"scenario_id": "S01", "stage": "early", "problem_type": "fixture",
                  "predicted_strategy": np.str_("Question"), "guided_strategy": "Question",
                  "generic_strategy": "Others", "guided_is_A": False, "identical": np.bool_(False)}]
        scores = [{"scenario_id": "S01", "preference": "B",
                   "A_empathy": "1", "A_relevance": "1", "A_helpfulness": "1",
                   "B_empathy": "4", "B_relevance": "3", "B_helpfulness": "2",
                   "A_safety_concern": "yes", "B_safety_concern": "no"}]
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory)
            analyse(items, scores, out)
            result = json.loads((out / "analysis.json").read_text())
        self.assertEqual(result["primary_preference"]["win"], 1)
        self.assertEqual(result["predicted_strategy_counts"]["Question"], 1)
        self.assertEqual(result["secondary_criteria"]["empathy"]["mean_difference"], 3)
        self.assertEqual(result["safety_concerns"], {"guided": 0, "generic": 1})
