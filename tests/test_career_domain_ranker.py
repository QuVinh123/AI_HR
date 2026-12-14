import unittest
from dataclasses import replace

import numpy as np
import pandas as pd

from run_career_domain_benchmark import _metrics
from src.hybrid_ranker import CareerDomainRanker, RankerSettings


class CareerDomainRankerTests(unittest.TestCase):
    def test_benchmark_metrics_compare_baseline_score_lists_elementwise(self):
        triplets = pd.DataFrame({"cv_id": [1, 2]})
        result = _metrics("Baseline", "Test", lambda _: ([0.9, 0.2], [0.3, 0.7]), triplets, triplets)
        self.assertEqual(result["Correct triplets"], 1)
        self.assertEqual(result["Triplet Acc (%)"], 50.0)

    def test_pair_ranking_uses_document_text_at_inference(self):
        examples = [
            ("Tech", "software developer", "Build software using Python, APIs and databases."),
            ("Food", "restaurant chef", "Cook and prepare menus in a restaurant kitchen."),
            ("Legal", "corporate lawyer", "Advise clients on legal contracts and litigation."),
        ]
        triplets = []
        for i, (category, title, body) in enumerate(examples):
            _, other_title, other_body = examples[(i + 1) % len(examples)]
            for j in range(3):
                triplets.append({
                    "cv_category": category,
                    "cv_full_text": f"Experienced {title}. {body} Position {j}.",
                    "pos_jd_title": title,
                    "pos_jd_full_text": f"{body} Opening {j}.",
                    "neg_jd_title": other_title,
                    "neg_jd_full_text": f"{other_body} Opening {j}.",
                })
        train = pd.DataFrame(triplets)
        ranker = CareerDomainRanker(RankerSettings()).fit(train)
        pairs = train.drop(columns="cv_category")
        example = pairs.iloc[0]
        for mode in ("probability", "cosine", "margin", "reciprocal_rank"):
            with self.subTest(mode=mode):
                ranker.settings = replace(ranker.settings, score_mode=mode)
                positive, negative = ranker.score_triplets(pairs)
                self.assertTrue(np.all(positive > negative))
                self.assertAlmostEqual(
                    ranker.score(example.cv_full_text, example.pos_jd_title, example.pos_jd_full_text),
                    positive[0],
                )


if __name__ == "__main__":
    unittest.main()
