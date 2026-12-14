import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from src.baselines import BM25Baseline
from src.config import has_model_checkpoint
from src.cv_loader import extract_text_from_file
from src.data_preprocessing import extract_experience_years, parse_cv_sections
from src.dataset_generator import identify_jd_category
from src.evaluate import compute_triplet_accuracy, fit_f1_threshold, score_embedding_triplets, split_triplets
from src.field_weighted_matcher import FieldWeightedMatcher


class FixedEncoder:
    def encode(self, texts, **kwargs):
        return np.asarray([[0.0, 1.0] if text == "negative" else [1.0, 0.0] for text in texts])


class RegressionTests(unittest.TestCase):
    def test_split_keeps_cv_ids_and_normalized_duplicates_together(self):
        rows = []
        for i in range(20):
            for neg in range(2):
                rows.append({
                    "cv_id": i,
                    "cv_full_text": "   CV 0 " if i == 19 else f"cv {i}",
                    "pos_jd_id": i,
                    "neg_jd_id": neg,
                    "pos_jd_full_text": "positive",
                    "neg_jd_full_text": "negative",
                })
        source = pd.DataFrame(rows)
        splits = split_triplets(source)
        cv_ids = [set(frame["cv_id"]) for frame in splits]
        self.assertEqual(sum(map(len, splits)), len(source))
        self.assertEqual(sum(map(len, cv_ids)), len(set.union(*cv_ids)))
        self.assertTrue(any({0, 19}.issubset(ids) for ids in cv_ids))
        self.assertEqual([s["cv_id"].tolist() for s in splits], [s["cv_id"].tolist() for s in split_triplets(source)])

    def test_test_f1_uses_validation_threshold(self):
        threshold = fit_f1_threshold([0.8, 0.9], [0.1, 0.2])
        metrics = compute_triplet_accuracy([0.4, 0.5], [0.2, 0.3], threshold=threshold)
        self.assertEqual(threshold, 0.8)
        self.assertEqual(metrics["Triplet Acc (%)"], 100)
        self.assertEqual(metrics["F1-Score (%)"], 0)
        self.assertEqual(compute_triplet_accuracy([0.3], [0.3])["Tie (%)"], 100)

    def test_pairwise_embedding_order(self):
        triplets = pd.DataFrame({
            "cv_full_text": ["cv", "cv"],
            "pos_jd_full_text": ["positive", "negative"],
            "neg_jd_full_text": ["negative", "positive"],
        })
        pos, neg, _ = score_embedding_triplets(FixedEncoder(), triplets)
        np.testing.assert_equal(pos, [1, 0])
        np.testing.assert_equal(neg, [0, 1])

    def test_bm25_uses_document_frequency(self):
        scorer = BM25Baseline()
        scorer.fit(["common rare", "common other", "common another"])
        self.assertGreater(scorer.compute_score("rare", "common rare"), scorer.compute_score("common", "common rare"))
        self.assertEqual(scorer.compute_score("unknown", "unknown term"), 0)

    def test_unrecognized_jd_skills_do_not_inflate_the_hybrid_score(self):
        source = {"skills": 1, "experience": 1, "summary": 1}
        matcher = FieldWeightedMatcher(FixedEncoder(), weights=source)
        full = matcher.match_cv_text_and_jd_text("Profile", "Position", "Role")
        fast = matcher.match_cv_text_and_jd_text("Profile", "Position", "Role", include_explanations=False)
        self.assertEqual(source, {"skills": 1, "experience": 1, "summary": 1})
        self.assertEqual(full["jd_skills"], [])
        self.assertEqual(full["skills_score"], full["dense_skills_score"])
        self.assertEqual(full["calibrated_match_score"], fast["calibrated_match_score"])

    def test_field_weight_tuning_applies_the_selected_weights(self):
        matcher = FieldWeightedMatcher(FixedEncoder())
        pos = np.array([[100, 0, 0, 80]])
        neg = np.array([[0, 100, 100, 80]])
        self.assertEqual(matcher.optimize_field_weights(pos, neg)["skills"], 0.60)
        self.assertGreater(matcher.weighted_triplet_scores(pos)[0], matcher.weighted_triplet_scores(neg)[0])

    def test_empty_cv_and_overlapping_work_periods(self):
        self.assertEqual(parse_cv_sections("")["experience"], "")
        self.assertEqual(parse_cv_sections(None)["professional_summary"]["seniority_level"], "Unknown")
        self.assertEqual(extract_experience_years("2019–2022, 2020–2024"), 5)
        self.assertEqual(extract_experience_years("Yêu cầu 3–5 năm kinh nghiệm", include_timeline=False), 3)
        cv = "EXPERIENCE\nSoftware Engineer (2020–2022)\nEDUCATION\nUniversity (2010–2016)"
        self.assertEqual(parse_cv_sections(cv)["professional_summary"]["estimated_yoe"], 2)

    def test_category_keywords_and_checkpoint_validation(self):
        self.assertEqual(identify_jd_category("Wonderful position", "An opportunity with activities"), "OTHER")
        with TemporaryDirectory() as directory:
            path = Path(directory)
            (path / "modules.json").touch()
            (path / "config.json").touch()
            self.assertFalse(has_model_checkpoint(path))
            (path / "model.safetensors").touch()
            self.assertTrue(has_model_checkpoint(path))

    def test_upload_formats_share_a_reader(self):
        self.assertEqual(extract_text_from_file(b"<h1>Skills</h1> <div>Python</div>", "cv.html"), "Skills Python")
        self.assertEqual(extract_text_from_file(b"", "empty.txt"), "")


if __name__ == "__main__":
    unittest.main()
