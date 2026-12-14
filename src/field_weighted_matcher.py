import numpy as np
import pandas as pd
from typing import Dict, List
from src.config import (
    DEFAULT_FIELD_WEIGHTS, DEFAULT_SBERT_MODEL, SBERT_COSINE_HIGH, SBERT_COSINE_LOW,
    SEMANTIC_SCORE_WEIGHT, THRESHOLD_HIGH_FIT, THRESHOLD_MEDIUM_FIT,
    YOE_SCORE_CAP, YOE_SCORE_FLOOR, YOE_SCORE_NEUTRAL, YOE_SCORE_WEIGHT,
)
from src.data_preprocessing import (
    parse_cv_sections, parse_jd_sections, extract_skills_from_text,
    extract_experience_years, extract_seniority_level, split_into_meaningful_sentences
)


def _rescale_cosine(
    raw_sim: float, lo: float = SBERT_COSINE_LOW, hi: float = SBERT_COSINE_HIGH
) -> float:
    """
    FIX 5: Rescale raw SBERT cosine similarity to a more intuitive [0, 100] range.
    SBERT cosine similarity in practice:
      - Unrelated texts: ~0.10 – 0.25
      - Partially related: ~0.30 – 0.55
      - Strongly related: ~0.60 – 0.92
    Rescaling makes 100% = maximum expected match, 0% = no similarity.
    """
    rescaled = (raw_sim - lo) / (hi - lo)
    return round(float(np.clip(rescaled, 0.0, 1.0)) * 100, 2)


class FieldWeightedMatcher:
    def __init__(self, model_or_path: str = DEFAULT_SBERT_MODEL, weights: Dict[str, float] = None):
        if isinstance(model_or_path, str):
            from sentence_transformers import SentenceTransformer

            print(f"Loading SBERT model for Field Weighted Matcher: {model_or_path}")
            self.model = SentenceTransformer(model_or_path)
        else:
            self.model = model_or_path

        source_weights = DEFAULT_FIELD_WEIGHTS if weights is None else weights
        total_w = sum(source_weights.values())
        if (
            source_weights.keys() != DEFAULT_FIELD_WEIGHTS.keys()
            or not np.isfinite(total_w)
            or total_w <= 0
            or any(weight < 0 for weight in source_weights.values())
        ):
            raise ValueError("Provide non-negative skills, experience and summary weights with a positive sum.")
        self.weights = {field: weight / total_w for field, weight in source_weights.items()}

    def compute_field_scores(
        self,
        cv_skills: str, cv_exp: str, cv_summary: str,
        jd_skills: str, jd_exp: str, jd_summary: str
    ) -> Dict[str, float]:
        """
        Encodes individual fields and computes cosine similarities.
        FIX 5: Apply rescaling to raw cosine scores for intuitive display.
        """
        texts = [
            cv_skills if cv_skills.strip() else "general background",
            jd_skills if jd_skills.strip() else "general requirements",
            cv_exp if cv_exp.strip() else "work experience",
            jd_exp if jd_exp.strip() else "job responsibilities",
            cv_summary if cv_summary.strip() else "profile summary",
            jd_summary if jd_summary.strip() else "job overview"
        ]
        embeddings = self.model.encode(texts, normalize_embeddings=True)

        # Raw cosine similarity (dot product of normalized vectors)
        raw_skills = float(np.dot(embeddings[0], embeddings[1]))
        raw_exp = float(np.dot(embeddings[2], embeddings[3]))
        raw_summary = float(np.dot(embeddings[4], embeddings[5]))

        # FIX 5: Rescale to intuitive [0, 100] range
        sim_skills_pct = _rescale_cosine(raw_skills)
        sim_exp_pct = _rescale_cosine(raw_exp)
        sim_summary_pct = _rescale_cosine(raw_summary)

        weighted_total_pct = (
            self.weights["skills"] * sim_skills_pct +
            self.weights["experience"] * sim_exp_pct +
            self.weights["summary"] * sim_summary_pct
        )

        return {
            "overall_match_score": round(weighted_total_pct, 2),
            "skills_score": sim_skills_pct,
            "experience_score": sim_exp_pct,
            "summary_score": sim_summary_pct,
            "raw_skills_cosine": round(raw_skills, 4),
            "raw_exp_cosine": round(raw_exp, 4),
            "raw_summary_cosine": round(raw_summary, 4),
            "weights_used": self.weights
        }

    def explain_sentence_alignment(self, cv_full_text: str, jd_full_text: str, max_items: int = 6) -> List[Dict]:
        """
        Explainable AI (XAI):
        Computes sentence-level semantic alignment between JD requirements and candidate CV.
        Returns top matching pairs with similarity scores and match category.
        """
        jd_sentences = split_into_meaningful_sentences(jd_full_text, min_len=20)
        cv_sentences = split_into_meaningful_sentences(cv_full_text, min_len=20)

        if not jd_sentences or not cv_sentences:
            return []

        # Limit to top representative JD sentences to keep computation fast
        sample_jd_sentences = jd_sentences[:max_items]

        # Encode sentences with SBERT
        jd_embs = self.model.encode(sample_jd_sentences, normalize_embeddings=True)
        cv_embs = self.model.encode(cv_sentences, normalize_embeddings=True)

        # Similarity matrix
        sim_matrix = np.dot(jd_embs, cv_embs.T)

        alignments = []
        for i, jd_sent in enumerate(sample_jd_sentences):
            best_cv_idx = int(np.argmax(sim_matrix[i]))
            best_sim = float(sim_matrix[i][best_cv_idx])
            best_cv_sent = cv_sentences[best_cv_idx]
            # FIX 5: Use rescaled score for display
            sim_percent = _rescale_cosine(best_sim)

            if sim_percent >= 65.0:
                badge = "🟢 Strong Alignment"
                color = "#059669"
            elif sim_percent >= 40.0:
                badge = "🟡 Moderate Alignment"
                color = "#d97706"
            else:
                badge = "🔴 Potential Gap"
                color = "#dc2626"

            alignments.append({
                "jd_requirement": jd_sent,
                "best_cv_evidence": best_cv_sent,
                "similarity_score": sim_percent,
                "alignment_badge": badge,
                "color": color
            })

        # Sort by similarity descending
        alignments.sort(key=lambda x: x['similarity_score'], reverse=True)
        return alignments

    def match_cv_text_and_jd_text(
        self, cv_full_text: str, jd_title: str, jd_description: str, *, include_explanations: bool = True
    ) -> Dict:
        """Helper for raw text inputs with deep skill gap analysis, YoE evaluation, and Explainable AI."""
        cv_parsed = parse_cv_sections(cv_full_text)
        jd_parsed = parse_jd_sections(jd_title, jd_description)
        jd_full_text = f"{jd_title}\n{jd_description}"

        base_res = self.compute_field_scores(
            cv_skills=cv_parsed['skills'],
            cv_exp=cv_parsed['experience'],
            cv_summary=cv_parsed['summary'],
            jd_skills=jd_parsed['skills'],
            jd_exp=jd_parsed['experience'],
            jd_summary=jd_parsed['summary']
        )

        # 1. Skill Entity Extraction & Gap Analysis
        cv_skills_set = set(extract_skills_from_text(cv_full_text))
        jd_skills_set = set(extract_skills_from_text(jd_full_text))

        matched_skills = sorted(list(cv_skills_set.intersection(jd_skills_set)))
        missing_skills = sorted(list(jd_skills_set.difference(cv_skills_set)))
        additional_skills = sorted(list(cv_skills_set.difference(jd_skills_set)))

        skill_coverage = round(
            (len(matched_skills) / max(1, len(jd_skills_set))) * 100, 1
        ) if jd_skills_set else 100.0

        # 2. Years of Experience (YoE) & Seniority Evaluation từ Structured Profile
        prof_summary = cv_parsed.get('professional_summary', {})
        cv_yoe = prof_summary.get('estimated_yoe', 0.0)
        jd_yoe = extract_experience_years(jd_full_text, include_timeline=False)
        cv_seniority = prof_summary.get('seniority_level') or extract_seniority_level(cv_full_text, yoe=cv_yoe)
        jd_seniority = extract_seniority_level(jd_full_text, yoe=jd_yoe)

        # Calculate YoE Fit Score & Penalty/Bonus
        if jd_yoe <= 0:
            yoe_score = YOE_SCORE_NEUTRAL
            yoe_status = "✅ Không có yêu cầu YoE cụ thể"
        elif cv_yoe >= jd_yoe:
            # Bonus for exceeding requirement, capped at 100
            excess_bonus = min(10.0, (cv_yoe - jd_yoe) * 2.0)
            yoe_score = min(YOE_SCORE_CAP, 90.0 + excess_bonus)
            yoe_status = f"✅ Đáp ứng / Vượt yêu cầu ({cv_yoe} năm vs {jd_yoe} năm yêu cầu)"
        else:
            # Experience deficit — proportional penalty but keep floor at 25%
            ratio = cv_yoe / jd_yoe
            yoe_score = round(max(YOE_SCORE_FLOOR, ratio * 85.0), 1)
            yoe_status = f"⚠️ Chưa đủ kinh nghiệm ({cv_yoe} năm vs {jd_yoe} năm yêu cầu)"

        dense_skills = base_res['skills_score']
        if not jd_skills_set:
            dense_weight, hybrid_mode = 1.0, "SBERT only (no recognized JD skills)"
        elif skill_coverage >= 50.0:
            dense_weight, hybrid_mode = 0.45, "45/55 (High Coverage)"
        elif skill_coverage >= 20.0:
            dense_weight, hybrid_mode = 0.65, "65/35 (Medium Coverage)"
        else:
            dense_weight, hybrid_mode = 0.85, "85/15 (Low Coverage)"
        hybrid_skills = round(dense_skills * dense_weight + skill_coverage * (1 - dense_weight), 2)
        components = [hybrid_skills, base_res["experience_score"], base_res["summary_score"], yoe_score]
        calibrated_score = float(self.weighted_triplet_scores(np.asarray(components)))
        if not include_explanations:
            return {
                "calibrated_match_score": calibrated_score,
                "skills_score": hybrid_skills,
                "experience_score": base_res["experience_score"],
                "summary_score": base_res["summary_score"],
                "yoe_score": yoe_score,
            }

        # Determine Fit Level
        if calibrated_score >= THRESHOLD_HIGH_FIT:
            fit_level = "HIGH"
            fit_badge = "🟢 STRONG MATCH (Phù hợp cao)"
        elif calibrated_score >= THRESHOLD_MEDIUM_FIT:
            fit_level = "MEDIUM"
            fit_badge = "🟡 MEDIUM MATCH (Phù hợp trung bình)"
        else:
            fit_level = "LOW"
            fit_badge = "🔴 LOW MATCH (Không phù hợp)"

        # FIX 8 data: Compute diagnostic reasons for low scores
        low_score_reasons = []
        if dense_skills < 35.0:
            low_score_reasons.append(f"Nội dung Kỹ năng SBERT thấp ({dense_skills:.0f}%) — có thể do section parsing chưa tách đúng trường skills")
        if skill_coverage < 20.0:
            low_score_reasons.append(f"Độ phủ kỹ năng từ khóa thấp ({skill_coverage:.0f}%) — ứng viên có thể dùng từ đồng nghĩa ngoài taxonomy")
        if base_res['experience_score'] < 30.0:
            low_score_reasons.append(f"Điểm phần Kinh nghiệm thấp ({base_res['experience_score']:.0f}%) — mô tả kinh nghiệm CV và JD ít tương đồng ngữ nghĩa")
        if cv_yoe < jd_yoe and jd_yoe > 0:
            low_score_reasons.append(f"Thiếu kinh nghiệm: CV có {cv_yoe} năm, JD yêu cầu {jd_yoe} năm → YoE penalty")
        if not cv_parsed['skills'].strip() or len(cv_parsed['skills']) < 50:
            low_score_reasons.append("Section Skills trong CV không được tách rõ ràng — hãy kiểm tra format CV")
        if not jd_parsed['skills'].strip() or len(jd_parsed['skills']) < 50:
            low_score_reasons.append("Section Skills trong JD không được tách rõ ràng — hãy kiểm tra format JD")

        # Constructive Recommendations
        recs = []
        if missing_skills:
            recs.append(f"Cần bổ sung/trau dồi các kỹ năng trọng yếu theo JD: {', '.join(missing_skills[:5])}")
        if cv_yoe < jd_yoe and jd_yoe > 0:
            recs.append(f"Kinh nghiệm làm việc ({cv_yoe} năm) chưa đạt yêu cầu tối thiểu của JD ({jd_yoe} năm).")
        if base_res['experience_score'] < 40.0:
            recs.append("Mô tả kinh nghiệm chưa làm nổi bật các trách nhiệm cốt lõi mà vị trí tuyển dụng yêu cầu.")
        if hybrid_skills > 70.0 and base_res['experience_score'] > 60.0 and cv_yoe >= jd_yoe:
            recs.append("Hồ sơ ứng viên có độ tương thích kỹ thuật và thâm niên vượt trội, ưu tiên mời phỏng vấn ngay.")

        # Explainable AI Sentence Alignment
        sentence_alignments = self.explain_sentence_alignment(cv_full_text, jd_full_text, max_items=6)
        projects_chunk = cv_parsed.get('semantic_chunks', {}).get('projects_chunk', '')
        projects_score = base_res["experience_score"]
        if projects_chunk.strip():
            embeddings = self.model.encode(
                [projects_chunk, jd_parsed["experience"] or jd_full_text], normalize_embeddings=True
            )
            projects_score = _rescale_cosine(float(np.dot(embeddings[0], embeddings[1])))

        # Radar Chart Metrics (kept for backend compatibility)
        radar_metrics = {
            "categories": [
                "Kỹ năng Kỹ thuật",
                "Kinh nghiệm Công việc",
                "Tổng quan / Học vấn",
                "Độ phủ Kỹ năng",
                "Thâm niên & Số năm KN"
            ],
            "scores": [
                hybrid_skills,
                base_res['experience_score'],
                base_res['summary_score'],
                skill_coverage,
                min(100.0, yoe_score)
            ]
        }

        return {
            **base_res,
            "skills_score": hybrid_skills,
            "dense_skills_score": dense_skills,
            "calibrated_match_score": calibrated_score,
            "cv_parsed": cv_parsed,
            "jd_parsed": jd_parsed,
            "cv_skills": sorted(list(cv_skills_set)),
            "jd_skills": sorted(list(jd_skills_set)),
            "matched_skills": matched_skills,
            "missing_skills": missing_skills,
            "additional_skills": additional_skills,
            "skill_coverage_rate": skill_coverage,
            "cv_yoe": cv_yoe,
            "jd_yoe": jd_yoe,
            "cv_seniority": cv_seniority,
            "jd_seniority": jd_seniority,
            "yoe_score": yoe_score,
            "yoe_status": yoe_status,
            "fit_level": fit_level,
            "fit_badge": fit_badge,
            "recommendations": recs,
            "sentence_alignments": sentence_alignments,
            "radar_metrics": radar_metrics,
            "projects_score": projects_score,
            "candidate_profile": cv_parsed.get("candidate_profile", {}),
            "education": cv_parsed.get("education", []),
            "personal_projects": cv_parsed.get("personal_projects", []),
            "structured_skills": cv_parsed.get("technical_skills", {}),
            "semantic_chunks": cv_parsed.get("semantic_chunks", {}),
            "low_score_reasons": low_score_reasons,   # FIX 8: diagnostic info
            "hybrid_skills_breakdown": {               # Transparency info
                "dense_sbert_score": dense_skills,
                "skill_coverage": skill_coverage,
                "hybrid_weight_mode": hybrid_mode,
            }
        }

    def weighted_triplet_scores(self, components: np.ndarray) -> np.ndarray:
        factors = [self.weights[field] * SEMANTIC_SCORE_WEIGHT for field in DEFAULT_FIELD_WEIGHTS]
        return np.round(components @ np.asarray([*factors, YOE_SCORE_WEIGHT]), 2)

    def triplet_score_components(self, triplets: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        fields = ("skills_score", "experience_score", "summary_score", "yoe_score")
        scores = []
        for label in ("pos", "neg"):
            columns = ["cv_full_text", f"{label}_jd_title", f"{label}_jd_full_text"]
            pairs = triplets[columns].fillna("").itertuples(index=False, name=None)
            cache = {}
            rows = []
            for pair in pairs:
                if pair not in cache:
                    result = self.match_cv_text_and_jd_text(*pair, include_explanations=False)
                    cache[pair] = [result[field] for field in fields]
                rows.append(cache[pair])
            scores.append(np.asarray(rows))
        return scores[0], scores[1]

    def optimize_field_weights(self, pos: np.ndarray, neg: np.ndarray) -> Dict[str, float]:
        """Grid search optimization to find optimal weights on validation set."""
        print("Optimizing Field Weights on Validation Set...")
        weight_candidates = [
            tuple(self.weights[field] for field in DEFAULT_FIELD_WEIGHTS),
            (0.60, 0.30, 0.10),
            (0.40, 0.40, 0.20),
            (0.70, 0.20, 0.10),
            (0.33, 0.33, 0.34)
        ]

        def accuracy(weights):
            factors = np.asarray([*(weight * SEMANTIC_SCORE_WEIGHT for weight in weights), YOE_SCORE_WEIGHT])
            return float(np.mean(np.round(pos @ factors, 2) > np.round(neg @ factors, 2)))

        best_weights = max(weight_candidates, key=accuracy)
        self.weights = dict(zip(DEFAULT_FIELD_WEIGHTS, best_weights))
        print(f"Field weights: {self.weights} (validation Triplet Acc: {accuracy(best_weights):.2%})")
        return self.weights.copy()
