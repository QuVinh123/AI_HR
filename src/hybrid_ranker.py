"""CPU CV–JD ranker learned from training triplets and their CV categories."""

from dataclasses import dataclass
import re

import numpy as np
import pandas as pd
from scipy.sparse import vstack
from scipy.special import expit, softmax
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import FeatureUnion
from sklearn.svm import LinearSVC

from src.config import RANDOM_SEED
from src.data_preprocessing import clean_text, extract_skills_from_text


CONTACT_PATTERN = re.compile(
    r"[\w.+-]+@[\w.-]+\.\w+|https?://\S+|(?<!\w)(?:\+?\d[ .()-]?){9,15}(?!\w)",
    re.IGNORECASE,
)


def _text(value: str, limit: int) -> str:
    return " ".join(CONTACT_PATTERN.sub(" ", clean_text(value)).split())[:limit]


def _job_text(title: str, body: str, settings) -> str:
    title = _text(title, 240)
    return (title + " ") * settings.title_weight + _text(body, settings.jd_body_limit)


def _vectorizer():
    return FeatureUnion([
        ("words", TfidfVectorizer(
            ngram_range=(1, 2), min_df=2, max_features=26000, sublinear_tf=True, dtype=np.float32,
        )),
        ("character", TfidfVectorizer(
            analyzer="char_wb", ngram_range=(3, 5), min_df=3, max_features=32000,
            sublinear_tf=True, dtype=np.float32,
        )),
    ], transformer_weights={"words": 1.0, "character": 0.65})


def _classifier(c: float, *, intercept: bool = True):
    return LinearSVC(C=c, fit_intercept=intercept, max_iter=5000, random_state=RANDOM_SEED)


@dataclass(frozen=True)
class RankerSettings:
    title_weight: int = 5
    classifier_c: float = 1.0
    cv_temperature: float = 0.25
    jd_temperature: float = 0.25
    pairwise_weight: float = 0.5
    skills_weight: float = 0.0
    jd_body_limit: int = 3200
    score_mode: str = "probability"


class CareerDomainRanker:
    """Match the CV's inferred domain to job profiles learned from positive and negative pairs."""

    def __init__(self, settings: RankerSettings):
        self.settings = settings

    def fit(self, train: pd.DataFrame, jd_domains: pd.DataFrame | None = None):
        cvs = train[["cv_full_text", "cv_category"]].drop_duplicates()
        cv_texts = [_text(text, 7500) for text in cvs["cv_full_text"]]
        self.cv_features = _vectorizer()
        self.cv_model = _classifier(self.settings.classifier_c)
        self.cv_model.fit(self.cv_features.fit_transform(cv_texts), cvs["cv_category"])

        pos = self._jobs(train, "pos")
        neg = self._jobs(train, "neg")
        self.jd_features = _vectorizer()
        self.jd_features.fit(list(dict.fromkeys(pos + neg)))
        pos_matrix = self.jd_features.transform(pos)
        neg_matrix = self.jd_features.transform(neg)
        unique_pos = ~pd.Series(pos).duplicated()
        jd_features = pos_matrix[unique_pos.to_numpy()]
        jd_labels = train.loc[unique_pos.to_numpy(), "cv_category"].to_numpy()
        if jd_domains is not None:
            domains = jd_domains[jd_domains["jd_category"].isin(self.cv_model.classes_)]
            domain_texts = [
                _job_text(title, body, self.settings)
                for title, body in domains[["clean_title", "clean_description"]].itertuples(index=False, name=None)
            ]
            if domain_texts:
                jd_features = vstack([jd_features, self.jd_features.transform(domain_texts)])
                jd_labels = np.concatenate([jd_labels, domains["jd_category"].to_numpy()])
        self.jd_model = _classifier(self.settings.classifier_c)
        self.jd_model.fit(jd_features, jd_labels)

        if len(self.cv_model.classes_) < 3 or not np.array_equal(self.cv_model.classes_, self.jd_model.classes_):
            raise ValueError("Training requires at least three domains with distinct positive JD examples.")

        pairwise_coefficients = []
        differences = pos_matrix - neg_matrix
        labels = train["cv_category"].to_numpy()
        for category in self.cv_model.classes_:
            delta = differences[labels == category]
            ranking = _classifier(self.settings.classifier_c, intercept=False)
            ranking.fit(vstack([delta, -delta]), np.repeat([1, 0], delta.shape[0]))
            pairwise_coefficients.append(ranking.coef_[0])
        self.pairwise_coefficients = np.asarray(pairwise_coefficients)
        return self

    def _jobs(self, triplets: pd.DataFrame, label: str) -> list[str]:
        fields = [f"{label}_jd_title", f"{label}_jd_full_text"]
        return [
            _job_text(title, body, self.settings)
            for title, body in triplets[fields].fillna("").itertuples(index=False, name=None)
        ]

    def _components(self, cvs: list[str], jobs: list[str]):
        cv_indices, unique_cvs = pd.factorize(np.asarray(cvs, dtype=object))
        jd_indices, unique_jobs = pd.factorize(np.asarray(jobs, dtype=object))
        cv_matrix = self.cv_features.transform(list(unique_cvs))
        jd_matrix = self.jd_features.transform(list(unique_jobs))
        cv_margins = self.cv_model.decision_function(cv_matrix)[cv_indices]
        jd_margins = self.jd_model.decision_function(jd_matrix)[jd_indices]
        pairwise_margins = (jd_matrix @ self.pairwise_coefficients.T)[jd_indices]
        cv_skills = [set(extract_skills_from_text(text)) for text in unique_cvs]
        jd_skills = [set(extract_skills_from_text(text)) for text in unique_jobs]
        skill_overlap = np.array([
            len(cv_skills[c] & jd_skills[j]) / max(1, len(jd_skills[j]))
            for c, j in zip(cv_indices, jd_indices)
        ])
        return cv_margins, jd_margins, pairwise_margins, skill_overlap

    @staticmethod
    def combine(components, settings: RankerSettings) -> np.ndarray:
        cv, jd, pairwise, skills = components
        cv_weights = softmax(cv / settings.cv_temperature, axis=1)
        jd_weights = softmax(jd / settings.jd_temperature, axis=1)
        pairwise_weights = softmax(pairwise / settings.jd_temperature, axis=1)
        combined_jd = jd_weights * (1 - settings.pairwise_weight) + pairwise_weights * settings.pairwise_weight
        domain_match = np.einsum("ij,ij->i", cv_weights, combined_jd)
        if settings.score_mode == "cosine":
            domain_match /= np.linalg.norm(cv_weights, axis=1) * np.linalg.norm(combined_jd, axis=1)
        elif settings.score_mode == "margin":
            margins = jd * (1 - settings.pairwise_weight) + pairwise * settings.pairwise_weight
            relative_margins = margins - margins.mean(axis=1, keepdims=True)
            domain_match = expit(np.einsum("ij,ij->i", cv_weights, relative_margins) / settings.jd_temperature)
        elif settings.score_mode == "reciprocal_rank":
            order = (-combined_jd).argsort(axis=1, kind="stable").argsort(axis=1, kind="stable")
            domain_match = np.einsum("ij,ij->i", cv_weights, 1 / (order + 1))
        return domain_match * (1 - settings.skills_weight) + skills * settings.skills_weight

    def triplet_components(self, triplets: pd.DataFrame):
        cvs = [_text(text, 7500) for text in triplets["cv_full_text"]]
        n = len(cvs)
        components = self._components(cvs + cvs, self._jobs(triplets, "pos") + self._jobs(triplets, "neg"))
        return tuple(values[:n] for values in components), tuple(values[n:] for values in components)

    def score_triplets(self, triplets: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        pos, neg = self.triplet_components(triplets)
        return self.combine(pos, self.settings), self.combine(neg, self.settings)

    def score(self, cv: str, jd_title: str, jd_body: str) -> float:
        features = self._components(
            [_text(cv, 7500)], [_job_text(jd_title, jd_body, self.settings)]
        )
        return float(self.combine(features, self.settings)[0])
