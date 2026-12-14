"""Shared train/validation/test protocol and CV–JD benchmark metrics."""

from hashlib import sha256
from time import perf_counter

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score, f1_score, precision_recall_curve, precision_score, recall_score, roc_auc_score,
)
from sklearn.model_selection import GroupShuffleSplit

from src.baselines import BM25Baseline, PretrainedSBERTBaseline, TFIDFBaseline
from src.config import DEFAULT_SBERT_MODEL, RANDOM_SEED, RESULTS_DIR, has_model_checkpoint
from src.field_weighted_matcher import FieldWeightedMatcher

TEXT_COLUMNS = ("cv_full_text", "pos_jd_full_text", "neg_jd_full_text")
JD_ID_COLUMNS = ("pos_jd_id", "neg_jd_id")
PROTOCOL = "cv-holdout-v2"


def split_triplets(triplets: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split by CV identity, joining IDs that have the same normalized CV text."""
    required = {"cv_id", *TEXT_COLUMNS, *JD_ID_COLUMNS}
    missing = required.difference(triplets.columns)
    if missing:
        raise ValueError(f"Missing triplet columns: {', '.join(sorted(missing))}")
    if triplets[list(required)].isna().any().any():
        raise ValueError("Triplet IDs and full texts must be present.")
    text_keys = triplets["cv_full_text"].map(lambda text: " ".join(text.casefold().split()))
    parents = {}

    def find(cv_id):
        while cv_id in parents:
            cv_id = parents[cv_id]
        return cv_id

    first_id_by_text = {}
    for cv_id, text in zip(triplets["cv_id"], text_keys):
        first = first_id_by_text.setdefault(text, cv_id)
        root, other = find(cv_id), find(first)
        if root != other:
            parents[root] = other

    groups = triplets["cv_id"].map(find)
    if groups.nunique() < 5:
        raise ValueError("At least five distinct CV groups are required for train/validation/test.")
    train_val_idx, test_idx = next(
        GroupShuffleSplit(test_size=0.20, random_state=RANDOM_SEED).split(triplets, groups=groups)
    )
    train_idx, val_idx = next(
        GroupShuffleSplit(test_size=0.125, random_state=RANDOM_SEED + 1).split(
            triplets.iloc[train_val_idx], groups=groups.iloc[train_val_idx]
        )
    )
    return tuple(
        triplets.iloc[indices].reset_index(drop=True)
        for indices in (train_val_idx[train_idx], train_val_idx[val_idx], test_idx)
    )


def split_summary(train: pd.DataFrame, val: pd.DataFrame, test: pd.DataFrame) -> str:
    seen_jds = set(train.loc[:, list(JD_ID_COLUMNS)].to_numpy().ravel())
    test_with_seen_jd = test.loc[:, list(JD_ID_COLUMNS)].isin(seen_jds).any(axis=1).sum()
    return (
        f"Triplets train/validation/test: {len(train)}/{len(val)}/{len(test)}. "
        f"CV identities and exact normalized duplicates are held out. "
        f"Test triplets with a JD ID seen in training: {test_with_seen_jd}/{len(test)}. "
        "Relevance labels are generated heuristically."
    )


def dataset_fingerprint(triplets: pd.DataFrame) -> str:
    row_hashes = pd.util.hash_pandas_object(triplets, index=False)
    return sha256(row_hashes.to_numpy().tobytes()).hexdigest()[:16]


def _validated_scores(pos_scores, neg_scores) -> tuple[np.ndarray, np.ndarray]:
    pos = np.asarray(pos_scores, dtype=float)
    neg = np.asarray(neg_scores, dtype=float)
    if pos.ndim != 1 or pos.shape != neg.shape or not pos.size:
        raise ValueError("Positive and negative scores must be non-empty and have equal lengths.")
    if not np.isfinite(pos).all() or not np.isfinite(neg).all():
        raise ValueError("All benchmark scores must be finite.")
    return pos, neg


def fit_f1_threshold(pos_scores, neg_scores) -> float:
    """Select an F1-maximizing classification threshold using validation scores."""
    pos, neg = _validated_scores(pos_scores, neg_scores)
    labels = np.repeat([1, 0], pos.size)
    precision, recall, thresholds = precision_recall_curve(labels, np.concatenate((pos, neg)))
    denom = precision[:-1] + recall[:-1]
    f1 = np.divide(2 * precision[:-1] * recall[:-1], denom, out=np.zeros_like(denom), where=denom > 0)
    return float(thresholds[np.argmax(f1)])


def compute_triplet_accuracy(pos_scores, neg_scores, *, threshold: float | None = None) -> dict:
    """Report ranking metrics and, when given a validation threshold, classification metrics."""
    pos, neg = _validated_scores(pos_scores, neg_scores)
    labels = np.repeat([1, 0], pos.size)
    scores = np.concatenate((pos, neg))
    metrics = {
        "Triplet Acc (%)": round(float(np.mean(pos > neg)) * 100, 2),
        "Tie (%)": round(float(np.mean(pos == neg)) * 100, 2),
        "Avg Margin": round(float(np.mean(pos - neg)), 4),
        "ROC-AUC": round(float(roc_auc_score(labels, scores)), 4),
    }
    if threshold is not None:
        predicted = scores >= threshold
        metrics.update({
            "Validation Threshold": threshold,
            "Accuracy (val threshold) (%)": round(accuracy_score(labels, predicted) * 100, 2),
            "F1-Score (%)": round(f1_score(labels, predicted, zero_division=0) * 100, 2),
            "Precision (%)": round(precision_score(labels, predicted, zero_division=0) * 100, 2),
            "Recall (%)": round(recall_score(labels, predicted, zero_division=0) * 100, 2),
        })
    return metrics


def score_embedding_triplets(model, triplets: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, float]:
    """Encode each distinct text once and compute only the corresponding pair scores."""
    texts = triplets.loc[:, list(TEXT_COLUMNS)].to_numpy()
    unique_ids, unique_texts = pd.factorize(texts.ravel())
    start = perf_counter()
    embeddings = model.encode(list(unique_texts), normalize_embeddings=True, show_progress_bar=False)
    cv, pos, neg = embeddings[unique_ids.reshape(-1, 3)].transpose(1, 0, 2)
    pos_scores = np.einsum("ij,ij->i", cv, pos)
    neg_scores = np.einsum("ij,ij->i", cv, neg)
    return pos_scores, neg_scores, (perf_counter() - start) * 1000 / len(triplets)


def _score_pairs(triplets: pd.DataFrame, score) -> tuple[list, list]:
    pos_scores, neg_scores = [], []
    for cv, pos, neg in triplets.loc[:, list(TEXT_COLUMNS)].itertuples(index=False, name=None):
        pos_scores.append(score(cv, pos))
        neg_scores.append(score(cv, neg))
    return pos_scores, neg_scores


def evaluate_all_models(
    df_test_triplets: pd.DataFrame, finetuned_model_path: str | None = None, *,
    train_triplets: pd.DataFrame, validation_triplets: pd.DataFrame,
) -> pd.DataFrame:
    """Fit baselines on train, select settings on validation and report results on test."""
    print("Evaluating models on held-out CVs...")
    results = []

    def evaluate(name, score):
        print(f"Evaluating {name}...")
        threshold = fit_f1_threshold(*score(validation_triplets))
        metrics = compute_triplet_accuracy(*score(df_test_triplets), threshold=threshold)
        results.append({"Model": name, **metrics})

    tfidf = TFIDFBaseline()
    tfidf.fit(list(dict.fromkeys(train_triplets.loc[:, list(TEXT_COLUMNS)].to_numpy().ravel())))
    evaluate("Baseline 1: TF-IDF + Cosine", lambda split: _score_pairs(split, tfidf.compute_similarity))

    bm25 = BM25Baseline()
    jd_corpus = train_triplets.loc[:, list(TEXT_COLUMNS[1:])].to_numpy().ravel()
    bm25.fit(list(dict.fromkeys(jd_corpus)))
    evaluate("Baseline 2: Okapi BM25", lambda split: _score_pairs(split, bm25.compute_score))

    base_model = PretrainedSBERTBaseline(model_name=DEFAULT_SBERT_MODEL).model
    evaluate("Baseline 3: Pre-trained SBERT", lambda split: score_embedding_triplets(base_model, split)[:2])

    field_model = base_model
    has_finetuned_model = bool(finetuned_model_path and has_model_checkpoint(finetuned_model_path))
    if has_finetuned_model:
        field_model = PretrainedSBERTBaseline(model_name=finetuned_model_path).model
        evaluate(
            "Proposed 1: SBERT + Hard Negative Mining",
            lambda split: score_embedding_triplets(field_model, split)[:2],
        )

    matcher = FieldWeightedMatcher(model_or_path=field_model)
    validation_pos, validation_neg = matcher.triplet_score_components(validation_triplets)
    matcher.optimize_field_weights(validation_pos, validation_neg)
    threshold = fit_f1_threshold(
        matcher.weighted_triplet_scores(validation_pos), matcher.weighted_triplet_scores(validation_neg)
    )
    test_pos, test_neg = matcher.triplet_score_components(df_test_triplets)
    metrics = compute_triplet_accuracy(
        matcher.weighted_triplet_scores(test_pos), matcher.weighted_triplet_scores(test_neg),
        threshold=threshold,
    )
    field_name = (
        "Proposed 2: SBERT + Field-Level Weighted (Full)"
        if has_finetuned_model else "Field-Level Weighted (Pre-trained)"
    )
    results.append({"Model": field_name, **metrics})
    df_results = pd.DataFrame(results)
    csv_path = RESULTS_DIR / "benchmark_results.csv"
    md_path = RESULTS_DIR / "benchmark_report.md"
    df_results.to_csv(csv_path, index=False)
    md_path.write_text(
        "# Resume–JD Matching Benchmark Results\n\n"
        f"{split_summary(train_triplets, validation_triplets, df_test_triplets)}\n\n"
        f"Field weights selected on validation: {matcher.weights}. "
        "The weighted matcher includes hybrid skill coverage and years of experience. "
        "Classification thresholds come from validation. Ties count as incorrect for Triplet Accuracy.\n\n"
        + df_results.to_markdown(index=False) + "\n",
        encoding="utf-8",
    )
    print(df_results.to_string(index=False))
    print(f"Reports saved to {csv_path} and {md_path}")
    return df_results
