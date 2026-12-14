"""Train a supervised CV–JD ranker and benchmark it on held-out documents."""

import argparse
from dataclasses import asdict, replace
from itertools import product
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from src.baselines import BM25Baseline, TFIDFBaseline
from src.config import CAREER_DOMAIN_MODEL_PATH, JD_FILE_PATH, OUTPUT_DIR, RESULTS_DIR
from src.cv_loader import extract_text_from_file
from src.data_preprocessing import clean_text, load_preprocessed_datasets
from src.dataset_generator import generate_contrastive_triplets, identify_jd_category
from src.evaluate import (
    TEXT_COLUMNS, _score_pairs, compute_triplet_accuracy, dataset_fingerprint,
    fit_f1_threshold, split_triplets,
)
from src.hybrid_ranker import CareerDomainRanker, RankerSettings

FRESH_SEED = 2718
BENCHMARK_NAME = "career_domain_benchmark"


def _content_key(text: str) -> str:
    return " ".join(text.casefold().split())


def new_document_sets(original: pd.DataFrame):
    """Create fixed training, validation and test cohorts outside the original triplet CSV."""
    cvs, jds = load_preprocessed_datasets(jd_sample_n=4500, parse_sections=False)
    original_cvs = set(original["cv_full_text"].map(_content_key))
    original_jds = {
        _content_key(text) for column in TEXT_COLUMNS[1:] for text in original[column]
    }
    old_jd_ids = set(original[["pos_jd_id", "neg_jd_id"]].to_numpy().ravel())

    cvs = cvs.assign(content_key=cvs["clean_full_text"].map(_content_key))
    cvs = cvs[~cvs["ID"].isin(original["cv_id"]) & ~cvs["content_key"].isin(original_cvs)]
    cvs = cvs.drop_duplicates("ID").drop_duplicates("content_key")
    held_out_cvs = cvs.sample(n=600, random_state=FRESH_SEED).reset_index(drop=True)
    training_cvs = cvs[~cvs["ID"].isin(held_out_cvs["ID"])]

    jds = jds.assign(content_key=jds["clean_description"].map(_content_key))
    jds = jds[~jds["job_id"].isin(old_jd_ids) & ~jds["content_key"].isin(original_jds)]
    jds = jds[jds["content_key"].ne("")].drop_duplicates("job_id").drop_duplicates("content_key")
    jds = jds.sample(frac=1, random_state=FRESH_SEED).reset_index(drop=True)
    cut = len(jds) // 3
    training_jds = pd.read_csv(JD_FILE_PATH, usecols=["job_id", "title", "description"], nrows=13500)
    training_jds = training_jds.dropna(subset=["job_id", "title", "description"])
    training_jds = training_jds[~training_jds["job_id"].isin(old_jd_ids | set(jds["job_id"]))]
    training_jds["clean_title"] = training_jds["title"].map(clean_text)
    training_jds["clean_description"] = training_jds["description"].map(clean_text)
    training_jds["content_key"] = training_jds["clean_description"].map(_content_key)
    training_jds = training_jds[
        training_jds["content_key"].ne("") & ~training_jds["content_key"].isin(original_jds | set(jds["content_key"]))
    ].drop_duplicates("job_id").drop_duplicates("content_key")
    training_jds = training_jds.sample(n=min(4000, len(training_jds)), random_state=FRESH_SEED)
    training_jds = training_jds.assign(jd_category=[
        identify_jd_category(title, desc)
        for title, desc in training_jds[["clean_title", "clean_description"]].itertuples(index=False, name=None)
    ])
    return (
        generate_contrastive_triplets(training_cvs, training_jds, 2, save=False),
        training_jds,
        generate_contrastive_triplets(held_out_cvs.iloc[:200], jds.iloc[:cut], 2, save=False),
        generate_contrastive_triplets(held_out_cvs.iloc[200:], jds.iloc[cut:], 2, save=False),
    )


def validation_candidates(model, validation, fresh_validation, training_source: str):
    """Score a fitted profile on both validation cohorts."""
    initial = model.settings
    regular = model.triplet_components(validation)
    fresh = model.triplet_components(fresh_validation)
    candidates = []
    temperatures = (0.07, 0.15, 0.35) if training_source == "Augmented" else (0.15, 0.35)
    modes = ("probability", "cosine", "margin", "reciprocal_rank") if training_source == "Augmented" else ("probability",)
    for cv_temp, jd_temp, pairwise, skills, mode in product(
        temperatures, temperatures, (0.0, 0.5, 1.0), (0.0, 0.08), modes,
    ):
        settings = replace(
            initial, cv_temperature=cv_temp, jd_temperature=jd_temp,
            pairwise_weight=pairwise, skills_weight=skills, score_mode=mode,
        )
        regular_scores = [model.combine(components, settings) for components in regular]
        fresh_scores = [model.combine(components, settings) for components in fresh]
        regular_acc = np.mean(regular_scores[0] > regular_scores[1])
        fresh_acc = np.mean(fresh_scores[0] > fresh_scores[1])
        objective = 0.7 * fresh_acc + 0.3 * regular_acc
        candidates.append({
            **asdict(settings), "Training data": training_source,
            "Original validation (%)": 100 * regular_acc, "Fresh validation (%)": 100 * fresh_acc,
            "Selection objective (%)": 100 * objective,
        })
    return pd.DataFrame(candidates)


def _cluster_interval(triplets, successes):
    groups, _ = pd.factorize(triplets["cv_id"])
    group_correct = np.bincount(groups, weights=successes)
    group_total = np.bincount(groups)
    draws = np.random.default_rng(FRESH_SEED).integers(0, len(group_total), (2000, len(group_total)))
    rates = group_correct[draws].sum(axis=1) / group_total[draws].sum(axis=1)
    return np.round(np.percentile(rates, [2.5, 97.5]) * 100, 2)


def _metrics(name, cohort, score, validation, test):
    threshold = fit_f1_threshold(*score(validation))
    pos, neg = score(test)
    correct = np.greater(pos, neg)
    low, high = _cluster_interval(test, correct)
    return {
        "Model": name, "Test cohort": cohort, "Test triplets": len(test), "Correct triplets": int(correct.sum()),
        **compute_triplet_accuracy(pos, neg, threshold=threshold),
        "Triplet CI 95% lower (%)": low, "Triplet CI 95% upper (%)": high,
    }


def benchmark(train, validation, test, fresh_validation, fresh_test, model):
    tfidf = TFIDFBaseline()
    bm25 = BM25Baseline()
    for baseline, columns in [(tfidf, TEXT_COLUMNS), (bm25, TEXT_COLUMNS[1:])]:
        baseline.fit(list(dict.fromkeys(train[list(columns)].to_numpy().ravel())))

    models = {
        "TF-IDF + Cosine": lambda frame: _score_pairs(frame, tfidf.compute_similarity),
        "Okapi BM25": lambda frame: _score_pairs(frame, bm25.compute_score),
        "Career Domain Ranker": model.score_triplets,
    }
    rows = []
    for name, score in models.items():
        for cohort, val, held_out in [
            ("Unseen CV", validation, test), ("Unseen CV and JD", fresh_validation, fresh_test),
        ]:
            rows.append(_metrics(name, cohort, score, val, held_out))
    return pd.DataFrame(rows)


def finish_benchmark(original, train, validation, test, fresh_validation, fresh_test, model, best):
    joblib.dump(model, CAREER_DOMAIN_MODEL_PATH, compress=3)
    report = benchmark(train, validation, test, fresh_validation, fresh_test, model)
    report.to_csv(RESULTS_DIR / f"{BENCHMARK_NAME}.csv", index=False)
    train_jd_ids = set(train[["pos_jd_id", "neg_jd_id"]].to_numpy().ravel())
    shared_jd_count = test[["pos_jd_id", "neg_jd_id"]].isin(train_jd_ids).any(axis=1).sum()
    (RESULTS_DIR / f"{BENCHMARK_NAME}.md").write_text(
        "# CV–JD Career Domain Ranker Benchmark\n\n"
        f"- Source triplets fingerprint: `{dataset_fingerprint(original)}`\n"
        f"- Fresh test fingerprint: `{dataset_fingerprint(fresh_test)}`\n"
        f"- Original train/validation/test: {len(train)}/{len(validation)}/{len(test)} triplets\n"
        f"- Original test triplets with at least one JD ID seen in original training: {shared_jd_count}/{len(test)}.\n"
        f"- Fresh validation/test: {len(fresh_validation)}/{len(fresh_test)} triplets (seed {FRESH_SEED})\n"
        f"- Training-only domain supervision: {len(model.cv_model.classes_)} CV categories. "
        "The inference inputs are CV text, JD title and JD description.\n"
        "- Fresh validation and test contain distinct CVs and JDs outside the full source triplet CSV, "
        "using document IDs and normalized exact content. Triplets retain heuristic relevance labels.\n"
        "- Configurations selected on validation only, weighting fresh validation 70% and original validation 30%. "
        "Thresholds are selected on the corresponding validation cohort. Confidence intervals bootstrap CV IDs.\n"
        f"- Training data: {best['Training data']}. "
        f"Original validation: {best['Original validation (%)']:.2f}%. "
        f"Fresh validation: {best['Fresh validation (%)']:.2f}%.\n"
        f"- Selected settings: `{asdict(model.settings)}`\n\n"
        + report.to_markdown(index=False, floatfmt=".4f") + "\n",
        encoding="utf-8",
    )
    print(report.to_string(index=False), flush=True)


def train_and_select(original_validation_csv: Path | None = None):
    original = pd.read_csv(OUTPUT_DIR / "triplets_dataset.csv")
    train, validation, test = split_triplets(original)
    extra_train, jd_domains, fresh_validation, fresh_test = new_document_sets(original)
    combined_train = pd.concat([train, extra_train], ignore_index=True)
    usable_jds = int(jd_domains["jd_category"].isin(combined_train["cv_category"]).sum())
    print(f"Original train/validation/test: {len(train)}/{len(validation)}/{len(test)}", flush=True)
    print(f"New CV and JD validation/test: {len(fresh_validation)}/{len(fresh_test)}", flush=True)
    original_models = {}
    candidates = []
    if original_validation_csv is None:
        for title_weight, c in product((2, 10), (0.5, 2.0)):
            initial = RankerSettings(title_weight=title_weight, classifier_c=c)
            print(f"Training original dataset, title weight {title_weight}, SVM C={c}...", flush=True)
            model = CareerDomainRanker(initial).fit(train)
            candidates.append(validation_candidates(model, validation, fresh_validation, "Original"))
            original_models[(title_weight, c)] = model
    else:
        source = pd.read_csv(original_validation_csv)
        candidates.append(source.assign(jd_body_limit=3200, score_mode="probability", **{"Training data": "Original"}))

    print(f"Training augmented dataset: {len(combined_train)} triplets and {usable_jds} labeled JD texts.", flush=True)
    initial = RankerSettings(title_weight=10, classifier_c=0.5, jd_body_limit=950)
    augmented = CareerDomainRanker(initial).fit(combined_train, jd_domains)
    candidates.append(validation_candidates(augmented, validation, fresh_validation, "Augmented"))
    candidates = pd.concat(candidates, ignore_index=True).sort_values(
        ["Selection objective (%)", "Fresh validation (%)", "Original validation (%)"],
        ascending=False, kind="stable",
    ).reset_index(drop=True)
    candidates.to_csv(RESULTS_DIR / f"{BENCHMARK_NAME}_validation.csv", index=False)
    best = candidates.iloc[0]
    values = {field: best[field] for field in asdict(RankerSettings())}
    for field in ("title_weight", "jd_body_limit"):
        values[field] = int(values[field])
    settings = RankerSettings(**values)
    if best["Training data"] == "Augmented":
        model = augmented
        best = best.copy()
        best["Training data"] = f"Augmented ({len(combined_train)} triplets, {usable_jds} additional JD texts)"
    else:
        model = original_models.get((settings.title_weight, settings.classifier_c))
        if model is None:
            model = CareerDomainRanker(settings).fit(train)
    model.settings = settings
    print(f"Selected {settings}, validation {best['Original validation (%)']:.2f}% "
          f"(original), {best['Fresh validation (%)']:.2f}% (fresh).", flush=True)
    return original, train, validation, test, fresh_validation, fresh_test, model, best


def run():
    finish_benchmark(*train_and_select())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cv_file", type=Path, help="Score a single pair with the saved ranker")
    parser.add_argument("--jd_title")
    parser.add_argument("--jd_file", type=Path)
    args = parser.parse_args()
    with threadpool_limits(limits=4):
        if args.cv_file is None and args.jd_file is None and args.jd_title is None:
            run()
            return
        if not all((args.cv_file, args.jd_title, args.jd_file)):
            parser.error("Provide --cv_file, --jd_title and --jd_file together.")
        cv, jd = (extract_text_from_file(path) for path in (args.cv_file, args.jd_file))
        if not cv.strip() or not jd.strip() or not args.jd_title.strip():
            parser.error("CV text, JD description and JD title must be non-empty.")
        ranker = joblib.load(CAREER_DOMAIN_MODEL_PATH)
        print(f"CV–JD relevance score: {ranker.score(cv, args.jd_title, jd):.4f} / 1")


if __name__ == "__main__":
    main()
