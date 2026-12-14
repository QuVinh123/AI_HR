"""Evaluate short-JD text classifiers on the existing AI HR CV-and-JD holdout."""

from itertools import product

import joblib
import numpy as np
import pandas as pd
from scipy.sparse import hstack
from scipy.special import softmax
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.naive_bayes import ComplementNB
from sklearn.svm import LinearSVC
from threadpoolctl import threadpool_limits

from run_career_domain_benchmark import new_document_sets
from src.config import CAREER_DOMAIN_MODEL_PATH, OUTPUT_DIR, RESULTS_DIR
from src.evaluate import dataset_fingerprint, split_triplets
from src.hybrid_ranker import _text


def unique_values(items):
    indices, values = pd.factorize(np.asarray(items, dtype=object))
    return indices, list(values)


def pair_inputs(frame):
    cvs, jds = [], []
    for label in ("pos", "neg"):
        cvs.extend(_text(cv, 7500) for cv in frame["cv_full_text"])
        jds.extend(
            (_text(t, 240), _text(b, 950))
            for t, b in frame[[f"{label}_jd_title", f"{label}_jd_full_text"]].fillna("").itertuples(index=False, name=None)
        )
    return cvs, jds


class ShortJobFeatures:
    def __init__(self, body_limit, binary):
        self.body_limit = body_limit
        self.vector = CountVectorizer if binary else TfidfVectorizer
        self.title = self.vector(ngram_range=(1, 2), min_df=1, **({"binary": True} if binary else {}))
        self.body = self.vector(ngram_range=(1, 2), min_df=2, **({"binary": True} if binary else {}))

    def fit(self, documents):
        title, body = zip(*documents)
        self.title.fit(title)
        self.body.fit([item[:self.body_limit] for item in body])
        return self

    def transform(self, documents):
        # Factorize integer indices before vectorizing repeated postings.
        index, unique = pd.factorize(pd.Series(documents, dtype=object))
        title, body = zip(*unique)
        features = hstack([self.title.transform(title) * 1.5,
                           self.body.transform([item[:self.body_limit] for item in body])], format="csr")
        return features[index]


def cv_margins(model, vectorizer, texts):
    indices, unique = unique_values(texts)
    return model.decision_function(vectorizer.transform(unique))[indices]


def jd_margins(model, features):
    if isinstance(model, ComplementNB):
        return model.predict_log_proba(features)
    return model.decision_function(features)


def triplet_scores(cv, jd, cv_temp, jd_temp, mix, baseline):
    cv_weights = softmax(cv / cv_temp, axis=1)
    jd_weights = softmax(jd / jd_temp, axis=1)
    affinity = np.einsum("ij,ij->i", cv_weights, jd_weights)
    return (1 - mix) * affinity + mix * baseline


def split_scores(scores):
    return np.split(scores, 2)


def accuracy(scores):
    pos, neg = split_scores(scores)
    return float(np.mean(pos > neg))


def aligned(margins, model, classes):
    positions = {category: i for i, category in enumerate(model.classes_)}
    indices = [positions[category] for category in classes]
    return margins[:, indices]


def run():
    original = pd.read_csv(OUTPUT_DIR / "triplets_dataset.csv")
    train, _, _ = split_triplets(original)
    extra, domains, validation, test = new_document_sets(original)
    assert dataset_fingerprint(original) == "254ad63d0dafdf07"
    assert dataset_fingerprint(test) == "566e2163e72d3bd1"
    combined = pd.concat([train, extra], ignore_index=True)
    cvs = combined[["cv_full_text", "cv_category"]].drop_duplicates()
    baseline = joblib.load(CAREER_DOMAIN_MODEL_PATH)
    classes = baseline.cv_model.classes_
    domain_docs = domains[domains["jd_category"].isin(classes)]
    training_jds = [
        (_text(t, 240), _text(b, 950))
        for t, b in domain_docs[["clean_title", "clean_description"]].itertuples(index=False, name=None)
    ]
    validation_cv, validation_jd = pair_inputs(validation)
    base_val = np.concatenate(baseline.score_triplets(validation))
    print(f"Baseline strict validation: {accuracy(base_val):.2%}; {len(training_jds)} JD training texts", flush=True)
    vocab = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=85000, sublinear_tf=True)
    cv_matrix = vocab.fit_transform([_text(x, 7500) for x in cvs["cv_full_text"]])
    cv_svm = LinearSVC(C=2, class_weight="balanced", max_iter=5000, random_state=42).fit(cv_matrix, cvs["cv_category"])
    cv_models = {
        "saved CV SVM": (baseline.cv_model, baseline.cv_features),
        "word CV SVM": (cv_svm, vocab),
    }
    cv_val = {
        name: aligned(cv_margins(model, vectorizer, validation_cv), model, classes)
        for name, (model, vectorizer) in cv_models.items()
    }
    candidates = []
    best_key = (accuracy(base_val),)
    best = None
    for limit, binary in product((300, 950), (True, False)):
        vectorizer = ShortJobFeatures(limit, binary).fit(training_jds)
        train_matrix = vectorizer.transform(training_jds)
        val_matrix = vectorizer.transform(validation_jd)
        learners = [
            ("LinearSVC C=0.5", LinearSVC(C=0.5, max_iter=5000, random_state=42)),
            ("LinearSVC C=4", LinearSVC(C=4, max_iter=5000, random_state=42)),
        ]
        if binary:
            learners.append(("ComplementNB", ComplementNB(alpha=0.1)))
        for tag, model in learners:
            model.fit(train_matrix, domain_docs["jd_category"])
            jd_val = aligned(jd_margins(model, val_matrix), model, classes)
            model_best = 0
            for cv_name, ctemp, jtemp, mix in product(cv_models, (0.1, 0.25), (0.15, 0.4, 1.0), (0, 0.25, 0.5)):
                scores = triplet_scores(cv_val[cv_name], jd_val, ctemp, jtemp, mix, base_val)
                acc = accuracy(scores)
                model_best = max(model_best, acc)
                info = {
                    "JD model": tag, "JD body characters": limit, "Binary term features": binary,
                    "CV model": cv_name, "CV temperature": ctemp, "JD temperature": jtemp,
                    "Baseline score weight": mix, "Strict validation Triplet Acc (%)": acc * 100,
                }
                candidates.append(info)
                key = (acc,)
                if key > best_key:
                    best_key = key
                    best = info, model, vectorizer
            print(f"{tag} | body {limit} | binary {binary} | best validation {model_best:.2%}", flush=True)
    pd.DataFrame(candidates).sort_values(
        "Strict validation Triplet Acc (%)", ascending=False, kind="stable"
    ).to_csv(RESULTS_DIR / "strict_holdout_validation_candidates.csv", index=False)
    if best is None:
        print("No candidate improved on the validation baseline. Test was kept unopened for the new variants.", flush=True)
        return
    info, model, vectorizer = best
    print(f"Frozen candidate: {info}", flush=True)
    tcvs, tjds = pair_inputs(test)
    cv_model, cv_vec = cv_models[info["CV model"]]
    cv_test = aligned(cv_margins(cv_model, cv_vec, tcvs), cv_model, classes)
    jd_test = aligned(jd_margins(model, vectorizer.transform(tjds)), model, classes)
    base_test = np.concatenate(baseline.score_triplets(test)) if info["Baseline score weight"] else 0
    test_scores = triplet_scores(
        cv_test, jd_test, info["CV temperature"], info["JD temperature"], info["Baseline score weight"], base_test
    )
    p, n = split_scores(test_scores)
    correct = int(np.count_nonzero(p > n))
    if info["Baseline score weight"]:
        bp, bn = split_scores(base_test)
        base_ok = bp > bn
        new_ok = p > n
        print(f"Corrected: {np.count_nonzero(new_ok & ~base_ok)}; regressed: {np.count_nonzero(base_ok & ~new_ok)}", flush=True)
    print(f"SAME STRICT TEST: {correct}/{len(test)}, Triplet Accuracy {accuracy(test_scores):.2%}", flush=True)


if __name__ == "__main__":
    with threadpool_limits(limits=4):
        run()
