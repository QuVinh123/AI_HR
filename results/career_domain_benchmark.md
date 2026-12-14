# CV–JD Career Domain Ranker Benchmark

- Source triplets fingerprint: `254ad63d0dafdf07`
- Fresh test fingerprint: `566e2163e72d3bd1`
- Original train/validation/test: 1364/198/392 triplets
- Original test triplets with at least one JD ID seen in original training: 379/392.
- Fresh validation/test: 372/800 triplets (seed 2718)
- Training-only domain supervision: 24 CV categories. The inference inputs are CV text, JD title and JD description.
- Fresh validation and test contain distinct CVs and JDs outside the full source triplet CSV, using document IDs and normalized exact content. Triplets retain heuristic relevance labels.
- Configurations selected on validation only, weighting fresh validation 70% and original validation 30%. Thresholds are selected on the corresponding validation cohort. Confidence intervals bootstrap CV IDs.
- Training data: Augmented (3137 triplets, 3263 additional JD texts). Original validation: 76.77%. Fresh validation: 71.51%.
- Selected settings: `{'title_weight': 10, 'classifier_c': np.float64(0.5), 'cv_temperature': np.float64(0.15), 'jd_temperature': np.float64(0.35), 'pairwise_weight': np.float64(0.5), 'skills_weight': np.float64(0.0), 'jd_body_limit': 950, 'score_mode': 'probability'}`

| Model                | Test cohort      |   Test triplets |   Correct triplets |   Triplet Acc (%) |   Tie (%) |   Avg Margin |   ROC-AUC |   Validation Threshold |   Accuracy (val threshold) (%) |   F1-Score (%) |   Precision (%) |   Recall (%) |   Triplet CI 95% lower (%) |   Triplet CI 95% upper (%) |
|:---------------------|:-----------------|----------------:|-------------------:|------------------:|----------:|-------------:|----------:|-----------------------:|-------------------------------:|---------------:|----------------:|-------------:|---------------------------:|---------------------------:|
| TF-IDF + Cosine      | Unseen CV        |             392 |                 68 |           17.3500 |    0.0000 |      -0.0832 |    0.2381 |                 0.0117 |                        50.0000 |        66.6700 |         50.0000 |     100.0000 |                    13.0100 |                    22.1900 |
| TF-IDF + Cosine      | Unseen CV and JD |             800 |                203 |           25.3700 |    0.0000 |      -0.0560 |    0.2889 |                 0.0128 |                        49.6900 |        66.3900 |         49.8400 |      99.3800 |                    21.5000 |                    29.1200 |
| Okapi BM25           | Unseen CV        |             392 |                145 |           36.9900 |    0.0000 |     -19.0271 |    0.3976 |                37.9185 |                        49.7400 |        66.0300 |         49.8700 |      97.7000 |                    31.3800 |                    42.6000 |
| Okapi BM25           | Unseen CV and JD |             800 |                272 |           34.0000 |    0.0000 |     -18.0113 |    0.3786 |                25.1321 |                        48.9400 |        65.4500 |         49.4600 |      96.7500 |                    30.3800 |                    37.5000 |
| Career Domain Ranker | Unseen CV        |             392 |                312 |           79.5900 |    0.0000 |       0.1887 |    0.7436 |                 0.0480 |                        60.8400 |        68.3800 |         57.3400 |      84.6900 |                    74.4900 |                    84.6900 |
| Career Domain Ranker | Unseen CV and JD |             800 |                557 |           69.6200 |    0.0000 |       0.0756 |    0.6665 |                 0.0291 |                        55.5600 |        68.4700 |         53.0600 |      96.5000 |                    65.7500 |                    73.3800 |
