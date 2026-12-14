# Benchmark lại các baseline

Giao thức: cv-holdout-v2. Dữ liệu: CSV triplets đi kèm dự án.

Triplets train/validation/test: 1364/198/392. CV identities and exact normalized duplicates are held out. Test triplets with a JD ID seen in training: 379/392. Relevance labels are generated heuristically.

Chấm trên 392 triplets với ngưỡng F1 chọn ở validation. Kết quả phản ánh mức độ khớp với nhãn sinh theo quy tắc. Ảnh hưởng của fine-tuning trên toàn bộ tập train cần một lượt huấn luyện riêng.

| Model                              |   Triplet Acc (%) |   Tie (%) |   ROC-AUC |   Validation Threshold |   Accuracy (val threshold) (%) |   F1-Score (%) |   Precision (%) |   Recall (%) |
|:-----------------------------------|------------------:|----------:|----------:|-----------------------:|-------------------------------:|---------------:|----------------:|-------------:|
| TF-IDF + Cosine                    |             17.35 |         0 |    0.2381 |              0.0116801 |                          50    |          66.67 |           50    |       100    |
| Okapi BM25                         |             36.99 |         0 |    0.3976 |             37.9185    |                          49.74 |          66.03 |           49.87 |        97.7  |
| Pre-trained SBERT all-MiniLM-L6-v2 |             39.29 |         0 |    0.4111 |              0.180198  |                          49.11 |          65.81 |           49.55 |        97.96 |
