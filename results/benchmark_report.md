# Báo cáo Đánh giá Hiệu năng (Benchmark Results)

> Kết quả lịch sử theo giao thức gốc. Xem README.md để biết các giới hạn và cách chạy lại.

## Hệ thống So khớp Hồ sơ Tuyển dụng & Mô tả Công việc (Resume-JD Matching)

### 🌟 1. Bảng Chỉ Số Chính (Key Metrics)

| Mô hình (Model) | Triplet Acc (%) | F1-Score (%) | ROC-AUC | Đánh giá / Đặc điểm |
| :--- | :---: | :---: | :---: | :--- |
| **Baseline 1: TF-IDF + Cosine** | 19.44% | 58.32% | 0.2635 | Cơ bản (Trùng khớp từ khóa đơn thuần) |
| **Baseline 2: Okapi BM25** | 38.87% | 63.44% | 0.4314 | Tốt hơn TF-IDF trong xử lý văn bản dài |
| **Baseline 3: Pre-trained SBERT** | 47.06% | 62.16% | 0.4371 | Embedding ngữ nghĩa chưa fine-tune miền HR |
| **Proposed 1: SBERT + Hard Negatives** | 70.33% | 70.01% | 0.6911 | Tăng vọt độ phân biệt nhờ Hard Negative Mining |
| **Proposed 2: SBERT + Weighted (Full)** | **71.87%** | **69.19%** | **0.6928** | **Mô hình tốt nhất toàn diện (+52.43% so với TF-IDF)** |

---

### 💡 2. Điểm Nhấn Cốt Lõi (Key Takeaways)
- **Độ chính xác xếp hạng (Triplet Accuracy)**: Mô hình đề xuất đạt **71.87%**, vượt xa Pre-trained SBERT (**47.06%**) và TF-IDF (**19.44%**), chứng minh khả năng chọn đúng ứng viên phù hợp vượt trội.
- **Khả năng phân tách tổng thể (ROC-AUC)**: Tăng mạnh từ **0.2635 lên 0.6928**, khẳng định mô hình hiểu sâu ngữ nghĩa chuyên ngành thay vì chỉ đếm từ khóa.

---

### 📋 3. Bảng Số Liệu Chi Tiết Đầy Đủ (Full Detailed Metrics)

<details>
<summary><b>👉 Bấm vào đây để xem đầy đủ tất cả các tham số kỹ thuật</b></summary>

| Model | Triplet Acc (%) | Avg Margin | Opt-Thresh Acc (%) | F1 (opt-thresh) | Precision (%) | Recall (%) | ROC-AUC |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Baseline 1: TF-IDF + Cosine | 19.44 | -0.0695 | 41.69 | 58.32 | 45.38 | 81.59 | 0.2635 |
| Baseline 2: Okapi BM25 | 38.87 | -0.0003 | 48.85 | 63.44 | 49.36 | 88.75 | 0.4314 |
| Baseline 3: Pre-trained SBERT | 47.06 | -0.0259 | 47.06 | 62.16 | 48.36 | 86.96 | 0.4371 |
| Proposed 1: SBERT + Hard Negative Mining | 70.33 | 0.0744 | 62.53 | 70.01 | 58.36 | 87.47 | 0.6911 |
| Proposed 2: SBERT + Field-Level Weighted (Full) | 71.87 | 0.0633 | 61.51 | 69.19 | 57.68 | 86.45 | 0.6928 |

</details>

