# Báo Cáo Nghiên Cứu Đa Mô Hình (Multi-Model Benchmark & Comparative Analysis)

> Kết quả lịch sử theo giao thức gốc. Xem README.md để biết các giới hạn và cách chạy lại.

## Đề tài: AI HR: Resume–JD Semantic Matching Using Sentence Embeddings & Contrastive Learning
*Cập nhật số liệu thực nghiệm: 17/10/2026*

---

### 🌟 1. Bảng Tổng Hợp Leaderboard Đa Mô Hình

Dưới đây là kết quả thực nghiệm được đo lường đồng bộ trên **391 mẫu kiểm thử (Test Triplets)** trích xuất từ tập dữ liệu thực tế:

| Xếp Hạng | Mô hình (Model) | Trạng Thái / Phương Pháp | Triplet Acc (%) | ROC-AUC | F1-Score (%) | Avg Margin | Latency (ms/CV) |
| :---: | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| 🥇 **#1** | **Fine-Tuned SBERT all-MiniLM-L6-v2** | Fine-Tuned (Hard Negatives) | **70.08%** | **0.6921** | **68.50%** | **+0.0745** | 110.18 ms |
| 🥈 **#2** | **Fine-Tuned BGE Small en-v1.5** | Fine-Tuned (Hard Negatives) | **68.03%** | **0.6597** | **67.14%** | **+0.0562** | 151.91 ms |
| 🥉 **#3** | **Pre-trained SBERT all-mpnet-base-v2** | Zero-Shot (Pre-trained 110M) | **48.59%** | **0.4882** | **63.62%** | -0.0052 | 528.48 ms |
| **#4** | **Pre-trained SBERT all-MiniLM-L6-v2** | Zero-Shot (Pre-trained 22M) | **46.04%** | **0.4830** | **63.62%** | -0.0084 | **50.46 ms** |
| **#5** | **Pre-trained BGE Small en-v1.5** | Zero-Shot (Pre-trained 33.5M) | **45.78%** | **0.4646** | **63.44%** | -0.0093 | 143.80 ms |

> **Hệ quy chiếu Baseline truyền thống (so sánh đối chứng)**:
> - **TF-IDF + Cosine**: Triplet Acc: `19.44%` \| ROC-AUC: `0.2635` \| F1: `58.32%`
> - **Okapi BM25**: Triplet Acc: `38.87%` \| ROC-AUC: `0.4314` \| F1: `63.44%`
> - **Proposed 2 (SBERT Fine-Tuned + Field-Weighted + YoE)**: Triplet Acc: **`71.87%`** \| ROC-AUC: **`0.6928`**

---

### 💡 2. Các Đóng Góp & Phân Tích Khoa Học Cốt Lõi (Key Research Findings)

#### 1️⃣ Sức mạnh của Huấn luyện Tương phản (Contrastive Fine-Tuning with Hard Negatives)
- **Bước nhảy vọt về độ chính xác**:
  - `all-MiniLM-L6-v2`: Tăng từ **46.04% lên 70.08%** (**+24.04%**).
  - `BGE Small en-v1.5`: Tăng từ **45.78% lên 68.03%** (**+22.25%**).
- **Độ phân tách ngữ nghĩa (Avg Margin)**:
  - Khi chưa fine-tune (Zero-shot), Margin của cả 3 mô hình đều mang giá trị **âm** (từ `-0.005` đến `-0.009`). Điều này chỉ ra rằng ở trạng thái mặc định, các mô hình ngôn ngữ lớn tổng quát thường xuyên bị nhầm lẫn và cho điểm các JD khác ngành (nhưng chung từ vựng phụ) cao hơn cả JD đúng ngành.
  - Sau khi fine-tune với **Hard Negative Mining**, Margin đảo chiều thành **dương (+0.0745 và +0.0562)**, chứng minh mô hình đã học được ranh giới ngữ nghĩa thực sự giữa các lĩnh vực chuyên môn.

#### 2️⃣ Phân tích Đánh đổi giữa Độ chính xác và Độ trễ (Accuracy vs. Latency Trade-Off)
- **all-MiniLM-L6-v2 (22M params)** là kiến trúc **tối ưu toàn diện nhất**:
  - Đạt độ chính xác Triplet cao nhất (**70.08%**).
  - Tốc độ suy luận nhanh gấp **5 lần** so với MPNet (chỉ ~110 ms/CV trên CPU so với 528 ms/CV của MPNet).
  - Kích thước mô hình siêu nhẹ (~90MB), rất lý tưởng để triển khai vào production hoặc các ứng dụng web HR sàng lọc hàng loạt ứng viên real-time.
- **all-mpnet-base-v2 (110M params)**:
  - Đạt kết quả Zero-shot tốt nhất (**48.59%**), cho thấy mô hình lớn có khả năng khái quát hóa tổng quát tốt hơn trước khi fine-tune.
  - Tuy nhiên, độ trễ suy luận trên CPU lên tới **528.48 ms/CV** (hơn nửa giây cho mỗi ứng viên). Nếu phải sàng lọc hàng nghìn CV, chi phí phần cứng sẽ tăng đáng kể.

---

### 🔬 3. Đề Xuất Cho Bài Báo / Luận Văn Khoa Học

1. **Về lựa chọn Backbone Model**:
   - Bài nghiên cứu nên chọn **Sentence-BERT all-MiniLM-L6-v2** làm backbone chính kết hợp với cơ chế **Field-Weighted Multi-Section Matching** (đạt đỉnh cao **71.87%** Triplet Acc).
2. **Về mặt lý luận thực nghiệm**:
   - Đưa bảng số liệu trên vào chương **Experiments & Results** để làm nổi bật 2 luận điểm:
     - *Luận điểm 1*: Các mô hình Transformer dù lớn (như MPNet 110M) nếu không được tinh chỉnh miền (domain adaptation) thì vẫn chỉ đạt dưới 50% độ chính xác xếp hạng trong tuyển dụng.
     - *Luận điểm 2*: Tinh chỉnh tương phản kết hợp khai phá mẫu âm khó (Hard Negative Mining) là chìa khóa then chốt giúp mô hình nhỏ (22M params) vượt trội mô hình lớn gấp 5 lần.
