<div align="center">
  <img src="assets/ai-hr-cover.svg" width="100%" alt="AI_HR · So khớp CV với mô tả công việc">
  <p><em>Một CV phù hợp với vị trí nào? Một vị trí phù hợp với những CV nào?</em></p>
  <p><a href="requirements.txt"><img src="assets/ai-hr-python.svg" alt="Python 3.12"></a> <a href="app.py"><img src="assets/ai-hr-ui.svg" alt="UI Streamlit"></a> <a href="thu_nghiem_tang_benchmark_800.py"><img src="assets/ai-hr-model.svg" alt="Model LinearSVC"></a> <a href="results/AI_HR_so_sanh_test_800.csv"><img src="assets/ai-hr-score.svg" alt="Triplet Acc 75.88%"></a> <a href="app.py"><img src="assets/ai-hr-batch.svg" alt="Batch 10–100 CV"></a></p>
  <p><a href="#demo">🚀 Chạy thử</a>　 · 　<a href="#pipeline">🔀 Pipeline</a>　 · 　<a href="#results">📊 Kết quả</a>　 · 　<a href="results/career_domain_benchmark.md">📄 Báo cáo</a></p>
</div>

**AI_HR** đối chiếu kỹ năng và kinh nghiệm trong CV với mô tả công việc (JD). Bạn có thể xem từng câu liên quan trong hồ sơ, xếp hạng tới **100 CV** cho một vị trí hoặc tìm việc phù hợp trong danh sách mẫu.

<a id="pipeline"></a>

## Pipeline so khớp CV–JD

![CV và JD được tách thành các phần, đối chiếu ngữ nghĩa, kỹ năng và số năm kinh nghiệm, rồi tổng hợp thành điểm phù hợp.](assets/ai-hr-pipeline.svg)

**Một cặp CV–JD là đơn vị xử lý chung.** Khi sàng lọc, ứng dụng giữ nguyên JD và lần lượt chấm từng CV. Khi gợi ý việc làm, ứng dụng giữ nguyên CV và lần lượt chấm các JD mẫu. Cả hai danh sách đều được sắp theo điểm giảm dần.

<details>
<summary><strong>🔎 Từ văn bản đến điểm phù hợp</strong></summary>

1. **Đọc hồ sơ.** [Bộ đọc tệp](src/cv_loader.py) lấy văn bản từ PDF có lớp chữ, DOCX, TXT hoặc HTML. Người dùng cũng có thể dán trực tiếp nội dung CV và JD.
2. **Tách thông tin.** [Bộ tiền xử lý](src/data_preprocessing.py) chuẩn hóa văn bản, tách các phần của hồ sơ, nhận diện kỹ năng và ước tính số năm kinh nghiệm.
3. **So sánh ngữ nghĩa.** [FieldWeightedMatcher](src/field_weighted_matcher.py) dùng Sentence Transformers để mã hóa văn bản thành vector. Độ tương đồng cosine của từng phần được quy đổi về thang 0–100.
4. **Kiểm tra kỹ năng.** Hệ thống đối chiếu các kỹ năng nhận diện được trong JD với CV. Nếu CV có 3 trong 4 kỹ năng yêu cầu, độ phủ là **75%**. Ở mức này, điểm kỹ năng kết hợp 45% điểm ngữ nghĩa và 55% độ phủ. Khi không nhận diện được kỹ năng nào trong JD, hệ thống dùng toàn bộ điểm ngữ nghĩa.
5. **Giải thích kết quả.** Ở chế độ 1–1, người đọc có thể kiểm tra các câu liên quan và các kỹ năng chưa tìm thấy trong CV. Ở chế độ hàng loạt, người dùng có thể xuất bảng xếp hạng ra CSV.

</details>

<details>
<summary><strong>⚖️ Cách tính điểm cho một cặp CV–JD</strong></summary>

Ứng dụng dùng [FieldWeightedMatcher](src/field_weighted_matcher.py) để chấm từng cặp CV–JD. Các trọng số nội dung có thể điều chỉnh ở thanh bên.

| Thành phần | Trọng số mặc định trong điểm nội dung |
| :--- | ---: |
| Kỹ năng | 50% |
| Kinh nghiệm | 35% |
| Tóm tắt | 15% |

**Điểm phù hợp** = 85% × điểm nội dung + 15% × điểm đáp ứng số năm kinh nghiệm.

**Ví dụ minh họa** · Với 80 điểm kỹ năng, 70 điểm kinh nghiệm và 60 điểm tóm tắt, điểm nội dung là `80 × 0,50 + 70 × 0,35 + 60 × 0,15 = 73,5`. Nếu ứng viên vừa đủ số năm yêu cầu, phần thâm niên đạt 90 điểm. Điểm cuối cùng là **75,98/100** sau khi làm tròn.

[Xem trọng số và ngưỡng mặc định](src/config.py)

</details>

<a id="results"></a>

## Kết quả thực nghiệm

**LinearSVC với JD rút gọn xếp đúng 607/800 bộ ba**, nhiều hơn Career Domain Ranker 50 bộ ba. Cả CV lẫn JD trong tập kiểm thử đều mới.

![Triplet Accuracy · LinearSVC 75,88%, Career Domain Ranker 69,62%, BM25 34,00%, TF-IDF 25,37%](assets/ai-hr-benchmark.svg)

> Mỗi bộ ba gồm một CV và hai JD. Mô hình xếp đúng khi JD phù hợp theo quy tắc nhóm nghề có điểm cao hơn JD còn lại. Chỉ số này đo chất lượng xếp hạng theo nhãn quy tắc.

<details>
<summary><strong>🧪 Pipeline thử nghiệm LinearSVC</strong></summary>

Thử nghiệm này đánh giá khả năng xếp hạng hai JD cho cùng một CV. Điểm 75,88% là tỷ lệ xếp đúng trên toàn tập kiểm thử. Ứng dụng chấm từng cặp bằng quy trình so khớp ở trên.

| Giai đoạn | Cách thực hiện |
| --- | --- |
| Chuẩn bị | Tạo các bộ ba gồm CV, JD phù hợp và JD đối chứng. Kiểm tra trùng lặp theo ID và văn bản đã chuẩn hóa. |
| Biểu diễn JD | Tạo vector TF-IDF riêng cho tiêu đề và phần đầu mô tả. Thử hai giới hạn 300 và 950 ký tự cho phần mô tả. |
| Xếp hạng | Dùng LinearSVC để tính điểm theo nhóm nghề cho JD. So sánh phân bố nhóm nghề của CV và JD, đồng thời thử kết hợp với điểm Career Domain Ranker. |
| Chọn cấu hình | So sánh các cấu hình trên 372 bộ ba validation. |
| Kiểm thử | Áp dụng cấu hình đã chọn cho 800 bộ ba mới. Hai JD bằng điểm được tính là một lượt xếp sai. |

[Mã thử nghiệm](thu_nghiem_tang_benchmark_800.py) · [Bảng kết quả gốc](results/AI_HR_so_sanh_test_800.csv)

</details>

### Từ tập validation đến tập kiểm thử

| Mô hình | Validation (372) | Kiểm thử (800) | Xếp đúng trên tập kiểm thử |
| :--- | ---: | ---: | ---: |
| **LinearSVC · JD rút gọn** | **77,42%** | **75,88%** | **607** |
| Career Domain Ranker | 71,51% | 69,62% | 557 |

<details>
<summary><strong>📈 Chỉ số phân loại trên 800 bộ ba</strong></summary>

| Mô hình | ROC-AUC | Precision | Recall | F1 |
| :--- | ---: | ---: | ---: | ---: |
| Career Domain Ranker | **0,6665** | **53,06%** | 96,50% | **68,47%** |
| Okapi BM25 | 0,3786 | 49,84% | 96,75% | 65,80% |
| TF-IDF + Cosine | 0,2889 | 49,69% | **99,38%** | 66,25% |

Ngưỡng phân loại được chọn trên tập validation. Báo cáo LinearSVC với JD rút gọn chỉ công bố kết quả xếp hạng.

</details>

<a id="demo"></a>

<details open>
<summary><strong>🚀 Chạy thử trên Windows · Python 3.12</strong></summary>

Mở PowerShell và chạy các lệnh dưới đây. Nếu đã tải mã nguồn, mở thư mục chứa [app.py](app.py) và bỏ qua hai lệnh đầu tiên.

```powershell
git clone https://github.com/QuVinh123/AI_HR.git
cd AI_HR
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Lần chạy đầu cần Internet để tải mô hình `sentence-transformers/all-MiniLM-L6-v2`. Kho mã nguồn có sẵn ví dụ trong ứng dụng và báo cáo tổng hợp. Dữ liệu CV, bộ dữ liệu huấn luyện và các mô hình đã tinh chỉnh được giữ ngoài GitHub. Để tái lập thí nghiệm LinearSVC cần có dữ liệu gốc và checkpoint Career Domain Ranker.

Mở [localhost:8501](http://localhost:8501), chọn **So Khớp 1-1 Nhanh**, chọn CV và JD mẫu rồi nhấn **So Khớp & Đánh Giá Nhanh**.

</details>
