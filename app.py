from html import escape
import time
import joblib
import streamlit as st
import pandas as pd
import plotly.graph_objects as go
from src.config import (
    CAREER_DOMAIN_MODEL_PATH, CV_FILE_PATH, DEFAULT_FIELD_WEIGHTS, DEFAULT_SBERT_MODEL, MODEL_SAVE_DIR,
    RESULTS_DIR, SEMANTIC_SCORE_WEIGHT, YOE_SCORE_WEIGHT, has_model_checkpoint,
)
from sentence_transformers import SentenceTransformer
from src.cv_loader import extract_text_from_file
from src.field_weighted_matcher import FieldWeightedMatcher
from src.baselines import TFIDFBaseline

# ==============================================================================
# PAGE CONFIGURATION & CUSTOM STYLING
# ==============================================================================
st.set_page_config(
    page_title="AI HR: Resume–JD Semantic Matcher & Screening Platform",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700&display=swap');
    
    html, body, [class*="css"] {
        font-family: 'Plus Jakarta Sans', sans-serif;
    }
    
    .hero-banner {
        background: linear-gradient(135deg, #1e3c72 0%, #2a5298 50%, #7928ca 100%);
        padding: 24px 30px;
        border-radius: 14px;
        color: white;
        margin-bottom: 22px;
        box-shadow: 0 8px 24px rgba(30, 60, 114, 0.15);
    }
    .hero-title {
        font-size: 2.0rem;
        font-weight: 700;
        margin-bottom: 6px;
        color: #ffffff;
    }
    .hero-subtitle {
        font-size: 0.98rem;
        opacity: 0.92;
        font-weight: 400;
        line-height: 1.5;
    }
    .badge-pill {
        display: inline-block;
        background: rgba(255, 255, 255, 0.18);
        border: 1px solid rgba(255, 255, 255, 0.3);
        padding: 3px 12px;
        border-radius: 20px;
        font-size: 0.8rem;
        margin-right: 6px;
        margin-top: 8px;
    }
    .metric-card {
        background: #ffffff;
        border: 1px solid #e2e8f0;
        border-radius: 12px;
        padding: 16px;
        text-align: center;
        box-shadow: 0 2px 8px rgba(0,0,0,0.03);
    }
    .metric-label {
        font-size: 0.82rem;
        color: #64748b;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.5px;
    }
    .metric-value {
        font-size: 1.75rem;
        font-weight: 700;
        color: #1e293b;
        margin-top: 4px;
    }
    .tech-box {
        background: #f8fafc;
        border-left: 4px solid #1e3c72;
        border-radius: 0 10px 10px 0;
        padding: 14px 18px;
        margin-bottom: 14px;
    }
    .tech-formula {
        background: #0f172a;
        color: #38bdf8;
        padding: 12px 16px;
        border-radius: 8px;
        font-family: monospace;
        font-size: 0.92rem;
        margin: 10px 0;
    }
    .skill-tag-matched {
        display: inline-block;
        background-color: #ecfdf5;
        color: #065f46;
        padding: 4px 12px;
        border-radius: 16px;
        font-size: 0.82rem;
        font-weight: 600;
        margin: 3px;
        border: 1px solid #a7f3d0;
    }
    .skill-tag-missing {
        display: inline-block;
        background-color: #fef2f2;
        color: #991b1b;
        padding: 4px 12px;
        border-radius: 16px;
        font-size: 0.82rem;
        font-weight: 600;
        margin: 3px;
        border: 1px solid #fecaca;
    }
    .skill-tag-extra {
        display: inline-block;
        background-color: #eff6ff;
        color: #1e40af;
        padding: 4px 12px;
        border-radius: 16px;
        font-size: 0.82rem;
        font-weight: 500;
        margin: 3px;
        border: 1px solid #bfdbfe;
    }
    .yoe-banner {
        background: #f8fafc;
        border: 1px solid #cbd5e1;
        border-radius: 10px;
        padding: 12px 18px;
        margin-top: 8px;
        margin-bottom: 14px;
    }
</style>
""", unsafe_allow_html=True)

# ==============================================================================
# AVAILABLE MODELS & CACHING
# ==============================================================================
AVAILABLE_MODELS = {
    label: str(path)
    for label, path in {
        "SBERT all-MiniLM-L6-v2 (Fine-Tuned)": MODEL_SAVE_DIR / "sbert_hard_negatives",
        "BGE Small en-v1.5 (Fine-Tuned)": MODEL_SAVE_DIR / "bge_small_en_v1_5_finetuned",
    }.items()
    if has_model_checkpoint(path)
}
AVAILABLE_MODELS["Pre-trained SBERT (Zero-Shot)"] = DEFAULT_SBERT_MODEL
CAREER_DOMAIN_LABEL = "Xếp hạng theo nhóm nghề (TF-IDF + SVM)"


@st.cache_resource
def load_embedding_model(model_path: str):
    return SentenceTransformer(model_path)


@st.cache_resource
def load_career_domain_ranker():
    return joblib.load(CAREER_DOMAIN_MODEL_PATH)


@st.cache_data
def load_sample_cv_pool(n_samples: int = 50):
    """Loads a realistic pool of N candidate resumes from Resume.csv."""
    candidates = []
    if CV_FILE_PATH.is_file():
        try:
            df = pd.read_csv(CV_FILE_PATH, usecols=['Category', 'Resume_str']).dropna()
            df = df[df['Resume_str'].str.strip().ne('')]
            by_category = df.groupby('Category').cumcount()
            sampled = df.loc[by_category.sort_values(kind='stable').index].head(n_samples).reset_index(drop=True)
            for idx, row in sampled.iterrows():
                cid = f"CV-{row['Category'][:4].upper()}-{idx+1:03d}"
                cname = f"Candidate #{idx+1} ({row['Category']})"
                text = str(row['Resume_str']) if pd.notna(row['Resume_str']) else ""
                if text.strip():
                    candidates.append({"id": cid, "name": cname, "category": row['Category'], "text": text})
            if candidates:
                return candidates
        except (OSError, ValueError) as exc:
            st.warning(f"Không thể đọc tập CV mẫu: {exc}")

    for i in range(1, n_samples + 1):
        candidates.append({
            "id": f"CAND-{i:03d}",
            "name": f"Sample Candidate #{i}",
            "category": "Technology",
            "text": f"Candidate #{i} with experience in Python, Machine Learning, SQL, and Software Development."
        })
    return candidates


# Sample Datasets for Demo
SAMPLE_JDS = {
    "Senior AI / Machine Learning Engineer": """Job Title: Senior AI / Machine Learning Engineer
Department: Artificial Intelligence Research & Development

Job Description:
We are seeking an experienced Senior AI/ML Engineer to build state-of-the-art Natural Language Processing (NLP) models, Sentence Embeddings, and semantic retrieval search engines.

Responsibilities:
- Design, train, and fine-tune transformer embedding models (Sentence-BERT, Bi-Encoders) using contrastive learning.
- Build automated data parsing and feature extraction pipelines for text documents.
- Deploy PyTorch deep learning models into scalable production services using REST APIs and Docker.
- Collaborate with backend engineers to integrate Vector Databases (FAISS, Qdrant) for high-speed dense retrieval.

Required Qualifications & Skills:
- 3+ years experience in Machine Learning, NLP, and Deep Learning.
- Strong proficiency in Python, PyTorch, Transformers, HuggingFace, Scikit-learn.
- Experience with Sentence Embeddings, Contrastive Learning, Vector Search.
- Solid background in SQL, Git, Docker, REST APIs, and MLOps best practices.""",

    "Senior Java Backend Developer": """Job Title: Senior Java Backend Developer
Company: Financial Tech Systems

Job Description:
Looking for an experienced Senior Java Developer to architect high-throughput microservices for our payment processing backend.

Responsibilities:
- Develop robust, scalable microservices using Java, Spring Boot, and Spring Cloud.
- Design database schemas and optimize query performance on PostgreSQL and Redis.
- Implement Kafka event-driven messaging pipelines.
- Write unit tests and maintain CI/CD pipelines on AWS.

Required Skills:
- 4+ years Java development experience (Spring Boot, Hibernate).
- Hands-on experience with MySQL, PostgreSQL, Redis, Kafka.
- Experience with Docker, Kubernetes, AWS, Jenkins, REST APIs.""",

    "Senior Data Analyst & BI Specialist": """Job Title: Senior Data Analyst & BI Specialist
Company: E-commerce Analytics Corp

Job Description:
Seeking a Senior Data Analyst to lead data visualization, business intelligence dashboards, and exploratory data mining.

Responsibilities:
- Build executive KPI dashboards using Power BI and Tableau.
- Write complex SQL queries for ETL data extraction and aggregation.
- Perform statistical modeling and predictive analysis using Python and Pandas.
- Present insights to stakeholders to drive strategic decision making.

Required Skills:
- 3+ years in Data Analysis, Business Intelligence, Data Mining.
- Expert in SQL, Python, Pandas, Power BI, Tableau, Excel.
- Strong communication, problem solving, and presentation skills.""",

    "Human Resources (HR) Manager": """Job Title: Human Resources (HR) Manager
Company: Global Enterprise

Job Description:
We are looking for an HR Manager to oversee talent acquisition, employee relations, performance management, and HR policy compliance.

Responsibilities:
- Lead end-to-end recruitment and candidate screening process.
- Manage employee onboarding, talent retention, and performance appraisals.
- Ensure compliance with labor laws and HR regulations.

Required Skills:
- 5+ years experience in HR Management or Talent Acquisition.
- Strong knowledge of HR processes, labor laws, payroll, and employee relations.
- Excellent interpersonal, leadership, and communication skills."""
}

SAMPLE_CVS = {
    "Candidate 1: Senior AI/ML Engineer (Strong Fit)": """SUMMARY
Senior AI & Machine Learning Engineer with 5+ years of experience in Natural Language Processing, Sentence Embeddings, PyTorch, Scikit-Learn, and MLOps pipelines.

SKILLS
Python, PyTorch, TensorFlow, HuggingFace, Transformers, Sentence-BERT, Vector Search, FAISS, Qdrant, REST APIs, Docker, Git, SQL, Machine Learning, Deep Learning, NLP, Data Analysis.

EXPERIENCE
Senior AI Engineer | TechCorp (2021 - Present)
- Developed semantic search engine using SBERT embeddings, improving retrieval accuracy by 35%.
- Fine-tuned BERT and LLM models for text classification and info extraction using contrastive learning.
- Built automated data parsing pipelines for structured resume parsing.
- Deployed deep learning models in Docker containers with FastAPI endpoints on AWS.""",

    "Candidate 2: Java & Cloud Backend Developer (Cross-domain)": """SUMMARY
Senior Backend Developer with 4 years building scalable enterprise microservices using Java, Spring Boot, PostgreSQL, and Kafka.

SKILLS
Java, Spring Boot, PostgreSQL, MySQL, Redis, Kafka, Docker, Kubernetes, AWS, Git, REST APIs, Microservices, CI/CD, Linux.

EXPERIENCE
Software Engineer | FinTech Solutions (2020 - Present)
- Built payment gateway microservices handling 50k rpm with Spring Boot and Kafka.
- Optimized database indexing on PostgreSQL and Redis cache layers.
- Automated CI/CD deployment pipelines on AWS with Docker.""",

    "Candidate 3: Senior Data Analyst (Partial Fit)": """SUMMARY
Data Analyst with 4+ years experience in business intelligence, SQL querying, dashboarding in Power BI and Tableau, and data manipulation with Python.

SKILLS
Python, SQL, Pandas, NumPy, Power BI, Tableau, Data Analysis, Data Mining, Statistics, Excel, Communication, Problem Solving.

EXPERIENCE
Lead Analyst | Retail Corp (2021 - Present)
- Created business performance dashboards in Power BI and Tableau.
- Executed complex SQL queries to model customer retention metrics.
- Developed Python pandas scripts for data cleaning and automated reporting."""
}

# ==============================================================================
# HERO BANNER
# ==============================================================================
st.markdown("""
<div class="hero-banner">
    <div class="hero-title">🤖 AI HR: Hệ Thống Sàng Lọc & Đối Soát Hồ Sơ Tuyển Dụng</div>
    <div class="hero-subtitle">
        Tự động sàng lọc hàng loạt 10 – 100 CV theo Job Description bằng Sentence-BERT Bi-Encoder, Contrastive Learning và Giải thích AI (XAI).
    </div>
    <div>
        <span class="badge-pill">⚡ Sàng lọc hàng loạt (Batch Screening)</span>
        <span class="badge-pill">🎯 SBERT Hard Negative Mining</span>
        <span class="badge-pill">⚖️ Phân tích Trọng số Section</span>
        <span class="badge-pill">🔍 Giải thích AI từng câu (Sentence XAI)</span>
        <span class="badge-pill">📊 Nghiên cứu & Benchmark Models</span>
    </div>
</div>
""", unsafe_allow_html=True)

# Sidebar Weight Configs
with st.sidebar:
    st.header("🤖 Lựa Chọn Mô Hình (Model)")
    selected_model_name = st.selectbox(
        "Mô hình AI đang sử dụng:",
        options=list(AVAILABLE_MODELS.keys()),
        index=0,
        key="app_active_model_selector"
    )
    active_model_path = AVAILABLE_MODELS[selected_model_name]

    st.markdown("---")
    st.header("⚙️ Cấu Hình Trọng Số (Weights)")
    st.markdown("Điều chỉnh mức độ ưu tiên của từng phần:")
    w_skills = st.slider("Kỹ năng (Skills Weight)", 0.1, 0.8, DEFAULT_FIELD_WEIGHTS["skills"], 0.05)
    w_exp = st.slider("Kinh nghiệm (Experience Weight)", 0.1, 0.8, DEFAULT_FIELD_WEIGHTS["experience"], 0.05)
    w_sum = st.slider("Học vấn / Tóm tắt (Summary)", 0.05, 0.5, DEFAULT_FIELD_WEIGHTS["summary"], 0.05)
    
    matcher = FieldWeightedMatcher(
        model_or_path=load_embedding_model(active_model_path),
        weights={"skills": w_skills, "experience": w_exp, "summary": w_sum},
    )
    norm_weights = matcher.weights

    st.info(f"**Trọng số chuẩn hóa**:\n- Skills: `{norm_weights['skills']*100:.1f}%`\n- Experience: `{norm_weights['experience']*100:.1f}%`\n- Summary: `{norm_weights['summary']*100:.1f}%`")
    
    if st.button("🔄 Xóa Cache & Nạp Lại Mô Hình Mới", width="stretch"):
        st.cache_resource.clear()
        st.cache_data.clear()
        st.rerun()

    st.markdown("---")
    st.caption("Active SBERT Model Path:")
    st.caption(f"`{active_model_path}`")

# ==============================================================================
# MAIN TABS NAVIGATION
# ==============================================================================
main_tabs = st.tabs([
    "👥 1. HR Sàng Lọc Hàng Loạt (Batch 10-100 CVs)",
    "🎯 2. So Khớp 1-1 Nhanh (Single CV)",
    "💼 3. Gợi Ý Việc Làm (Job Recommender)",
    "🔬 4. Phòng Nghiên Cứu & Benchmark Models"
])

# ==============================================================================
# TAB 1: HR BATCH SCREENING (CORE WORKFLOW: INPUT JD -> BATCH 10-100 CVs -> EXPLANATION)
# ==============================================================================
with main_tabs[0]:
    st.markdown("### 👥 Quy Trình Tuyển Dụng: Sàng Lọc Hàng Loạt 10 – 100 Ứng Viên")
    st.write("HR nhập 1 bản Mô tả công việc (JD), sau đó tải lên hoặc chọn 10 – 100 CV để hệ thống xếp hạng độ phù hợp và giải thích chi tiết từng ứng viên.")

    col_jd_in, col_cv_in = st.columns([1, 1])

    with col_jd_in:
        st.markdown("#### 📋 Bước 1: HR Nhập Yêu Cầu Tuyển Dụng (JD)")
        jd_input_source = st.radio("Nguồn JD:", ["Chọn JD Vị Trí Mẫu", "Nhập JD Tùy Chỉnh"], horizontal=True, key="batch_jd_src")
        
        if jd_input_source == "Chọn JD Vị Trí Mẫu":
            sel_jd_title = st.selectbox("Chọn Vị trí Tuyển dụng:", list(SAMPLE_JDS.keys()), key="batch_sel_jd")
            sel_jd_text = SAMPLE_JDS[sel_jd_title]
            with st.expander("Xem chi tiết nội dung JD", expanded=False):
                st.text_area("JD Content", value=sel_jd_text, height=180, disabled=True, key="batch_jd_view")
        else:
            sel_jd_title = st.text_input("Tiêu đề vị trí (Job Title):", "Senior Machine Learning Engineer", key="batch_custom_title")
            sel_jd_text = st.text_area("Nội dung Mô tả Công việc (Job Description):", height=200, placeholder="Dán yêu cầu, kỹ năng, trách nhiệm của vị trí...", key="batch_custom_desc")

    with col_cv_in:
        st.markdown("#### 📂 Bước 2: HR Đưa Danh Sách 10 – 100 CV")
        cv_source_choice = st.radio(
            "Phương thức nạp CV:",
            ["Chọn Tập Ứng Viên Mẫu từ Dataset (10 - 100 CVs)", "Tải lên Hàng Loạt File CV (.pdf, .docx, .txt)"],
            horizontal=True,
            key="batch_cv_mode"
        )

        batch_candidates = []
        if cv_source_choice.startswith("Chọn Tập"):
            batch_size = st.select_slider("Chọn số lượng ứng viên cần sàng lọc:", options=[10, 25, 50, 100], value=25)
            with st.spinner(f"Đang nạp {batch_size} hồ sơ ứng viên từ cơ sở dữ liệu..."):
                raw_pool = load_sample_cv_pool(n_samples=batch_size)
                batch_candidates = [{"name": c['name'], "text": c['text'], "id": c['id']} for c in raw_pool]
            st.success(f"✅ Đã sẵn sàng nạp **{len(batch_candidates)} ứng viên** đa ngành nghề để đối soát với JD!")
        else:
            uploaded_files = st.file_uploader(
                "Tải lên từ 10 đến 100 file CV (PDF, DOCX, TXT):",
                type=["pdf", "docx", "txt", "html"],
                accept_multiple_files=True,
                key="batch_uploader"
            )
            if uploaded_files:
                for index, uf in enumerate(uploaded_files):
                    c_text = extract_text_from_file(uf.getvalue(), uf.name)
                    if c_text.strip():
                        batch_candidates.append({"name": uf.name, "text": c_text, "id": f"upload-{index}"})
                st.success(f"✅ Đã đọc thành công **{len(batch_candidates)} files CV** được tải lên.")
            else:
                st.info("💡 Bạn có thể chọn nhiều file cùng lúc (từ 10 - 100 files) để hệ thống tự động xử lý.")

    st.markdown("---")
    col_btn, _ = st.columns([1.5, 2])
    with col_btn:
        start_screening = st.button("🚀 Bắt Đầu Sàng Lọc & Xếp Hạng Ứng Viên", type="primary", width="stretch")

    if start_screening:
        if not sel_jd_text.strip():
            st.error("Vui lòng nhập nội dung Job Description (JD) trước khi tiến hành sàng lọc.")
        elif not batch_candidates:
            st.warning("Vui lòng tải lên hoặc chọn tập danh sách ứng viên.")
        else:
            prog_bar = st.progress(0)
            status_text = st.empty()
            
            screening_results = []
            t_start = time.time()

            for i, cand in enumerate(batch_candidates):
                status_text.text(f"Đang phân tích ứng viên {i+1}/{len(batch_candidates)}: {cand['name'][:40]}...")
                m_res = matcher.match_cv_text_and_jd_text(cand['text'], sel_jd_title, sel_jd_text)
                
                screening_results.append({
                    "id": cand['id'],
                    "name": m_res.get('candidate_profile', {}).get('full_name') or cand['name'],
                    "calibrated_score": m_res['calibrated_match_score'],
                    "skills_score": m_res['skills_score'],
                    "experience_score": m_res['experience_score'],
                    "summary_score": m_res['summary_score'],
                    "yoe_score": m_res['yoe_score'],
                    "fit_level": m_res['fit_level'],
                    "fit_badge": m_res['fit_badge'],
                    "seniority": f"{m_res['cv_seniority']} (~{m_res['cv_yoe']}y)",
                    "yoe_status": m_res['yoe_status'],
                    "skill_coverage": m_res['skill_coverage_rate'],
                    "has_jd_skills": bool(m_res['jd_skills']),
                    "matched_skills": m_res['matched_skills'],
                    "missing_skills": m_res['missing_skills'],
                    "additional_skills": m_res['additional_skills'],
                    "sentence_alignments": m_res.get('sentence_alignments', []),
                    "cv_parsed": m_res.get('cv_parsed', {}),
                    "jd_parsed": m_res.get('jd_parsed', {}),
                    "recommendations": m_res['recommendations'],
                    "raw_text": cand['text']
                })
                prog_bar.progress((i + 1) / len(batch_candidates))

            elapsed = time.time() - t_start
            status_text.empty()
            prog_bar.empty()

            st.session_state['batch_screening_results'] = screening_results
            st.session_state['batch_jd_title'] = sel_jd_title
            st.session_state['batch_model_label'] = selected_model_name
            st.session_state['batch_weights'] = matcher.weights.copy()
            st.success(f"🎉 Hoàn thành sàng lọc **{len(screening_results)} ứng viên** trong `{elapsed:.2f}s` (`{elapsed/len(screening_results)*1000:.1f}ms/CV`)!")

    # Display Leaderboard and Deep-dive if results are present in session_state
    if 'batch_screening_results' in st.session_state:
        results = st.session_state['batch_screening_results']
        jd_title_cur = st.session_state['batch_jd_title']
        batch_weights = st.session_state['batch_weights']
        st.caption(f"Kết quả gần nhất · {st.session_state['batch_model_label']}")
        
        df_screen = pd.DataFrame(results).sort_values(by="calibrated_score", ascending=False).reset_index(drop=True)
        medals = ["🥇 1st", "🥈 2nd", "🥉 3rd"] + [f"{i+1}th" for i in range(3, len(df_screen))]
        df_screen.insert(0, "Rank", medals[:len(df_screen)])
        df_screen.loc[~df_screen["has_jd_skills"], "skill_coverage"] = None

        n_high = sum(1 for r in results if r['fit_level'] == "HIGH")
        n_med = sum(1 for r in results if r['fit_level'] == "MEDIUM")
        top_score = df_screen["calibrated_score"].max()
        avg_score = df_screen["calibrated_score"].mean()

        st.markdown(f"### 🏆 Bảng Xếp Hạng Ứng Viên Cho Vị Trí: `{jd_title_cur}`")
        
        sc1, sc2, sc3, sc4, sc5 = st.columns(5)
        with sc1:
            st.markdown(f'<div class="metric-card"><div class="metric-label">Tổng số CV</div><div class="metric-value">{len(results)}</div></div>', unsafe_allow_html=True)
        with sc2:
            st.markdown(f'<div class="metric-card"><div class="metric-label">Phù hợp Cao (HIGH)</div><div class="metric-value" style="color:#059669;">{n_high}</div></div>', unsafe_allow_html=True)
        with sc3:
            st.markdown(f'<div class="metric-card"><div class="metric-label">Phù hợp Vừa (MED)</div><div class="metric-value" style="color:#d97706;">{n_med}</div></div>', unsafe_allow_html=True)
        with sc4:
            st.markdown(f'<div class="metric-card"><div class="metric-label">Điểm Cao Nhất</div><div class="metric-value" style="color:#1e3c72;">{top_score:.1f}%</div></div>', unsafe_allow_html=True)
        with sc5:
            st.markdown(f'<div class="metric-card"><div class="metric-label">Điểm Trung Bình</div><div class="metric-value" style="color:#6366f1;">{avg_score:.1f}%</div></div>', unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)

        f_col1, f_col2 = st.columns([1, 2])
        with f_col1:
            fit_filter = st.selectbox("Lọc theo mức độ phù hợp:", ["Tất cả (All)", "Chỉ Phù Hợp Cao (HIGH FIT)", "Phù Hợp Vừa trở lên (HIGH + MEDIUM)", "Phù Hợp Thấp (LOW FIT)"])
        with f_col2:
            search_query = st.text_input("🔍 Tìm kiếm ứng viên hoặc kỹ năng:", placeholder="Ví dụ: Python, SBERT, Candidate #1...")

        filtered_df = df_screen.copy()
        if fit_filter == "Chỉ Phù Hợp Cao (HIGH FIT)":
            filtered_df = filtered_df[filtered_df['fit_level'] == "HIGH"]
        elif fit_filter == "Phù Hợp Vừa trở lên (HIGH + MEDIUM)":
            filtered_df = filtered_df[filtered_df['fit_level'].isin(["HIGH", "MEDIUM"])]
        elif fit_filter == "Phù Hợp Thấp (LOW FIT)":
            filtered_df = filtered_df[filtered_df['fit_level'] == "LOW"]

        if search_query.strip() and not filtered_df.empty:
            sq = search_query.lower()
            filtered_df = filtered_df[filtered_df.apply(lambda row: sq in str(row['name']).lower() or any(sq in str(s).lower() for s in row['matched_skills']), axis=1)]

        display_cols = ["Rank", "name", "calibrated_score", "fit_badge", "skills_score", "experience_score", "seniority", "skill_coverage"]
        df_render = filtered_df[display_cols].rename(columns={
            "name": "Tên Ứng Viên",
            "calibrated_score": "Điểm Match (%)",
            "fit_badge": "Đánh Giá",
            "skills_score": "Kỹ Năng (%)",
            "experience_score": "Kinh Nghiệm (%)",
            "seniority": "Thâm Niên",
            "skill_coverage": "Độ Phủ Skill (%)"
        })
        st.dataframe(df_render, width="stretch", hide_index=True)

        csv_leaderboard = df_render.to_csv(index=False)
        st.download_button(
            "📥 Xuất Báo Cáo Xếp Hạng (CSV)",
            data=csv_leaderboard,
            file_name=f"screening_leaderboard_{jd_title_cur[:20].replace(' ', '_')}.csv",
            mime="text/csv"
        )

        st.markdown("---")
        # ======================================================================
        # CANDIDATE DEEP-DIVE & EXPLANATION SECTION
        # ======================================================================
        st.markdown("### 🔍 Bước 3: Xem Giải Thích Chi Tiết Từng Ứng Viên (Candidate Explanation)")
        st.write("Chọn một ứng viên từ danh sách để xem báo cáo phân tích đa chiều, đối sánh thâm niên, kỹ năng và giải thích từng câu bằng AI:")

        candidate_options = {f"{row['Rank']} - {row['name']} ({row['calibrated_score']:.1f}%)": row['id'] for _, row in df_screen.iterrows()}
        selected_cand_label = st.selectbox("Chọn Ứng Viên Cần Đánh Giá Chi Tiết:", list(candidate_options.keys()))
        selected_cand_id = candidate_options[selected_cand_label]
        
        cand_detail = next(r for r in results if r['id'] == selected_cand_id)

        exp_tabs = st.tabs([
            "⚙️ 1. Phân Tích Điểm & Luồng Xử Lý Kỹ Thuật",
            "🎯 2. Phân Tích Kỹ Năng (Skill Gap)",
            "⏳ 3. Thâm Niên & Kinh Nghiệm",
            "🔍 4. Giải Thích AI Từng Câu (Sentence XAI)",
            "💡 5. Đánh Giá & Câu Hỏi Phỏng Vấn"
        ])

        # --- SUB-TAB 1: TECHNICAL BREAKDOWN & SCORES ---
        with exp_tabs[0]:
            st.markdown(f"#### 🌟 Tổng quan Đánh giá: `{cand_detail['name']}`")
            st.markdown(f"### {cand_detail['fit_badge']}")
            
            e1, e2, e3, e4 = st.columns(4)
            with e1:
                st.markdown(f'<div class="metric-card"><div class="metric-label">Điểm Tổng Hợp</div><div class="metric-value" style="color:#1e3c72;">{cand_detail["calibrated_score"]:.1f}%</div></div>', unsafe_allow_html=True)
            with e2:
                st.markdown(f'<div class="metric-card"><div class="metric-label">Khớp Kỹ Năng</div><div class="metric-value" style="color:#059669;">{cand_detail["skills_score"]:.1f}%</div></div>', unsafe_allow_html=True)
            with e3:
                st.markdown(f'<div class="metric-card"><div class="metric-label">Khớp Kinh Nghiệm</div><div class="metric-value" style="color:#2563eb;">{cand_detail["experience_score"]:.1f}%</div></div>', unsafe_allow_html=True)
            with e4:
                st.markdown(f'<div class="metric-card"><div class="metric-label">Khớp Thâm Niên (YoE)</div><div class="metric-value" style="color:#7c3aed;">{cand_detail["yoe_score"]:.1f}%</div></div>', unsafe_allow_html=True)

            st.markdown("<br>", unsafe_allow_html=True)
            
            st.markdown("##### ⚙️ Chi Tiết Tính Toán Trọng Số Ngữ Nghĩa (Field-Weighted Calculation):")
            st.markdown("""
            <div class="tech-formula">
                Calibrated_Score = (W_skills * Sim_skills + W_exp * Sim_exp + W_sum * Sim_sum) * 85% + (YoE_Score * 15%)
            </div>
            """, unsafe_allow_html=True)

            df_field_calc = pd.DataFrame([
                {
                    "Thành Phần (Section)": "1. Kỹ năng Chuyên môn (Skills)",
                    "Trọng Số (Weight)": f"{batch_weights['skills']*100:.1f}%",
                    "Điểm Thành Phần": f"{cand_detail['skills_score']:.1f}%",
                    "Đóng Góp Điểm": f"{(cand_detail['skills_score'] * batch_weights['skills'] * SEMANTIC_SCORE_WEIGHT):.2f}%"
                },
                {
                    "Thành Phần (Section)": "2. Kinh nghiệm Làm việc (Experience)",
                    "Trọng Số (Weight)": f"{batch_weights['experience']*100:.1f}%",
                    "Điểm Thành Phần": f"{cand_detail['experience_score']:.1f}%",
                    "Đóng Góp Điểm": f"{(cand_detail['experience_score'] * batch_weights['experience'] * SEMANTIC_SCORE_WEIGHT):.2f}%"
                },
                {
                    "Thành Phần (Section)": "3. Tóm tắt / Học vấn (Summary)",
                    "Trọng Số (Weight)": f"{batch_weights['summary']*100:.1f}%",
                    "Điểm Thành Phần": f"{cand_detail['summary_score']:.1f}%",
                    "Đóng Góp Điểm": f"{(cand_detail['summary_score'] * batch_weights['summary'] * SEMANTIC_SCORE_WEIGHT):.2f}%"
                },
                {
                    "Thành Phần (Section)": "4. Thâm Niên & Số Năm KN (YoE Factor)",
                    "Trọng Số (Weight)": "15.0% (Calibration)",
                    "Điểm Thành Phần": f"{cand_detail['yoe_score']:.1f}%",
                    "Đóng Góp Điểm": f"{(cand_detail['yoe_score'] * YOE_SCORE_WEIGHT):.2f}%"
                }
            ])
            st.dataframe(df_field_calc, width="stretch", hide_index=True)

            with st.expander("📄 Xem chi tiết các đoạn text được tách tự động (Parsed Sections)"):
                p_c1, p_c2 = st.columns(2)
                with p_c1:
                    st.markdown("**Trích xuất từ CV:**")
                    st.caption("• **Skills Section**:")
                    st.text_area("CV Skills", cand_detail['cv_parsed'].get('skills', '')[:400], height=80, disabled=True, key=f"cv_s_{selected_cand_id}")
                    st.caption("• **Experience Section**:")
                    st.text_area("CV Experience", cand_detail['cv_parsed'].get('experience', '')[:400], height=80, disabled=True, key=f"cv_e_{selected_cand_id}")
                with p_c2:
                    st.markdown("**Trích xuất từ JD:**")
                    st.caption("• **JD Skills Section**:")
                    st.text_area("JD Skills", cand_detail['jd_parsed'].get('skills', '')[:400], height=80, disabled=True, key=f"jd_s_{selected_cand_id}")
                    st.caption("• **JD Experience Section**:")
                    st.text_area("JD Experience", cand_detail['jd_parsed'].get('experience', '')[:400], height=80, disabled=True, key=f"jd_e_{selected_cand_id}")

        # --- SUB-TAB 2: SKILL GAP ---
        with exp_tabs[1]:
            st.markdown("#### 🎯 Báo cáo Chi Tiết Kỹ Năng (Skill Gap Analysis)")
            if cand_detail["has_jd_skills"]:
                st.write(f"**Tỷ lệ bao phủ yêu cầu kỹ năng**: `{cand_detail['skill_coverage']}%`")
                st.progress(cand_detail['skill_coverage'] / 100.0)

            st.markdown("**✅ Kỹ năng trùng khớp với JD (Matched Skills):**")
            if cand_detail['matched_skills']:
                html_m = " ".join([f'<span class="skill-tag-matched">✓ {s}</span>' for s in cand_detail['matched_skills']])
                st.markdown(html_m, unsafe_allow_html=True)
            else:
                st.caption("Không phát hiện từ khóa kỹ năng trùng khớp trực tiếp.")

            st.markdown("<br>**❌ Kỹ năng còn thiếu theo yêu cầu JD (Missing Skills):**", unsafe_allow_html=True)
            if cand_detail['missing_skills']:
                html_mis = " ".join([f'<span class="skill-tag-missing">✗ {s}</span>' for s in cand_detail['missing_skills']])
                st.markdown(html_mis, unsafe_allow_html=True)
            elif cand_detail["has_jd_skills"]:
                st.success("Các kỹ năng nhận diện được trong JD đều có trong CV.")
            else:
                st.caption("Chưa nhận diện được kỹ năng từ JD.")

            st.markdown("<br>**➕ Kỹ năng bổ sung nổi bật của ứng viên (Additional Skills):**", unsafe_allow_html=True)
            if cand_detail['additional_skills']:
                html_add = " ".join([f'<span class="skill-tag-extra">+ {s}</span>' for s in cand_detail['additional_skills'][:15]])
                st.markdown(html_add, unsafe_allow_html=True)

        # --- SUB-TAB 3: EXPERIENCE & SENIORITY ---
        with exp_tabs[2]:
            st.markdown("#### ⏳ Phân tích Thâm niên & Lịch sử Làm việc")
            st.markdown(f"""
            <div class="yoe-banner">
                <b>⏳ Đối sánh cấp bậc & số năm kinh nghiệm:</b><br>
                • <b>Hồ sơ ứng viên</b>: <code>{cand_detail['seniority']}</code><br>
                • <b>Trạng thái đối sánh</b>: {cand_detail['yoe_status']}<br>
                • <b>Điểm số thâm niên (YoE Score)</b>: <b>{cand_detail['yoe_score']}%</b>
            </div>
            """, unsafe_allow_html=True)
            with st.expander("📄 Xem đoạn trích CV gốc của ứng viên"):
                st.text_area("Resume Text Preview", cand_detail['raw_text'][:2000], height=200, disabled=True, key=f"raw_{selected_cand_id}")

        # --- SUB-TAB 4: SENTENCE-LEVEL XAI ---
        with exp_tabs[3]:
            st.markdown("#### 🔍 Giải Thích AI: Đối Sánh Bằng Chứng Từng Câu (Sentence XAI)")
            st.caption("Mạng nơ-ron liên kết trực tiếp từng câu yêu cầu trong JD với câu bằng chứng phù hợp nhất trong CV ứng viên:")

            if cand_detail['sentence_alignments']:
                for idx, align in enumerate(cand_detail['sentence_alignments']):
                    with st.expander(f"📌 Yêu cầu #{idx+1}: {align['jd_requirement'][:85]}... | {align['alignment_badge']} ({align['similarity_score']}%)", expanded=(idx < 2)):
                        col_r, col_e = st.columns(2)
                        with col_r:
                            st.markdown(f"**📋 Yêu cầu trong JD:**\n> {align['jd_requirement']}")
                        with col_e:
                            st.markdown(f"**📄 Bằng chứng trong CV ({align['similarity_score']}% Match):**\n> {align['best_cv_evidence']}")
            else:
                st.info("Đã hoàn tất phân tích đối sánh ngữ nghĩa từng câu.")

        # --- SUB-TAB 5: RECOMMENDATIONS & INTERVIEW QUESTIONS ---
        with exp_tabs[4]:
            st.markdown("#### 💡 Gợi Ý Tuyển Dụng & Câu Hỏi Phỏng Vấn Dành Riêng Cho Ứng Viên")
            st.markdown("**Nhận xét từ hệ thống AI:**")
            for rec in cand_detail['recommendations']:
                st.markdown(f"- 📌 {rec}")

            st.markdown("<br>**🎯 Câu hỏi phỏng vấn đề xuất (Dựa trên điểm thiếu sót & thế mạnh):**", unsafe_allow_html=True)
            if cand_detail['missing_skills']:
                st.markdown(f"1. *Ứng viên chưa đề cập nhiều về kỹ năng `{', '.join(cand_detail['missing_skills'][:3])}`. Hãy hỏi về kinh nghiệm thực tế của ứng viên với các công nghệ này trong quá khứ.*")
            if cand_detail['matched_skills']:
                st.markdown(f"2. *Ứng viên có thế mạnh về `{', '.join(cand_detail['matched_skills'][:3])}`. Hãy yêu cầu ứng viên chia sẻ một dự án phức tạp nhất từng triển khai bằng kỹ năng này.*")
            st.markdown("3. *Hãy yêu cầu ứng viên giải thích quy trình giải quyết vấn đề và tối ưu hóa hệ thống trong vai trò gần nhất.*")


# ==============================================================================
# TAB 2: SINGLE CV - JD QUICK MATCHER
# ==============================================================================
with main_tabs[1]:
    st.markdown("### 🎯 So Khớp 1-1 Nhanh (Single CV – JD Quick Match)")
    st.write("Thử nghiệm so khớp nhanh 1 hồ sơ ứng viên đơn lẻ với 1 bản mô tả công việc cụ thể.")

    col_s_cv, col_s_jd = st.columns(2)
    with col_s_cv:
        st.markdown("##### 📄 1. Hồ sơ Ứng viên (CV)")
        s_cv_choice = st.selectbox("Chọn mẫu CV có sẵn:", ["-- Nhập tùy chỉnh / Tải file --"] + list(SAMPLE_CVS.keys()), key="s_cv_sel")
        if s_cv_choice != "-- Nhập tùy chỉnh / Tải file --":
            s_cv_text = SAMPLE_CVS[s_cv_choice]
            s_cv_text = st.text_area("Nội dung CV:", value=s_cv_text, height=240, key=f"s_cv_area1_{s_cv_choice}")
        else:
            s_upload = st.file_uploader("Tải file CV (.pdf, .docx, .txt):", type=["pdf", "docx", "txt", "html"], key="s_cv_up")
            if s_upload:
                s_cv_text = extract_text_from_file(s_upload.getvalue(), s_upload.name)
                if s_cv_text.strip():
                    st.success(f"Đã đọc: `{s_upload.name}`")
                else:
                    st.warning("Tệp CV không có văn bản đọc được.")
            else:
                s_cv_text = st.text_area("Dán nội dung CV vào đây:", height=240, placeholder="Dán văn bản CV...", key="s_cv_area2")

    with col_s_jd:
        st.markdown("##### 📋 2. Mô tả Công việc (JD)")
        s_jd_choice = st.selectbox("Chọn vị trí JD mục tiêu:", list(SAMPLE_JDS.keys()) + ["-- Nhập JD tùy chỉnh --"], key="s_jd_sel")
        if s_jd_choice == "-- Nhập JD tùy chỉnh --":
            s_jd_title = st.text_input("Job Title:", "Senior Software Engineer", key="s_jd_t")
            s_jd_desc = st.text_area("Job Description:", height=200, placeholder="Dán nội dung JD...", key="s_jd_d")
        else:
            s_jd_title = s_jd_choice
            s_jd_desc = SAMPLE_JDS[s_jd_choice]
            st.text_area("Nội dung JD:", value=s_jd_desc, height=200, disabled=True, key="s_jd_d2")

    if st.button("🚀 So Khớp & Đánh Giá Nhanh", type="primary", width="stretch", key="s_btn_match"):
        if not s_cv_text.strip() or not s_jd_desc.strip():
            st.error("Vui lòng cung cấp cả nội dung CV và JD.")
        else:
            with st.spinner("Đang trích xuất đặc trưng ngữ nghĩa và tính toán điểm số..."):
                s_res = matcher.match_cv_text_and_jd_text(s_cv_text, s_jd_title, s_jd_desc)

            # Hiển thị thông tin hồ sơ ứng viên bóc tách được (nếu có)
            profile = s_res.get('candidate_profile', {})
            if profile.get('full_name'):
                contact = profile.get('contact_info', {})
                contact_parts = []
                if contact.get('phone'): contact_parts.append(f"📞 {escape(contact['phone'])}")
                if contact.get('email'): contact_parts.append(f"✉️ {escape(contact['email'])}")
                if contact.get('github'): contact_parts.append(f"<a href='{escape(contact['github'])}' target='_blank'>🔗 GitHub</a>")
                if contact.get('linkedin'): contact_parts.append(f"<a href='{escape(contact['linkedin'])}' target='_blank'>🔗 LinkedIn</a>")
                contact_html = " &nbsp;|&nbsp; ".join(contact_parts)
                target_title = profile.get('target_title', '')
                title_html = f" — <span style='font-weight: 400; color: #475569;'>{escape(target_title)}</span>" if target_title else ""
                
                st.markdown(f"""
                <div style="background: rgba(30, 60, 114, 0.05); border: 1px solid rgba(30, 60, 114, 0.15); border-radius: 10px; padding: 12px 18px; margin-bottom: 12px;">
                    <div style="font-size: 1.15rem; font-weight: 700; color: #1e3c72;">👤 {escape(profile['full_name'])}{title_html}</div>
                    <div style="font-size: 0.88rem; color: #475569; margin-top: 5px;">{contact_html}</div>
                </div>
                """, unsafe_allow_html=True)

            st.markdown(f"### {s_res['fit_badge']}")
            m1, m2, m3, m4 = st.columns(4)
            with m1:
                st.markdown(f'<div class="metric-card"><div class="metric-label">Điểm Tổng Hợp</div><div class="metric-value" style="color:#1e3c72;">{s_res["calibrated_match_score"]:.1f}%</div></div>', unsafe_allow_html=True)
            with m2:
                st.markdown(f'<div class="metric-card"><div class="metric-label">Kỹ Năng (Hybrid)</div><div class="metric-value" style="color:#059669;">{s_res["skills_score"]:.1f}%</div></div>', unsafe_allow_html=True)
            with m3:
                st.markdown(f'<div class="metric-card"><div class="metric-label">Kinh Nghiệm & Dự Án</div><div class="metric-value" style="color:#2563eb;">{s_res["experience_score"]:.1f}%</div></div>', unsafe_allow_html=True)
            with m4:
                st.markdown(f'<div class="metric-card"><div class="metric-label">Thâm Niên (YoE)</div><div class="metric-value" style="color:#7c3aed;">{s_res["yoe_score"]:.1f}%</div></div>', unsafe_allow_html=True)

            st.markdown("<br>", unsafe_allow_html=True)

            # FIX 8: Show diagnostic warning when score is low
            if s_res['calibrated_match_score'] < 45.0 and s_res.get('low_score_reasons'):
                with st.expander("⚠️ Tại Sao Điểm Thấp? — Phân Tích Chẩn Đoán Kỹ Thuật", expanded=True):
                    st.warning("Hệ thống phát hiện các nguyên nhân có thể gây điểm thấp:")
                    for reason in s_res['low_score_reasons']:
                        st.markdown(f"- 🔸 {reason}")
                    st.info("💡 **Gợi ý**: Hãy kiểm tra lại định dạng CV/JD. Đảm bảo các section (Kỹ năng, Kinh nghiệm) được tách dòng rõ ràng bằng tiêu đề. Dùng panel '🔬 Debug Parsing' phía dưới để xem text được phân tích.")

            s_tabs = st.tabs([
                "⚙️ 1. Phân Tích Điểm & Trọng Số",
                "🎯 2. Đối Soát Kỹ Năng (Skill Gap)",
                "⏳ 3. Thâm Niên (YoE)",
                "🔍 4. Giải Thích AI Từng Câu (Sentence XAI)",
                "💡 5. Đánh Giá & Câu Hỏi Phỏng Vấn",
                "🔬 6. Debug Parsing & Kỹ Thuật"
            ])

            with s_tabs[0]:
                st.markdown("##### ⚙️ Chi Tiết Phân Rã Điểm Số Kỹ Thuật:")
                st.markdown("""
                <div class="tech-formula">
                    Calibrated_Score = (W_skills × Hybrid_Skills + W_exp × SBERT_Exp + W_sum × SBERT_Sum) × 85% + (YoE_Score × 15%)
                </div>
                """, unsafe_allow_html=True)

                hb = s_res.get('hybrid_skills_breakdown', {})
                df_s_calc = pd.DataFrame([
                    {
                        "Trường So Khớp": "Kỹ năng — SBERT Dense (Rescaled)",
                        "Trọng Số": f"{norm_weights['skills']*100:.1f}%",
                        "Điểm": f"{hb.get('dense_sbert_score', s_res.get('dense_skills_score', 0)):.1f}%",
                        "Ghi Chú": f"Raw cosine: {s_res.get('raw_skills_cosine', 0):.3f}"
                    },
                    {
                        "Trường So Khớp": "Kỹ năng — Độ Phủ Entity (Taxonomy)",
                        "Trọng Số": "—",
                        "Điểm": f"{s_res['skill_coverage_rate']:.1f}%" if s_res["jd_skills"] else "—",
                        "Ghi Chú": hb.get('hybrid_weight_mode', '—')
                    },
                    {
                        "Trường So Khớp": "✅ Kỹ năng Hybrid (Adaptive Blend)",
                        "Trọng Số": f"{norm_weights['skills']*100:.1f}%",
                        "Điểm": f"{s_res['skills_score']:.1f}%",
                        "Ghi Chú": "SBERT + Coverage adaptive blend"
                    },
                    {
                        "Trường So Khớp": "Kinh nghiệm (Experience SBERT)",
                        "Trọng Số": f"{norm_weights['experience']*100:.1f}%",
                        "Điểm": f"{s_res['experience_score']:.1f}%",
                        "Ghi Chú": f"Raw cosine: {s_res.get('raw_exp_cosine', 0):.3f}"
                    },
                    {
                        "Trường So Khớp": "Tóm tắt / Học vấn (Summary SBERT)",
                        "Trọng Số": f"{norm_weights['summary']*100:.1f}%",
                        "Điểm": f"{s_res['summary_score']:.1f}%",
                        "Ghi Chú": f"Raw cosine: {s_res.get('raw_summary_cosine', 0):.3f}"
                    },
                    {
                        "Trường So Khớp": "Hệ số Thâm niên (YoE Calibration)",
                        "Trọng Số": "15.0%",
                        "Điểm": f"{s_res['yoe_score']:.1f}%",
                        "Ghi Chú": s_res['yoe_status']
                    }
                ])
                st.dataframe(df_s_calc, width="stretch", hide_index=True)

                contributions = [
                    s_res[f"{field}_score"] * norm_weights[field] * SEMANTIC_SCORE_WEIGHT
                    for field in DEFAULT_FIELD_WEIGHTS
                ] + [s_res["yoe_score"] * YOE_SCORE_WEIGHT]
                fig_contrib = go.Figure(go.Bar(
                    x=["Kỹ năng Hybrid", "Kinh nghiệm", "Tóm tắt", "Thâm niên YoE"],
                    y=contributions,
                    marker_color=["#059669", "#2563eb", "#7c3aed", "#d97706"],
                    text=[f"{value:.1f} pts" for value in contributions],
                    textposition="auto"
                ))
                fig_contrib.update_layout(
                    title="Đóng Góp Điểm Từng Thành Phần",
                    height=280,
                    margin=dict(l=10, r=10, t=40, b=10),
                    yaxis_title="Điểm đóng góp"
                )
                st.plotly_chart(fig_contrib, width="stretch")

            with s_tabs[1]:
                st.markdown("##### 🎯 Chi Tiết Kỹ Năng:")
                if s_res["jd_skills"]:
                    st.write(f"**Tỷ lệ bao phủ yêu cầu kỹ năng**: `{s_res['skill_coverage_rate']}%`")
                    st.progress(s_res['skill_coverage_rate'] / 100.0)

                st.markdown("**✅ Kỹ năng trùng khớp với JD:**")
                if s_res['matched_skills']:
                    html_m = " ".join([f'<span class="skill-tag-matched">✓ {s}</span>' for s in s_res['matched_skills']])
                    st.markdown(html_m, unsafe_allow_html=True)
                else:
                    st.caption("Không phát hiện từ khóa kỹ năng trùng khớp trực tiếp. Hệ thống đang dùng SBERT semantics để đánh giá.")

                st.markdown("<br>**❌ Kỹ năng còn thiếu theo yêu cầu JD:**", unsafe_allow_html=True)
                if s_res['missing_skills']:
                    html_mis = " ".join([f'<span class="skill-tag-missing">✗ {s}</span>' for s in s_res['missing_skills']])
                    st.markdown(html_mis, unsafe_allow_html=True)
                elif s_res["jd_skills"]:
                    st.success("Các kỹ năng nhận diện được trong JD đều có trong CV.")
                else:
                    st.caption("Chưa nhận diện được kỹ năng từ JD.")

                st.markdown("<br>**➕ Kỹ năng bổ sung của ứng viên:**", unsafe_allow_html=True)
                if s_res['additional_skills']:
                    html_add = " ".join([f'<span class="skill-tag-extra">+ {s}</span>' for s in s_res['additional_skills'][:15]])
                    st.markdown(html_add, unsafe_allow_html=True)

            with s_tabs[2]:
                st.markdown(f"""
                <div class="yoe-banner">
                    <b>⏳ Phân tích cấp bậc & số năm kinh nghiệm:</b><br>
                    • <b>Ứng viên</b>: <code>{s_res['cv_seniority']} (~{s_res['cv_yoe']} năm)</code><br>
                    • <b>Yêu cầu JD</b>: <code>{s_res['jd_seniority']} (~{s_res['jd_yoe']} năm)</code><br>
                    • <b>Trạng thái</b>: {s_res['yoe_status']}<br>
                    • <b>Điểm số thâm niên</b>: <b>{s_res['yoe_score']}%</b>
                </div>
                """, unsafe_allow_html=True)

            with s_tabs[3]:
                st.markdown("##### 🔍 Giải Thích AI: Đối Sánh Bằng Chứng Từng Câu (Sentence XAI)")
                if s_res.get('sentence_alignments'):
                    for idx, align in enumerate(s_res['sentence_alignments']):
                        with st.expander(f"📌 Yêu cầu #{idx+1}: {align['jd_requirement'][:85]}... | {align['alignment_badge']} ({align['similarity_score']}%)", expanded=(idx < 2)):
                            col_r, col_e = st.columns(2)
                            with col_r:
                                st.markdown(f"**📋 Yêu cầu trong JD:**\n> {align['jd_requirement']}")
                            with col_e:
                                st.markdown(f"**📄 Bằng chứng trong CV ({align['similarity_score']}% Match):**\n> {align['best_cv_evidence']}")
                else:
                    st.info("Đã hoàn tất phân tích đối sánh ngữ nghĩa từng câu.")

            with s_tabs[4]:
                st.markdown("##### 💡 Gợi Ý Tuyển Dụng & Câu Hỏi Phỏng Vấn Đề Xuất:")
                for rec in s_res.get('recommendations', []):
                    st.markdown(f"- 📌 {rec}")
                if s_res.get('missing_skills'):
                    st.markdown(f"1. *Hỏi về kinh nghiệm thực tế với `{', '.join(s_res['missing_skills'][:3])}`.*")
                if s_res.get('matched_skills'):
                    st.markdown(f"2. *Yêu cầu chia sẻ dự án thực tế nổi bật nhất sử dụng `{', '.join(s_res['matched_skills'][:3])}`.*")

            # FIX 7: Debug Panel — Transparency into what was parsed
            with s_tabs[5]:
                st.markdown("##### 🔬 Debug: Kiểm Tra Kết Quả Phân Tách Section (Parsed Sections)")
                st.caption("Panel này giúp bạn kiểm tra xem hệ thống đã tách CV và JD thành các section đúng chưa. Nếu section trống hoặc sai nội dung, điểm số sẽ không chính xác.")

                db_c1, db_c2 = st.columns(2)
                with db_c1:
                    st.markdown("**📄 Nội dung được trích từ CV:**")
                    cv_p = s_res.get('cv_parsed', {})
                    st.markdown("🔧 **Section: Skills**")
                    skills_len = len(cv_p.get('skills', ''))
                    if skills_len < 50:
                        st.error(f"⚠️ Rất ngắn ({skills_len} ký tự) — có thể parse thất bại!")
                    else:
                        st.success(f"✅ {skills_len} ký tự")
                    st.text_area("CV Skills Parsed", cv_p.get('skills', '')[:500], height=100, disabled=True, key="dbg_cv_s")

                    st.markdown("🔧 **Section: Experience**")
                    exp_len = len(cv_p.get('experience', ''))
                    if exp_len < 50:
                        st.error(f"⚠️ Rất ngắn ({exp_len} ký tự) — có thể parse thất bại!")
                    else:
                        st.success(f"✅ {exp_len} ký tự")
                    st.text_area("CV Experience Parsed", cv_p.get('experience', '')[:500], height=100, disabled=True, key="dbg_cv_e")

                    st.markdown("🔧 **Section: Summary**")
                    st.text_area("CV Summary Parsed", cv_p.get('summary', '')[:300], height=80, disabled=True, key="dbg_cv_m")

                with db_c2:
                    st.markdown("**📋 Nội dung được trích từ JD:**")
                    jd_p = s_res.get('jd_parsed', {})
                    st.markdown("🔧 **Section: Skills**")
                    jd_skills_len = len(jd_p.get('skills', ''))
                    if jd_skills_len < 50:
                        st.error(f"⚠️ Rất ngắn ({jd_skills_len} ký tự) — có thể parse thất bại!")
                    else:
                        st.success(f"✅ {jd_skills_len} ký tự")
                    st.text_area("JD Skills Parsed", jd_p.get('skills', '')[:500], height=100, disabled=True, key="dbg_jd_s")

                    st.markdown("🔧 **Section: Experience**")
                    jd_exp_len = len(jd_p.get('experience', ''))
                    if jd_exp_len < 50:
                        st.error(f"⚠️ Rất ngắn ({jd_exp_len} ký tự) — có thể parse thất bại!")
                    else:
                        st.success(f"✅ {jd_exp_len} ký tự")
                    st.text_area("JD Experience Parsed", jd_p.get('experience', '')[:500], height=100, disabled=True, key="dbg_jd_e")

                    st.markdown("🔧 **Section: Summary**")
                    st.text_area("JD Summary Parsed", jd_p.get('summary', '')[:300], height=80, disabled=True, key="dbg_jd_m")

                st.markdown("---")
                st.markdown("**🔢 Raw SBERT Cosine Scores (trước rescaling):**")
                raw_df = pd.DataFrame([
                    {"Section": "Skills", "Raw Cosine": s_res.get('raw_skills_cosine', '—'), "Rescaled (%)": f"{s_res.get('dense_skills_score', 0):.1f}%"},
                    {"Section": "Experience", "Raw Cosine": s_res.get('raw_exp_cosine', '—'), "Rescaled (%)": f"{s_res.get('experience_score', 0):.1f}%"},
                    {"Section": "Summary", "Raw Cosine": s_res.get('raw_summary_cosine', '—'), "Rescaled (%)": f"{s_res.get('summary_score', 0):.1f}%"}
                ])
                st.dataframe(raw_df, width="stretch", hide_index=True)
                st.caption("Rescaling: (raw − 0.10) / (0.92 − 0.10) × 100%. SBERT thực tế: unrelated~0.10-0.25, partial~0.30-0.55, strong~0.60-0.92.")

                st.markdown("**🧮 Hybrid Skills Score Breakdown:**")
                hb = s_res.get('hybrid_skills_breakdown', {})
                st.json(hb)


# ==============================================================================
# TAB 3: JOB RECOMMENDER (FOR CANDIDATES)
# ==============================================================================
with main_tabs[2]:
    st.markdown("### 💼 Gợi Ý Việc Làm Phù Hợp Nhất Cho Ứng Viên")
    st.write("Dán nội dung CV để tìm vị trí phù hợp trong danh sách JD mẫu.")

    cand_rec_text = st.text_area("Nội dung CV của bạn:", value=SAMPLE_CVS["Candidate 1: Senior AI/ML Engineer (Strong Fit)"], height=180, key="rec_input_area")

    recommend = st.button("🔍 Đề Xuất Công Việc Phù Hợp", type="primary", width="stretch", key="rec_btn")
    if recommend and not cand_rec_text.strip():
        st.error("Vui lòng nhập nội dung CV.")
    elif recommend:
        with st.spinner("Đang quét toàn bộ vị trí tuyển dụng..."):
            rec_results = []
            for j_title, j_desc in SAMPLE_JDS.items():
                m_res = matcher.match_cv_text_and_jd_text(cand_rec_text, j_title, j_desc)
                rec_results.append({
                    "Job Title": j_title,
                    "Calibrated Match (%)": m_res['calibrated_match_score'],
                    "Skills Match (%)": m_res['skills_score'],
                    "Experience Match (%)": m_res['experience_score'],
                    "YoE Fit": m_res['yoe_status'],
                    "Skill Coverage (%)": f"{m_res['skill_coverage_rate']}%" if m_res['jd_skills'] else '—',
                    "Fit Badge": m_res['fit_badge'],
                    "Matched Skills": ", ".join(m_res['matched_skills']),
                    "Missing Skills": ", ".join(m_res['missing_skills'])
                })

            df_rec = pd.DataFrame(rec_results).sort_values(by="Calibrated Match (%)", ascending=False).reset_index(drop=True)

        st.markdown("### 🎯 Danh Sách Công Việc Được Đề Xuất:")
        for i, row in df_rec.iterrows():
            with st.container():
                st.markdown(f"#### #{i+1}: {row['Job Title']} — **{row['Calibrated Match (%)']}% Match**")
                st.markdown(f"{row['Fit Badge']} | **Thâm niên**: {row['YoE Fit']} | **Độ phủ Kỹ năng**: `{row['Skill Coverage (%)']}`")
                if row['Matched Skills']:
                    st.caption(f"✓ Kỹ năng khớp: {row['Matched Skills']}")
                if row['Missing Skills']:
                    st.caption(f"✗ Kỹ năng cần bổ sung: {row['Missing Skills']}")
                st.markdown("---")


# ==============================================================================
# TAB 4: RESEARCH & MODEL BENCHMARKS (DEDICATED RESEARCH SUBTASK)
# ==============================================================================
with main_tabs[3]:
    st.markdown("### 🔬 Phòng Nghiên Cứu: Luồng Kỹ Thuật & Số Liệu Benchmark Đa Mô Hình")
    st.write("Khu vực nghiên cứu khoa học: Hiển thị minh bạch toàn bộ các giai đoạn xử lý kỹ thuật và bảng số liệu đối chuẩn định lượng giữa các models.")

    research_subtabs = st.tabs([
        "🏆 1. Bảng Số Liệu Benchmark Đa Mô Hình",
        "⚙️ 2. Chi Tiết Từng Phần Xử Lý Kỹ Thuật Đã Làm",
        "🔬 3. So Sánh Kiến Trúc & Cơ Chế Từng Model",
        "🧪 4. Phòng Thử Nghiệm Tùy Biến (Model Sandbox)"
    ])

    # --- RESEARCH SUB-TAB 1: FULL BENCHMARK LEADERBOARD ---
    with research_subtabs[0]:
        sources = {
            "Benchmark tổng hợp": "benchmark_results.csv",
            "Benchmark đa mô hình": "multi_model_benchmark_results.csv",
        }
        if (RESULTS_DIR / "career_domain_benchmark.csv").is_file():
            sources["Benchmark xếp hạng theo nhóm nghề"] = "career_domain_benchmark.csv"
        source = st.selectbox("Bộ kết quả", sources, key="benchmark_source")
        filename = sources[source]
        path = RESULTS_DIR / filename
        if path.is_file():
            benchmark = pd.read_csv(path)
            if {"Model", "Triplet Acc (%)", "ROC-AUC"}.issubset(benchmark.columns):
                if "Test cohort" in benchmark:
                    st.caption("Hai tập test theo quy tắc gán nhãn. Unseen CV and JD giữ riêng cả CV và JD.")
                elif "F1 (opt-thresh)" in benchmark or "Latency (ms/CV)" in benchmark:
                    st.caption("Kết quả lưu từ giao thức cũ. Nhãn được tạo theo quy tắc và ngưỡng F1 được chọn trên test.")
                else:
                    st.caption("Kết quả trên CV giữ lại. Ngưỡng F1 được chọn trên validation.")
                st.dataframe(benchmark, width="stretch", hide_index=True)
                score_col, auc_col = st.columns(2)
                for column, metric, limit in [
                    (score_col, "Triplet Acc (%)", 100), (auc_col, "ROC-AUC", 1),
                ]:
                    if "Test cohort" in benchmark:
                        fig = go.Figure([
                            go.Bar(x=rows["Model"], y=rows[metric], name=cohort)
                            for cohort, rows in benchmark.groupby("Test cohort", sort=False)
                        ])
                    else:
                        fig = go.Figure(go.Bar(x=benchmark["Model"], y=benchmark[metric]))
                    fig.update_layout(title=metric, yaxis_range=[0, limit], height=380, barmode="group")
                    column.plotly_chart(fig, width="stretch")
                st.download_button("📥 Tải số liệu CSV", data=path.read_bytes(), file_name=filename, mime="text/csv")
            else:
                st.error("CSV benchmark thiếu các cột số liệu cần thiết.")
        else:
            st.info("Chưa có kết quả cho bộ benchmark này.")

    # --- RESEARCH SUB-TAB 2: TECHNICAL PIPELINE BREAKDOWN ---
    with research_subtabs[1]:
        st.markdown("#### ⚙️ Chi Tiết Từng Phần Xử Lý Kỹ Thuật Đã Triển Khai")
        st.write("Hệ thống hoạt động qua 5 giai đoạn kỹ thuật độc lập và chặt chẽ:")

        st.markdown("""
        <div class="tech-box">
            <h4>1️⃣ Giai Đoạn 1: Tiền Xử Lý Dữ Liệu & Phân Đoạn Cấu Trúc (Data Preprocessing & Section Parsing)</h4>
            <ul>
                <li><b>Trình đọc đa định dạng (<code>cv_loader.py</code>)</b>: Tự động trích xuất nội dung văn bản từ các file <code>.pdf</code>, <code>.docx</code>, <code>.txt</code>, <code>.html</code>.</li>
                <li><b>Làm sạch văn bản</b>: Loại bỏ thẻ HTML, chuẩn hóa khoảng trắng và ký tự phi in ấn.</li>
                <li><b>Bóc tách Section theo ngữ cảnh</b>: Tách CV và JD thành 3 trường độc lập (hỗ trợ song ngữ EN & VI):
                    <ul>
                        <li><code>skills</code>: Kỹ năng chuyên môn, công nghệ sử dụng.</li>
                        <li><code>experience</code>: Lịch sử làm việc, trách nhiệm công việc.</li>
                        <li><code>summary</code>: Giới thiệu bản thân, học vấn, mục tiêu nghề nghiệp.</li>
                    </ul>
                </li>
                <li><b>Trích xuất Thâm niên & Kỹ năng</b>: Sử dụng Taxonomy >100 kỹ năng đa ngành và thuật toán nhận diện số năm kinh nghiệm (YoE) từ các cụm từ (ví dụ <i>3+ years</i>) và mốc thời gian (<i>2019 - 2024</i>).</li>
            </ul>
        </div>

        <div class="tech-box">
            <h4>2️⃣ Giai Đoạn 2: Khai Phá Mẫu Âm Khó & Sinh Tập Triplet (Hard Negative Mining)</h4>
            <ul>
                <li><b>Gán nhãn 24 danh mục nghề nghiệp</b>: Tự động phân loại JD vào các ngành nghề tương ứng với tập CV (<i>IT, Finance, HR, Engineering, Sales,...</i>).</li>
                <li><b>Chỉ mục TF-IDF</b>: Xây dựng ma trận tần suất từ vựng trên toàn bộ tập văn bản JD.</li>
                <li><b>Khai phá Hard Negatives</b>: Với mỗi CV ngành A, thuật toán tìm các JD thuộc <b>ngành khác</b> nhưng có độ tương đồng TF-IDF cao nhất với CV đó (những JD chứa chung các từ khóa phụ như <i>SQL, Python, Communication</i>).</li>
                <li><b>Sinh bộ ba (Triplets)</b>: Tạo cấu trúc dữ liệu <code>(Anchor CV, Positive JD, Hard Negative JD)</code> lưu vào <code>triplets_dataset.csv</code>.</li>
            </ul>
        </div>

        <div class="tech-box">
            <h4>3️⃣ Giai Đoạn 3: Huấn Luyện Tương Phản Bi-Encoder (Contrastive Fine-Tuning)</h4>
            <ul>
                <li><b>Kiến trúc Sentence-BERT Bi-Encoder</b>: Chuyển đổi văn bản thành dense vectors 384 chiều (hoặc 768 chiều với MPNet).</li>
                <li><b>Hàm mất mát <code>MultipleNegativesRankingLoss</code></b>:
                     <br>Tăng độ tương đồng của cặp CV–JD dương và giảm độ tương đồng với các JD âm trong batch.</li>
                <li><b>Siêu tham số huấn luyện</b>: Optimizer AdamW, Learning Rate $2\times 10^{-5}$, Linear Warmup 10%, Batch Size 16.</li>
            </ul>
        </div>

        <div class="tech-box">
            <h4>4️⃣ Giai Đoạn 4: So Khớp Trọng Số Theo Trường & Hiệu Chuẩn Thâm Niên (Field-Weighted Matching)</h4>
            <ul>
                <li><b>Mã hóa vector độc lập từng section</b>: Encode riêng <code>(CV_skills, JD_skills)</code>, <code>(CV_exp, JD_exp)</code>, <code>(CV_sum, JD_sum)</code>.</li>
                <li><b>Tính Cosine Similarity</b>: Tích vô hướng của hai vector đã chuẩn hóa cho từng cặp trường.</li>
                <li><b>Tối ưu trọng số Grid Search</b>: Benchmark chọn trọng số trên validation. Demo mặc định dùng Skills 50%, Experience 35%, Summary 15%.</li>
                <li><b>Hiệu chuẩn số năm kinh nghiệm (YoE Score)</b>: Thưởng điểm nếu đạt/vượt yêu cầu số năm kinh nghiệm, phạt điểm theo tỷ lệ nếu thiếu kinh nghiệm so với JD.</li>
            </ul>
        </div>

        <div class="tech-box">
            <h4>5️⃣ Giai Đoạn 5: Trí Tuệ Nhân Tạo Có Thể Giải Thích Từng Câu (Sentence-Level XAI)</h4>
            <ul>
                <li><b>Phân tách câu có ý nghĩa</b>: Bẻ nhỏ văn bản JD và CV thành các câu độc lập.</li>
                <li><b>Tính ma trận tương đồng câu</b>: So sánh từng câu JD với các câu trong CV.</li>
                <li><b>Nối bằng chứng</b>: Tìm câu trong CV có độ trùng khớp ngữ nghĩa cao nhất với từng câu yêu cầu trong JD và gắn nhãn trực quan (🟢 Strong, 🟡 Moderate, 🔴 Gap).</li>
            </ul>
        </div>
        """, unsafe_allow_html=True)

    # --- RESEARCH SUB-TAB 3: MODEL MECHANISM COMPARISON ---
    with research_subtabs[2]:
        st.markdown("#### 🔬 So Sánh Kiến Trúc & Cơ Chế Hoạt Động Giữa Các Models")

        m_tabs = st.tabs([
            "1. TF-IDF + Cosine",
            "2. Okapi BM25",
            "3. Pre-trained SBERT",
            "4. Proposed SBERT + Hard Negatives",
            "5. Multi-Model (BGE & MPNet)"
        ])

        with m_tabs[0]:
            st.markdown("""
            ### 🏷️ Baseline 1: TF-IDF + Cosine Similarity
            - **Nguyên lý hoạt động**: Tạo vector thưa (Sparse Vector) dựa trên tần suất xuất hiện từ ($TF$) và tần suất nghịch đảo trong văn bản ($IDF$).
            - **Ưu điểm**: Tốc độ tính toán siêu nhanh, không tốn tài nguyên GPU.
            - **Nhược điểm chí mạng**: Hoàn toàn bỏ sót ngữ nghĩa và từ đồng nghĩa (ví dụ: *"Machine Learning"* không khớp *"Trí tuệ nhân tạo"* nếu không có từ khóa bề mặt).
            """)

        with m_tabs[1]:
            st.markdown("""
            ### 📑 Baseline 2: Okapi BM25
            - **Nguyên lý hoạt động**: Hàm xếp hạng xác suất dựa trên tần suất từ được điều chuẩn theo độ dài trung bình của tài liệu ($k_1=1.5, b=0.75$).
            - **Ưu điểm**: Xử lý văn bản dài tốt hơn TF-IDF, tránh việc văn bản dài được cộng điểm quá mức.
            - **Nhược điểm**: Vẫn là mô hình khớp từ khóa từ vựng, không có hiểu biết ngữ cảnh sâu.
            """)

        with m_tabs[2]:
            st.markdown("""
            ### 🌐 Baseline 3: Pre-trained SBERT (`all-MiniLM-L6-v2`) Zero-Shot
            - **Nguyên lý hoạt động**: Sử dụng Transformer Bi-Encoder tiền huấn luyện trên 1 tỷ cặp câu tiếng Anh để ánh xạ văn bản sang không gian vector 384 chiều.
            - **Ưu điểm**: Hiểu được các từ đồng nghĩa và cấu trúc câu phức tạp.
            - **Nhược điểm**: Do chưa được huấn luyện trên miền dữ liệu HR, mô hình dễ nhầm lẫn giữa các vị trí khác nhau có chung từ khóa phụ (ví dụ: Developer vs Data Analyst cùng biết Python).
            """)

        with m_tabs[3]:
            st.markdown("""
            ### ⚡ Proposed 1 & 2: SBERT Fine-Tuned (Hard Negative Mining + Field-Weighted)
            - **Nguyên lý hoạt động**: Fine-tune mô hình Bi-Encoder với `MultipleNegativesRankingLoss` trên tập dữ liệu Triplet đã qua khai phá Hard Negatives, kết hợp so khớp trọng số theo 3 trường (Skills 50%, Experience 35%, Summary 15%).
            """)

        with m_tabs[4]:
            st.markdown("""
            ### 🚀 Multi-Model Benchmarks: BGE-Small & all-mpnet-base-v2
            - **BGE Small en-v1.5** và **all-mpnet-base-v2** được so sánh trong bảng benchmark đa mô hình khi chạy được phép đo.
            """)

    # --- RESEARCH SUB-TAB 4: INTERACTIVE MODEL SANDBOX ---
    with research_subtabs[3]:
        st.markdown("#### 🧪 Phòng Thử Nghiệm Model Trực Tiếp (Model Sandbox)")
        st.write("Cho phép nhà nghiên cứu thay đổi mô hình và cấu hình trọng số để so sánh kết quả tức thì:")

        sb_col1, sb_col2 = st.columns(2)
        with sb_col1:
            exp_model_choice = st.selectbox(
                "Chọn Mô Hình Thử Nghiệm:",
                [
                    "Proposed 2: Fine-Tuned SBERT + Field-Weighted + YoE",
                    "Proposed 1: Fine-Tuned SBERT (Hard Negatives)",
                    "Baseline 3: Pre-trained SBERT (all-MiniLM-L6-v2)",
                    "Baseline 1: TF-IDF + Cosine",
                ] + ([CAREER_DOMAIN_LABEL] if CAREER_DOMAIN_MODEL_PATH.is_file() else []),
                key="exp_model_sel"
            )
            exp_w_s = st.slider("Trọng số Skills:", 0.1, 0.8, 0.50, 0.05, key="exp_ws")
            exp_w_e = st.slider("Trọng số Experience:", 0.1, 0.8, 0.35, 0.05, key="exp_we")
            exp_w_m = st.slider("Trọng số Summary:", 0.05, 0.5, 0.15, 0.05, key="exp_wm")

        with sb_col2:
            sandbox_cv = st.selectbox("CV mẫu", list(SAMPLE_CVS), key="sandbox_cv")
            sandbox_jd = st.selectbox("JD mẫu", list(SAMPLE_JDS), key="sandbox_jd")
            if st.button("Chấm điểm mẫu", key="sandbox_run"):
                cv = SAMPLE_CVS[sandbox_cv]
                jd = SAMPLE_JDS[sandbox_jd]
                finetuned = MODEL_SAVE_DIR / "sbert_hard_negatives"
                if exp_model_choice == CAREER_DOMAIN_LABEL:
                    score = load_career_domain_ranker().score(cv, sandbox_jd, jd)
                elif exp_model_choice.startswith("Baseline 1"):
                    score = TFIDFBaseline().compute_similarity(cv, jd) * 100
                elif exp_model_choice.startswith("Baseline 3"):
                    embeddings = load_embedding_model(DEFAULT_SBERT_MODEL).encode([cv, jd], normalize_embeddings=True)
                    score = float(embeddings[0] @ embeddings[1]) * 100
                elif not has_model_checkpoint(finetuned):
                    st.warning("Chưa có trọng số MiniLM fine-tuned.")
                    score = None
                elif exp_model_choice.startswith("Proposed 1"):
                    embeddings = load_embedding_model(str(finetuned)).encode([cv, jd], normalize_embeddings=True)
                    score = float(embeddings[0] @ embeddings[1]) * 100
                else:
                    sandbox_matcher = FieldWeightedMatcher(
                        load_embedding_model(str(finetuned)),
                        weights={"skills": exp_w_s, "experience": exp_w_e, "summary": exp_w_m},
                    )
                    score = sandbox_matcher.match_cv_text_and_jd_text(
                        cv, sandbox_jd, jd, include_explanations=False,
                    )["calibrated_match_score"]
                if score is not None:
                    display_score = f"{score:.4f} / 1" if exp_model_choice == CAREER_DOMAIN_LABEL else f"{score:.2f}%"
                    st.metric("Điểm trên cặp mẫu", display_score)
                st.caption("Các trọng số chỉ áp dụng cho mô hình Field-Weighted trong Sandbox.")

