import re
from datetime import date
from typing import Any, Dict, Tuple, List

import pandas as pd
from src.config import CV_FILE_PATH, JD_FILE_PATH, RANDOM_SEED

def clean_text(text: str) -> str:
    """Cleans HTML tags, multi-spaces, and special non-printable characters."""
    if not isinstance(text, str):
        return ""
    # Strip HTML tags
    text = re.sub(r'<[^>]+>', ' ', text)
    # Remove URL links
    text = re.sub(r'http[s]?://\S+', ' ', text)
    # Replace multiple spaces while keeping reasonable single spaces
    text = re.sub(r'[ \t\r\f\v]+', ' ', text)
    text = re.sub(r'\n+', '\n', text)
    return text.strip()

# ==============================================================================
# FIX 1: Comprehensive Skill Taxonomy — Expanded with aliases, Vietnamese & abbreviations
# ==============================================================================
SKILL_TAXONOMY = {
    # Programming Languages & Core
    "python", "java", "c++", "c#", "golang", "go", "rust", "javascript", "typescript",
    "php", "ruby", "swift", "kotlin", "scala", "r", "dart", "sql", "html", "css",
    "bash", "shell", "powershell", "perl", "matlab", "vba",

    # Abbreviations & Short Forms (crucial for matching)
    "ml", "dl", "ai", "nlp", "cv", "api", "etl", "elt", "oop", "sdk", "ide",
    "ner", "asr", "tts", "rag", "llm", "llms", "pii", "ci/cd",

    # Frameworks & Libraries
    "react", "react native", "angular", "vue", "vue.js", "next.js", "node.js", "express",
    "django", "flask", "fastapi", "spring", "spring boot", "asp.net", ".net core", "laravel",
    "flutter", "tensorflow", "pytorch", "keras", "scikit-learn", "huggingface", "hugging face",
    "transformers", "opencv", "spacy", "nltk", "pandas", "numpy", "matplotlib", "seaborn",
    "streamlit", "gradio", "celery", "pydantic", "sqlalchemy",

    # Generative AI, LLMs, NLP & Audio / Speech
    "langchain", "llamaindex", "llamacpp", "llama.cpp", "langsmith", "ollama", "vllm",
    "whisper", "faster-whisper", "speech-to-text", "text-to-speech", "speaker diarization",
    "speech recognition", "pii masking", "machine translation", "named entity recognition",
    "fine-tuning", "fine tuning", "prompt engineering", "lora", "qlora", "peft", "ppo", "dpo",
    "retrieval augmented generation", "sentence embeddings", "contrastive learning",
    "vector search", "large language models", "deep learning", "machine learning",
    "computer vision", "trí tuệ nhân tạo", "học máy", "xử lý ngôn ngữ", "thị giác máy tính",

    # Databases & Vector Storage
    "chromadb", "faiss", "qdrant", "milvus", "weaviate", "pinecone", "postgresql", "mysql",
    "mongodb", "redis", "elasticsearch", "sqlite", "oracle", "cassandra", "dynamodb",
    "mariadb", "neo4j", "bigquery", "snowflake",

    # Cloud, DevOps, MLOps & Infrastructure
    "mlflow", "dvc", "wandb", "kubeflow", "docker", "kubernetes", "k8s", "terraform",
    "ansible", "jenkins", "gitlab ci", "github actions", "linux", "nginx", "apache",
    "microservices", "kafka", "rabbitmq", "rest api", "graphql", "grpc",
    "aws", "azure", "gcp", "google cloud", "rbac", "iam", "git",

    # Data Engineering & BI
    "data analysis", "data mining", "data engineering", "power bi", "tableau", "spark",
    "hadoop", "airflow", "dbt",

    # Design & Creative
    "figma", "adobe xd", "photoshop", "illustrator", "ui/ux", "wireframing", "prototyping",
    "user research", "after effects", "premiere pro", "indesign",

    # Management, Business & HR
    "agile", "scrum", "kanban", "jira", "confluence", "product management",
    "project management", "recruitment", "talent acquisition", "hris", "payroll",
    "performance management", "labor law", "employee relations", "business development",
    "sales", "crm", "salesforce", "hubspot", "digital marketing", "seo", "sem",
    "google analytics", "financial analysis", "accounting", "auditing", "taxation", "budgeting",

    # Soft Skills & Competencies
    "leadership", "communication", "teamwork", "problem solving", "critical thinking",
    "time management", "negotiation", "presentation", "mentoring", "strategic planning"
}

# ==============================================================================
# FIX 6: Improved YoE extraction — handles more Vietnamese patterns
# ==============================================================================
def extract_skills_from_text(text: str) -> List[str]:
    """Extracts known skill keywords from text using whole-word boundary matching."""
    if not isinstance(text, str) or not text.strip():
        return []

    text_lower = " " + text.lower() + " "
    found_skills = []

    # Sort taxonomy by length descending to match multi-word skills first
    sorted_taxonomy = sorted(SKILL_TAXONOMY, key=lambda s: len(s), reverse=True)

    matched_ranges = []
    for skill in sorted_taxonomy:
        # Regex to match exact skill token with word boundaries or punctuation
        # More flexible boundary for short abbreviations (ml, dl, ai, cv)
        if len(skill) <= 3:
            # For short abbreviations, require stricter word boundary
            pattern = r'(?<![a-zA-Z0-9_])' + re.escape(skill) + r'(?![a-zA-Z0-9_])'
        else:
            pattern = r'(?<![a-zA-Z0-9_#+])' + re.escape(skill) + r'(?![a-zA-Z0-9_#+])'
        for match in re.finditer(pattern, text_lower):
            start, end = match.span()
            # Avoid overlapping sub-matches
            if not any(s <= start < e or s < end <= e for s, e in matched_ranges):
                matched_ranges.append((start, end))
                # Standardize aliases
                norm_skill = skill
                if norm_skill == "hugging face":
                    norm_skill = "huggingface"
                found_skills.append(norm_skill)
                break  # Record skill once

    return sorted(list(set(found_skills)))


def extract_experience_years(text: str, *, include_timeline: bool = True) -> float:
    """Estimate experience from stated durations and, optionally, work date ranges."""
    if not isinstance(text, str) or not text.strip():
        return 0.0

    text_lower = text.lower()
    direct_pattern = (
        r'(?<![\w.])(\d+(?:\.\d+)?)(?:\s*(?:[-–—]|\bto\b|\bđến\b)\s*\d+(?:\.\d+)?)?'
        r'\+?\s*(?:years?|yrs?|năm)\b'
    )
    detected_years = [float(match.group(1)) for match in re.finditer(direct_pattern, text_lower)]
    max_direct = max((years for years in detected_years if 0 < years <= 40), default=0.0)
    if not include_timeline:
        return round(max_direct, 1)

    timeline_pattern = (
        r'\b(19\d{2}|20\d{2})\s*(?:[-–—]|\bto\b|\bđến\b)\s*'
        r'(19\d{2}|20\d{2}|present|now|current|hiện\s*tại|nay)\b'
    )
    current_year = date.today().year
    timeline_spans = []
    for m in re.finditer(timeline_pattern, text_lower):
        start = int(m.group(1))
        end = int(m.group(2)) if m.group(2).isdigit() else current_year
        if start <= end <= current_year and end - start <= 35:
            timeline_spans.append((start, max(end, start + 0.5)))
    total = 0.0
    last_end = 0.0
    for start, end in sorted(timeline_spans):
        if end > last_end:
            total += end - max(start, last_end)
            last_end = end
    return round(max(max_direct, min(total, 35.0)), 1)


def extract_seniority_level(text: str, yoe: float = None) -> str:
    """
    Determines Seniority Level based on title/text keywords and Years of Experience.
    """
    if not isinstance(text, str):
        return "Unknown"

    text_lower = text.lower()

    if re.search(r'\b(lead|principal|head|director|manager|architect|trưởng phòng|quản lý|tech lead)\b', text_lower):
        return "Lead / Manager"
    if re.search(r'\b(senior|sr\.|chuyên viên cao cấp|kỹ sư cao cấp)\b', text_lower):
        return "Senior"
    if re.search(r'\b(mid|middle|intermediate|chuyên viên)\b', text_lower):
        return "Mid-Level"
    if re.search(r'\b(junior|jr\.|entry level|mới tốt nghiệp)\b', text_lower):
        return "Junior"
    if re.search(r'\b(intern|internship|fresher|thực tập|thực tập sinh)\b', text_lower):
        return "Intern / Fresher"

    if yoe is not None:
        if yoe >= 7.0:
            return "Lead / Manager"
        elif yoe >= 4.0:
            return "Senior"
        elif yoe >= 2.0:
            return "Mid-Level"
        elif yoe >= 1.0:
            return "Junior"
        elif yoe > 0.0:
            return "Intern / Fresher"

    return "Mid-Level"


def split_into_meaningful_sentences(text: str, min_len: int = 15) -> List[str]:
    """
    Splits text into meaningful sentences or bullet points for explainable alignment.
    Supports newlines, bullet points, colons with subsections, and sentence boundaries.
    """
    if not isinstance(text, str) or not text.strip():
        return []

    # Split by newlines, bullet points, colons, or periods
    raw_lines = re.split(r'[\r\n•\-\*\•]+|(?<=[.!?])\s+|(?<=[;])\s+', text)
    sentences = []
    for line in raw_lines:
        cleaned = re.sub(r'\s+', ' ', line).strip()
        if len(cleaned) >= min_len and not cleaned.lower().startswith(('summary:', 'skills:', 'experience:', 'education:')):
            sentences.append(cleaned)
    return sentences


# ==============================================================================
# BÓC TÁCH THỰC THỂ CẤU TRÚC (STRUCTURED ENTITY EXTRACTION)
# ==============================================================================
def extract_cv_entities_structured(raw_text: str) -> Dict[str, Any]:
    """
    Bóc tách toàn diện tất cả thực thể trong CV thành cấu trúc JSON chuẩn:
    - Hồ sơ cá nhân (Họ tên, Vị trí, Email, Điện thoại, GitHub, LinkedIn)
    - Tóm tắt chuyên môn (Summary, YoE, Seniority, Lĩnh vực)
    - Học vấn (Trường, Bằng cấp, Niên khóa, Địa điểm)
    - Kinh nghiệm làm việc (Công ty, Chức danh, Thời gian, Dự án con, Trách nhiệm)
    - Dự án cá nhân (Tên dự án, Tech stack, Thời gian, Mô tả, Metrics)
    - Kỹ năng kỹ thuật theo danh mục (Ngôn ngữ, AI/ML, Dữ liệu, MLOps, Ngoại ngữ)
    - Semantic Chunks tối ưu hóa cho mô hình SBERT tạo vector embedding.
    """
    text = raw_text.strip() if isinstance(raw_text, str) else ""
    lines = [l.strip() for l in text.split("\n") if l.strip()]

    cv_data = {
        "candidate_profile": {
            "full_name": "",
            "target_title": "",
            "contact_info": {
                "phone": "",
                "email": "",
                "github": "",
                "linkedin": ""
            }
        },
        "professional_summary": {
            "summary_text": "",
            "estimated_yoe": 0.0,
            "seniority_level": "Unknown",
            "core_specializations": []
        },
        "education": [],
        "work_experience": [],
        "personal_projects": [],
        "technical_skills": {
            "programming_languages_and_frameworks": [],
            "ai_machine_learning_nlp": [],
            "data_processing_and_storage": [],
            "mlops_devops_tools": [],
            "certifications_and_languages": [],
            "all_extracted_skills": []
        },
        "semantic_chunks": {
            "skills_chunk": "",
            "experience_chunk": "",
            "projects_chunk": "",
            "summary_chunk": "",
            "combined_experience_chunk": ""
        }
    }
    if not text:
        return cv_data

    # 1. Trích xuất thông tin liên hệ & Profile từ các dòng đầu
    header_lines = lines[:10]
    for line in header_lines:
        # Tên thường viết hoa hoặc nổi bật ở đầu
        if not cv_data["candidate_profile"]["full_name"]:
            if re.search(r'^[A-ZÀ-Ỹ\s]{4,40}$', line) and not any(h in line.upper() for h in ["SUMMARY", "RESUME", "CURRICULUM", "CV", "ENGINEER", "DEVELOPER"]):
                cv_data["candidate_profile"]["full_name"] = line
        
        # Vị trí mục tiêu
        if not cv_data["candidate_profile"]["target_title"]:
            if re.search(r'\b(ENGINEER|DEVELOPER|DATA SCIENTIST|ANALYST|MANAGER|KỸ SƯ|CHUYÊN VIÊN)\b', line, re.IGNORECASE):
                if line != cv_data["candidate_profile"]["full_name"]:
                    cv_data["candidate_profile"]["target_title"] = line

        # SĐT
        phone_m = re.search(r'(\b0\d{9,10}\b|\+84\d{9,10})', line)
        if phone_m and not cv_data["candidate_profile"]["contact_info"]["phone"]:
            cv_data["candidate_profile"]["contact_info"]["phone"] = phone_m.group(1)

        # Email
        email_m = re.search(r'[\w\.-]+@[\w\.-]+\.\w+', line)
        if email_m and not cv_data["candidate_profile"]["contact_info"]["email"]:
            cv_data["candidate_profile"]["contact_info"]["email"] = email_m.group(0)

        # GitHub
        github_m = re.search(r'(?:https?://)?(?:www\.)?github\.com/([A-Za-z0-9_-]+)', line, re.IGNORECASE)
        if github_m and not cv_data["candidate_profile"]["contact_info"]["github"]:
            cv_data["candidate_profile"]["contact_info"]["github"] = f"https://github.com/{github_m.group(1)}"

        # LinkedIn
        linkedin_m = re.search(r'(?:https?://)?(?:www\.)?linkedin\.com/in/([A-Za-z0-9_-]+)', line, re.IGNORECASE)
        if linkedin_m and not cv_data["candidate_profile"]["contact_info"]["linkedin"]:
            cv_data["candidate_profile"]["contact_info"]["linkedin"] = f"https://linkedin.com/in/{linkedin_m.group(1)}"

    # 2. Phân đoạn các khối chính (Section Blocks)
    known_sec_headers = [
        "SUMMARY", "PROFESSIONAL SUMMARY", "PROFILE", "CAREER OBJECTIVE", "TÓM TẮT", "MỤC TIÊU",
        "EDUCATION", "ACADEMIC BACKGROUND", "HỌC VẤN", "BẰNG CẤP",
        "EXPERIENCE", "WORK EXPERIENCE", "PROFESSIONAL EXPERIENCE", "KINH NGHIỆM", "QUÁ TRÌNH LÀM VIỆC",
        "PERSONAL PROJECTS", "PROJECTS", "DỰ ÁN", "DỰ ÁN CÁ NHÂN",
        "TECHNICAL SKILLS", "SKILLS", "CORE COMPETENCIES", "KỸ NĂNG", "CHUYÊN MÔN"
    ]
    pattern_headers = r'(?:^|\n)\s*(?:[-•*]?\s*)(' + '|'.join([re.escape(h) for h in known_sec_headers]) + r')[:\s]*(?=\n|$)'

    splits = re.split(pattern_headers, text, flags=re.IGNORECASE)
    parsed_blocks = {}
    if len(splits) > 1:
        for idx in range(1, len(splits), 2):
            sec_name = splits[idx].strip().upper()
            sec_content = splits[idx + 1].strip() if idx + 1 < len(splits) else ""
            parsed_blocks[sec_name] = sec_content

    # Helper tìm content theo keywords
    def find_section_content(keywords):
        for k in keywords:
            for s_name, s_val in parsed_blocks.items():
                if k in s_name:
                    return s_val
        return ""

    # 3. Chi tiết từng mục:
    # A. Summary
    sum_content = find_section_content(["SUMMARY", "PROFILE", "OBJECTIVE", "TÓM TẮT", "MỤC TIÊU"])
    if not sum_content and len(lines) > 2:
        sum_content = " ".join(lines[1:5])
    
    cv_data["professional_summary"]["summary_text"] = sum_content
    exp_content = find_section_content(["EXPERIENCE", "KINH NGHIỆM", "LÀM VIỆC"])
    yoe_val = max(
        extract_experience_years(sum_content or "\n".join(lines[:3]), include_timeline=False),
        extract_experience_years(exp_content),
    )
    seniority_val = extract_seniority_level(text, yoe=yoe_val)
    cv_data["professional_summary"]["estimated_yoe"] = yoe_val
    cv_data["professional_summary"]["seniority_level"] = seniority_val

    # B. Education
    edu_content = find_section_content(["EDUCATION", "HỌC VẤN", "BẰNG CẤP", "ACADEMIC"])
    if edu_content:
        edu_lines = [l.strip() for l in edu_content.split("\n") if l.strip()]
        edu_item = {
            "institution": "",
            "degree": "",
            "period": "",
            "location": ""
        }
        for l in edu_lines:
            if re.search(r'\b(University|College|Đại học|Học viện|School|Institute)\b', l, re.IGNORECASE):
                edu_item["institution"] = l
            elif re.search(r'\b(Bachelor|Master|Degree|Cử nhân|Kỹ sư|Thạc sĩ|Doctor|PhD)\b', l, re.IGNORECASE):
                edu_item["degree"] = l
            elif re.search(r'\b(199\d|20[0-2]\d)\s*[-–]\s*(199\d|20[0-2]\d|Present|Now|Hiện tại)\b', l, re.IGNORECASE):
                edu_item["period"] = l
            elif re.search(r'\b(Vietnam|City|Hà Nội|Hồ Chí Minh|Đà Nẵng)\b', l, re.IGNORECASE):
                edu_item["location"] = l
        if edu_item["institution"] or edu_item["degree"]:
            cv_data["education"].append(edu_item)

    # C. Work Experience
    if exp_content:
        exp_lines = [l.strip() for l in exp_content.split("\n") if l.strip()]
        company_line = exp_lines[0] if exp_lines else ""
        cv_data["work_experience"].append({
            "raw_experience_content": exp_content,
            "company_name": company_line,
            "extracted_roles": [l for l in exp_lines if re.search(r'\b(Engineer|Developer|Lead|Specialist|Manager|Intern)\b', l, re.IGNORECASE)]
        })

    # D. Personal Projects
    proj_content = find_section_content(["PERSONAL PROJECTS", "PROJECTS", "DỰ ÁN"])
    if proj_content:
        cv_data["personal_projects"].append({
            "raw_projects_content": proj_content
        })

    # E. Technical Skills
    skills_content = find_section_content(["TECHNICAL SKILLS", "SKILLS", "KỸ NĂNG", "CHUYÊN MÔN"])
    all_skills_found = extract_skills_from_text(text)
    cv_data["technical_skills"]["all_extracted_skills"] = all_skills_found

    if skills_content:
        # Phân loại danh mục nếu có
        for line in skills_content.split("\n"):
            line_c = line.strip()
            if not line_c:
                continue
            if re.search(r'Programming Languages?|Ngôn ngữ lập trình', line_c, re.IGNORECASE):
                cv_data["technical_skills"]["programming_languages_and_frameworks"] = [s.strip().rstrip('.,;') for s in re.split(r'[,:•]+', line_c)[1:] if s.strip()]
            elif re.search(r'AI/ML|Machine Learning|Deep Learning', line_c, re.IGNORECASE):
                cv_data["technical_skills"]["ai_machine_learning_nlp"] = [s.strip().rstrip('.,;') for s in re.split(r'[,:•]+', line_c)[1:] if s.strip()]
            elif re.search(r'Data Processing|Dữ liệu|Database', line_c, re.IGNORECASE):
                cv_data["technical_skills"]["data_processing_and_storage"] = [s.strip().rstrip('.,;') for s in re.split(r'[,:•]+', line_c)[1:] if s.strip()]
            elif re.search(r'DevOps|MLOps|Cloud', line_c, re.IGNORECASE):
                cv_data["technical_skills"]["mlops_devops_tools"] = [s.strip().rstrip('.,;') for s in re.split(r'[,:•]+', line_c)[1:] if s.strip()]
            elif re.search(r'English|Tiếng Anh|Certificate|Chứng chỉ', line_c, re.IGNORECASE):
                cv_data["technical_skills"]["certifications_and_languages"].append(line_c)

    # 4. Tạo Semantic Chunks chuẩn hóa cho SBERT Vectorization
    skills_text_clean = skills_content if skills_content else ", ".join(all_skills_found)
    cv_data["semantic_chunks"]["skills_chunk"] = f"Technical Skills and Qualifications: {skills_text_clean}".strip()
    cv_data["semantic_chunks"]["experience_chunk"] = exp_content if exp_content else text[:800]
    cv_data["semantic_chunks"]["projects_chunk"] = proj_content if proj_content else ""
    cv_data["semantic_chunks"]["summary_chunk"] = (
        f"Candidate: {cv_data['candidate_profile']['full_name'] or 'Candidate'}, "
        f"Target Title: {cv_data['candidate_profile']['target_title'] or 'Specialist'}. "
        f"Seniority: {seniority_val} (~{yoe_val} years experience). "
        f"Summary: {sum_content}."
    )
    # Gộp cả Experience và Projects để SBERT có cái nhìn toàn diện nhất
    if exp_content and proj_content:
        combined_exp = f"{exp_content}\n\nKey Projects:\n{proj_content}".strip()
    elif exp_content:
        combined_exp = exp_content.strip()
    elif proj_content:
        combined_exp = f"Key Projects:\n{proj_content}".strip()
    else:
        combined_exp = ""

    cv_data["semantic_chunks"]["combined_experience_chunk"] = combined_exp

    return cv_data


def parse_cv_sections(cv_text: str) -> Dict[str, Any]:
    """
    Intelligently parses full CV text into structured sections.
    Enhanced to return both legacy fields (skills, experience, summary)
    and rich structured entities for advanced matching and UI display.
    """
    entities = extract_cv_entities_structured(cv_text)
    
    # Legacy section format fallback to guarantee 100% backward compatibility
    legacy_secs = parse_sections_from_text(cv_text, is_jd=False)

    skills_val = entities["semantic_chunks"]["skills_chunk"] if len(entities["semantic_chunks"]["skills_chunk"].strip()) > 35 else legacy_secs["skills"]
    exp_val = entities["semantic_chunks"]["combined_experience_chunk"] if len(entities["semantic_chunks"]["combined_experience_chunk"].strip()) > 20 else legacy_secs["experience"]
    sum_val = entities["semantic_chunks"]["summary_chunk"] if len(entities["semantic_chunks"]["summary_chunk"].strip()) > 20 else legacy_secs["summary"]

    # Merge rich entities with legacy structure
    result = {
        "skills": skills_val,
        "experience": exp_val,
        "summary": sum_val,
        # Rich Structured Attributes
        "candidate_profile": entities["candidate_profile"],
        "professional_summary": entities["professional_summary"],
        "education": entities["education"],
        "work_experience": entities["work_experience"],
        "personal_projects": entities["personal_projects"],
        "technical_skills": entities["technical_skills"],
        "semantic_chunks": entities["semantic_chunks"]
    }
    return result


def parse_jd_sections(title: str, description: str, skills_desc: str = "") -> Dict[str, str]:
    """
    Intelligently parses JD fields into 3 structured sections:
    - skills (requirements, technical stack, qualifications)
    - experience (responsibilities, duties, description)
    - summary (title, company context, overview, benefits)
    """
    combined_desc = f"{description}\n{skills_desc}".strip()
    return parse_sections_from_text(combined_desc, default_title=title, is_jd=True)


def parse_sections_from_text(raw_text: str, default_title: str = "", is_jd: bool = False, _depth: int = 0) -> Dict[str, str]:
    """
    Robust section extractor supporting multi-line formatting, bullet points,
    colons, inline paragraphs, and bilingual (English/Vietnamese) section keywords.

    FIX 2: Correct default section initialization for JD vs CV.
    FIX 3: Enhanced inline text regex for Vietnamese text without separators.
    FIX 4: Guard against infinite recursion when sections are absent or headings recurse.
    """
    if not isinstance(raw_text, str) or not raw_text.strip():
        return {"skills": "", "experience": "", "summary": ""}

    text = raw_text.strip()

    # Section keyword patterns (Bilingual EN & VI) — expanded
    skills_pattern = r'(skills|technical skills|key competencies|core qualifications|expertise|technologies|kỹ năng|ky nang|chuyên môn|công nghệ|yêu cầu công việc|yeu cau|qualifications|requirements|lập trình|khung làm việc|frameworks|tech stack|kinh nghiệm bắt buộc|yêu cầu kỹ thuật)'
    exp_pattern = r'(experience|work history|employment history|professional experience|work experience|career history|kinh nghiệm|kinh nghiem|quá trình làm việc|trách nhiệm|trach nhiem|nhiệm vụ|mô tả công việc|responsibilities|duties|dự án|projects|vai trò|vị trí)'
    summary_pattern = r'(education|academic background|summary|profile|objective|certifications|educational history|học vấn|hoc van|bằng cấp|chứng chỉ|mục tiêu|giới thiệu|tổng quan|overview|about|mô tả chung|tốt nghiệp|degree)'
    benefits_pattern = r'(quyền lợi|benefits|phúc lợi|chế độ|lương thưởng|mức lương|compensation)'

    # ==================================================================
    # FIX 2: Correct starting section:
    # CV: usually starts with personal info / summary → "summary"
    # JD: usually starts with responsibilities → "experience"
    # ==================================================================
    current_sec = "experience" if is_jd else "summary"

    # Pre-normalize: separate glued section headings onto newlines if not already preceded by newline
    text = re.sub(
        r'(?<![\r\n])\s*(Trách nhiệm(?:\s*chính)?|Yêu cầu(?:\s*công việc)?|Lập trình(?:\s*&\s*Framework)?|Kỹ năng(?:\s*AI/ML)?|MLOps(?:\s*&\s*Data)?|Deployment(?:\s*&\s*MLOps)?|Responsibilities|Requirements|Qualifications|Experience|Education)[:：\s]',
        r'\n\1',
        text, flags=re.IGNORECASE
    )

    # 1. First attempt: Line-by-line heading detection
    lines = re.split(r'[\r\n]+', text)
    skills_chunks = []
    exp_chunks = []
    summary_chunks = []

    for line in lines:
        line_clean = line.strip()
        if not line_clean:
            continue
        line_lower = line_clean.lower()

        # Check for section header line (e.g. "Yêu cầu công việc:", "KỸ NĂNG:", "Trách nhiệm chính:")
        is_skills_hdr = bool(
            re.search(r'^\s*[-•*]?\s*' + skills_pattern, line_lower) or
            (re.search(skills_pattern, line_lower) and len(line_clean) < 80 and ':' in line_clean)
        )
        is_exp_hdr = bool(
            re.search(r'^\s*[-•*]?\s*' + exp_pattern, line_lower) or
            (re.search(exp_pattern, line_lower) and len(line_clean) < 80 and ':' in line_clean)
        )
        is_sum_hdr = bool(
            re.search(r'^\s*[-•*]?\s*' + summary_pattern, line_lower) or
            (re.search(summary_pattern, line_lower) and len(line_clean) < 80 and ':' in line_clean)
        )
        is_ben_hdr = bool(re.search(r'^\s*[-•*]?\s*' + benefits_pattern, line_lower))

        if is_ben_hdr:
            current_sec = "benefits"
            continue
        elif is_skills_hdr and not is_exp_hdr:
            current_sec = "skills"
            parts = re.split(r'[:：\-–]', line_clean, maxsplit=1)
            if len(parts) > 1 and len(parts[1].strip()) > 5:
                skills_chunks.append(parts[1].strip())
            continue
        elif is_exp_hdr and not is_skills_hdr:
            current_sec = "experience"
            parts = re.split(r'[:：\-–]', line_clean, maxsplit=1)
            if len(parts) > 1 and len(parts[1].strip()) > 5:
                exp_chunks.append(parts[1].strip())
            continue
        elif is_sum_hdr and not is_exp_hdr:
            current_sec = "summary"
            parts = re.split(r'[:：\-–]', line_clean, maxsplit=1)
            if len(parts) > 1 and len(parts[1].strip()) > 5:
                summary_chunks.append(parts[1].strip())
            continue

        if current_sec == "skills":
            skills_chunks.append(line_clean)
        elif current_sec == "experience":
            exp_chunks.append(line_clean)
        elif current_sec == "summary":
            summary_chunks.append(line_clean)

    # ==================================================================
    # FIX 3: Enhanced inline text fallback for text pasted without newlines
    # Handles cases like: "Trách nhiệm chínhSpeech & NLP: ... Yêu cầu công việcKinh nghiệm..."
    # ==================================================================
    if (not skills_chunks or not exp_chunks) and len(text) > 100:
        # Pattern 1: Standard split with colon separator
        inline_splits = re.split(
            r'(Trách nhiệm(?:\s+chính)?|Yêu cầu(?:\s+công việc)?|Kinh nghiệm(?:\s+công việc)?|Kỹ năng(?:\s+yêu cầu)?|Học vấn|Quyền lợi|Responsibilities|Requirements(?:\s+\S+)?|Skills(?:\s+\S+)?|Experience(?:\s+\S+)?|Education|Qualifications)[:：\s]*',
            text, flags=re.IGNORECASE
        )

        if len(inline_splits) > 2:
            for idx in range(1, len(inline_splits), 2):
                hdr = inline_splits[idx].lower().strip()
                chunk_text = inline_splits[idx + 1].strip() if idx + 1 < len(inline_splits) else ""
                if not chunk_text:
                    continue
                if re.search(skills_pattern, hdr) and not re.search(exp_pattern, hdr):
                    skills_chunks.append(chunk_text)
                elif re.search(exp_pattern, hdr):
                    exp_chunks.append(chunk_text)
                elif re.search(summary_pattern, hdr):
                    summary_chunks.append(chunk_text)

        # Pattern 2: No-separator inline (e.g. "Trách nhiệm chínhSpeech & NLP")
        # Use capital letter boundary detection to split concatenated headings
        # Guarded by _depth == 0 to strictly prevent any infinite recursion
        if _depth == 0 and (not skills_chunks or not exp_chunks):
            # Insert newlines before known headings only if NOT already preceded by a newline
            text_reformat = re.sub(
                r'(?<![\r\n])\s*(Trách nhiệm(?:\s*chính)?|Yêu cầu(?:\s*công việc)?|Lập trình(?:\s*&\s*Framework)?|Kỹ năng(?:\s*AI/ML)?|MLOps(?:\s*&\s*Data)?|Deployment(?:\s*&\s*MLOps)?)',
                r'\n\1',
                text, flags=re.IGNORECASE
            )
            if text_reformat != text:
                # Re-parse at most once with reformatted text (guard with _depth=1)
                reparse = parse_sections_from_text(text_reformat, default_title=default_title, is_jd=is_jd, _depth=_depth + 1)
                # Merge if we got better results
                re_clean = re.sub(r'\s+', ' ', text_reformat).strip()
                if reparse.get('skills') and not skills_chunks and reparse['skills'] != re_clean:
                    skills_chunks = [reparse['skills']]
                if reparse.get('experience') and not exp_chunks and reparse['experience'] != re_clean:
                    exp_chunks = [reparse['experience']]
                if reparse.get('summary') and not summary_chunks:
                    summary_chunks = [reparse['summary']]

    # ==================================================================
    # FIX 2 (continued): Better fallback — use full text instead of truncated slice
    # When parsing fails, SBERT works better on full relevant text
    # ==================================================================
    clean_full = re.sub(r'\s+', ' ', text).strip()

    # For skills fallback: use the entire text (SBERT will still find relevant parts)
    # Previously was: clean_full[:600] which could cut mid-sentence
    res_skills = " ".join(skills_chunks).strip() if skills_chunks else clean_full
    res_exp = " ".join(exp_chunks).strip() if exp_chunks else clean_full
    res_sum = " ".join(summary_chunks).strip() if summary_chunks else clean_full[:400]

    if default_title and not res_sum.lower().startswith("job title"):
        res_sum = f"Job Title: {default_title}. {res_sum}"

    return {
        "skills": re.sub(r'\s+', ' ', res_skills).strip(),
        "experience": re.sub(r'\s+', ' ', res_exp).strip(),
        "summary": re.sub(r'\s+', ' ', res_sum).strip()
    }


def load_preprocessed_datasets(
    cv_sample_n: int = None, jd_sample_n: int = None, *, parse_sections: bool = True
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Loads Resume.csv and postings.csv, applies section parsing, and returns cleaned dataframes.
    """
    print("Loading CV dataset from", CV_FILE_PATH)
    df_cv = pd.read_csv(CV_FILE_PATH)
    if cv_sample_n and len(df_cv) > cv_sample_n:
        df_cv = df_cv.sample(n=cv_sample_n, random_state=RANDOM_SEED).reset_index(drop=True)

    df_cv['clean_full_text'] = df_cv['Resume_str'].apply(clean_text)
    df_cv = df_cv[df_cv['clean_full_text'].ne("")].copy()

    if parse_sections:
        parsed_cvs = df_cv['clean_full_text'].apply(parse_cv_sections)
        df_cv['cv_skills'] = [p['skills'] for p in parsed_cvs]
        df_cv['cv_experience'] = [p['experience'] for p in parsed_cvs]
        df_cv['cv_summary'] = [p['summary'] for p in parsed_cvs]

    print(f"Loaded {len(df_cv)} CV records across categories: {df_cv['Category'].nunique()}")

    print("Loading JD dataset from", JD_FILE_PATH)
    use_cols = ['job_id', 'title', 'description', 'skills_desc']
    nrows = (jd_sample_n * 3) if jd_sample_n else None
    df_jd = pd.read_csv(JD_FILE_PATH, usecols=use_cols, nrows=nrows)
    df_jd = df_jd.dropna(subset=['title', 'description']).reset_index(drop=True)

    if jd_sample_n and len(df_jd) > jd_sample_n:
        df_jd = df_jd.sample(n=jd_sample_n, random_state=RANDOM_SEED).reset_index(drop=True)

    df_jd['clean_title'] = df_jd['title'].apply(clean_text)
    df_jd['clean_description'] = df_jd['description'].apply(clean_text)
    df_jd['clean_skills_desc'] = df_jd['skills_desc'].fillna('').apply(clean_text)

    if parse_sections:
        parsed_jds = [
            parse_jd_sections(row['clean_title'], row['clean_description'], row['clean_skills_desc'])
            for _, row in df_jd.iterrows()
        ]
        df_jd['jd_skills'] = [p['skills'] for p in parsed_jds]
        df_jd['jd_experience'] = [p['experience'] for p in parsed_jds]
        df_jd['jd_summary'] = [p['summary'] for p in parsed_jds]

    print(f"Loaded {len(df_jd)} JD records.")
    return df_cv, df_jd
