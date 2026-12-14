"""
extract_entities.py
===================
Script thử nghiệm bóc tách thực thể từ tệp sample_cv.pdf do người dùng cung cấp và xuất JSON.
Chạy hoàn toàn bằng các công cụ mã nguồn mở (Open-Source), không dùng LLM/API ngoài.
"""

import os
import re
import json
import pymupdf

def clean_inline_text(text: str) -> str:
    """Loại bỏ ký tự thừa, chuẩn hóa khoảng trắng."""
    text = re.sub(r'[ \t]+', ' ', text)
    text = re.sub(r'\n+', '\n', text)
    return text.strip()

def extract_entities_from_pdf(pdf_path: str) -> dict:
    with pymupdf.open(pdf_path) as doc:
        raw_blocks = [
            block[4].strip()
            for page in doc
            for block in page.get_text("blocks", sort=True)
            if block[6] == 0 and block[4].strip()
        ]

    # Cấu trúc JSON đầu ra chuẩn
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
            "seniority_level": "",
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
            "certifications_and_languages": []
        },
        "semantic_chunks_for_vectorization": {
            "skills_chunk": "",
            "experience_chunk": "",
            "projects_chunk": "",
            "summary_chunk": ""
        }
    }

    # =========================================================================
    # A. BÓC TÁCH THÔNG TIN CÁ NHÂN (PROFILE & CONTACT)
    # =========================================================================
    # Khối 0, 1, 2, 3 thường là tên, chức danh và thông tin liên hệ
    for block in raw_blocks[:6]:
        # Tên thường viết in hoa ở đầu
        if not cv_data["candidate_profile"]["full_name"] and re.search(r'^[A-ZÀ-Ỹ\s]{5,}$', block):
            cv_data["candidate_profile"]["full_name"] = block.strip()
        elif "AI ENGINEER" in block.upper() and not cv_data["candidate_profile"]["target_title"]:
            cv_data["candidate_profile"]["target_title"] = block.strip()

        # Số điện thoại
        phone_match = re.search(r'(0\d{9,10}|\+84\d{9,10})', block)
        if phone_match and not cv_data["candidate_profile"]["contact_info"]["phone"]:
            cv_data["candidate_profile"]["contact_info"]["phone"] = phone_match.group(1)

        # Email
        email_match = re.search(r'[\w\.-]+@[\w\.-]+\.\w+', block)
        if email_match and not cv_data["candidate_profile"]["contact_info"]["email"]:
            cv_data["candidate_profile"]["contact_info"]["email"] = email_match.group(0)

        # GitHub
        github_match = re.search(r'(?:github\.com/)([A-Za-z0-9_-]+)', block)
        if github_match and not cv_data["candidate_profile"]["contact_info"]["github"]:
            cv_data["candidate_profile"]["contact_info"]["github"] = f"https://{github_match.group(0)}"

        # LinkedIn
        linkedin_match = re.search(r'(?:linkedin\.com/in/)([A-Za-z0-9_-]+)', block)
        if linkedin_match and not cv_data["candidate_profile"]["contact_info"]["linkedin"]:
            cv_data["candidate_profile"]["contact_info"]["linkedin"] = f"https://{linkedin_match.group(0)}"

    # =========================================================================
    # B. PHÂN TÁCH SECTION DỰA VÀO CÁC HEADING LỚN
    # =========================================================================
    sections = {}
    current_sec = "HEADER"
    sections[current_sec] = []

    known_headers = ["SUMMARY", "EDUCATION", "EXPERIENCE", "PERSONAL PROJECTS", "TECHNICAL SKILLS"]

    for b in raw_blocks:
        b_clean = b.strip()
        if b_clean in known_headers:
            current_sec = b_clean
            sections[current_sec] = []
        else:
            sections[current_sec].append(b_clean)

    # =========================================================================
    # C. BÓC TÁCH TỪNG SECTION
    # =========================================================================

    # 1. SUMMARY
    if "SUMMARY" in sections:
        sum_text = " ".join(sections["SUMMARY"]).replace("\n", " ").strip()
        cv_data["professional_summary"]["summary_text"] = sum_text
        
        # Bóc tách YoE
        yoe_m = re.search(r'(over|at least|khoảng|hơn)?\s*(\d+(?:\.\d+)?)\+?\s*(?:year|năm)', sum_text, re.IGNORECASE)
        if yoe_m:
            cv_data["professional_summary"]["estimated_yoe"] = float(yoe_m.group(2))
        
        # Cấp bậc
        if cv_data["professional_summary"]["estimated_yoe"] >= 4.0 or "Senior" in sum_text:
            cv_data["professional_summary"]["seniority_level"] = "Senior"
        elif cv_data["professional_summary"]["estimated_yoe"] >= 2.0:
            cv_data["professional_summary"]["seniority_level"] = "Mid-Level"
        elif cv_data["professional_summary"]["estimated_yoe"] >= 1.0:
            cv_data["professional_summary"]["seniority_level"] = "Junior"
        else:
            cv_data["professional_summary"]["seniority_level"] = "Fresher / Intern"

        # Specializations
        specs = ["Deep Learning", "Natural Language Processing (NLP)", "Speech-to-Text", "MLOps", "LLM integration", "containerized deployment"]
        cv_data["professional_summary"]["core_specializations"] = [s for s in specs if s.lower() in sum_text.lower()]

    # 2. EDUCATION
    if "EDUCATION" in sections:
        edu_text = "\n".join(sections["EDUCATION"])
        lines = [l.strip() for l in edu_text.split("\n") if l.strip()]
        
        edu_entry = {
            "institution": "",
            "degree": "",
            "start_date": "",
            "end_date": "",
            "location": ""
        }
        for l in lines:
            if "UNIVERSITY" in l.upper() or "ĐẠI HỌC" in l.upper():
                edu_entry["institution"] = l
            if "BACHELOR" in l.upper() or "CỬ NHÂN" in l.upper() or "KỸ SƯ" in l.upper():
                edu_entry["degree"] = l
            date_m = re.search(r'(Sep\s+\d{4}|\w+\s+\d{4})\s*[-–]\s*(Present|Now|\w+\s+\d{4})', l, re.IGNORECASE)
            if date_m:
                edu_entry["start_date"] = date_m.group(1)
                edu_entry["end_date"] = date_m.group(2)
            if "VIETNAM" in l.upper() or "CITY" in l.upper():
                edu_entry["location"] = l

        if any(edu_entry.values()):
            cv_data["education"].append(edu_entry)

    # 3. WORK EXPERIENCE
    if sections.get("EXPERIENCE"):
        exp_blocks = sections["EXPERIENCE"]
        # Phân tích công ty và các dự án
        company_info = exp_blocks[0] if exp_blocks else ""
        comp_lines = [l.strip() for l in company_info.split("\n") if l.strip()]
        
        work_entry = {
            "company_name": comp_lines[0] if comp_lines else "",
            "job_title": "",
            "period": "",
            "location": "",
            "sub_projects_and_responsibilities": []
        }
        for l in comp_lines:
            if re.search(r'(March|Jan|Feb|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)\s+\d{4}', l):
                work_entry["period"] = l
            elif "ENGINEER" in l.upper():
                work_entry["job_title"] = l
            elif "CITY" in l.upper() or "QUẬN" in l.upper():
                work_entry["location"] = l

        # Các dự án/nhiệm vụ trong công ty
        # Gom các sub-projects
        sub_proj_titles = [
            "LLM Integration (Cross-Project)",
            "Automated Call Center Audio Transcription System",
            "SEO-Customized Machine Translation Engine",
            "AI-Powered Keyword Intelligence and Clustering Tool"
        ]
        
        full_exp_text = "\n".join(exp_blocks[1:])
        
        # Bóc tách từng sub-project
        for title in sub_proj_titles:
            pattern = re.escape(title) + r'[:\s]*(.*?)(?=(?:' + '|'.join([re.escape(t) for t in sub_proj_titles]) + r')|$)'
            m = re.search(pattern, full_exp_text, re.DOTALL | re.IGNORECASE)
            if m:
                desc = clean_inline_text(m.group(1))
                # Trích xuất công nghệ chính
                techs = []
                for tech in ["Faster-Whisper", "Speech-to-Text", "Speaker Diarization", "Named Entity Recognition", "NER", "PII masking", "Machine Translation", "Glossary injection", "Large Language Models", "LLMs", "Semantic analysis", "Clustering"]:
                    if tech.lower() in desc.lower():
                        techs.append(tech)
                
                work_entry["sub_projects_and_responsibilities"].append({
                    "project_title": title,
                    "description": desc,
                    "technologies_used": sorted(set(techs))
                })

        cv_data["work_experience"].append(work_entry)

    # 4. PERSONAL PROJECTS
    if "PERSONAL PROJECTS" in sections:
        proj_blocks = sections["PERSONAL PROJECTS"]
        full_proj_text = "\n".join(proj_blocks)
        
        proj_definitions = [
            {
                "name": "RAG Pipeline ChatBot (RBAC Internal Banking)",
                "stack": "LangChain, ChromaDB",
                "date": "Nov 2025",
                "key_tools": ["LangChain", "ChromaDB", "Gemini API Embedding", "BGE-Large", "Gwen3 Embedding", "Ollama", "DeepSeek-R1", "RAGas", "LlamaIndex"],
                "metrics": "0.87 faithfulness, 0.89 relevance in human evaluation, 100 benchmark queries"
            },
            {
                "name": "Medical Chatbot — Transformer | PyTorch",
                "stack": "Transformer, PyTorch",
                "date": "Apr 2024",
                "key_tools": ["PyTorch", "Transformer", "GPT", "Byte Pair Encoding (BPE)", "PPO", "DPO"],
                "metrics": "BLEU score to 41.7, 4.5/5 response quality in human evaluation"
            },
            {
                "name": "Fake News Classification (NLP) | Scikit-learn, Gensim",
                "stack": "Scikit-learn, Gensim",
                "date": "Apr 2025",
                "key_tools": ["Scikit-learn", "Gensim", "Naive Bayes", "Logistic Regression", "Decision Tree", "Bag-of-Words (BoW)", "Doc2Vec"],
                "metrics": "91.2% accuracy using Doc2Vec with Logistic Regression"
            }
        ]

        for p_def in proj_definitions:
            # Tìm đoạn văn liên quan đến project
            pattern = re.escape(p_def["name"][:20]) + r'.*?(?=(?:' + '|'.join([re.escape(p["name"][:20]) for p in proj_definitions if p != p_def]) + r')|TECHNICAL SKILLS|$)'
            m = re.search(pattern, full_proj_text, re.DOTALL | re.IGNORECASE)
            if not m:
                continue
            raw_proj = m.group(0)
            desc_text = clean_inline_text(raw_proj)
            # Lọc bỏ tiêu đề dự án, tech stack và ngày tháng ở đầu mô tả
            desc_text = re.sub(r'^.*?' + re.escape(p_def["date"]), '', desc_text, flags=re.IGNORECASE | re.DOTALL)
            for drop_w in [p_def["name"], p_def["stack"], "UI/UX", "Process Flows", "|"]:
                desc_text = desc_text.replace(drop_w, "")
            desc_text = re.sub(r'^[\|\s\-\–\n]+', '', desc_text).strip()
            # Xóa các dòng rỗng
            desc_text = re.sub(r'\n+', '\n', desc_text).strip()

            cv_data["personal_projects"].append({
                "project_name": p_def["name"],
                "tech_stack_summary": p_def["stack"] if p_def["stack"].casefold() in raw_proj.casefold() else "",
                "completion_date": p_def["date"] if p_def["date"].casefold() in raw_proj.casefold() else "",
                "description_and_tasks": desc_text,
                "technologies_used": [tool for tool in p_def["key_tools"] if tool.casefold() in raw_proj.casefold()],
                "achievements_and_metrics": p_def["metrics"] if p_def["metrics"].casefold() in raw_proj.casefold() else ""
            })

    # 5. TECHNICAL SKILLS
    if "TECHNICAL SKILLS" in sections:
        skills_text = "\n".join(sections["TECHNICAL SKILLS"])
        
        # Programming Languages
        prog_m = re.search(r'Programming Languages[:\s]+(.*?)(?=\n[A-Z]|$)', skills_text, re.DOTALL)
        if prog_m:
            items = [i.strip().rstrip('.,;') for i in re.split(r'[,،•]+', prog_m.group(1)) if i.strip().rstrip('.,;')]
            cv_data["technical_skills"]["programming_languages_and_frameworks"] = items

        # AI/ML
        aiml_m = re.search(r'AI/ML[:\s]+(.*?)(?=\n[A-Z]|$)', skills_text, re.DOTALL)
        if aiml_m:
            items = [i.strip().rstrip('.,;') for i in re.split(r'[,،•]+', aiml_m.group(1)) if i.strip().rstrip('.,;')]
            cv_data["technical_skills"]["ai_machine_learning_nlp"] = items

        # Data Processing
        data_m = re.search(r'Data Processing[:\s]+(.*?)(?=\n[A-Z]|$)', skills_text, re.DOTALL)
        if data_m:
            items = [i.strip().rstrip('.,;') for i in re.split(r'[,،•]+', data_m.group(1)) if i.strip().rstrip('.,;')]
            cv_data["technical_skills"]["data_processing_and_storage"] = items

        # MLOps & DevOps
        mlops_m = re.search(r'MLOps & DevOps[:\s]+(.*?)(?=\n[A-Z]|$)', skills_text, re.DOTALL)
        if mlops_m:
            items = [i.strip().rstrip('.,;') for i in re.split(r'[,،•]+', mlops_m.group(1)) if i.strip().rstrip('.,;')]
            cv_data["technical_skills"]["mlops_devops_tools"] = items

        # Languages & Certificates
        eng_m = re.search(r'English[:\s]+(.*?)(?=\n|$)', skills_text)
        if eng_m:
            cv_data["technical_skills"]["certifications_and_languages"].append(f"English: {eng_m.group(1).strip()}")

    # =========================================================================
    # D. NARRATIVE CHUNKS FOR VECTORIZATION (CHUẨN HÓA CHO SBERT EMBEDDING)
    # =========================================================================
    all_skills = (
        cv_data["technical_skills"]["programming_languages_and_frameworks"] +
        cv_data["technical_skills"]["ai_machine_learning_nlp"] +
        cv_data["technical_skills"]["data_processing_and_storage"] +
        cv_data["technical_skills"]["mlops_devops_tools"]
    )
    cv_data["semantic_chunks_for_vectorization"]["skills_chunk"] = (
        f"Technical Skills and Proficiencies: {', '.join(all_skills)}. "
        f"Certifications: {', '.join(cv_data['technical_skills']['certifications_and_languages'])}."
    )

    exp_narrative = []
    for exp in cv_data["work_experience"]:
        sub_descs = " ".join([f"{p['project_title']}: {p['description']}" for p in exp["sub_projects_and_responsibilities"]])
        exp_narrative.append(f"Role: {exp['job_title']} at {exp['company_name']} ({exp['period']}). Responsibilities: {sub_descs}")
    cv_data["semantic_chunks_for_vectorization"]["experience_chunk"] = " ".join(exp_narrative)

    proj_narrative = []
    for p in cv_data["personal_projects"]:
        proj_narrative.append(f"Project {p['project_name']} using {p['tech_stack_summary']}. Key achievements: {p['achievements_and_metrics']}. Details: {p['description_and_tasks']}")
    cv_data["semantic_chunks_for_vectorization"]["projects_chunk"] = " ".join(proj_narrative)

    cv_data["semantic_chunks_for_vectorization"]["summary_chunk"] = (
        f"Candidate: {cv_data['candidate_profile']['full_name']}, Title: {cv_data['candidate_profile']['target_title']}. "
        f"Experience Level: {cv_data['professional_summary']['seniority_level']} with {cv_data['professional_summary']['estimated_yoe']} years experience. "
        f"Summary: {cv_data['professional_summary']['summary_text']} "
        f"Education: {cv_data['education'][0]['degree'] if cv_data['education'] else ''} from {cv_data['education'][0]['institution'] if cv_data['education'] else ''}."
    )

    return cv_data


if __name__ == "__main__":
    import sys
    if hasattr(sys.stdout, 'reconfigure'):
        sys.stdout.reconfigure(encoding='utf-8')

    base_dir = os.path.dirname(os.path.abspath(__file__))
    input_pdf = os.path.join(base_dir, "sample_cv.pdf")
    output_json = os.path.join(base_dir, "cv_entities_output.json")

    print(f"[*] Bắt đầu bóc tách thực thể từ: {input_pdf}")
    extracted_data = extract_entities_from_pdf(input_pdf)

    with open(output_json, "w", encoding="utf-8") as f:
        json.dump(extracted_data, f, ensure_ascii=False, indent=2)

    print(f"[✓] Bóc tách thành công! Đã ghi kết quả ra file: {output_json}\n")
    print("=" * 60)
    print("TỔNG HỢP CÁC THỰC THỂ ĐÃ BÓC TÁCH ĐƯỢC:")
    print("=" * 60)
    print(f"• Họ và Tên:          {extracted_data['candidate_profile']['full_name']}")
    print(f"• Vị trí mong muốn:   {extracted_data['candidate_profile']['target_title']}")
    print(f"• Email:              {extracted_data['candidate_profile']['contact_info']['email']}")
    print(f"• Điện thoại:         {extracted_data['candidate_profile']['contact_info']['phone']}")
    print(f"• GitHub:             {extracted_data['candidate_profile']['contact_info']['github']}")
    print(f"• LinkedIn:           {extracted_data['candidate_profile']['contact_info']['linkedin']}")
    print(f"• Số năm kinh nghiệm: {extracted_data['professional_summary']['estimated_yoe']} năm ({extracted_data['professional_summary']['seniority_level']})")
    print(f"• Học vấn:            {len(extracted_data['education'])} mục")
    print(f"• Kinh nghiệm:        {len(extracted_data['work_experience'])} công ty")
    print(f"• Dự án cá nhân:      {len(extracted_data['personal_projects'])} dự án lớn")
    print(f"• Kỹ năng bóc tách:   {len(extracted_data['technical_skills']['programming_languages_and_frameworks'])} ngôn ngữ/framework, {len(extracted_data['technical_skills']['ai_machine_learning_nlp'])} AI/ML skills, {len(extracted_data['technical_skills']['mlops_devops_tools'])} MLOps skills")
    print(f"• Chứng chỉ:          {extracted_data['technical_skills']['certifications_and_languages']}")
    print("=" * 60)
