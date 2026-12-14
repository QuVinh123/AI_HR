import os
import sys

if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')
if hasattr(sys.stderr, 'reconfigure'):
    sys.stderr.reconfigure(encoding='utf-8')

import argparse
from src.config import DEFAULT_SBERT_MODEL, MODEL_SAVE_DIR, has_model_checkpoint
from src.cv_loader import extract_text_from_file
from src.field_weighted_matcher import FieldWeightedMatcher
from src.baselines import TFIDFBaseline, PretrainedSBERTBaseline

def run_cli_demo(cv_file_path: str = None, cv_text: str = None, jd_title: str = None, jd_description: str = None, model_name: str = None):
    print("=========================================================")
    print("  INTERACTIVE DEMO: CV - JD MATCHING (SENTENCE EMBEDDING)")
    print("=========================================================\n")

    # Load CV content
    if cv_file_path:
        if not os.path.isfile(cv_file_path):
            raise SystemExit(f"CV file not found: {cv_file_path}")
        print(f"Reading CV from imported file: {cv_file_path}")
        cv_content = extract_text_from_file(cv_file_path)
        if not cv_content.strip():
            raise SystemExit("The selected CV file contains no readable text.")
    elif cv_text:
        cv_content = cv_text
    else:
        # Sample default CV text if none provided
        cv_content = """
        SUMMARY
        Senior AI & Machine Learning Engineer with 5+ years of experience in Natural Language Processing,
        Sentence Embeddings, PyTorch, Scikit-Learn, and MLOps pipelines.
        SKILLS
        Python, PyTorch, TensorFlow, HuggingFace Transformers, Sentence-BERT, Vector Databases (FAISS, Qdrant),
        REST APIs, Docker, Git, SQL, Data Preprocessing, Model Deployment.
        EXPERIENCE
        Senior AI Engineer | TechCorp (2021 - Present)
        - Developed semantic search engine using SBERT embeddings, improving retrieval accuracy by 35%.
        - Fine-tuned BERT and LLM models for text classification and info extraction.
        - Built automated data parsing pipelines for structured resume parsing.
        """

    if not jd_title:
        jd_title = "Senior AI / Machine Learning Engineer"
    if not jd_description:
        jd_description = """
        Job Description:
        We are seeking a Senior AI/ML Engineer to build state-of-the-art NLP models and semantic matching systems.
        Responsibilities:
        - Design and fine-tune transformer embedding models (SBERT, Bi-Encoders).
        - Implement text preprocessing, feature extraction, and model optimization.
        - Collaborate with backend engineers to deploy PyTorch models via Docker & REST APIs.
        Required Skills:
        - Strong proficiency in Python, PyTorch, Transformers, Sentence Embeddings.
        - Experience with Vector Databases, Docker, SQL, and MLOps tools.
        - 3+ years experience in NLP and Machine Learning.
        """

    # Check for model path
    model_map = {
        "bge_small": os.path.join(MODEL_SAVE_DIR, "bge_small_en_v1_5_finetuned"),
        "bge": os.path.join(MODEL_SAVE_DIR, "bge_small_en_v1_5_finetuned"),
        "minilm": os.path.join(MODEL_SAVE_DIR, "sbert_hard_negatives"),
        "mpnet": os.path.join(MODEL_SAVE_DIR, "all_mpnet_base_v2_finetuned"),
    }

    if model_name in model_map:
        local_path = model_map[model_name]
        model_path = local_path if has_model_checkpoint(local_path) else {
            "minilm": DEFAULT_SBERT_MODEL,
            "bge_small": "BAAI/bge-small-en-v1.5",
            "bge": "BAAI/bge-small-en-v1.5",
            "mpnet": "sentence-transformers/all-mpnet-base-v2",
        }[model_name]
    elif model_name:
        model_path = model_name
    else:
        finetuned_path = os.path.join(MODEL_SAVE_DIR, "sbert_hard_negatives")
        model_path = finetuned_path if has_model_checkpoint(finetuned_path) else DEFAULT_SBERT_MODEL

    print(f"Using Model: {model_path}\n")

    # Field-Weighted Matcher (Proposed Model)
    matcher = FieldWeightedMatcher(model_or_path=model_path)
    result = matcher.match_cv_text_and_jd_text(cv_content, jd_title, jd_description)

    # Baselines for comparison
    tfidf = TFIDFBaseline()
    tfidf_score = tfidf.compute_similarity(cv_content, f"{jd_title} {jd_description}") * 100

    sbert_raw = PretrainedSBERTBaseline()
    sbert_raw_score = sbert_raw.compute_similarity(cv_content, f"{jd_title} {jd_description}") * 100

    print("---------------------------------------------------------")
    print(f"Target JD Title: {jd_title}")
    print("---------------------------------------------------------")
    print(f"🎯 Calibrated Proposed Match Score: {result['calibrated_match_score']}%")
    print(f"Fit Assessment: {result['fit_badge']}")
    print("Seniority & YoE Alignment:")
    print(f"  • Candidate: {result['cv_seniority']} (~{result['cv_yoe']} years)")
    print(f"  • Target JD: {result['jd_seniority']} (~{result['jd_yoe']} years)")
    print(f"  • YoE Status: {result['yoe_status']}")
    print("\nDetailed Field Breakdown:")
    print(f"  • Skills Match Score:         {result['skills_score']}%  (Weight: {result['weights_used']['skills']})")
    print(f"  • Experience Match Score:     {result['experience_score']}%  (Weight: {result['weights_used']['experience']})")
    print(f"  • Summary Match Score:        {result['summary_score']}%  (Weight: {result['weights_used']['summary']})")
    if result["jd_skills"]:
        print(f"  • Skill Requirement Coverage: {result['skill_coverage_rate']}%")
    print("---------------------------------------------------------")
    print("Skill Gap Analysis:")
    print(f"  ✓ Matched Skills:  {', '.join(result['matched_skills']) if result['matched_skills'] else 'None'}")
    print(f"  ✗ Missing Skills:  {', '.join(result['missing_skills']) if result['missing_skills'] else 'None'}")
    print(f"  + Extra Skills:    {', '.join(result['additional_skills'][:8]) if result['additional_skills'] else 'None'}")
    print("---------------------------------------------------------")
    print("🔍 Explainable AI (Top Sentence Alignments):")
    for idx, align in enumerate(result.get('sentence_alignments', [])[:3]):
        print(f"  [{idx+1}] Req: {align['jd_requirement'][:60]}...")
        print(f"      -> Evidence ({align['similarity_score']}%): {align['best_cv_evidence'][:70]}...")
    print("---------------------------------------------------------")
    print("Side-by-Side Model Score Comparison:")
    print(f"  1. TF-IDF + Cosine (Keyword Only):       {tfidf_score:.2f}%")
    print(f"  2. Pre-trained SBERT (Zero-shot):       {sbert_raw_score:.2f}%")
    print(f"  3. Proposed Fine-tuned SBERT (Field-W): {result['calibrated_match_score']:.2f}%")
    if result['recommendations']:
        print("---------------------------------------------------------")
        print("💡 Recommendations:")
        for rec in result['recommendations']:
            print(f"  - {rec}")
    print("=========================================================\n")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="CV-JD Matcher CLI Demo")
    parser.add_argument("--cv_file", type=str, help="Path to imported CV file (.pdf, .docx, .txt)")
    parser.add_argument("--jd_title", type=str, help="Target Job Title")
    parser.add_argument("--model", type=str, default=None, help="Model ID or path: bge_small, minilm, mpnet, or custom path")
    args = parser.parse_args()
    run_cli_demo(cv_file_path=args.cv_file, jd_title=args.jd_title, model_name=args.model)
