import random
import re
import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from src.config import OUTPUT_DIR, RANDOM_SEED

# Heuristic Mapping between CV Category and JD Title Keywords
CATEGORY_KEYWORD_MAP = {
    'INFORMATION-TECHNOLOGY': ['software', 'developer', 'engineer', 'data', 'it', 'python', 'java', 'web', 'system', 'cloud', 'security'],
    'FINANCE': ['finance', 'financial', 'analyst', 'investment', 'banking', 'portfolio', 'tax', 'auditor'],
    'ACCOUNTANT': ['accountant', 'accounting', 'payroll', 'auditor', 'bookkeeper', 'tax'],
    'HR': ['hr', 'human resources', 'recruiter', 'talent', 'payroll', 'people operations'],
    'ENGINEERING': ['engineer', 'engineering', 'mechanical', 'civil', 'electrical', 'quality', 'manufacturing'],
    'DESIGNER': ['designer', 'graphic', 'ux', 'ui', 'creative', 'art director', 'visual'],
    'CHEF': ['chef', 'cook', 'culinary', 'kitchen', 'restaurant', 'food'],
    'HEALTHCARE': ['nurse', 'nursing', 'medical', 'clinical', 'healthcare', 'therapist', 'physician'],
    'SALES': ['sales', 'account executive', 'business development', 'inside sales', 'territory manager'],
    'TEACHER': ['teacher', 'instructor', 'tutor', 'professor', 'education', 'academic', 'faculty'],
    'BUSINESS-DEVELOPMENT': ['business development', 'partnership', 'growth', 'sales', 'account manager'],
    'ADVOCATE': ['attorney', 'legal', 'counsel', 'lawyer', 'paralegal', 'litigation'],
    'CONSTRUCTION': ['construction', 'site manager', 'project manager', 'building', 'contractor'],
    'DIGITAL-MEDIA': ['media', 'social media', 'content', 'digital marketing', 'editor', 'producer'],
    'PUBLIC-RELATIONS': ['public relations', 'pr', 'communications', 'media relations'],
    'BANKING': ['bank', 'banking', 'teller', 'loan', 'mortgage', 'underwriter'],
    'FITNESS': ['fitness', 'trainer', 'gym', 'wellness', 'coach'],
    'AUTOMOBILE': ['automotive', 'vehicle', 'mechanic', 'service technician', 'auto'],
    'AVIATION': ['pilot', 'flight', 'aviation', 'aircraft', 'aerospace'],
    'AGRICULTURE': ['agriculture', 'farm', 'agronomy', 'crop', 'soil'],
    'APPAREL': ['apparel', 'fashion', 'textile', 'garment', 'merchandiser'],
    'ARTS': ['art', 'artist', 'illustrator', 'photographer', 'gallery'],
    'BPO': ['customer service', 'call center', 'bpo', 'support', 'help desk'],
    'CONSULTANT': ['consultant', 'advisory', 'strategy', 'management consultant']
}

def identify_jd_category(title: str, description: str) -> str:
    """Classifies JD into one of the 24 CV Categories using Keyword Match heuristic."""
    text_lower = f"{title} {description[:300]}".lower()
    best_cat = None
    max_matches = 0

    for cat, keywords in CATEGORY_KEYWORD_MAP.items():
        matches = sum(1 for kw in keywords if re.search(rf"(?<!\w){re.escape(kw)}(?!\w)", text_lower))
        if matches > max_matches:
            max_matches = matches
            best_cat = cat

    return best_cat if max_matches > 0 else "OTHER"

def generate_contrastive_triplets(
    df_cv: pd.DataFrame, df_jd: pd.DataFrame, max_triplets_per_cv: int = 3, *, save: bool = True
) -> pd.DataFrame:
    """
    Generates Triplets: (Anchor_CV, Positive_JD, Hard_Negative_JD)
    using Hard Negative Mining via TF-IDF Similarity.
    """
    print("Assigning heuristic categories to Job Postings...")
    rng = random.Random(RANDOM_SEED)
    if "jd_category" not in df_jd:
        df_jd = df_jd.assign(jd_category=[
            identify_jd_category(row['clean_title'], row['clean_description'])
            for _, row in df_jd.iterrows()
        ])

    print("Building TF-IDF Index over JDs for Hard Negative Mining...")
    tfidf = TfidfVectorizer(max_features=5000, stop_words='english')
    jd_tfidf_matrix = tfidf.fit_transform(df_jd['clean_description'].tolist())
    cv_tfidf_matrix = tfidf.transform(df_cv['clean_full_text'].tolist())

    triplets = []

    print("Mining Positive Pairs and Hard Negatives...")
    sim_matrix = cosine_similarity(cv_tfidf_matrix, jd_tfidf_matrix)

    df_jd_reset = df_jd.reset_index(drop=True)
    df_cv_reset = df_cv.reset_index(drop=True)
    jd_categories = df_jd_reset["jd_category"].to_numpy()
    jd_ids = df_jd_reset["job_id"].to_numpy() if "job_id" in df_jd_reset else df_jd_reset.index.to_numpy()
    jd_text_keys = df_jd_reset["clean_description"].map(lambda text: " ".join(text.casefold().split())).to_numpy()

    for cv_i, cv_row in df_cv_reset.iterrows():
        cv_cat = cv_row['Category']
        cv_text = cv_row['clean_full_text']
        cv_skills = cv_row.get('cv_skills', '')
        cv_exp = cv_row.get('cv_experience', '')
        cv_sum = cv_row.get('cv_summary', '')
        sim_scores = sim_matrix[cv_i]

        # Find matching JDs in the same category (Positive Candidates)
        pos_jd_indices = np.flatnonzero(jd_categories == cv_cat)
        if len(pos_jd_indices) == 0:
            continue  # Skip CVs with no matching JDs

        # Pick positives with HIGHEST TF-IDF similarity to CV within category
        pos_sims = [(idx, float(sim_scores[idx])) for idx in pos_jd_indices]
        pos_sims.sort(key=lambda x: x[1], reverse=True)
        top_pos_indices = [idx for idx, _ in pos_sims[:max(5, max_triplets_per_cv)]]
        selected_pos_indices = rng.sample(top_pos_indices, min(len(top_pos_indices), max_triplets_per_cv))

        for pos_idx in selected_pos_indices:
            pos_jd_row = df_jd_reset.iloc[pos_idx]

            # Hard Negative Mining:
            # Pick from top-5 most similar JDs from a DIFFERENT category
            non_cat_indices = np.flatnonzero(
                (jd_categories != cv_cat) & (jd_categories != "OTHER")
                & (jd_ids != jd_ids[pos_idx]) & (jd_text_keys != jd_text_keys[pos_idx])
            )
            if not len(non_cat_indices):
                continue
            non_cat_sims = sim_scores[non_cat_indices]
            top_k = min(5, len(non_cat_indices))
            top_hard_local = np.argpartition(non_cat_sims, -top_k)[-top_k:]
            hard_neg_idx = non_cat_indices[rng.choice(top_hard_local)]

            neg_jd_row = df_jd_reset.iloc[hard_neg_idx]

            triplets.append({
                "cv_id": cv_row.get('ID', cv_i),
                "cv_category": cv_cat,
                "cv_full_text": cv_text,
                "cv_skills": cv_skills,
                "cv_experience": cv_exp,
                "cv_summary": cv_sum,
                
                "pos_jd_id": pos_jd_row.get('job_id', pos_idx),
                "pos_jd_title": pos_jd_row.get('clean_title', ''),
                "pos_jd_full_text": pos_jd_row.get('clean_description', ''),
                "pos_jd_skills": pos_jd_row.get('jd_skills', ''),
                "pos_jd_experience": pos_jd_row.get('jd_experience', ''),
                "pos_jd_summary": pos_jd_row.get('jd_summary', ''),

                "neg_jd_id": neg_jd_row.get('job_id', hard_neg_idx),
                "neg_jd_title": neg_jd_row.get('clean_title', ''),
                "neg_jd_full_text": neg_jd_row.get('clean_description', ''),
                "neg_jd_skills": neg_jd_row.get('jd_skills', ''),
                "neg_jd_experience": neg_jd_row.get('jd_experience', ''),
                "neg_jd_summary": neg_jd_row.get('jd_summary', ''),

                "tfidf_hard_neg_sim": float(sim_scores[hard_neg_idx])
            })

    if not triplets:
        raise ValueError("No triplets could be generated from the available CV and JD categories.")
    df_triplets = pd.DataFrame(triplets)
    print(f"Generated {len(df_triplets)} contrastive triplets.")
    if save:
        save_path = OUTPUT_DIR / "triplets_dataset.csv"
        df_triplets.to_csv(save_path, index=False)
        print(f"Saved triplets to {save_path}")
    return df_triplets

