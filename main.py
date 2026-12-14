import sys

from run_full_training import train_and_evaluate
from src.config import SAMPLE_CV_COUNT, SAMPLE_JD_COUNT
from src.data_preprocessing import load_preprocessed_datasets
from src.dataset_generator import generate_contrastive_triplets


def run_pipeline(quick_run: bool = True):
    cv_n = 300 if quick_run else SAMPLE_CV_COUNT
    jd_n = 1500 if quick_run else SAMPLE_JD_COUNT

    print(f"Preprocessing up to {cv_n} CVs and {jd_n} JDs...")
    df_cv, df_jd = load_preprocessed_datasets(cv_sample_n=cv_n, jd_sample_n=jd_n)
    print("Generating triplets with hard negative mining...")
    triplets = generate_contrastive_triplets(df_cv, df_jd, max_triplets_per_cv=2)
    train_and_evaluate(triplets)


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    run_pipeline(quick_run="--full" not in sys.argv)
