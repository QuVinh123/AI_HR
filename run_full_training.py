import argparse
import sys

import pandas as pd

from src.config import MODEL_SAVE_DIR, OUTPUT_DIR
from src.contrastive_trainer import ContrastiveSBERTTrainer
from src.evaluate import evaluate_all_models, split_summary, split_triplets


def train_and_evaluate(triplets: pd.DataFrame, *, epochs: int = 3):
    train, validation, test = split_triplets(triplets)
    print(split_summary(train, validation, test))

    model_name = "sbert_hard_negatives"
    trainer = ContrastiveSBERTTrainer()
    trainer.train(train, epochs=epochs, output_subdir_name=model_name)
    return evaluate_all_models(
        test, finetuned_model_path=str(MODEL_SAVE_DIR / model_name),
        train_triplets=train, validation_triplets=validation,
    )


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description="Train MiniLM and benchmark it on held-out CVs.")
    parser.add_argument("--epochs", type=int, default=3)
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("--epochs must be at least 1")

    triplets_csv = OUTPUT_DIR / "triplets_dataset.csv"
    if not triplets_csv.is_file():
        raise SystemExit(f"Missing {triplets_csv}. Run main.py to generate triplets.")
    print(f"Loading triplets from {triplets_csv}")
    train_and_evaluate(pd.read_csv(triplets_csv), epochs=args.epochs)


if __name__ == "__main__":
    main()
