"""Fine-tune and benchmark embedding models with a common held-out CV split."""

import argparse
import platform
import sys
from datetime import datetime
from pathlib import Path

import pandas as pd
from sentence_transformers import SentenceTransformer

from src.config import MODEL_SAVE_DIR, OUTPUT_DIR, RESULTS_DIR, has_model_checkpoint
from src.contrastive_trainer import ContrastiveSBERTTrainer
from src.evaluate import (
    PROTOCOL, compute_triplet_accuracy, dataset_fingerprint, fit_f1_threshold,
    score_embedding_triplets, split_summary, split_triplets,
)

MODELS_TO_TRAIN = [
    {
        "id": "minilm",
        "name": "sentence-transformers/all-MiniLM-L6-v2",
        "save_dir": "sbert_all_minilm_l6_v2_finetuned",
        "display_name": "SBERT all-MiniLM-L6-v2 (22M params)",
        "max_seq_length": 256
    },
    {
        "id": "bge_small",
        "name": "BAAI/bge-small-en-v1.5",
        "save_dir": "bge_small_en_v1_5_finetuned",
        "display_name": "BGE Small en-v1.5 (33.5M params)",
        "max_seq_length": 512
    },
    {
        "id": "mpnet",
        "name": "sentence-transformers/all-mpnet-base-v2",
        "save_dir": "all_mpnet_base_v2_finetuned",
        "display_name": "SBERT all-mpnet-base-v2 (110M params)",
        "max_seq_length": 384
    }
]


def score_model_on_triplets(model, validation: pd.DataFrame, test: pd.DataFrame) -> dict:
    validation_pos, validation_neg, _ = score_embedding_triplets(model, validation)
    threshold = fit_f1_threshold(validation_pos, validation_neg)
    pos, neg, elapsed = score_embedding_triplets(model, test)
    return {
        **compute_triplet_accuracy(pos, neg, threshold=threshold),
        "Latency (ms/triplet)": round(elapsed, 2),
        "Device": str(model.device),
    }


def save_benchmark_results(rows: list[dict], dataset_id: str, summary: str) -> None:
    df_results = pd.DataFrame(rows)
    csv_out = RESULTS_DIR / "multi_model_benchmark_results.csv"
    if csv_out.is_file():
        existing = pd.read_csv(csv_out, dtype={"Dataset": str})
        metadata = {"Protocol", "Dataset", "Hardware"}
        if metadata.issubset(existing.columns):
            same_run = (
                existing["Protocol"].eq(PROTOCOL)
                & existing["Dataset"].eq(dataset_id)
                & existing["Hardware"].eq(platform.processor())
            )
            remaining = ~existing["Model"].isin(df_results["Model"])
            df_results = pd.concat([existing[same_run & remaining], df_results], ignore_index=True)

    df_results = df_results.sort_values("Triplet Acc (%)", ascending=False).reset_index(drop=True)
    df_results.to_csv(csv_out, index=False)
    report = RESULTS_DIR / "multi_model_benchmark_report.md"
    report.write_text(
        "# Multi-Model Benchmark Report\n\n"
        f"Updated {datetime.now():%Y-%m-%d %H:%M:%S}. Protocol: {PROTOCOL}. Dataset: {dataset_id}.\n\n"
        f"{summary}\n\n"
        "Classification thresholds come from validation. "
        "Latency is amortized batch inference per triplet after model load and validation warm-up. "
        "Repeated input texts within the batch are encoded once.\n\n"
        + df_results.to_markdown(index=False) + "\n",
        encoding="utf-8",
    )
    print(df_results.to_string(index=False))
    print(f"Reports saved to {csv_out} and {report}")


def process_single_model(cfg: dict, train, validation, test, args, checkpoint_dir: Path) -> list[dict]:
    name = cfg["display_name"].split("(")[0].strip()
    save_target = checkpoint_dir / cfg["save_dir"]
    marker = save_target / ".training_complete"
    rows = []

    print(f"Evaluating pre-trained {name}...")
    try:
        model = SentenceTransformer(cfg["name"])
        model.max_seq_length = cfg["max_seq_length"]
        rows.append({
            "Model": f"Pre-trained {name}",
            "Status": "Zero-Shot (Pre-trained)",
            **score_model_on_triplets(model, validation, test),
        })
    except Exception as exc:
        print(f"Pre-trained evaluation failed for {name}: {exc}")
    model = None

    try:
        if not args.eval_only and (args.force_retrain or not marker.is_file() or not has_model_checkpoint(save_target)):
            marker.unlink(missing_ok=True)
            trainer = ContrastiveSBERTTrainer(cfg["name"], max_seq_length=cfg["max_seq_length"])
            trainer.train(train, epochs=args.epochs, output_subdir_name=str(save_target.relative_to(MODEL_SAVE_DIR)))
            if not has_model_checkpoint(save_target):
                raise RuntimeError(f"Training did not produce a complete checkpoint at {save_target}")
            marker.touch()
            model = trainer.model
        elif marker.is_file() and has_model_checkpoint(save_target):
            model = SentenceTransformer(str(save_target))
        else:
            print(f"No checkpoint for {name} and this split. Fine-tuned evaluation skipped.")
            return rows

        rows.append({
            "Model": f"Fine-Tuned {name}",
            "Status": "Fine-Tuned (Hard Negatives)",
            **score_model_on_triplets(model, validation, test),
        })
        if len(rows) == 2:
            delta = rows[1]["Triplet Acc (%)"] - rows[0]["Triplet Acc (%)"]
            print(f"Change in Triplet Accuracy: {delta:+.2f} percentage points")
    except Exception as exc:
        print(f"Fine-tuned training or evaluation failed for {name}: {exc}")
    return rows


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model_id", type=str.lower, default="all", choices=["all", *(m["id"] for m in MODELS_TO_TRAIN)])
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--eval_only", action="store_true", help="Evaluate models already available for this split.")
    mode.add_argument("--force_retrain", action="store_true", help="Train even if a checkpoint for this split exists.")
    parser.add_argument("--epochs", type=int, default=2)
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("--epochs must be at least 1")
    return args


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    args = parse_arguments()
    csv_path = OUTPUT_DIR / "triplets_dataset.csv"
    if not csv_path.is_file():
        raise SystemExit(f"Missing {csv_path}. Run main.py to generate triplets.")

    triplets = pd.read_csv(csv_path)
    dataset_id = dataset_fingerprint(triplets)
    train, validation, test = split_triplets(triplets)
    summary = split_summary(train, validation, test)
    print(summary)

    checkpoint_dir = MODEL_SAVE_DIR / PROTOCOL / dataset_id
    results = []
    for cfg in MODELS_TO_TRAIN:
        if args.model_id in ("all", cfg["id"]):
            results.extend(process_single_model(cfg, train, validation, test, args, checkpoint_dir))
    if not results:
        raise SystemExit("No benchmark evaluations finished successfully.")

    for row in results:
        row.update({"Protocol": PROTOCOL, "Dataset": dataset_id, "Hardware": platform.processor()})
    save_benchmark_results(results, dataset_id, summary)


if __name__ == "__main__":
    main()
