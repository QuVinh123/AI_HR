"""
Contrastive SBERT Trainer module.
Handles fine-tuning of Sentence Transformers using MultipleNegativesRankingLoss.
"""

import pandas as pd
from torch.utils.data import DataLoader
from sentence_transformers import SentenceTransformer, InputExample, losses
from transformers import set_seed

from src.config import (
    DEFAULT_SBERT_MODEL, MAX_SEQ_LENGTH, MODEL_SAVE_DIR, RANDOM_SEED, TRAIN_BATCH_SIZE, LEARNING_RATE,
)


class ContrastiveSBERTTrainer:
    """Trainer for fine-tuning Sentence Transformers on triplet data."""

    def __init__(self, model_name: str = DEFAULT_SBERT_MODEL, max_seq_length: int = MAX_SEQ_LENGTH):
        print(f"Initializing SBERT model for Contrastive Fine-Tuning: {model_name}")
        set_seed(RANDOM_SEED)
        self.model = SentenceTransformer(model_name)
        self.model.max_seq_length = max_seq_length

    def train(
        self, 
        df_triplets: pd.DataFrame, 
        use_hard_negatives: bool = True,
        epochs: int = 3, 
        batch_size: int = TRAIN_BATCH_SIZE,
        output_subdir_name: str = "sbert_hard_negatives"
    ) -> SentenceTransformer:
        """
        Fine-tunes SBERT Bi-Encoder on the Triplet Dataset.
        Uses MultipleNegativesRankingLoss with optional Hard Negative support.

        Args:
            df_triplets: DataFrame containing 'cv_full_text', 'pos_jd_full_text', 'neg_jd_full_text'.
            use_hard_negatives: Whether to include hard negatives in the loss function.
            epochs: Number of training epochs.
            batch_size: Training batch size.
            output_subdir_name: Directory name to save the model inside MODEL_SAVE_DIR.

        Returns:
            The fine-tuned SentenceTransformer model.
        """
        print(f"Preparing training data from {len(df_triplets)} triplets...")
        columns = ["cv_full_text", "pos_jd_full_text"]
        if use_hard_negatives:
            columns.append("neg_jd_full_text")
        texts = df_triplets[columns].fillna("")
        texts = texts[texts.apply(lambda col: col.str.strip().ne("")).all(axis=1)]
        if texts.empty:
            raise ValueError("No complete training examples are available.")
        train_examples = [InputExample(texts=list(row)) for row in texts.itertuples(index=False, name=None)]

        train_dataloader = DataLoader(train_examples, shuffle=True, batch_size=batch_size)

        # MultipleNegativesRankingLoss naturally leverages standard and hard negatives
        train_loss = losses.MultipleNegativesRankingLoss(model=self.model)

        save_path = MODEL_SAVE_DIR / output_subdir_name

        neg_type = 'In-Batch + Hard Negatives' if use_hard_negatives else 'In-Batch Negatives Only'
        print(f"Starting Fine-Tuning ({neg_type}) for {epochs} epochs...")

        self.model.fit(
            train_objectives=[(train_dataloader, train_loss)],
            epochs=epochs,
            warmup_steps=int(len(train_dataloader) * epochs * 0.1),
            output_path=str(save_path),
            optimizer_params={'lr': LEARNING_RATE},
            save_best_model=False,
            show_progress_bar=True
        )

        print(f"Model fine-tuning completed! Saved to: {save_path}")
        return self.model

