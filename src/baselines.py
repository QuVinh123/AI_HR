import re
from collections import Counter
from math import log1p
from typing import List, Tuple

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from src.config import DEFAULT_SBERT_MODEL

class TFIDFBaseline:
    def __init__(self, max_features: int = 10000):
        self.vectorizer = TfidfVectorizer(max_features=max_features, stop_words='english')
        self.is_fitted = False

    def fit(self, corpus: List[str]):
        self.vectorizer.fit(corpus)
        self.is_fitted = True

    def compute_similarity(self, text_a: str, text_b: str) -> float:
        if not self.is_fitted:
            self.fit([text_a, text_b])
        vecs = self.vectorizer.transform([text_a, text_b])
        return float(cosine_similarity(vecs[0:1], vecs[1:2])[0][0])

    def predict_pairs(self, text_pairs: List[Tuple[str, str]]) -> List[float]:
        if not text_pairs:
            return []
        if not self.is_fitted:
            self.fit([text for pair in text_pairs for text in pair])
        return [self.compute_similarity(a, b) for a, b in text_pairs]


class BM25Baseline:
    """Okapi BM25 using IDF and average document length from a reference corpus."""
    def __init__(self, k1: float = 1.5, b: float = 0.75):
        self.k1 = k1
        self.b = b
        self.idf = {}
        self.avgdl = 1.0
        self.is_fitted = False

    def _tokenize(self, text: str) -> List[str]:
        return re.findall(r'\b\w+(?:\+\+|#)?', text.lower())

    def fit(self, corpus: List[str]):
        documents = [self._tokenize(text) for text in corpus]
        if not documents:
            raise ValueError("BM25 needs at least one reference document.")
        n_documents = len(documents)
        self.avgdl = sum(map(len, documents)) / n_documents or 1.0
        frequencies = Counter(term for tokens in documents for term in set(tokens))
        self.idf = {
            term: log1p((n_documents - count + 0.5) / (count + 0.5))
            for term, count in frequencies.items()
        }
        self.is_fitted = True

    def compute_score(self, query: str, document: str) -> float:
        if not self.is_fitted:
            self.fit([document])
        tokens = self._tokenize(document)
        frequencies = Counter(tokens)
        length_factor = self.k1 * (1 - self.b + self.b * len(tokens) / self.avgdl)
        return sum(
            self.idf[term] * frequencies[term] * (self.k1 + 1)
            / (frequencies[term] + length_factor)
            for term in set(self._tokenize(query)) & frequencies.keys() & self.idf.keys()
        )

    def predict_pairs(self, text_pairs: List[Tuple[str, str]]) -> List[float]:
        if text_pairs and not self.is_fitted:
            self.fit([document for _, document in text_pairs])
        return [self.compute_score(q, d) for q, d in text_pairs]


class PretrainedSBERTBaseline:
    """Zero-shot Pre-trained Sentence-BERT Baseline."""
    def __init__(self, model_name: str = DEFAULT_SBERT_MODEL):
        from sentence_transformers import SentenceTransformer

        print(f"Loading Pre-trained SBERT model: {model_name}...")
        self.model = SentenceTransformer(model_name)

    def compute_similarity(self, text_a: str, text_b: str) -> float:
        embeddings = self.model.encode([text_a, text_b], normalize_embeddings=True)
        sim = float(np.dot(embeddings[0], embeddings[1]))
        return sim

    def predict_pairs(self, text_pairs: List[Tuple[str, str]], batch_size: int = 32) -> List[float]:
        if not text_pairs:
            return []
        texts_a = [pair[0] for pair in text_pairs]
        texts_b = [pair[1] for pair in text_pairs]

        emb_a = self.model.encode(texts_a, batch_size=batch_size, normalize_embeddings=True)
        emb_b = self.model.encode(texts_b, batch_size=batch_size, normalize_embeddings=True)

        scores = [float(np.dot(emb_a[i], emb_b[i])) for i in range(len(text_pairs))]
        return scores
