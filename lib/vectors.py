"""Vector representations and batched nearest-neighbor matching for M03."""

import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

from .model import OOS, tokens


def mean_word_vectors(texts, words):
    """Return request vectors and (known, total) token counts per request."""
    matrix = np.zeros((len(texts), words.vector_size), dtype=np.float32)
    coverage = []
    for index, text in enumerate(texts):
        terms = tokens(text, stemming=False)
        known = [term for term in terms if term in words]
        coverage.append((len(known), len(terms)))
        if known:
            matrix[index] = np.mean(words[known], axis=0)
    return matrix, coverage


def nearest_matches(query_vectors, training_vectors, labels, batch_size=128):
    """Return (label, positive cosine, training index) for each query."""
    if training_vectors.shape[0] != len(labels) or not len(labels) or OOS in labels:
        raise ValueError("Provide one supported label per training vector")
    if batch_size < 1:
        raise ValueError("Batch size must be positive")

    matches = []
    for start in range(0, query_vectors.shape[0], batch_size):
        similarities = cosine_similarity(
            query_vectors[start : start + batch_size], training_vectors
        )
        # argmax returns the first occurrence of each maximum.
        for row, index in zip(similarities, similarities.argmax(axis=1), strict=True):
            score = float(row[index])
            if score > 0:
                matches.append((labels[index], min(score, 1.0), int(index)))
            else:
                matches.append((OOS, 0.0, None))
    return matches
