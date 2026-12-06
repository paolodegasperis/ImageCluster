"""Cosine ranking and set agreement for a single retrieval trial."""

import numpy as np


def unit_vectors(values):
    values = np.asarray(values, dtype=np.float64)
    if values.ndim != 2 or not values.shape[1]:
        raise ValueError("Cosine similarity requires a matrix of nonempty vectors.")
    norms = np.linalg.norm(values, axis=1)
    valid = np.isfinite(values).all(axis=1) & np.isfinite(norms) & (norms > 0)
    return values[valid] / norms[valid, None], valid


def cosine_rank(ids, vectors, query, k):
    query, valid = unit_vectors(query)
    if len(valid) != 1 or not valid[0] or vectors.shape[1] != query.shape[1]:
        raise ValueError("Query vector is invalid or incompatible with the image embedding space.")
    scores = np.clip(vectors @ query[0], -1, 1)
    order = np.lexsort((np.asarray(ids, dtype=str), -scores))[:k]
    return [{"id": ids[i], "rank": rank, "score": float(scores[i])} for rank, i in enumerate(order, 1)]


def agreement(left, right, k):
    if not k or len(left) != k or len(right) != k:
        return None
    a = {row["id"] for row in left}
    b = {row["id"] for row in right}
    if len(a) != k or len(b) != k:
        return None
    common = len(a & b)
    return {"common": common, "overlap_percent": 100 * common / k, "jaccard": common / len(a | b)}


def selection_bounds(requested, n):
    k = min(requested, n)
    minimum = 100 * max(0, 2 * k - n) / k if k else None
    warning = ""
    if k and k == n:
        warning = "K equals N. Overlap and Jaccard provide no information about image selection."
    elif minimum:
        warning = f"K exceeds half of N. At least {minimum:.2f}% Top-K overlap is inevitable."
    return {"n": n, "k": k, "minimum_overlap_percent": minimum, "warning": warning}
