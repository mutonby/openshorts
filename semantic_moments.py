"""Build and search an optional model-backed index of one source transcript."""
import hashlib
import json
import os
import tempfile
from pathlib import Path
from zipfile import BadZipFile

import numpy as np

import llm_backend
from moment_search import MAX_RESULTS


def _passages(units):
    passages = []
    labels, start, end = [], 0, 0
    size = 0
    for lo, hi, _tokens, _times, label in units:
        label = " ".join(label.split())[:800]
        if labels and (hi - start > 40 or lo - end > 8 or size + len(label) > 950):
            passages.append((start, end, " ".join(labels)))
            labels, size = [], 0
        if not labels:
            start = lo
        labels.append(label)
        size += len(label)
        end = hi
    if labels:
        passages.append((start, end, " ".join(labels)))
    return passages


def _normalized(vectors):
    values = np.asarray(vectors, dtype=np.float32)
    if values.ndim != 2 or not 1 <= values.shape[1] <= 8192 or not np.isfinite(values).all():
        raise ValueError("Invalid embedding vectors.")
    norms = np.linalg.norm(values, axis=1)
    if not np.isfinite(norms).all() or (norms == 0).any():
        raise ValueError("Invalid embedding magnitudes.")
    return values / norms[:, None]


def _source_vectors(directory, passages, model):
    stamp = hashlib.sha256(json.dumps([llm_backend.base_url(), model, passages],
                                      ensure_ascii=False).encode()).hexdigest()
    path = Path(directory, ".highlight", "source-embeddings.npz")
    try:
        with np.load(path, allow_pickle=False) as cached:
            vectors = cached["vectors"]
            if (cached["stamp"].item() == stamp and vectors.ndim == 2
                    and vectors.shape[0] == len(passages) and np.isfinite(vectors).all()):
                return vectors
    except (OSError, ValueError, KeyError, BadZipFile):
        pass

    batches = []
    for start in range(0, len(passages), 32):
        texts = [text for _, _, text in passages[start:start + 32]]
        vectors = _normalized(llm_backend.embed_texts(texts, model))
        if len(vectors) != len(texts):
            raise ValueError("Incomplete embedding batch.")
        batches.append(vectors)
    result = np.vstack(batches)
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=".source-embeddings-", delete=False) as stream:
        temporary = Path(stream.name)
        try:
            np.savez_compressed(stream, stamp=stamp, vectors=result)
            stream.close()
            os.replace(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)
    return result


def search(directory, plan, units, query, model):
    passages = _passages(units)
    matches = []
    if not passages:
        return {"matches": matches, "scope": "semantic_transcript"}
    vectors = _source_vectors(directory, passages, model)
    query_vector = _normalized(llm_backend.embed_texts([query], model))
    if query_vector.shape != (1, vectors.shape[1]):
        raise ValueError("Query and source embeddings have different dimensions.")
    scores = vectors @ query_vector[0]
    duration = plan["source_duration"]
    for index in np.argsort(-scores, kind="stable")[:MAX_RESULTS]:
        if scores[index] <= 0:
            break
        at, stop, snippet = passages[index]
        start = min(max(0, at - 4), max(0, duration - 5))
        end = min(duration, start + 45, max(stop + 3, start + 5))
        candidate = next((i for i, clip in enumerate(plan["shorts"], 1)
                          if clip["start"] <= at < clip["end"]), None)
        matches.append({"kind": "transcript", "time": round(at, 3), "start": round(start, 3), "end": round(end, 3),
                        "candidate_id": candidate, "text": snippet[:220]})
    return {"matches": matches, "scope": "semantic_transcript"}
