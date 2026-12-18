"""Hybrid, document-agnostic retrieval over the existing FAISS index.

Combines dense semantic search with BM25-style lexical ranking. The existing
FAISS index and chunks.json remain compatible; no re-indexing is required.
"""
import math
import re
from collections import Counter

from .faiss_index import load_faiss_index
from .embedding import encode_texts

_STOP = {
    "the", "a", "an", "and", "or", "but", "is", "are", "was", "were", "be",
    "been", "being", "to", "of", "in", "on", "for", "with", "by", "as", "at",
    "from", "that", "this", "these", "those", "it", "its", "their", "they",
    "them", "we", "our", "you", "your", "can", "may", "will", "would",
    "should", "could", "do", "does", "did", "has", "have", "had", "what",
    "which", "who", "whom", "where", "when", "why", "how", "about", "into",
    "than", "then", "over", "under", "using", "use", "used", "following",
}

def _tokens(text):
    # Keep meaningful alphanumeric terms and common technical identifiers.
    return [
        token for token in re.findall(r"[a-z0-9][a-z0-9_-]*", str(text or "").lower())
        if len(token) > 2 and token not in _STOP
    ]

def _bm25_scores(query_tokens, documents, k1=1.5, b=0.75):
    """Small dependency-free BM25 implementation over the indexed chunks."""
    tokenized = [_tokens(row.get("text", "")) for row in documents]
    n_docs = len(tokenized)
    if not n_docs or not query_tokens:
        return [0.0] * n_docs

    doc_freq = Counter()
    for terms in tokenized:
        doc_freq.update(set(terms))

    avg_len = sum(map(len, tokenized)) / max(n_docs, 1)
    scores = []
    query_counts = Counter(query_tokens)
    for terms in tokenized:
        tf = Counter(terms)
        doc_len = len(terms)
        score = 0.0
        for term, qtf in query_counts.items():
            df = doc_freq.get(term, 0)
            if not df:
                continue
            # BM25 with positive IDF; rare terms such as a dataset name matter.
            idf = math.log(1.0 + (n_docs - df + 0.5) / (df + 0.5))
            freq = tf.get(term, 0)
            denom = freq + k1 * (1.0 - b + b * doc_len / max(avg_len, 1.0))
            if freq:
                score += idf * (freq * (k1 + 1.0) / denom) * min(qtf, 2)
        scores.append(score)
    return scores

def _expanded_query(query):
    """Add a conservative wording variant without assuming a document domain."""
    q = str(query or "").strip()
    variants = [q]
    # Remove question framing words while preserving all content terms.
    compact = re.sub(
        r"\b(what is|what are|who is|who are|explain|describe|tell me about|"
        r"what is the|what are the|and what is its|and its)\b",
        " ", q, flags=re.IGNORECASE
    )
    compact = re.sub(r"\s+", " ", compact).strip(" ?.,")
    if compact and compact.lower() != q.lower():
        variants.append(compact)
    return variants

def retrieve(query, top_k=6):
    """Hybrid retrieval with a real dense score for every candidate.

    BM25-only candidates are re-embedded and scored against the query; they are
    never assigned a fake zero similarity. This keeps the verifier's existing
    similarity threshold meaningful and allows lexical search to recover
    passages missed by the initial FAISS top-k.
    """
    index, chunks = load_faiss_index()
    if not chunks:
        return []

    candidate_k = min(len(chunks), max(int(top_k) * 5, 30))
    variants = _expanded_query(query)

    dense_best = {}
    query_vectors = []
    for variant in variants:
        qvec = encode_texts([variant])[0]
        query_vectors.append(qvec)
        scores, ids = index.search(qvec.reshape(1, -1), candidate_k)
        for score, idx in zip(scores[0], ids[0]):
            idx = int(idx)
            if idx >= 0 and (idx not in dense_best or float(score) > dense_best[idx]):
                dense_best[idx] = float(score)

    query_terms = []
    for variant in variants:
        query_terms.extend(_tokens(variant))
    lexical = _bm25_scores(query_terms, chunks)
    lexical_order = sorted(range(len(chunks)), key=lambda i: lexical[i], reverse=True)
    lexical_candidates = [
        idx for idx in lexical_order[:candidate_k] if lexical[idx] > 0
    ]

    # Union the dense and lexical candidate pools. Re-embed only lexical-only
    # candidates so each candidate gets a genuine cosine/inner-product score.
    candidates = set(dense_best) | set(lexical_candidates)
    missing_dense = [idx for idx in candidates if idx not in dense_best]
    if missing_dense:
        texts = [str(chunks[idx].get("text", "")) for idx in missing_dense]
        doc_vectors = encode_texts(texts)
        for idx, doc_vec in zip(missing_dense, doc_vectors):
            dense_best[idx] = max(
                float(query_vec @ doc_vec) for query_vec in query_vectors
            )

    dense_order = sorted(candidates, key=lambda i: dense_best[i], reverse=True)
    dense_rank = {idx: rank for rank, idx in enumerate(dense_order, start=1)}
    lexical_rank = {
        idx: rank for rank, idx in enumerate(lexical_candidates, start=1)
    }

    # Reciprocal-rank fusion uses both independent rankings. Dense ranking has
    # slightly greater weight; lexical search improves recall for exact names.
    fused = {}
    for idx in candidates:
        score = 1.0 / (60 + dense_rank[idx])
        if idx in lexical_rank:
            score += 0.75 / (60 + lexical_rank[idx])
        fused[idx] = score

    ranked = sorted(candidates, key=lambda i: fused[i], reverse=True)
    results = []
    for idx in ranked[:max(int(top_k), 1)]:
        row = dict(chunks[idx])
        row["similarity"] = float(dense_best[idx])
        row["hybrid_score"] = float(fused[idx])
        row["semantic_rank"] = dense_rank[idx]
        row["lexical_rank"] = lexical_rank.get(idx)
        results.append(row)
    return results
