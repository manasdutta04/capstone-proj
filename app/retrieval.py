"""Help-centre retrieval: Chroma dense index, BM25, reciprocal-rank fusion and re-ranking.

Every retriever indexes the string "<doc_id>: <text>", because customers quote policy
identifiers and the identifier is part of what they search for.
"""
import json
import re
from functools import lru_cache

import chromadb
import numpy as np
from chromadb.config import Settings
from rank_bm25 import BM25Okapi

CORPUS_PATH = "data/help_center.json"
CHROMA_DIR = "chroma_store"
COLLECTION = "help_center"
EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
RERANK_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
EMBED_DIM = 384
TOP_K = 10
RRF_K = 60


# ---------------------------------------------------------------- corpus
@lru_cache(maxsize=1)
def load_corpus():
    with open(CORPUS_PATH) as handle:
        docs = json.load(handle)
    return [{"doc_id": d["doc_id"], "text": d["text"], "indexed": f"{d['doc_id']}: {d['text']}",
             "category": d["doc_id"].split("-")[1]} for d in docs]


def doc_by_id():
    return {d["doc_id"]: d for d in load_corpus()}


def recursive_split(text, chunk_size=300, separators=("\n\n", "\n", ". ", " ", "")):
    """Recursive character splitter: split on the coarsest separator that keeps chunks small enough."""
    if len(text) <= chunk_size:
        return [text]
    sep = next((s for s in separators if s and s in text), "")
    parts = text.split(sep) if sep else list(text)
    chunks, current = [], ""
    for part in parts:
        candidate = f"{current}{sep}{part}" if current else part
        if len(candidate) <= chunk_size:
            current = candidate
        else:
            if current:
                chunks.append(current)
            current = part if len(part) <= chunk_size else ""
            if len(part) > chunk_size:
                rest = separators[separators.index(sep) + 1:] if sep in separators else ("",)
                chunks.extend(recursive_split(part, chunk_size, rest))
    if current:
        chunks.append(current)
    return chunks


# ---------------------------------------------------------------- models
@lru_cache(maxsize=1)
def get_embedder():
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(EMBED_MODEL)


@lru_cache(maxsize=1)
def get_reranker():
    from sentence_transformers import CrossEncoder
    return CrossEncoder(RERANK_MODEL)


def embed(texts):
    """Unit-length embeddings, the same model for documents and queries."""
    return get_embedder().encode(list(texts), normalize_embeddings=True, convert_to_numpy=True)


# ---------------------------------------------------------------- Chroma index
def _client():
    return chromadb.PersistentClient(path=CHROMA_DIR, settings=Settings(anonymized_telemetry=False))


def build_index():
    """(Re)build the persisted cosine collection from the corpus and return it."""
    client = _client()
    if COLLECTION in [c.name for c in client.list_collections()]:
        client.delete_collection(COLLECTION)
    collection = client.create_collection(COLLECTION, configuration={"hnsw": {"space": "cosine"}})
    docs = load_corpus()
    vectors = embed([d["indexed"] for d in docs])
    collection.add(ids=[d["doc_id"] for d in docs], embeddings=vectors.tolist(),
                   documents=[d["indexed"] for d in docs],
                   metadatas=[{"category": d["category"]} for d in docs])
    return collection, vectors


@lru_cache(maxsize=1)
def get_collection():
    client = _client()
    if COLLECTION not in [c.name for c in client.list_collections()]:
        return build_index()[0]
    return client.get_collection(COLLECTION)


# ---------------------------------------------------------------- retrievers
def dense_search(query, k=TOP_K, where=None):
    """[(doc_id, cosine similarity)] best first; similarity = 1 - cosine distance."""
    res = get_collection().query(query_embeddings=embed([query]).tolist(), n_results=k, where=where)
    return [(i, 1.0 - d) for i, d in zip(res["ids"][0], res["distances"][0])]


def tokenize(text):
    """Lower-case letters-and-digits tokens, so ZPOL-GC-04 becomes zpol, gc, 04."""
    return re.findall(r"[a-z0-9]+", text.lower())


@lru_cache(maxsize=1)
def _bm25():
    docs = load_corpus()
    return BM25Okapi([tokenize(d["indexed"]) for d in docs]), [d["doc_id"] for d in docs]


def bm25_search(query, k=TOP_K):
    """[(doc_id, BM25 score)] for documents with a positive score, best first."""
    model, ids = _bm25()
    scores = model.get_scores(tokenize(query))
    order = sorted(range(len(ids)), key=lambda j: (-scores[j], j))
    return [(ids[j], float(scores[j])) for j in order if scores[j] > 0][:k]


def hybrid_search(query, k=TOP_K):
    """Reciprocal rank fusion of the dense and BM25 top-10 lists: sum of 1 / (60 + rank)."""
    fused = {}
    for results in (dense_search(query, TOP_K), bm25_search(query, TOP_K)):
        for rank, (doc_id, _) in enumerate(results, start=1):
            fused[doc_id] = fused.get(doc_id, 0.0) + 1.0 / (RRF_K + rank)
    order = sorted(fused.items(), key=lambda item: (-item[1], item[0]))
    return order[:k]


def rerank_search(query, k=TOP_K):
    """Hybrid top-10 re-ordered by the cross-encoder's relevance score."""
    candidates = [doc_id for doc_id, _ in hybrid_search(query, TOP_K)]
    if not candidates:
        return []
    lookup = doc_by_id()
    scores = get_reranker().predict([(query, lookup[c]["indexed"]) for c in candidates])
    order = sorted(zip(candidates, scores), key=lambda item: (-float(item[1]), item[0]))
    return [(c, float(s)) for c, s in order][:k]


RETRIEVERS = {
    "dense": dense_search,
    "bm25": bm25_search,
    "hybrid": hybrid_search,
    "hybrid + cross-encoder": rerank_search,
}


def top_similarity(query):
    """Highest dense cosine similarity for the query (used by the refusal guardrail)."""
    hits = dense_search(query, 1)
    return hits[0][1] if hits else 0.0


def vector_checks(vectors):
    norms = np.linalg.norm(vectors, axis=1)
    return vectors.shape[1], float(np.max(np.abs(norms - 1)))
