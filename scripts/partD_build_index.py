"""Rebuild the persisted Chroma collection of help-centre policies.

Run from the repository root:
    PYTHONPATH=. python scripts/partD_build_index.py

The chroma_store/ folder is git-ignored; this one command recreates it.
"""
from app.retrieval import (CHROMA_DIR, COLLECTION, EMBED_DIM, build_index, dense_search, load_corpus,
                           recursive_split, vector_checks)


def main():
    docs = load_corpus()
    longest_text = max(len(d["text"]) for d in docs)
    longest_indexed = max(len(d["indexed"]) for d in docs)
    chunks = [len(recursive_split(d["indexed"], chunk_size=300)) for d in docs]
    assert all(n == 1 for n in chunks), "a document was split into several chunks"
    print(f"documents: {len(docs)}; longest policy text {longest_text} chars, longest indexed string "
          f"{longest_indexed} chars; chunk_size=300 leaves {sum(chunks)} chunks (one per document)")

    collection, vectors = build_index()
    dim, max_dev = vector_checks(vectors)
    assert dim == EMBED_DIM, f"unexpected embedding dimension {dim}"
    assert max_dev < 1e-6, "embeddings are not unit length"
    config = collection.configuration_json or {}
    space = (config.get("hnsw") or {}).get("space")
    assert space == "cosine", f"collection distance is {space}, expected cosine"
    print(f"embedding dimension {dim}; max | ||v|| - 1 | = {max_dev:.2e}; distance space: {space}")
    print(f"collection '{COLLECTION}' in {CHROMA_DIR}/ holds {collection.count()} documents")

    query = "how long does a refund take"
    print(f"metadata-filtered query (category = RF only): '{query}'")
    for doc_id, sim in dense_search(query, k=3, where={"category": "RF"}):
        print(f"  {doc_id}  similarity {sim:.4f}")


if __name__ == "__main__":
    main()
