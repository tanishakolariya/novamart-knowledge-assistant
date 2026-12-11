"""
DEMO 3 - RETRIEVAL: dense vs BM25 vs hybrid (RRF) vs reranked, plus filters & query rewriting.

Run:  python 03_retrieval_strategies.py
      python 03_retrieval_strategies.py "your own question here"

Curriculum demo: "Run the same question through vector-only, BM25-only, hybrid and reranked
retrieval. Inspect the retrieved evidence BEFORE scoring the generated answer."
"""

import sys

from rag_utils import (
    KB_DIR, Reranker, VectorIndex, banner, bm25_search, expand_query, get_embedder, load_documents,
    make_chunks, multi_query, rrf, show_hits,
)

QUESTIONS = sys.argv[1:] or [
    "How do I get my money back for a laptop?",  # vocabulary mismatch: 'money back' vs 'refund'
    "VC-18650-B",                                # exact identifier: BM25 shines
    "How long do I have to return a phone?",     # old vs new policy: authority & recency
]

docs = load_documents(KB_DIR)
chunks = make_chunks(docs, strategy="heading")
emb = get_embedder([c["text"] for c in chunks])
index = VectorIndex(chunks, emb)
reranker = Reranker()
print(f"Embedder : {emb.name}\nReranker : {reranker.name}\nChunks   : {len(chunks)}")

# Filters are applied in APPLICATION CODE at query time - never "asked" of the LLM.
customer_can_see = lambda c: c["meta"].get("access") == "public"
active_only = lambda c: customer_can_see(c) and c["meta"].get("status") == "active"

for q in QUESTIONS:
    banner(f"QUESTION: {q}")
    dense = index.search(q, k=5, where=customer_can_see)
    sparse = bm25_search(chunks, q, k=5, where=customer_can_see)
    show_hits("1) Dense / vector only (meaning)", dense)
    show_hits("2) Sparse / BM25 only (exact words)", sparse)

    hybrid = rrf([[c for c, _ in dense], [c for c, _ in sparse]])[:5]
    show_hits("3) Hybrid = Reciprocal Rank Fusion of 1 + 2", hybrid)

    show_hits("4) Hybrid + reranker (top 3)", reranker.rerank(q, hybrid, top_n=3))

    # Query rewriting / multi-query: search several phrasings, fuse all rankings
    variants = multi_query(q)
    rankings = []
    for v in variants:
        rankings.append([c for c, _ in index.search(v, k=5, where=active_only)])
        rankings.append([c for c, _ in bm25_search(chunks, v, k=5, where=active_only)])
    print(f"\n   query variants: {variants}")
    show_hits("5) Multi-query + hybrid + ACTIVE-only filter + rerank", reranker.rerank(q, rrf(rankings)[:6], top_n=3))

banner("What to notice")
print(
    """  * Dense (with neural embeddings) finds meaning ('money back' ~ 'refund') but can miss exact
    codes like VC-18650-B. The offline char-ngram stand-in only matches spelling.
  * BM25 nails exact terms/IDs/numbers but misses synonyms.
  * RRF combines RANKS, so incompatible score scales (BM25 ~0-10, cosine ~0-1) don't matter.
  * The reranker reads query+chunk together - slower, so we only run it on the top candidates.
  * The status=active filter removes the superseded 30-day policy (authority & recency).
  * Raw scores are NOT portable thresholds - validate any cut-off on an eval set (Demo 5)."""
)
print(f"\n  Expanded example: '{QUESTIONS[0]}' -> '{expand_query(QUESTIONS[0])}'")
