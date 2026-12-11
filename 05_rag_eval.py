"""
DEMO 5 - EVALUATING RAG: measure RETRIEVAL separately from ANSWER quality.

Run:  python 05_rag_eval.py            (uses Claude if configured, else the offline answerer)
      python 05_rag_eval.py --no-llm

  Retrieval metrics (did we FIND the right evidence?)
    Recall@K : fraction of the relevant docs that appear in the top K
    MRR      : 1 / rank of the first relevant doc (rewards putting it at the top)
  Answer metrics (did we USE the evidence correctly?)
    correctness : expected fact present in the answer
    abstention  : unanswerable questions must get "I don't know"
  Failure attribution: retrieval miss  vs  generation miss -> fix the right stage.

Rule from the curriculum: change ONE variable at a time (chunking, top-k, hybrid, reranking).
"""

import importlib
import json
import re
import sys

from rag_utils import (
    DATA_DIR, KB_DIR, Reranker, VectorIndex, banner, bm25_search, get_embedder, load_documents, make_chunks, rrf,
)

K = 3
EVAL = json.loads((DATA_DIR / "eval_set.json").read_text(encoding="utf-8"))
answerable = [e for e in EVAL if e["relevant_docs"]]

docs = load_documents(KB_DIR)
public_active = lambda c: c["meta"].get("access") == "public" and c["meta"].get("status") == "active"
reranker = Reranker()


def build(strategy):
    chunks = make_chunks(docs, strategy=strategy, size=25, overlap=5)
    return chunks, VectorIndex(chunks, get_embedder([c["text"] for c in chunks]))


def retrievers(chunks, index):
    dense = lambda q: [c for c, _ in index.search(q, 8, public_active)]
    sparse = lambda q: [c for c, _ in bm25_search(chunks, q, 8, public_active)]
    hybrid = lambda q: [c for c, _ in rrf([dense(q), sparse(q)])[:8]]
    rerank = lambda q: [c for c, _ in reranker.rerank(q, [(c, 0) for c in hybrid(q)], top_n=8)]
    return {"dense only": dense, "BM25 only": sparse, "hybrid (RRF)": hybrid, "hybrid + rerank": rerank}


def doc_ranking(chunk_list):
    """Chunks -> unique doc IDs in rank order (several chunks can come from one doc)."""
    return list(dict.fromkeys(c["doc_id"] for c in chunk_list))


def recall_at_k(ranked, relevant, k=K):
    return len(set(ranked[:k]) & set(relevant)) / len(relevant)


def mrr(ranked, relevant):
    for i, d in enumerate(ranked, 1):
        if d in relevant:
            return 1 / i
    return 0.0


def check_groundedness(answer, hits):
    if "don't know" in answer.lower():
        return "N/A", "N/A"

    cited_ids = re.findall(r"\[([^\]]+)\]", answer)

    # Keep ALL chunks belonging to each document
    evidence = {}
    for c, _ in hits:
        evidence.setdefault(c["doc_id"], []).append(
            " ".join(c["text"].lower().split())
        )

    citation_valid = bool(cited_ids) and all(
        doc_id in evidence for doc_id in cited_ids
    )

    claim = re.sub(r"\s*\[[^\]]+\]", "", answer).strip()
    claim = " ".join(claim.lower().split())

    grounded = citation_valid and any(
        claim in chunk
        for doc_id in cited_ids
        for chunk in evidence.get(doc_id, [])
    )

    return citation_valid, grounded

banner("PART 2 - ANSWER QUALITY + FAILURE ATTRIBUTION (full pipeline from Demo 4)")
RAGPipeline = importlib.import_module("04_end_to_end_rag").RAGPipeline
rag = RAGPipeline()
use_llm = "--no-llm" not in sys.argv
passed = 0

for i, e in enumerate(EVAL, start=1):
    hits = rag.retrieve(e["question"])
    found = {c["doc_id"] for c, _ in hits}

    from rag_utils import generate_answer
    answer, engine = generate_answer(e["question"], hits, use_llm=use_llm)

    if e["expected_answer_contains"] == ["ABSTAIN"]:
        ok = "don't know" in answer.lower()
        verdict = "PASS (abstained)" if ok else "FAIL - unsupported generation"
    else:
        retrieval_ok = bool(found & set(e["relevant_docs"]))
        ok = all(x.lower() in answer.lower() for x in e["expected_answer_contains"])

        if ok:
            verdict = "PASS"
        elif not retrieval_ok:
            verdict = "FAIL - RETRIEVAL miss"
        else:
            verdict = "FAIL - GENERATION miss"

    passed += ok

    print(f"\n{e['id']:<4} {verdict}")
    print(f"     Q: {e['question']}")
    print(f"     A: {answer[:140]}")

    if i <= 10:
        if "don't know" in answer.lower():
            print("     Citation valid: N/A | Grounded: N/A (abstained)")
        else:
            citation_valid, grounded = check_groundedness(answer, hits)
            print(f"     Citation valid: {citation_valid} | Grounded: {grounded}")

print(f"\nAnswer pass rate: {passed}/{len(EVAL)}   (engine: {engine})")

