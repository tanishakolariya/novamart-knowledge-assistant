"""
DEMO 2 - WHY RAG? Same question, three ways.

Run:  python 02_why_rag.py

  A) Ask the model with NO company context      -> it guesses (hallucination / generic answer)
  B) Paste the WHOLE knowledge base into prompt -> works for 8 files, breaks for 80,000 files
  C) RAG: retrieve the 2-3 relevant chunks      -> correct, current, cited, cheap
"""

from rag_utils import (
    KB_DIR, Reranker, banner, bm25_search, generate_answer, load_documents, make_chunks, rrf,
    VectorIndex, get_embedder, tokenize,
)

QUESTION = "How many days do I have to return a laptop?"

docs = load_documents(KB_DIR)
chunks = make_chunks(docs, strategy="heading")

banner("A) No retrieval - the model only has its training data")
try:
    import anthropic

    client = anthropic.Anthropic()
    r = client.messages.create(
        model="claude-opus-5-5",
        max_tokens=1000,
        output_config={"effort": "low"},
        messages=[{"role": "user", "content": f"I bought a laptop from NovaMart. {QUESTION} Answer in one sentence."}],
    )
    print("  LLM says:", "".join(b.text for b in r.content if b.type == "text"))
except Exception:
    print("  (No LLM configured - showing a typical answer from a model WITHOUT our documents)")
    print('  LLM says: "Most retailers allow returns within 30 days of purchase."')
print("  Problem: NovaMart's ACTIVE policy is 15 days for electronics. The model cannot know")
print("  private, recent or company-specific facts. It sounds confident anyway.")

banner("B) Stuff everything into the prompt")
total_tokens = sum(len(d["text"].split()) for d in docs) * 1.3
print(f"  8 documents ~ {total_tokens:,.0f} tokens -> fits today.")
print(f"  A real company: 80,000 documents ~ {total_tokens * 10_000:,.0f} tokens -> does NOT fit, costs a lot,")
print("  is slow, and mixes the OLD 30-day policy with the NEW 15-day policy (conflict!).")

banner("C) RAG - retrieve only what matters, then answer with citations")
emb = get_embedder([c["text"] for c in chunks])
index = VectorIndex(chunks, emb)
active = lambda c: c["meta"].get("status") == "active"  # authority filter
dense = [c for c, _ in index.search(QUESTION, k=5, where=active)]
sparse = [c for c, _ in bm25_search(chunks, QUESTION, k=5, where=active)]
fused = rrf([dense, sparse])[:5]
top = Reranker().rerank(QUESTION, fused, top_n=3)
for c, s in top:
    print(f"  retrieved: {c['doc_id']:<16} {c['section']}")
answer, engine = generate_answer(QUESTION, top)
print(f"\n  Answer ({engine}):\n  {answer}")
print(f"\n  Prompt size: ~{sum(len(c['text'].split()) for c, _ in top) * 1.3:.0f} tokens instead of {total_tokens:,.0f}")
