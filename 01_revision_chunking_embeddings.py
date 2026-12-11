"""
DEMO 1 - REVISION (Modules 1, 6, 7): chunks, embeddings, similarity, deterministic IDs.

Run:  python 01_revision_chunking_embeddings.py

Talking points
  * Same document, three chunking strategies -> very different retrieval units.
  * Overlap protects facts that sit on a chunk boundary.
  * Structure-aware chunks keep a heading with its paragraph (meaning stays together).
  * Deterministic IDs (doc_id + content hash) make re-ingestion idempotent.
  * Similarity is relative: compare scores against each other, not against a magic number.
"""

from rag_utils import (
    KB_DIR, banner, chunk_by_heading, chunk_fixed, cosine, get_embedder, load_documents, stable_id,
)

docs = {d["doc_id"]: d for d in load_documents(KB_DIR)}
refund = docs["POL-REFUND-v2"]["text"]

banner("1. FIXED-SIZE chunks (12 words, no overlap)")
for i, c in enumerate(chunk_fixed(refund, size=12, overlap=0)[:6], 1):
    print(f"  [{i}] {c}")
print("  ^ Notice how sentences get cut in half - '15 days' may land away from 'Electronics'.")

banner("2. FIXED-SIZE chunks (12 words, 4 words overlap)")
for i, c in enumerate(chunk_fixed(refund, size=12, overlap=4)[:6], 1):
    print(f"  [{i}] {c}")
print("  ^ Overlap repeats the boundary words, so a fact split across chunks survives in one of them.")

banner("3. STRUCTURE-AWARE chunks (one per heading)")
for heading, body in chunk_by_heading(refund):
    print(f"  * {heading}\n      {body.replace(chr(10), ' ')}")
print("  ^ Each chunk is a complete idea, and the heading path travels with it.")

banner("4. Deterministic chunk IDs (idempotent upserts - Module 7)")
for heading, body in chunk_by_heading(refund)[:3]:
    print(f"  {stable_id('POL-REFUND-v2', heading + body):<26} <- {heading}")
print("  Re-run this script: the IDs are identical. Change one word: only that chunk's ID changes.")

banner("5. Embeddings + cosine similarity (revision from Module 1)")
queries = ["How do I get my money back?", "When is my refunding processed?"]
sentences = [
    "Refunds are paid to the original payment method within 5 business days.",
    "Standard delivery takes 3 to 5 business days.",
    "Employees receive 24 days of paid annual leave.",
]
emb = get_embedder(queries + sentences)
print(f"  Embedding model: {emb.name}")
for query in queries:
    print(f"\n  Query: '{query}'")
    q = emb.embed(query)
    for s in sentences:
        print(f"    sim = {cosine(q, emb.embed(s)):.3f}   {s}")
print(
    "\n  Read the numbers:"
    "\n  * Neural embeddings: 'money back' ~ 'Refunds are paid' wins even with ZERO shared words."
    "\n  * Char-ngram stand-in: 'money back' scores 0 everywhere (vocabulary mismatch!), but"
    "\n    'refunding' ~ 'Refunds' works because they share spelling."
    "\n  * Lesson: lexical matching misses synonyms; semantic matching can miss exact codes."
    "\n    Today we combine both = HYBRID retrieval."
)
