"""
DEMO 4 - END-TO-END RAG PIPELINE with citations, abstention and permission filters.

    Ingest -> parse/chunk -> embed/index -> retrieve (hybrid) -> rerank
           -> construct evidence context -> answer + cite (or abstain)

Run:
  python 04_end_to_end_rag.py                       # interactive chat
  python 04_end_to_end_rag.py "How long is the battery warranty?"
  python 04_end_to_end_rag.py --show-prompt "Is shipping free for 1200 rupees?"
  python 04_end_to_end_rag.py --role hr "How many days of annual leave do employees get?"
  python 04_end_to_end_rag.py --no-llm "..."        # force the offline extractive answerer

Try these to see abstention and access control:
  "Does NovaMart sell gift cards?"                       -> should abstain
  "How many days of annual leave do employees get?"      -> customer: abstain, hr: answers
"""

import argparse

from rag_utils import (
    KB_DIR, SYSTEM_PROMPT, Reranker, VectorIndex, banner, bm25_search, build_context, generate_answer,
    get_embedder, load_documents, make_chunks, multi_query, rrf,
)


class RAGPipeline:
    def __init__(self, top_k: int = 6, top_n: int = 3):
        self.top_k, self.top_n = top_k, top_n
        # ---- INGESTION (offline, runs when documents change) ----
        self.docs = load_documents(KB_DIR)
        self.chunks = make_chunks(self.docs, strategy="heading")
        self.embedder = get_embedder([c["text"] for c in self.chunks])
        self.index = VectorIndex(self.chunks, self.embedder)
        self.reranker = Reranker()

    def permission_filter(self, role: str):
        allowed = {"customer": {"public"}, "hr": {"public", "internal_hr"}}[role]
        return lambda c: c["meta"].get("access") in allowed and c["meta"].get("status") == "active"

    def retrieve(self, question: str, role: str = "customer"):
        where = self.permission_filter(role)
        rankings = []
        for q in multi_query(question):                                           # query rewriting
            rankings.append([c for c, _ in self.index.search(q, self.top_k, where)])   # dense
            rankings.append([c for c, _ in bm25_search(self.chunks, q, self.top_k, where)])  # sparse
        candidates = rrf(rankings)[: self.top_k]                                    # hybrid fusion
        return self.reranker.rerank(question, candidates, self.top_n)              # 2nd stage

    def ask(self, question: str, role: str = "customer", use_llm: bool = True, show_prompt: bool = False):
        hits = self.retrieve(question, role)
        print("\n  Evidence retrieved:")
        for c, s in hits:
            print(f"    {s:6.3f}  [{c['doc_id']}] {c['section']}")
        if show_prompt:
            print("\n  ---------------- PROMPT SENT TO THE LLM ----------------")
            print("  SYSTEM:\n    " + SYSTEM_PROMPT.replace("\n", "\n    "))
            print("  USER:\n    " + (build_context(hits) + f"\n\nQuestion: {question}").replace("\n", "\n    "))
            print("  --------------------------------------------------------")
        answer, engine = generate_answer(question, hits, use_llm=use_llm)
        print(f"\n  Answer ({engine}):\n  {answer}\n")
        return answer, hits


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("question", nargs="*")
    ap.add_argument("--role", default="customer", choices=["customer", "hr"])
    ap.add_argument("--no-llm", action="store_true")
    ap.add_argument("--show-prompt", action="store_true")
    args = ap.parse_args()

    rag = RAGPipeline()
    banner(f"NovaMart RAG assistant  |  {len(rag.docs)} docs, {len(rag.chunks)} chunks  |  role={args.role}")
    print(f"  embedder: {rag.embedder.name}\n  reranker: {rag.reranker.name}")

    if args.question:
        rag.ask(" ".join(args.question), args.role, not args.no_llm, args.show_prompt)
    else:
        print("  Type a question (blank line to quit).")
        while True:
            q = input("\nYou: ").strip()
            if not q:
                break
            rag.ask(q, args.role, not args.no_llm, args.show_prompt)
