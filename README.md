# Module 8: RAG, Retrieval & Knowledge Graph (code examples)

Small, readable Python demos for the live session. **They run with plain Python 3.10+ and need no installs.**

```bash
cd code_examples
python 01_revision_chunking_embeddings.py
python 02_why_rag.py
python 03_retrieval_strategies.py
python 04_end_to_end_rag.py --show-prompt "Is shipping free for 1200 rupees?"
python 05_rag_eval.py
python 06_knowledge_graph_rag.py
```

## Optional upgrades (the code picks them up automatically)

| Install | What changes |
|---|---|
| `pip install sentence-transformers` | Real neural embeddings (`all-MiniLM-L6-v2`) and a real cross-encoder reranker (`ms-marco-MiniLM-L-6-v2`). Downloads about 100 MB of models the first time. |
| `pip install anthropic` + `ant auth login` (or set `ANTHROPIC_API_KEY`) | Real grounded answers from Claude (`claude-opus-5-5`) instead of the offline "pick the best sentence" answerer. |

Without them, each demo prints which **stand-in** it used, so students always know what they are looking at.

> **Instructor tip:** run everything **offline first**. The offline answerer fails 3 eval questions even though retrieval found the right evidence. That is the best way to teach "measure retrieval separately from generation". Then switch on Claude and re-run `05_rag_eval.py` to watch the generation failures disappear.

## Files

| File | Session part | What it shows |
|---|---|---|
| `rag_utils.py` | (shared) | Loading + metadata, 3 chunkers, deterministic IDs, BM25, embeddings, flat vector index with filters, RRF, query expansion, reranker, grounded prompt, citations, abstention |
| `01_revision_chunking_embeddings.py` | Revision | Fixed vs overlap vs heading chunks, idempotent chunk IDs, cosine similarity, vocabulary mismatch |
| `02_why_rag.py` | Why RAG | No context vs whole knowledge base in the prompt vs RAG (correct, cited, ~6x fewer tokens) |
| `03_retrieval_strategies.py` | Retrieval | Dense vs BM25 vs hybrid (RRF) vs reranked, multi-query rewriting, authority/recency filter |
| `04_end_to_end_rag.py` | Full pipeline | Interactive assistant, `--show-prompt`, abstention, role-based permission filter (`--role hr`) |
| `05_rag_eval.py` | Evaluation | Recall@3 + MRR per configuration, answer pass rate, retrieval-miss vs generation-miss attribution |
| `06_knowledge_graph_rag.py` | Knowledge graph | Ontology validation, entity resolution, provenance, temporal edges, 3-hop GraphRAG, permissions, Cypher |

## Data (fictional company "NovaMart")

* `data/knowledge_base/*.md`: 8 documents with front-matter metadata (`doc_id`, `version`, `effective_date`, `status`, `access`). It includes a **superseded** refund policy (v1, 30 days) and the **active** one (v2, 15 days for electronics), plus an **HR-only** document for the permission demo.
* `data/graph/*.csv`: master data (suppliers with aliases, components, bill of materials with validity dates, orders).
* `data/eval_set.json`: 10 questions with the expected source docs and answer facts (one is unanswerable, to test abstention).
