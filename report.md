# NovaMart Knowledge Assistant — Retrieval Report

## 1. Summary

**Recommended configuration:**

- **Chunking:** Heading-based chunking to preserve document and section context , this was working properly i did not had to change 
- **Retriever stack:** Hybrid dense + BM25 retrieval using Reciprocal Rank Fusion (RRF). The reranker did not improve measured retrieval metrics.
- **Retrieval and answer settings:** Top-k = 3; extractive answer overlap threshold = 0.34, with explicit abstention when evidence is insufficient, i also checked with threshold = 0.20 but the results where bad so i kept it 0.34 

## 2. Baseline vs Final

| Metric | Baseline | Final | Change |
|---|---:|---:|---:|
| Recall@3 | 1.00 | 1.00 | 0.00 |
| MRR | 1.00 | 1.00 | 0.00 |
| Answer pass rate | 70% (14/20) | 100% (20/20) | +30 pts |
| Abstention accuracy | 1/1 | 1/1 | No change |

*Baseline refers to the initial answer pipeline before answer-selection improvements. Retrieval metrics are from the evaluated configurations; the final selected configuration uses heading chunks and hybrid retrieval. Abstention accuracy is based on the single unanswerable evaluation question.*

## 3. What Worked / What Didn't

Hybrid retrieval achieved Recall@3 = 1.00 and MRR = 1.00. BM25 alone had a slightly lower MRR of 0.97, while dense retrieval achieved 1.00. Heading, fixed, and paragraph chunking produced the same hybrid retrieval metrics. Increasing top-k from 3 to 5 or 8 also produced no improvement. Adding a reranker did not improve the measured metrics, so the simpler hybrid configuration was selected.

The main improvement came from answer selection, not retrieval. The initial answer pass rate was 14/20. Three instructive failures occurred even though relevant evidence had been retrieved. Intent-aware sentence scoring improved evidence selection, bringing the final answer pass rate to 20/20( by improving and addind the keywords in the extraction function). The final first-10 groundedness check found all nine factual answers cited and supported by retrieved evidence; the unanswerable question abstained correctly.

## 4. Representative Failures

- **Q6 — Recalled-product refund:** The system returned the normal 15-day return policy instead of the recall exception. Failed at the generation/answer-selection stage; relevant evidence was retrieved.
- **Q7 — Password reset:** The answer missed the 15-minute reset-link expiry and selected general reset instructions. Failed at generation/answer selection; intent-aware scoring addressed this.
- **MH2 — Warehouse history:** Hybrid RAG returned Bengaluru Hub for 15 May 2025, although Pune Hub was valid on that date. This was a temporal reasoning/answer-selection failure. Graph traversal correctly returned Pune Hub using dated relationships.

## 5. When Would I NOT Use a Graph Here?

I would not use a knowledge graph for straightforward questions that can be answered from one document or a small number of independent text chunks, such as product prices, basic warranty details, or return-policy questions. The hybrid RAG pipeline already achieved perfect retrieval metrics on this evaluation. Building and maintaining a graph adds entity-resolution, ontology, data-synchronization, and permission-management costs. In the warehouse comparison, graph traversal achieved 3/3 correct answers against 1/3 for hybrid RAG, showing its value for multi-hop and temporal questions. Therefore, I would use GraphRAG selectively for relationship-heavy queries rather than replace RAG entirely.

## 6. Next Steps

1. Expand the evaluation dataset with more temporal, multi-hop, ambiguous, and unanswerable questions.
2. Evaluate answer quality and citation validity across all 20 questions, not only the first 10.
3. Test more temporal edge cases, including missing dates, expired relationships, and conflicting source records.
4. Add automated graph tests for incorrect aliases, invalid relationships, and unauthorized traversal.
5. Measure latency and maintenance cost for hybrid RAG versus GraphRAG before production deployment.