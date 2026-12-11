"""
DEMO 6 - KNOWLEDGE GRAPH + GraphRAG for a MULTI-HOP question.

Run:  python 06_knowledge_graph_rag.py
      python 06_knowledge_graph_rag.py --role customer     (see graph permissions block PII edges)

Question: "Which customers are affected by the recall from VoltCell?"
  Needs 3 hops:  Supplier -SUPPLIES-> Component -USED_IN-> Product <-PURCHASED- Customer
  No single text chunk contains this answer, so vector search alone cannot answer it.

What the demo shows (curriculum Module 8, KG sections):
  * Ontology: allowed entity types + relationship types, validated on every edge
  * Deterministic construction from structured master data (CSV = Module 6 pipeline output)
  * Entity resolution: 'Volt Cell Limited' / 'VoltCell' -> one canonical node SUP-01
  * 'LLM-extracted' triples from text, validated against the ontology (a bad one is rejected)
  * Provenance on every edge + temporal validity (valid_from / valid_to)
  * Entity linking, bounded k-hop traversal, permission checks during traversal
  * Serialising paths as compact triples for the LLM, and the equivalent Cypher query
"""

from ast import alias
import csv
import sys
from datetime import date
def estimate_tokens(text):
    words = len(text.split())
    return words, round(words * 1.3)

from rag_utils import (
    DATA_DIR, KB_DIR, VectorIndex, banner, generate_answer, get_embedder, load_documents,
    make_chunks, bm25_search, rrf,
)

G = DATA_DIR / "graph"
ROLE = sys.argv[sys.argv.index("--role") + 1] if "--role" in sys.argv else "support_agent"
QUESTION = "Which customers are affected by the recall from VoltCell?"

# ------------------------------------------------------------------ 1. ONTOLOGY (schema)
ONTOLOGY = {
    "SUPPLIES": ("Supplier", "Component"),
    "USED_IN": ("Component", "Product"),
    "PURCHASED": ("Customer", "Product"),
    "AFFECTS": ("Recall", "Component"),
    "STOCKED_AT": ("Product", "Warehouse"),
}
SENSITIVE_EDGES = {"PURCHASED"}  # customer purchase history = personal data


class KnowledgeGraph:
    def __init__(self):
        self.nodes, self.edges, self.alias = {}, [], {}

    def add_node(self, nid, ntype, name, **props):
        self.nodes[nid] = {"id": nid, "type": ntype, "name": name, **props}
        self.alias[name.lower()] = nid

    def resolve(self, mention: str):
        """Entity resolution / linking: map any surface form to a canonical node ID."""
        return self.alias.get(mention.strip().lower())

    def add_edge(self, src, rel, dst, source, method="deterministic", confidence=1.0, valid_from=None, valid_to=None):
        s_type, d_type = self.nodes[src]["type"], self.nodes[dst]["type"]
        if ONTOLOGY.get(rel) != (s_type, d_type):  # ontology validation
            raise ValueError(f"ontology violation: ({s_type})-[{rel}]->({d_type}) is not allowed")
        self.edges.append(dict(src=src, rel=rel, dst=dst, source=source, method=method,
                               confidence=confidence, valid_from=valid_from, valid_to=valid_to))

    def out(self, nid, rel):
        return [e for e in self.edges if e["src"] == nid and e["rel"] == rel]

    def inc(self, nid, rel):
        return [e for e in self.edges if e["dst"] == nid and e["rel"] == rel]


def read(name):
    with open(G / name, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def d(s):
    return date.fromisoformat(s) if s else None


kg = KnowledgeGraph()

banner("STEP 1 - Deterministic construction from structured master data")
for r in read("suppliers.csv"):
    kg.add_node(r["supplier_id"], "Supplier", r["name"])
    for a in r["aliases"].split("|"):
        kg.alias[a.lower()] = r["supplier_id"]  # entity-resolution table
for r in read("components.csv"):
    kg.add_node(r["component_id"], "Component", r["name"])
    sup = kg.resolve(r["supplier_name"])
    print(f"  entity resolution: '{r['supplier_name']}' -> {sup} ({kg.nodes[sup]['name']})")
    kg.add_edge(sup, "SUPPLIES", r["component_id"], source="components.csv")
products = {r["product"] for r in read("product_components.csv")} | {r["product"] for r in read("orders.csv")}
for p in sorted(products):
    kg.add_node("PRD-" + p.replace(" ", "_"), "Product", p)
for r in read("product_components.csv"):
    kg.add_edge(r["component_id"], "USED_IN", kg.resolve(r["product"]), source=r["source"],
                valid_from=d(r["valid_from"]), valid_to=d(r["valid_to"]))
for r in read("orders.csv"):
    if not kg.resolve(r["customer_name"]):
        kg.add_node(r["customer_id"], "Customer", r["customer_name"])
    kg.add_edge(r["customer_id"], "PURCHASED", kg.resolve(r["product"]), source=r["order_id"],
                valid_from=d(r["order_date"]))
# Load warehouse nodes and STOCKED_AT relationships
for r in read("warehouses.csv"):
    warehouse_id = r["warehouse_id"]

    if warehouse_id not in kg.nodes:
        kg.add_node(warehouse_id, "Warehouse", r["warehouse_name"])

    # Entity resolution: alternate names for the same warehouse
    if warehouse_id == "WH-BLR":
        kg.alias["bangalore warehouse"] = warehouse_id
        kg.alias["wh-blr"] = warehouse_id

    kg.add_edge(
        kg.resolve(r["product"]),
        "STOCKED_AT",
        warehouse_id,
        source=r["source"],
        valid_from=d(r["valid_from"]),
        valid_to=d(r["valid_to"])
    )

print("  Warehouse aliases:")
for alias in ["Bengaluru Hub", "Bangalore Warehouse", "WH-BLR", "Bengaluru Hub East"]:
    resolved = kg.resolve(alias)
    print(f"    '{alias}' -> {resolved}")
print(f"  graph: {len(kg.nodes)} nodes, {len(kg.edges)} edges")

banner("STEP 2 - 'LLM extraction' from unstructured text, validated against the ontology")
kg.add_node("RCL-2025-03", "Recall", "Battery recall 2025-03", window_from=date(2025, 3, 1), window_to=date(2025, 6, 30))
# In production an LLM reads recall_notice_2025.md and proposes these triples (structured output).
extracted = [
    ("RCL-2025-03", "AFFECTS", "VC-18650-B battery cell", 0.94),
    ("VoltCell Ltd", "SUPPLIES", "NovaBook Air 14", 0.41),  # hallucinated: Supplier->Product not allowed
]
for s, rel, o, conf in extracted:
    src = s if s in kg.nodes else kg.resolve(s)
    dst = kg.resolve(o)
    try:
        kg.add_edge(src, rel, dst, source="NOTICE-RECALL-2025-03", method="llm_extraction", confidence=conf)
        print(f"  ACCEPTED  ({s})-[{rel}]->({o})  conf={conf}")
    except ValueError as err:
        print(f"  REJECTED  ({s})-[{rel}]->({o})  conf={conf}  <- {err}")

banner(f"STEP 3 - GraphRAG retrieval   role={ROLE}\n  Q: {QUESTION}")
# 3a. Entity linking: find graph entities mentioned in the question
linked = [nid for alias, nid in kg.alias.items() if alias in QUESTION.lower()]
supplier = linked[0]
print(f"  entity linking: 'VoltCell' -> {supplier}")
# 3b. Bounded traversal (max 3 hops) with relationship-type,
# temporal and permission filters

paths, blocked = [], 0
graph_context = []

recall = kg.nodes["RCL-2025-03"]
recalled = {
    e["dst"] for e in kg.out("RCL-2025-03", "AFFECTS")
}

for e1 in kg.out(supplier, "SUPPLIES"):  # hop 1
    if e1["dst"] not in recalled:
        continue

    for e2 in kg.out(e1["dst"], "USED_IN"):  # hop 2
        vt = e2["valid_to"]

        if vt and vt < recall["window_from"]:
            print(
                f"  skip expired edge: {kg.nodes[e1['dst']]['name']} USED_IN "
                f"{kg.nodes[e2['dst']]['name']} (valid_to {vt})"
            )
            continue

        for e3 in kg.inc(e2["dst"], "PURCHASED"):  # hop 3

            # Check permission before following the customer relationship
            if e3["rel"] in SENSITIVE_EDGES and ROLE != "support_agent":
                blocked += 1
                continue

            # Exclude purchases made before the affected batch window
            if e3["valid_from"] < recall["window_from"]:
                continue

            paths.append((e1, e2, e3))

            # Collect the complete evidence path with provenance
            graph_context.append(
                f"{kg.nodes[e3['src']]['name']} "
                f"PURCHASED {kg.nodes[e3['dst']]['name']} "
                f"USED_IN {kg.nodes[e2['src']]['name']} "
                f"SUPPLIES {kg.nodes[e1['src']]['name']} "
                f"{e1['source']} {e2['source']} {e3['source']}"
            )

# Estimate the graph evidence context size
words, tokens = estimate_tokens("\n".join(graph_context))
print(f"  Graph context: {words} words ≈ {tokens} tokens")
print(f"  Permission-blocked paths: {blocked}")
# 3c. Serialise as compact triples WITH provenance (not a raw graph dump)
n = lambda i: kg.nodes[i]["name"]
lines = []
for e1, e2, e3 in paths:
    lines.append(f"({n(e3['src'])}) -PURCHASED[{e3['source']}, {e3['valid_from']}]-> ({n(e3['dst'])}) "
                 f"<-USED_IN[{e2['source']}]- ({n(e2['src'])}) <-SUPPLIES- ({n(e1['src'])}); "
                 f"({n(e2['src'])}) is AFFECTED by recall NOTICE-RECALL-2025-03")

for l in lines or ["  (none)"]:
    print("   ", l)
if blocked:
    print(f"\n  {blocked} PURCHASED edges hidden: role '{ROLE}' may not traverse customer personal data.")

graph_chunk = {"chunk_id": "GRAPH#1", "doc_id": "KG-PATHS", "section": "graph evidence",
               "text": "graph evidence\n" + "\n".join(lines), "meta": {"status": "active", "effective_date": "2025-09-20"}}
answer, engine = generate_answer(QUESTION, [(graph_chunk, 1.0)])
if engine.startswith("extractive"):
    # Graph results are already structured: without an LLM we can still format them directly.
    answer = (
        "Affected customers: " + "; ".join(
            f"{n(e3['src'])} ({n(e3['dst'])}, order {e3['source']})" for e1, e2, e3 in paths
        ) + " [KG-PATHS]"
        if paths else "I don't know based on the available documents."
    )
    engine = "deterministic formatting of graph paths (no LLM)"
print(f"\n  Graph-assisted answer ({engine}):\n  {answer}")
print("  Ground truth: Asha Rao, Meera Iyer, Sneha Patil (Rahul's watch uses the new cell; Arjun &")
print("  Fatima bought before the faulty March-June 2025 batch).")
banner("STEP 3B - WAREHOUSE MULTI-HOP QUESTIONS")

def edge_active_on(edge, when):
    return (
        (edge["valid_from"] is None or edge["valid_from"] <= when)
        and
        (edge["valid_to"] is None or edge["valid_to"] >= when)
    )


warehouse_questions = [
    ("MH1", "As of 1 July 2025, which warehouses stock products containing the recalled VoltCell component?", date(2025, 7, 1), None),
    ("MH2", "Which warehouse held NovaPower 20K on 15 May 2025?", date(2025, 5, 15), "NovaPower 20K"),
    ("MH3", "Which warehouse held NovaPower 20K on 15 June 2025?", date(2025, 6, 15), "NovaPower 20K"),
]

supplier_id = kg.resolve("VoltCell")
recalled_components = {
    e["dst"] for e in kg.out("RCL-2025-03", "AFFECTS")
}

for qid, question, as_of, target_product in warehouse_questions:
    paths = []
    graph_context = []

    for e1 in kg.out(supplier_id, "SUPPLIES"):
        component = e1["dst"]

        if component not in recalled_components:
            continue

        for e2 in kg.out(component, "USED_IN"):
            if not edge_active_on(e2, as_of):
                continue

            product = e2["dst"]
            if target_product and kg.nodes[product]["name"] != target_product:
                continue

            for e3 in kg.out(product, "STOCKED_AT"):
                if edge_active_on(e3, as_of):
                    paths.append((e1, e2, e3))

    warehouse_ids = sorted({p[2]["dst"] for p in paths})

    print(f"\n{qid}: {question}")
    print(f"  As-of date: {as_of}")
    for e1, e2, e3 in paths:
        print(
            f"  Evidence path: {kg.nodes[e1['src']]['name']}"
            f" -SUPPLIES[{e1['source']}]-> {kg.nodes[e1['dst']]['name']}"
            f" -USED_IN[{e2['source']}]-> {kg.nodes[e2['dst']]['name']}"
            f" -STOCKED_AT[{e3['source']}]-> {kg.nodes[e3['dst']]['name']}"
        )

        graph_context.append(
            f"{kg.nodes[e1['src']]['name']} SUPPLIES "
            f"{kg.nodes[e1['dst']]['name']} USED_IN "
            f"{kg.nodes[e2['dst']]['name']} STOCKED_AT "
            f"{kg.nodes[e3['dst']]['name']} "
            f"{e1['source']} {e2['source']} {e3['source']}"
        )

    words, tokens = estimate_tokens("\n".join(graph_context))
    print(f"  Graph context: {words} words ≈ {tokens} tokens")
    answer = ", ".join(kg.nodes[w]["name"] for w in warehouse_ids)
    print(f"  Graph answer: {answer if answer else 'No matching warehouse found'}")


banner("STEP 4 - Hybrid RAG baseline on the same warehouse questions")

# Convert structured CSV records into searchable text documents.
components = {r["component_id"]: r["name"] for r in read("components.csv")}

structured_docs = []

def add_structured_doc(doc_id, heading, text, source):
    structured_docs.append({
        "doc_id": doc_id,
        "text": f"# {heading}\n\n## Record\n{text}\nSource: {source}",
        "meta": {"access": "public", "status": "active"}
    })

# Supplier -> Component
for r in read("components.csv"):
    add_structured_doc(
        f"CSV-{r['component_id']}",
        "Supplier component relationship",
        f"{r['supplier_name']} supplies {r['name']} ({r['component_id']}).",
        "components.csv"
    )

# Component -> Product
for r in read("product_components.csv"):
    component_name = components[r["component_id"]]
    add_structured_doc(
        f"CSV-BOM-{r['component_id']}-{r['product'].replace(' ', '-')}",
        "Product component relationship",
        f"{component_name} is used in {r['product']} "
        f"from {r['valid_from']} to {r['valid_to'] or 'no end date'}.",
        r["source"]
    )

# Product -> Warehouse
for r in read("warehouses.csv"):
    add_structured_doc(
        f"CSV-WH-{r['warehouse_id']}-{r['product'].replace(' ', '-')}",
        "Product warehouse relationship",
        f"{r['product']} was stocked at {r['warehouse_name']} "
        f"from {r['valid_from']} to {r['valid_to'] or 'no end date'}.",
        r["source"]
    )

# Combine original knowledge-base documents and CSV records.
docs = load_documents(KB_DIR)
all_docs = docs + structured_docs
chunks = make_chunks(all_docs, strategy="heading")

embedder = get_embedder([c["text"] for c in chunks])
index = VectorIndex(chunks, embedder)

# Ask the same three questions using hybrid retrieval.
for qid, question, as_of, target_product in warehouse_questions:
    dense_hits = index.search(question, k=3)
    keyword_hits = bm25_search(chunks, question, k=3)

    rankings = [
        [c for c, score in dense_hits],
        [c for c, score in keyword_hits]
    ]
    hits = rrf(rankings)[:3]

print(f"\n{qid}: {question}")
print("  Retrieved evidence:")

context = "\n".join(c["text"] for c, score in hits)
words, tokens = estimate_tokens(context)
print(f"  Context: {words} words ≈ {tokens} tokens")
for c, score in hits:
    print(f"    [{c['doc_id']}] {c['text'][:180]}")

    answer, engine = generate_answer(question, hits)
    print(f"  Hybrid RAG answer ({engine}): {answer}")
