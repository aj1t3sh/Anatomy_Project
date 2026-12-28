"""Automated RAG evaluation across 24 questions (18 in-scope + 6 refusal tests)."""

import json
from pathlib import Path
from typing import Any, Dict, List

from module_3_rag.embeddings.embedder import EmbeddingService
from module_3_rag.generation.generator import compute_evidence_confidence
from module_3_rag.retrieval.retriever import retrieve_relevant_chunks
from module_3_rag.vector_store.chroma_store import ChromaVectorStore


def evaluate_rag_pipeline(
    embedder: EmbeddingService,
    vector_store: ChromaVectorStore,
    questions_path: str | Path = "module_3_rag/evaluation/eval_questions.json",
    top_k: int = 5,
    similarity_threshold: float = 0.35,
    save_report_path: str | Path | None = "module_3_rag/evaluation/evaluation_report.json",
) -> Dict[str, Any]:
    questions: List[Dict[str, Any]] = json.loads(Path(questions_path).read_text(encoding="utf-8"))

    in_scope = [q for q in questions if not q["should_refuse"]]
    out_of_scope = [q for q in questions if q["should_refuse"]]

    hits = 0
    precisions: List[float] = []
    relevances: List[float] = []
    faithfulness_scores: List[float] = []
    correct_refusals = 0

    details: List[Dict[str, Any]] = []
    correct_retrieval_examples: List[Dict[str, Any]] = []
    incorrect_retrieval_examples: List[Dict[str, Any]] = []
    refusal_examples: List[Dict[str, Any]] = []

    for item in questions:
        q = item["question"]
        chunks = retrieve_relevant_chunks(q, embedder, vector_store, top_k=top_k)
        supporting = [c for c in chunks if c["similarity"] >= similarity_threshold]
        confidence = compute_evidence_confidence(q, supporting if supporting else chunks)

        if item["should_refuse"]:
            refused = len(supporting) == 0
            if refused:
                correct_refusals += 1
            entry = {
                "id": item["id"],
                "question": q,
                "type": "unsupported_refusal",
                "refused": refused,
                "top_similarity": chunks[0]["similarity"] if chunks else 0.0,
                "confidence": confidence,
            }
            details.append(entry)
            refusal_examples.append(entry)
            continue

        expected_doc = (item.get("expected_document") or "").lower()
        expected_terms = [t.lower() for t in item.get("expected_terms", [])]

        doc_matches = [
            c for c in chunks if expected_doc and expected_doc in c["metadata"].get("document", "").lower()
        ]
        hit = len(doc_matches) > 0
        if hit:
            hits += 1

        precision = len(doc_matches) / max(len(chunks), 1)
        precisions.append(precision)

        combined_text = " ".join(c["content"].lower() for c in supporting)
        if expected_terms and supporting:
            term_hits = sum(1 for t in expected_terms if t in combined_text)
            faithfulness = term_hits / len(expected_terms)
        else:
            faithfulness = 0.0
        faithfulness_scores.append(faithfulness)

        top_sim = chunks[0]["similarity"] if chunks else 0.0
        relevances.append(top_sim)

        entry = {
            "id": item["id"],
            "question": q,
            "type": "in_scope",
            "hit": hit,
            "precision_at_k": round(precision, 4),
            "faithfulness_term_coverage": round(faithfulness, 4),
            "top_similarity": top_sim,
            "confidence": confidence,
            "refused": len(supporting) == 0,
            "top_source": chunks[0]["metadata"]["document"] if chunks else None,
            "top_section": chunks[0]["metadata"]["section"] if chunks else None,
        }
        details.append(entry)
        if hit and not entry["refused"]:
            correct_retrieval_examples.append(entry)
        else:
            incorrect_retrieval_examples.append(entry)

    report = {
        "total_questions": len(questions),
        "in_scope_questions": len(in_scope),
        "unsupported_questions": len(out_of_scope),
        "top_k": top_k,
        "similarity_threshold": similarity_threshold,
        "metrics": {
            "retrieval_hit_rate": round(hits / max(len(in_scope), 1), 4),
            "retrieval_precision": round(sum(precisions) / max(len(precisions), 1), 4),
            "answer_faithfulness": round(sum(faithfulness_scores) / max(len(faithfulness_scores), 1), 4),
            "source_relevance": round(sum(relevances) / max(len(relevances), 1), 4),
            "correct_refusal_rate": round(correct_refusals / max(len(out_of_scope), 1), 4),
        },
        "examples": {
            "correct_retrieval": correct_retrieval_examples[:4],
            "incorrect_retrieval": incorrect_retrieval_examples[:3],
            "refusals": refusal_examples[:4],
        },
        "results": details,
    }
    if save_report_path:
        dest = Path(save_report_path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report
