"""Grounded Gemini answer generator with deterministic evidence-based confidence and strict refusal."""

import json
import re
from typing import Any, Dict, List, Optional, Set

from fastapi import HTTPException, status
from shared.config import get_settings
from shared.logging import setup_logging

logger = setup_logging("module_3.generator")

_STOPWORDS = {
    "the", "and", "for", "with", "that", "this", "from", "are", "was", "were",
    "have", "has", "had", "what", "which", "where", "when", "why", "how", "does",
    "into", "onto", "about", "during", "between", "under", "over", "explain", "describe",
}

REFUSAL_MESSAGE = (
    "The available anatomy knowledge base does not contain sufficient supporting information "
    "to answer this question reliably. No textbook citation can be provided."
)

GROUNDED_PROMPT = """You are a strict, evidence-grounded anatomy tutor.
Answer the student's question ONLY using the numbered textbook passages provided below.
Do NOT invent textbook citations, page numbers, or unsupported facts.
If the passages do not contain enough evidence to answer the question accurately, set "sufficient_evidence" to false and explain that the knowledge base lacks supporting information.

Retrieved textbook passages:
{context}

Student question: {question}

Return strictly valid JSON with EXACTLY these keys:
{
  "answer": "Concise, accurate answer grounded strictly in the retrieved passages, referencing section names where helpful.",
  "sufficient_evidence": true,
  "cited_chunk_ids": ["chunk_id_1"]
}
Do not include markdown code fences outside the JSON object."""


def _content_tokens(text: str) -> Set[str]:
    return {
        tok
        for tok in re.findall(r"[a-z]{3,}", (text or "").lower())
        if tok not in _STOPWORDS
    }


def compute_evidence_confidence(question: str, chunks: List[Dict[str, Any]]) -> float:
    """Compute a deterministic confidence score [0, 1] from retrieval similarity and query overlap.

    Formula: 0.70 * top_similarity + 0.20 * mean_top3_similarity + 0.10 * query_term_coverage
    Never relies on an arbitrary LLM self-reported confidence number.
    """
    if not chunks:
        return 0.0
    sims = sorted((float(c.get("similarity", 0.0)) for c in chunks), reverse=True)
    top_sim = sims[0]
    mean_top3 = sum(sims[:3]) / len(sims[:3])

    q_toks = _content_tokens(question)
    if q_toks:
        ctx_toks = _content_tokens(" ".join(c.get("content", "") for c in chunks[:3]))
        coverage = len(q_toks & ctx_toks) / len(q_toks)
    else:
        coverage = 0.0

    score = 0.70 * top_sim + 0.20 * mean_top3 + 0.10 * coverage
    return round(max(0.0, min(1.0, score)), 4)


def _format_sources(chunks: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    sources = []
    seen = set()
    for ch in chunks:
        meta = ch.get("metadata", {})
        cid = ch.get("chunk_id", "")
        if cid in seen:
            continue
        seen.add(cid)
        sources.append(
            {
                "document": meta.get("document", "Unknown"),
                "section": meta.get("section", "General"),
                "page": meta.get("page"),
                "chunk_id": cid,
                "source": meta.get("source", ""),
                "license": meta.get("license", ""),
                "similarity": ch.get("similarity", 0.0),
            }
        )
    return sources


def _extract_json(raw: str) -> Dict[str, Any]:
    text = (raw or "").strip()
    fence = re.search(r"```(?:json)?\s*(.*?)\s*```", text, re.DOTALL | re.IGNORECASE)
    if fence:
        text = fence.group(1).strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        s, e = text.find("{"), text.rfind("}")
        if s != -1 and e > s:
            return json.loads(text[s : e + 1])
        raise ValueError("Malformed JSON returned by Gemini RAG generator.")


class RagGenerator:
    """Wrapper around Gemini for grounded answer synthesis."""

    def generate(self, question: str, chunks: List[Dict[str, Any]]) -> Dict[str, Any]:
        settings = get_settings()
        if not settings.gemini_configured:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail=(
                    "GEMINI_API_KEY is not configured. Retrieval and refusal work locally, "
                    "but grounded answer synthesis requires a valid GEMINI_API_KEY in .env."
                ),
            )
        context_lines = []
        for idx, ch in enumerate(chunks, start=1):
            meta = ch.get("metadata", {})
            page_str = f", page {meta['page']}" if meta.get("page") is not None else ""
            context_lines.append(
                f"[{idx}] chunk_id={ch['chunk_id']} | document={meta.get('document')} | "
                f"section={meta.get('section')}{page_str}\n{ch['content']}"
            )
        prompt = GROUNDED_PROMPT.replace("{context}", "\n\n".join(context_lines)).replace(
            "{question}", question.strip()
        )
        from google import genai
        from google.genai import types

        try:
            client = genai.Client(api_key=settings.gemini_api_key)
            resp = client.models.generate_content(
                model=settings.gemini_model_text,
                contents=prompt,
                config=types.GenerateContentConfig(
                    response_mime_type="application/json",
                    temperature=0.1,
                ),
            )
            return _extract_json(resp.text or "")
        except HTTPException:
            raise
        except Exception as exc:
            logger.error("Gemini RAG generation failed: %s", exc)
            raise HTTPException(
                status_code=status.HTTP_502_BAD_GATEWAY,
                detail=f"Gemini RAG generation error: {exc}",
            )


_default_generator = RagGenerator()


def get_rag_generator() -> RagGenerator:
    return _default_generator


def build_grounded_response(
    question: str,
    retrieved_chunks: List[Dict[str, Any]],
    generator: RagGenerator,
    similarity_threshold: Optional[float] = None,
) -> Dict[str, Any]:
    settings = get_settings()
    threshold = similarity_threshold if similarity_threshold is not None else settings.rag_similarity_threshold

    supporting = [c for c in retrieved_chunks if float(c.get("similarity", 0.0)) >= threshold]
    confidence = compute_evidence_confidence(question, supporting if supporting else retrieved_chunks)

    if not supporting:
        return {
            "question": question,
            "answer": REFUSAL_MESSAGE,
            "sources": [],
            "retrieved_chunks": [
                {"chunk_id": c["chunk_id"], "content": c["content"], "similarity": c["similarity"]}
                for c in retrieved_chunks
            ],
            "confidence": confidence,
            "grounded": False,
            "refused": True,
            "general_note": "Retrieved chunks did not meet the minimum semantic similarity threshold.",
        }

    llm_out = generator.generate(question=question, chunks=supporting)
    sufficient = bool(llm_out.get("sufficient_evidence", True))
    if not sufficient:
        return {
            "question": question,
            "answer": str(llm_out.get("answer") or REFUSAL_MESSAGE),
            "sources": [],
            "retrieved_chunks": [
                {"chunk_id": c["chunk_id"], "content": c["content"], "similarity": c["similarity"]}
                for c in supporting
            ],
            "confidence": confidence,
            "grounded": False,
            "refused": True,
            "general_note": "Insufficient supporting evidence in retrieved textbook sections.",
        }

    valid_ids = {c["chunk_id"] for c in supporting}
    raw_cited = llm_out.get("cited_chunk_ids") or []
    cited_ids = [cid for cid in raw_cited if cid in valid_ids]
    cited_chunks = [c for c in supporting if c["chunk_id"] in cited_ids] or supporting[:3]

    return {
        "question": question,
        "answer": str(llm_out.get("answer", "")).strip() or REFUSAL_MESSAGE,
        "sources": _format_sources(cited_chunks),
        "retrieved_chunks": [
            {"chunk_id": c["chunk_id"], "content": c["content"], "similarity": c["similarity"]}
            for c in supporting
        ],
        "confidence": confidence,
        "grounded": True,
        "refused": False,
        "general_note": None,
    }
