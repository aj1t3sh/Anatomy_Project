"""Configurable section-aware overlapping chunker attaching persistent citation metadata."""

from typing import Any, Dict, List
from module_3_rag.preprocessing.cleaner import deduplicate_records, split_into_sections


def chunk_records(
    raw_records: List[Dict[str, Any]],
    document_id: str,
    chunk_size: int = 600,
    chunk_overlap: int = 100,
) -> List[Dict[str, Any]]:
    if chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be smaller than chunk_size")

    records = deduplicate_records(raw_records)
    chunks: List[Dict[str, Any]] = []
    counter = 1

    for rec in records:
        sections = split_into_sections(rec["text"], default_section=rec.get("section", "General"))
        for heading, body in sections:
            if not body:
                continue
            start = 0
            length = len(body)
            while start < length:
                end = min(start + chunk_size, length)
                # Prefer breaking at a sentence or word boundary when not at the end
                if end < length:
                    sentence_break = body.rfind(". ", start + chunk_size // 2, end)
                    if sentence_break != -1:
                        end = sentence_break + 1
                    else:
                        space_break = body.rfind(" ", start + chunk_size // 2, end)
                        if space_break != -1:
                            end = space_break
                piece = body[start:end].strip()
                if len(piece) >= 20:
                    chunk_id = f"{document_id}_chunk_{counter:04d}"
                    chunks.append(
                        {
                            "chunk_id": chunk_id,
                            "content": piece,
                            "metadata": {
                                "document_id": document_id,
                                "document": str(rec.get("document", "Unknown Document")),
                                "source": str(rec.get("source", "Unknown Source")),
                                "license": str(rec.get("license", "Educational Reference")),
                                "section": str(heading),
                                "page": int(rec["page"]) if rec.get("page") is not None else -1,
                                "doc_type": str(rec.get("doc_type", "text")),
                                "chunk_id": chunk_id,
                            },
                        }
                    )
                    counter += 1
                if end >= length:
                    break
                start = max(end - chunk_overlap, start + 1)
    return chunks
