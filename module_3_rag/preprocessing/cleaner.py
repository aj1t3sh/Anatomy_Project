"""Text cleaning, deduplication, and section heading detection for anatomy knowledge ingestion."""

import hashlib
import re
from typing import Any, Dict, List, Tuple

_HEADING_RE = re.compile(r"^(?:#{1,3}\s+|Section\s+\d+[:.\s-]+|[A-Z][A-Za-z0-9\s/-]{3,60}:$)")


def clean_text(text: str) -> str:
    cleaned = (text or "").replace("\r\n", "\n").replace("\r", "\n")
    cleaned = re.sub(r"[ \t]+", " ", cleaned)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned.strip()


def split_into_sections(text: str, default_section: str = "General") -> List[Tuple[str, str]]:
    lines = clean_text(text).split("\n")
    sections: List[Tuple[str, str]] = []
    current_heading = default_section
    buffer: List[str] = []

    for line in lines:
        stripped = line.strip()
        if not stripped:
            continue
        if _HEADING_RE.match(stripped) and len(stripped) <= 80:
            if buffer:
                sections.append((current_heading, " ".join(buffer).strip()))
                buffer = []
            current_heading = re.sub(r"^#{1,3}\s+", "", stripped).rstrip(":").strip()
        else:
            buffer.append(stripped)

    if buffer:
        sections.append((current_heading, " ".join(buffer).strip()))
    return sections


def deduplicate_records(records: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    seen_hashes = set()
    unique: List[Dict[str, Any]] = []
    for rec in records:
        norm = clean_text(rec.get("text", "")).lower()
        if not norm:
            continue
        digest = hashlib.sha256(norm.encode("utf-8")).hexdigest()
        if digest not in seen_hashes:
            seen_hashes.add(digest)
            updated = dict(rec)
            updated["text"] = clean_text(rec["text"])
            unique.append(updated)
    return unique
