"""Independent multi-format document loaders preserving document, source, license, section, and page metadata."""

import csv
import io
import json
from pathlib import Path
from typing import Any, Dict, List

from bs4 import BeautifulSoup
from pypdf import PdfReader


def _record(
    text: str,
    document: str,
    source: str,
    license_info: str,
    section: str = "General",
    page: int | None = None,
    doc_type: str = "text",
) -> Dict[str, Any]:
    return {
        "text": text.strip(),
        "document": document,
        "source": source,
        "license": license_info,
        "section": section,
        "page": page,
        "doc_type": doc_type,
    }


def load_pdf_bytes(data: bytes, document: str, source: str, license_info: str) -> List[Dict[str, Any]]:
    reader = PdfReader(io.BytesIO(data))
    records: List[Dict[str, Any]] = []
    for idx, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""
        if text.strip():
            records.append(
                _record(
                    text=text,
                    document=document,
                    source=source,
                    license_info=license_info,
                    section=f"Page {idx}",
                    page=idx,
                    doc_type="pdf",
                )
            )
    return records


def load_text_bytes(
    data: bytes,
    document: str,
    source: str,
    license_info: str,
    doc_type: str = "text",
) -> List[Dict[str, Any]]:
    content = data.decode("utf-8", errors="ignore")
    if not content.strip():
        return []
    return [
        _record(
            text=content,
            document=document,
            source=source,
            license_info=license_info,
            section="Full Document",
            page=None,
            doc_type=doc_type,
        )
    ]


def load_csv_glossary_bytes(data: bytes, document: str, source: str, license_info: str) -> List[Dict[str, Any]]:
    content = data.decode("utf-8", errors="ignore")
    reader = csv.DictReader(io.StringIO(content))
    records: List[Dict[str, Any]] = []
    for row_idx, row in enumerate(reader, start=1):
        term = (row.get("term") or row.get("structure") or "").strip()
        definition = (row.get("definition") or row.get("description") or "").strip()
        section = (row.get("section") or row.get("system") or "Anatomy Glossary").strip()
        clinical = (row.get("clinical_note") or "").strip()
        if not term and not definition:
            continue
        text = f"Term: {term}. Definition: {definition}."
        if clinical:
            text += f" Clinical Note: {clinical}."
        records.append(
            _record(
                text=text,
                document=document,
                source=source,
                license_info=license_info,
                section=section,
                page=row_idx,
                doc_type="glossary_csv",
            )
        )
    return records


def load_json_records_bytes(data: bytes, document: str, source: str, license_info: str) -> List[Dict[str, Any]]:
    payload = json.loads(data.decode("utf-8"))
    items = payload if isinstance(payload, list) else payload.get("records", [payload])
    records: List[Dict[str, Any]] = []
    for idx, item in enumerate(items, start=1):
        if not isinstance(item, dict):
            continue
        text = str(item.get("content") or item.get("text") or "").strip()
        if not text:
            continue
        section = str(item.get("section") or "JSON Record").strip()
        page_val = item.get("page")
        page = int(page_val) if isinstance(page_val, (int, float)) else None
        records.append(
            _record(
                text=text,
                document=str(item.get("document") or document),
                source=str(item.get("source") or source),
                license_info=str(item.get("license") or license_info),
                section=section,
                page=page,
                doc_type="json",
            )
        )
    return records


def load_html_bytes(data: bytes, document: str, source: str, license_info: str) -> List[Dict[str, Any]]:
    html = data.decode("utf-8", errors="ignore")
    soup = BeautifulSoup(html, "lxml")
    for tag in soup(["script", "style", "nav", "footer", "header"]):
        tag.decompose()
    records: List[Dict[str, Any]] = []
    current_section = soup.title.string.strip() if soup.title and soup.title.string else "Web Page"
    buffer: List[str] = []

    for elem in soup.find_all(["h1", "h2", "h3", "p", "li"]):
        txt = elem.get_text(" ", strip=True)
        if not txt:
            continue
        if elem.name in {"h1", "h2", "h3"}:
            if buffer:
                records.append(
                    _record(
                        text="\n".join(buffer),
                        document=document,
                        source=source,
                        license_info=license_info,
                        section=current_section,
                        page=None,
                        doc_type="html",
                    )
                )
                buffer = []
            current_section = txt
        else:
            buffer.append(txt)

    if buffer:
        records.append(
            _record(
                text="\n".join(buffer),
                document=document,
                source=source,
                license_info=license_info,
                section=current_section,
                page=None,
                doc_type="html",
            )
        )
    return records


def load_document_by_extension(
    filename: str,
    data: bytes,
    document: str,
    source: str,
    license_info: str,
) -> List[Dict[str, Any]]:
    ext = Path(filename).suffix.lower()
    if ext == ".pdf":
        return load_pdf_bytes(data, document, source, license_info)
    if ext == ".csv":
        return load_csv_glossary_bytes(data, document, source, license_info)
    if ext == ".json":
        return load_json_records_bytes(data, document, source, license_info)
    if ext in {".html", ".htm"}:
        return load_html_bytes(data, document, source, license_info)
    if ext in {".txt", ".md"}:
        doc_type = "transcript" if "transcript" in filename.lower() else "text"
        return load_text_bytes(data, document, source, license_info, doc_type=doc_type)
    raise ValueError(f"Unsupported RAG document extension '{ext}'. Allowed: .pdf, .csv, .json, .html, .txt, .md")
