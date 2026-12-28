"""Builds a multi-format anatomy reference corpus in datasets/raw/rag_corpus/ and seeds ChromaDB."""

import csv
import json
from pathlib import Path
from typing import Dict, List

from reportlab.lib.pagesizes import letter
from reportlab.pdfgen import canvas

from module_2_transformers.dataset.build_dataset import SYSTEM_KNOWLEDGE
from module_3_rag.chunking.chunker import chunk_records
from module_3_rag.embeddings.embedder import get_embedding_service
from module_3_rag.evaluation.evaluate_rag import evaluate_rag_pipeline
from module_3_rag.ingestion.loaders import load_document_by_extension
from module_3_rag.vector_store.chroma_store import get_vector_store


def _write_pdf(dest: Path, title: str, entries: List[Dict[str, str]], system_name: str) -> None:
    c = canvas.Canvas(str(dest), pagesize=letter)
    width, height = letter
    for page_idx, entry in enumerate(entries, start=1):
        y = height - 60
        c.setFont("Helvetica-Bold", 14)
        c.drawString(50, y, f"{title} — Section: {entry['structure'].title()}")
        y -= 28
        c.setFont("Helvetica-Oblique", 10)
        c.drawString(50, y, f"System: {system_name} | Alternate Name: {entry['alt']} | Page {page_idx}")
        y -= 26
        c.setFont("Helvetica", 11)
        paragraphs = [
            f"Primary Function: The {entry['structure']} ({entry['alt']}) {entry['function']}.",
            f"Anatomical Relations: It {entry['relation']}.",
            f"Clinical Correlation: {entry['clinical']}.",
            f"Viva Focus Question: {entry['followup']}",
        ]
        for para in paragraphs:
            words = para.split()
            line = ""
            for w in words:
                candidate = (line + " " + w).strip()
                if len(candidate) > 85:
                    c.drawString(50, y, line)
                    y -= 16
                    line = w
                else:
                    line = candidate
            if line:
                c.drawString(50, y, line)
                y -= 24
        c.showPage()
    c.save()


def create_corpus_files(corpus_dir: str | Path = "datasets/raw/rag_corpus") -> List[Dict]:
    out = Path(corpus_dir)
    out.mkdir(parents=True, exist_ok=True)
    docs = []

    # 1. PDF textbook sections (Cardiovascular Anatomy)
    cv_pdf = out / "cardiovascular_anatomy.pdf"
    _write_pdf(
        cv_pdf,
        "Cardiovascular Anatomy",
        SYSTEM_KNOWLEDGE["Cardiovascular System"],
        "Cardiovascular System",
    )
    docs.append(
        {
            "path": cv_pdf,
            "document": "Cardiovascular Anatomy",
            "source": "Curated Academic Textbook Notes (PDF)",
            "license": "CC BY 4.0",
        }
    )

    # 2. Structured plain-text textbook (Respiratory Anatomy)
    resp_lines = []
    for entry in SYSTEM_KNOWLEDGE["Respiratory System"]:
        resp_lines.append(f"## {entry['structure'].title()}")
        resp_lines.append(
            f"The {entry['structure']} ({entry['alt']}) is a core structure of the Respiratory System. "
            f"Function: It {entry['function']}. "
            f"Relations: It {entry['relation']}. "
            f"Clinical note: {entry['clinical']}."
        )
        resp_lines.append("")
    resp_txt = out / "respiratory_anatomy.txt"
    resp_txt.write_text("\n".join(resp_lines), encoding="utf-8")
    docs.append(
        {
            "path": resp_txt,
            "document": "Respiratory Anatomy",
            "source": "Curated Academic Textbook Notes (TXT)",
            "license": "CC BY 4.0",
        }
    )

    # 3. HTML web page (Nervous System Anatomy)
    html_parts = ["<html><head><title>Nervous System Anatomy</title></head><body><h1>Nervous System Anatomy</h1>"]
    for entry in SYSTEM_KNOWLEDGE["Nervous System"]:
        html_parts.append(f"<h2>{entry['structure'].title()}</h2>")
        html_parts.append(
            f"<p>The {entry['structure']} ({entry['alt']}) {entry['function']}. "
            f"Anatomically, it {entry['relation']}. "
            f"Clinically, {entry['clinical']}.</p>"
        )
    html_parts.append("</body></html>")
    ns_html = out / "nervous_system_anatomy.html"
    ns_html.write_text("\n".join(html_parts), encoding="utf-8")
    docs.append(
        {
            "path": ns_html,
            "document": "Nervous System Anatomy",
            "source": "Curated Open Web Anatomy Reference (HTML)",
            "license": "CC BY 4.0",
        }
    )

    # 4. JSON records (Musculoskeletal Anatomy)
    msk_records = []
    for idx, entry in enumerate(SYSTEM_KNOWLEDGE["Musculoskeletal System"], start=1):
        msk_records.append(
            {
                "document": "Musculoskeletal Anatomy",
                "section": entry["structure"].title(),
                "page": idx,
                "source": "Curated Structured Anatomy JSON",
                "license": "CC BY 4.0",
                "content": (
                    f"The {entry['structure']} ({entry['alt']}) {entry['function']}. "
                    f"Anatomical relations: {entry['relation']}. "
                    f"Clinical correlation: {entry['clinical']}."
                ),
            }
        )
    msk_json = out / "musculoskeletal_anatomy.json"
    msk_json.write_text(json.dumps(msk_records, indent=2), encoding="utf-8")
    docs.append(
        {
            "path": msk_json,
            "document": "Musculoskeletal Anatomy",
            "source": "Curated Structured Anatomy JSON",
            "license": "CC BY 4.0",
        }
    )

    # 5. Practical manual markdown (Digestive and Renal Anatomy)
    dr_lines = []
    for sys_name in ["Digestive System", "Renal System"]:
        for entry in SYSTEM_KNOWLEDGE[sys_name]:
            dr_lines.append(f"## {entry['structure'].title()} ({sys_name})")
            dr_lines.append(
                f"The {entry['structure']} ({entry['alt']}) {entry['function']}. "
                f"It {entry['relation']}. "
                f"Clinically, {entry['clinical']}."
            )
            dr_lines.append("")
    dr_md = out / "digestive_renal_anatomy.md"
    dr_md.write_text("\n".join(dr_lines), encoding="utf-8")
    docs.append(
        {
            "path": dr_md,
            "document": "Digestive and Renal Anatomy",
            "source": "Curated Practical Manual Pages (Markdown)",
            "license": "CC BY 4.0",
        }
    )

    # 6. Anatomy Glossary CSV
    glossary_csv = out / "anatomy_glossary.csv"
    with glossary_csv.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=["term", "section", "definition", "clinical_note"])
        writer.writeheader()
        for sys_name, entries in SYSTEM_KNOWLEDGE.items():
            for entry in entries[:4]:
                writer.writerow(
                    {
                        "term": entry["structure"].title(),
                        "section": sys_name,
                        "definition": f"{entry['alt'].capitalize()} that {entry['function']}",
                        "clinical_note": entry["clinical"],
                    }
                )
    docs.append(
        {
            "path": glossary_csv,
            "document": "Anatomy Glossary Table",
            "source": "Curated Anatomy Glossary (CSV)",
            "license": "CC BY 4.0",
        }
    )

    # 7. Lecture transcript
    transcript_txt = out / "cardiac_lecture_transcript.txt"
    transcript_txt.write_text(
        "Section 1: Heart Valves Review\n"
        "[00:00:30] Welcome to today's cardiovascular viva review. Remember the mitral valve guards the left atrioventricular orifice "
        "and prevents backflow from the left ventricle into the left atrium during ventricular systole.\n"
        "[00:01:45] The tricuspid valve performs the analogous role on the right side between the right atrium and right ventricle.\n\n"
        "Section 2: Conduction System\n"
        "[00:03:00] Electrical excitation begins at the sinoatrial node in the upper posterior right atrium, then pauses briefly "
        "at the atrioventricular node inside the triangle of Koch so atrial contraction completes before ventricular ejection.\n",
        encoding="utf-8",
    )
    docs.append(
        {
            "path": transcript_txt,
            "document": "Cardiovascular Anatomy Lecture Transcript",
            "source": "Curated Viva Review Lecture Transcript",
            "license": "CC BY 4.0",
        }
    )
    return docs


def index_and_evaluate():
    docs = create_corpus_files()
    embedder = get_embedding_service()
    store = get_vector_store()

    total_chunks = 0
    for idx, meta in enumerate(docs, start=1):
        path: Path = meta["path"]
        records = load_document_by_extension(
            filename=path.name,
            data=path.read_bytes(),
            document=meta["document"],
            source=meta["source"],
            license_info=meta["license"],
        )
        doc_id = f"seed_doc_{idx:02d}"
        chunks = chunk_records(records, document_id=doc_id, chunk_size=600, chunk_overlap=100)
        embeddings = embedder.embed_texts([c["content"] for c in chunks])
        total_chunks += store.upsert_chunks(chunks, embeddings)
        print(f"Indexed {len(chunks)} chunks from {path.name}")

    print(f"Total chunks indexed in ChromaDB: {store.count()}")
    report = evaluate_rag_pipeline(embedder=embedder, vector_store=store, top_k=5, similarity_threshold=0.35)
    print("RAG Evaluation Metrics:", json.dumps(report["metrics"], indent=2))
    return report


if __name__ == "__main__":
    index_and_evaluate()
