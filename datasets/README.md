# Anatomy Datasets Documentation

## 1. Provenance & Licensing

This repository includes a **locally curated, original educational anatomy corpus** stored under `datasets/raw/` and `datasets/processed/`.

- **Authoring & Provenance:** Compiled specifically for the *Anatomy – AI Viva Examiner* academic project using standard **Terminologia Anatomica** nomenclature and core undergraduate human anatomy concepts consistent with open-access medical education references (e.g., *OpenStax Anatomy & Physiology 2e*, CC BY 4.0 — concepts referenced without verbatim copying).
- **License:** Original compiled dataset files in this repository are released for educational and research use under **CC BY 4.0**.
- **No Fabricated Provenance:** We explicitly state that this dataset is **curated locally** (60 core anatomical structures across 6 major organ systems) rather than downloaded from a large proprietary benchmark like USMLE/MedQA.

## 2. Dataset Splits & Sizes

Generated deterministically via:

```bash
python -m module_2_transformers.dataset.build_dataset
```

- **Body Systems (6 classes):** Cardiovascular System, Respiratory System, Nervous System, Musculoskeletal System, Digestive System, Renal System.
- **Difficulty Levels (3 classes):** Basic, Intermediate, Advanced.
- **Task Datasets:**
  1. `encoder_*.json`: 360 deduplicated anatomy viva questions (252 train / 54 val / 54 test).
  2. `decoder_*.json`: 240 context → clinical-correlation follow-up question pairs (168 train / 36 val / 36 test).
  3. `seq2seq_*.json`: 180 anatomy passage → concise revision note pairs (126 train / 27 val / 27 test).

Exact generated counts are recorded in `datasets/processed/dataset_stats.json`.

## 3. Preprocessing & Leakage Prevention

1. Whitespace normalization and typographic standardization.
2. Exact deduplication on primary input text (`question`, `context`, or `passage`).
3. Stratified 70% / 15% / 15% split grouped by `body_system`.
4. Automated assertions verify **zero exact overlap** between training and test splits.
5. Domain abbreviation expansion inside `AnatomyTokenizer` (`av` → `atrioventricular`, `sa` → `sinoatrial`, `cns` → `central nervous system`, etc.).

## 4. Limitations & Expansion Path

Because this academic corpus covers 60 core anatomical structures, the custom transformers trained from scratch in Module 2 demonstrate genuine learning on in-domain anatomy vocabulary and structures, **not** open-ended medical board-level generalization.

To scale up accuracy and generative fluency:
1. Download **OpenStax Anatomy & Physiology 2e** (CC BY 4.0) chapters and extract QA/summary pairs.
2. Incorporate **MedMCQA** anatomy subset (`subject_name == "Anatomy"`, Apache/MIT/academic license — verify current card before distribution).
3. Re-run `train_all.py` with increased `d_model`, `n_layers`, and vocabulary size on GPU or Apple Silicon MPS.

## 5. Module 3 RAG Knowledge Base Sources

Module 3 uses curated educational textbook-style reference documents stored in `datasets/raw/rag_corpus/` spanning Cardiovascular, Respiratory, Nervous, Musculoskeletal, Digestive, and Renal anatomy plus a glossary CSV and sample lecture transcript. Every document carries explicit `document`, `source`, `license`, `section`, and `page` metadata.
