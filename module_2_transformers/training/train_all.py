"""Orchestrates dataset building, training of all 3 custom transformers, and comparison report generation."""

import json
from pathlib import Path

from module_2_transformers.dataset.build_dataset import build_datasets
from module_2_transformers.training.train_decoder import train_decoder
from module_2_transformers.training.train_encoder import train_encoder
from module_2_transformers.training.train_encoder_decoder import train_encoder_decoder


def run_all():
    print("1/4 Building curated anatomy datasets...")
    ds_stats = build_datasets(".")
    print(json.dumps(ds_stats, indent=2))

    print("\n2/4 Training Encoder-Only Anatomy Classifier...")
    enc_eval = train_encoder()
    print(
        f"Encoder done in {enc_eval['training_duration_seconds']}s | "
        f"system_acc={enc_eval['test_metrics']['body_system']['accuracy']} | "
        f"diff_acc={enc_eval['test_metrics']['difficulty']['accuracy']}"
    )

    print("\n3/4 Training Decoder-Only Clinical Follow-up Generator...")
    dec_eval = train_decoder()
    print(
        f"Decoder done in {dec_eval['training_duration_seconds']}s | "
        f"test_loss={dec_eval['test_metrics']['test_loss']} | "
        f"ppl={dec_eval['test_metrics']['test_perplexity']} | "
        f"token_f1={dec_eval['test_metrics']['avg_token_f1']}"
    )

    print("\n4/4 Training Encoder-Decoder Revision Note Summarizer...")
    s2s_eval = train_encoder_decoder()
    print(
        f"Seq2Seq done in {s2s_eval['training_duration_seconds']}s | "
        f"test_loss={s2s_eval['test_metrics']['test_loss']} | "
        f"ppl={s2s_eval['test_metrics']['test_perplexity']} | "
        f"rouge_l={s2s_eval['test_metrics']['avg_rouge_l']}"
    )

    comparison = {
        "dataset_summary": ds_stats,
        "configuration_justification": (
            "Compact Pre-LN transformer dimensions (d_model=96–128, n_layers=2–3, n_heads=4, dropout=0.12–0.15, "
            "tied embeddings for LM/Seq2Seq) prevent severe overfitting on the 60-structure academic anatomy corpus "
            "while remaining fast to train on CPU/Apple Silicon MPS."
        ),
        "limitations": (
            "Trained from scratch exclusively on the locally curated 60-structure anatomy dataset (no pretrained weights). "
            "Generalization to unseen anatomical structures outside the vocabulary requires expanding the corpus "
            "(e.g., OpenStax Anatomy & Physiology 2e / MedMCQA anatomy subset) and retraining."
        ),
        "models": {
            "encoder": enc_eval,
            "decoder": dec_eval,
            "encoder_decoder": s2s_eval,
        },
    }
    out_path = Path("module_2_transformers/checkpoints/comparison_report.json")
    out_path.write_text(json.dumps(comparison, indent=2), encoding="utf-8")
    print(f"\nSaved full comparison report to {out_path}")


if __name__ == "__main__":
    run_all()
