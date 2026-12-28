"""Independent training script for the from-scratch Encoder-Decoder Revision Note Transformer."""

import json
from pathlib import Path
import random
import time
from typing import Dict, List

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from module_2_transformers.encoder_decoder.model import AnatomySeq2SeqTransformer
from module_2_transformers.evaluation.metrics import safe_perplexity, summarize_generation_metrics
from module_2_transformers.tokenizer.anatomy_tokenizer import AnatomyTokenizer, BOS_ID, EOS_ID, PAD_ID
from module_2_transformers.training.config import Seq2SeqTrainConfig, select_device


def _set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _encode_pairs(records: List[Dict], tokenizer: AnatomyTokenizer, max_src: int, max_tgt: int):
    srcs, tgt_in, tgt_out = [], [], []
    for r in records:
        s = tokenizer.encode(r["passage"], max_len=max_src, add_eos=True, pad_to_max=True)
        t = tokenizer.encode(r["revision_note"], max_len=max_tgt + 1, add_bos=True, add_eos=True, pad_to_max=True)
        srcs.append(s)
        tgt_in.append(t[:-1])
        tgt_out.append(t[1:])
    return (
        torch.tensor(srcs, dtype=torch.long),
        torch.tensor(tgt_in, dtype=torch.long),
        torch.tensor(tgt_out, dtype=torch.long),
    )


def train_encoder_decoder(
    dataset_dir: str | Path = "datasets/processed",
    checkpoint_dir: str | Path = "module_2_transformers/checkpoints",
    config: Seq2SeqTrainConfig | None = None,
    device_pref: str = "auto",
) -> Dict:
    cfg = config or Seq2SeqTrainConfig()
    _set_seed(cfg.seed)
    device = select_device(device_pref)

    ds_dir = Path(dataset_dir)
    ckpt_dir = Path(checkpoint_dir) / "encoder_decoder"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    train_data = json.loads((ds_dir / "seq2seq_train.json").read_text(encoding="utf-8"))
    val_data = json.loads((ds_dir / "seq2seq_val.json").read_text(encoding="utf-8"))
    test_data = json.loads((ds_dir / "seq2seq_test.json").read_text(encoding="utf-8"))

    tokenizer = AnatomyTokenizer(min_freq=1, max_vocab_size=5000)
    tokenizer.fit([r["passage"] for r in train_data] + [r["revision_note"] for r in train_data])
    tokenizer.save(ckpt_dir / "tokenizer.json")

    src_tr, ti_tr, to_tr = _encode_pairs(train_data, tokenizer, cfg.max_src_len, cfg.max_tgt_len)
    src_va, ti_va, to_va = _encode_pairs(val_data, tokenizer, cfg.max_src_len, cfg.max_tgt_len)
    src_te, ti_te, to_te = _encode_pairs(test_data, tokenizer, cfg.max_src_len, cfg.max_tgt_len)

    train_loader = DataLoader(TensorDataset(src_tr, ti_tr, to_tr), batch_size=cfg.batch_size, shuffle=True)

    max_len = max(cfg.max_src_len, cfg.max_tgt_len) + 4
    model = AnatomySeq2SeqTransformer(
        vocab_size=tokenizer.vocab_size,
        d_model=cfg.d_model,
        n_layers=cfg.n_layers,
        n_heads=cfg.n_heads,
        d_ff=cfg.d_ff,
        max_len=max_len,
        dropout=cfg.dropout,
        pad_id=PAD_ID,
    ).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.learning_rate, weight_decay=cfg.weight_decay)
    criterion = nn.CrossEntropyLoss(ignore_index=PAD_ID)

    history = {"train_loss": [], "val_loss": [], "val_perplexity": []}
    best_val_loss = float("inf")
    start_time = time.time()

    for epoch in range(1, cfg.epochs + 1):
        model.train()
        running_loss = 0.0
        for bsrc, bti, bto in train_loader:
            bsrc, bti, bto = bsrc.to(device), bti.to(device), bto.to(device)
            optimizer.zero_grad()
            logits = model(bsrc, bti)
            loss = criterion(logits.view(-1, logits.size(-1)), bto.view(-1))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            running_loss += float(loss.item()) * bsrc.size(0)
        tr_loss = running_loss / len(train_data)

        model.eval()
        with torch.no_grad():
            v_logits = model(src_va.to(device), ti_va.to(device))
            v_loss = float(criterion(v_logits.view(-1, v_logits.size(-1)), to_va.to(device).view(-1)).item())

        history["train_loss"].append(round(tr_loss, 4))
        history["val_loss"].append(round(v_loss, 4))
        history["val_perplexity"].append(safe_perplexity(v_loss))

        if v_loss < best_val_loss:
            best_val_loss = v_loss
            torch.save(
                {"model_state_dict": model.state_dict(), "model_config": model.config},
                ckpt_dir / "model.pt",
            )

    duration = round(time.time() - start_time, 2)

    ckpt = torch.load(ckpt_dir / "model.pt", map_location=device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    with torch.no_grad():
        t_logits = model(src_te.to(device), ti_te.to(device))
        test_loss = float(criterion(t_logits.view(-1, t_logits.size(-1)), to_te.to(device).view(-1)).item())

    gen_pairs = []
    for rec in test_data[:12]:
        src_ids = tokenizer.encode(rec["passage"], max_len=cfg.max_src_len, add_eos=True)
        out_ids = model.summarize(src_ids, bos_id=BOS_ID, eos_id=EOS_ID, max_new_tokens=36)
        pred = tokenizer.decode(out_ids)
        gen_pairs.append({"input": rec["passage"], "prediction": pred, "reference": rec["revision_note"]})

    evaluation = {
        "model_name": "AnatomySeq2SeqTransformer (Encoder-Decoder Transformer)",
        "architecture": "Bidirectional Encoder + Causal Decoder + Cross-Attention + Sinusoidal PE + Tied Output Projection",
        "device": str(device),
        "parameters": model.count_parameters(),
        "vocab_size": tokenizer.vocab_size,
        "training_duration_seconds": duration,
        "final_train_loss": history["train_loss"][-1],
        "best_val_loss": round(best_val_loss, 4),
        "test_metrics": {
            "test_loss": round(test_loss, 4),
            "test_perplexity": safe_perplexity(test_loss),
            **summarize_generation_metrics(gen_pairs),
        },
        "sample_predictions": gen_pairs[:5],
    }

    (ckpt_dir / "training_config.json").write_text(json.dumps(cfg.to_dict(), indent=2), encoding="utf-8")
    (ckpt_dir / "training_history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    (ckpt_dir / "evaluation_report.json").write_text(json.dumps(evaluation, indent=2), encoding="utf-8")
    return evaluation


if __name__ == "__main__":
    report = train_encoder_decoder()
    print(json.dumps(report, indent=2))
