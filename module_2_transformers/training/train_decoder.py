"""Independent training script for the from-scratch Decoder-Only Causal Transformer."""

import json
from pathlib import Path
import random
import time
from typing import Dict, List

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from module_2_transformers.decoder.model import AnatomyDecoderLM
from module_2_transformers.evaluation.metrics import safe_perplexity, summarize_generation_metrics
from module_2_transformers.tokenizer.anatomy_tokenizer import AnatomyTokenizer, BOS_ID, EOS_ID, PAD_ID
from module_2_transformers.training.config import DecoderTrainConfig, select_device


def _set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _format_seq(context: str, followup: str) -> str:
    return f"context: {context} <sep> question: {followup}"


def _encode_lm_split(records: List[Dict], tokenizer: AnatomyTokenizer, max_len: int):
    inputs, targets = [], []
    for r in records:
        ids = tokenizer.encode(
            _format_seq(r["context"], r["followup"]),
            max_len=max_len + 1,
            add_bos=True,
            add_eos=True,
            pad_to_max=True,
        )
        inputs.append(ids[:-1])
        targets.append(ids[1:])
    return torch.tensor(inputs, dtype=torch.long), torch.tensor(targets, dtype=torch.long)


def _extract_question(decoded: str) -> str:
    if "question:" in decoded:
        return decoded.split("question:", 1)[1].strip()
    return decoded.strip()


def train_decoder(
    dataset_dir: str | Path = "datasets/processed",
    checkpoint_dir: str | Path = "module_2_transformers/checkpoints",
    config: DecoderTrainConfig | None = None,
    device_pref: str = "auto",
) -> Dict:
    cfg = config or DecoderTrainConfig()
    _set_seed(cfg.seed)
    device = select_device(device_pref)

    ds_dir = Path(dataset_dir)
    ckpt_dir = Path(checkpoint_dir) / "decoder"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    train_data = json.loads((ds_dir / "decoder_train.json").read_text(encoding="utf-8"))
    val_data = json.loads((ds_dir / "decoder_val.json").read_text(encoding="utf-8"))
    test_data = json.loads((ds_dir / "decoder_test.json").read_text(encoding="utf-8"))

    tokenizer = AnatomyTokenizer(min_freq=1, max_vocab_size=5000)
    tokenizer.fit([_format_seq(r["context"], r["followup"]) for r in train_data])
    tokenizer.save(ckpt_dir / "tokenizer.json")

    x_tr, y_tr = _encode_lm_split(train_data, tokenizer, cfg.max_len)
    x_va, y_va = _encode_lm_split(val_data, tokenizer, cfg.max_len)
    x_te, y_te = _encode_lm_split(test_data, tokenizer, cfg.max_len)

    train_loader = DataLoader(TensorDataset(x_tr, y_tr), batch_size=cfg.batch_size, shuffle=True)

    model = AnatomyDecoderLM(
        vocab_size=tokenizer.vocab_size,
        d_model=cfg.d_model,
        n_layers=cfg.n_layers,
        n_heads=cfg.n_heads,
        d_ff=cfg.d_ff,
        max_len=cfg.max_len,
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
        for bx, by in train_loader:
            bx, by = bx.to(device), by.to(device)
            optimizer.zero_grad()
            logits = model(bx)
            loss = criterion(logits.view(-1, logits.size(-1)), by.view(-1))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            running_loss += float(loss.item()) * bx.size(0)
        tr_loss = running_loss / len(train_data)

        model.eval()
        with torch.no_grad():
            v_logits = model(x_va.to(device))
            v_loss = float(criterion(v_logits.view(-1, v_logits.size(-1)), y_va.to(device).view(-1)).item())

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

    # Load best checkpoint and evaluate on test split
    ckpt = torch.load(ckpt_dir / "model.pt", map_location=device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    with torch.no_grad():
        t_logits = model(x_te.to(device))
        test_loss = float(criterion(t_logits.view(-1, t_logits.size(-1)), y_te.to(device).view(-1)).item())

    gen_pairs = []
    for rec in test_data[:12]:
        prompt_text = f"context: {rec['context']} <sep> question:"
        prompt_ids = tokenizer.encode(prompt_text, max_len=cfg.max_len - 18, add_bos=True)
        out_ids = model.generate(prompt_ids, max_new_tokens=22, temperature=0.0, eos_id=EOS_ID)
        pred_q = _extract_question(tokenizer.decode(out_ids))
        gen_pairs.append({"input": rec["context"], "prediction": pred_q, "reference": rec["followup"]})

    # Demonstrate different sampling configurations on a fixed prompt
    demo_prompt = "The student explained the function of the mitral valve."
    demo_ids = tokenizer.encode(f"context: {demo_prompt} <sep> question:", add_bos=True)
    sampling_configs = [
        {"name": "Greedy (temp=0.0)", "temperature": 0.0, "top_k": 1, "top_p": 1.0, "seed": 42},
        {"name": "Focused (temp=0.5, top_k=5, top_p=0.8)", "temperature": 0.5, "top_k": 5, "top_p": 0.8, "seed": 7},
        {"name": "Balanced (temp=0.9, top_k=15, top_p=0.92)", "temperature": 0.9, "top_k": 15, "top_p": 0.92, "seed": 19},
        {"name": "Creative (temp=1.3, top_k=40, top_p=0.98)", "temperature": 1.3, "top_k": 40, "top_p": 0.98, "seed": 99},
    ]
    sampling_comparison = []
    for sc in sampling_configs:
        out = model.generate(
            demo_ids,
            max_new_tokens=24,
            temperature=sc["temperature"],
            top_k=sc["top_k"],
            top_p=sc["top_p"],
            eos_id=EOS_ID,
            seed=sc["seed"],
        )
        sampling_comparison.append(
            {
                "config": sc["name"],
                "temperature": sc["temperature"],
                "top_k": sc["top_k"],
                "top_p": sc["top_p"],
                "output": _extract_question(tokenizer.decode(out)),
            }
        )

    evaluation = {
        "model_name": "AnatomyDecoderLM (Decoder-Only Causal Transformer)",
        "architecture": "Causal Masked Multi-Head Self-Attention + Learned PE + Pre-LN FFN + Tied LM Head",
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
        "sampling_comparison_prompt": demo_prompt,
        "sampling_comparison": sampling_comparison,
        "sample_predictions": gen_pairs[:5],
    }

    (ckpt_dir / "training_config.json").write_text(json.dumps(cfg.to_dict(), indent=2), encoding="utf-8")
    (ckpt_dir / "training_history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    (ckpt_dir / "evaluation_report.json").write_text(json.dumps(evaluation, indent=2), encoding="utf-8")
    return evaluation


if __name__ == "__main__":
    report = train_decoder()
    print(json.dumps(report, indent=2))
