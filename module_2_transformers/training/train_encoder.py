"""Independent training script for the from-scratch Encoder-Only Anatomy Classifier."""

import json
from pathlib import Path
import random
import time
from typing import Dict, List

import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from module_2_transformers.encoder.model import AnatomyEncoderClassifier
from module_2_transformers.tokenizer.anatomy_tokenizer import AnatomyTokenizer
from module_2_transformers.training.config import EncoderTrainConfig, select_device


def _set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _encode_split(records: List[Dict], tokenizer: AnatomyTokenizer, sys_map: Dict, diff_map: Dict, max_len: int):
    x = [tokenizer.encode(r["question"], max_len=max_len, pad_to_max=True) for r in records]
    y_sys = [sys_map[r["body_system"]] for r in records]
    y_diff = [diff_map[r["difficulty"]] for r in records]
    return (
        torch.tensor(x, dtype=torch.long),
        torch.tensor(y_sys, dtype=torch.long),
        torch.tensor(y_diff, dtype=torch.long),
    )


def train_encoder(
    dataset_dir: str | Path = "datasets/processed",
    checkpoint_dir: str | Path = "module_2_transformers/checkpoints",
    config: EncoderTrainConfig | None = None,
    device_pref: str = "auto",
) -> Dict:
    cfg = config or EncoderTrainConfig()
    _set_seed(cfg.seed)
    device = select_device(device_pref)

    ds_dir = Path(dataset_dir)
    ckpt_dir = Path(checkpoint_dir) / "encoder"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    train_data = json.loads((ds_dir / "encoder_train.json").read_text(encoding="utf-8"))
    val_data = json.loads((ds_dir / "encoder_val.json").read_text(encoding="utf-8"))
    test_data = json.loads((ds_dir / "encoder_test.json").read_text(encoding="utf-8"))
    label_maps = json.loads((ds_dir / "label_maps.json").read_text(encoding="utf-8"))

    systems = label_maps["body_systems"]
    difficulties = label_maps["difficulties"]
    sys_to_id = {s: i for i, s in enumerate(systems)}
    diff_to_id = {d: i for i, d in enumerate(difficulties)}

    tokenizer = AnatomyTokenizer(min_freq=1, max_vocab_size=4000)
    tokenizer.fit([r["question"] for r in train_data])
    tokenizer.save(ckpt_dir / "tokenizer.json")

    x_tr, ys_tr, yd_tr = _encode_split(train_data, tokenizer, sys_to_id, diff_to_id, cfg.max_len)
    x_va, ys_va, yd_va = _encode_split(val_data, tokenizer, sys_to_id, diff_to_id, cfg.max_len)
    x_te, ys_te, yd_te = _encode_split(test_data, tokenizer, sys_to_id, diff_to_id, cfg.max_len)

    train_loader = DataLoader(TensorDataset(x_tr, ys_tr, yd_tr), batch_size=cfg.batch_size, shuffle=True)

    model = AnatomyEncoderClassifier(
        vocab_size=tokenizer.vocab_size,
        num_systems=len(systems),
        num_difficulties=len(difficulties),
        d_model=cfg.d_model,
        n_layers=cfg.n_layers,
        n_heads=cfg.n_heads,
        d_ff=cfg.d_ff,
        max_len=cfg.max_len,
        dropout=cfg.dropout,
    ).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.learning_rate, weight_decay=cfg.weight_decay)
    criterion = nn.CrossEntropyLoss()

    history = {"train_loss": [], "val_loss": [], "val_system_acc": [], "val_difficulty_acc": []}
    best_val_loss = float("inf")
    start_time = time.time()

    for epoch in range(1, cfg.epochs + 1):
        model.train()
        running_loss = 0.0
        for bx, by_s, by_d in train_loader:
            bx, by_s, by_d = bx.to(device), by_s.to(device), by_d.to(device)
            optimizer.zero_grad()
            logits_s, logits_d = model(bx)
            loss = criterion(logits_s, by_s) + criterion(logits_d, by_d)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            running_loss += float(loss.item()) * bx.size(0)
        train_loss = running_loss / len(train_data)

        model.eval()
        with torch.no_grad():
            ls, ld = model(x_va.to(device))
            v_loss = float((criterion(ls, ys_va.to(device)) + criterion(ld, yd_va.to(device))).item())
            ps = ls.argmax(dim=-1).cpu().numpy()
            pd = ld.argmax(dim=-1).cpu().numpy()
            sys_acc = float(accuracy_score(ys_va.numpy(), ps))
            diff_acc = float(accuracy_score(yd_va.numpy(), pd))

        history["train_loss"].append(round(train_loss, 4))
        history["val_loss"].append(round(v_loss, 4))
        history["val_system_acc"].append(round(sys_acc, 4))
        history["val_difficulty_acc"].append(round(diff_acc, 4))

        if v_loss < best_val_loss:
            best_val_loss = v_loss
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "model_config": model.config,
                    "label_maps": label_maps,
                },
                ckpt_dir / "model.pt",
            )

    duration = round(time.time() - start_time, 2)

    # Evaluate best checkpoint on held-out test split
    ckpt = torch.load(ckpt_dir / "model.pt", map_location=device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    with torch.no_grad():
        ls, ld = model(x_te.to(device))
        sys_preds = ls.argmax(dim=-1).cpu().numpy()
        diff_preds = ld.argmax(dim=-1).cpu().numpy()

    s_prec, s_rec, s_f1, _ = precision_recall_fscore_support(
        ys_te.numpy(), sys_preds, average="macro", zero_division=0
    )
    d_prec, d_rec, d_f1, _ = precision_recall_fscore_support(
        yd_te.numpy(), diff_preds, average="macro", zero_division=0
    )
    cm = confusion_matrix(ys_te.numpy(), sys_preds, labels=list(range(len(systems)))).tolist()

    samples = []
    for i in range(min(5, len(test_data))):
        samples.append(
            {
                "input": test_data[i]["question"],
                "expected_body_system": test_data[i]["body_system"],
                "predicted_body_system": systems[int(sys_preds[i])],
                "expected_difficulty": test_data[i]["difficulty"],
                "predicted_difficulty": difficulties[int(diff_preds[i])],
            }
        )

    evaluation = {
        "model_name": "AnatomyEncoderClassifier (Encoder-Only Transformer)",
        "architecture": "Multi-Head Self-Attention + Sinusoidal PE + Pre-LN FFN + Dual Classification Heads",
        "device": str(device),
        "parameters": model.count_parameters(),
        "vocab_size": tokenizer.vocab_size,
        "training_duration_seconds": duration,
        "final_train_loss": history["train_loss"][-1],
        "best_val_loss": round(best_val_loss, 4),
        "test_metrics": {
            "body_system": {
                "accuracy": round(float(accuracy_score(ys_te.numpy(), sys_preds)), 4),
                "precision": round(float(s_prec), 4),
                "recall": round(float(s_rec), 4),
                "f1": round(float(s_f1), 4),
                "confusion_matrix": cm,
                "labels": systems,
            },
            "difficulty": {
                "accuracy": round(float(accuracy_score(yd_te.numpy(), diff_preds)), 4),
                "precision": round(float(d_prec), 4),
                "recall": round(float(d_rec), 4),
                "f1": round(float(d_f1), 4),
            },
        },
        "sample_predictions": samples,
    }

    (ckpt_dir / "training_config.json").write_text(json.dumps(cfg.to_dict(), indent=2), encoding="utf-8")
    (ckpt_dir / "training_history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    (ckpt_dir / "evaluation_report.json").write_text(json.dumps(evaluation, indent=2), encoding="utf-8")
    return evaluation


if __name__ == "__main__":
    report = train_encoder()
    print(json.dumps(report, indent=2))
