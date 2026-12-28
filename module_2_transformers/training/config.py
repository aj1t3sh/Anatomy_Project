"""Configurable training settings and automatic hardware device detection."""

from dataclasses import asdict, dataclass
from typing import Dict
import torch


def select_device(preferred: str = "auto") -> torch.device:
    pref = (preferred or "auto").lower()
    if pref == "cpu":
        return torch.device("cpu")
    if pref == "cuda" and torch.cuda.is_available():
        return torch.device("cuda")
    if pref == "mps" and torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


@dataclass
class EncoderTrainConfig:
    d_model: int = 96
    n_layers: int = 2
    n_heads: int = 4
    d_ff: int = 192
    max_len: int = 48
    dropout: float = 0.15
    learning_rate: float = 3e-3
    batch_size: int = 16
    epochs: int = 35
    weight_decay: float = 1e-2
    optimizer: str = "AdamW"
    loss_function: str = "CrossEntropyLoss (sum of body_system + difficulty)"
    seed: int = 42

    def to_dict(self) -> Dict:
        return asdict(self)


@dataclass
class DecoderTrainConfig:
    d_model: int = 128
    n_layers: int = 3
    n_heads: int = 4
    d_ff: int = 256
    max_len: int = 64
    dropout: float = 0.12
    learning_rate: float = 2.5e-3
    batch_size: int = 16
    epochs: int = 55
    weight_decay: float = 1e-2
    optimizer: str = "AdamW"
    loss_function: str = "Causal CrossEntropyLoss (next-token prediction)"
    seed: int = 42

    def to_dict(self) -> Dict:
        return asdict(self)


@dataclass
class Seq2SeqTrainConfig:
    d_model: int = 128
    n_layers: int = 2
    n_heads: int = 4
    d_ff: int = 256
    max_src_len: int = 80
    max_tgt_len: int = 48
    dropout: float = 0.12
    learning_rate: float = 2.5e-3
    batch_size: int = 16
    epochs: int = 60
    weight_decay: float = 1e-2
    optimizer: str = "AdamW"
    loss_function: str = "Seq2Seq CrossEntropyLoss (teacher-forced revision notes)"
    seed: int = 42

    def to_dict(self) -> Dict:
        return asdict(self)
