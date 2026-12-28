"""From-scratch Decoder-Only Causal Transformer for Clinical Follow-up Question Generation."""

import math
from typing import List, Optional
import torch
import torch.nn as nn
import torch.nn.functional as F


class CausalMultiHeadAttention(nn.Module):
    def __init__(self, d_model: int, n_heads: int, max_len: int, dropout: float = 0.1):
        super().__init__()
        assert d_model % n_heads == 0, "d_model must be divisible by n_heads"
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads

        self.qkv_proj = nn.Linear(d_model, 3 * d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        self.attn_dropout = nn.Dropout(dropout)
        causal = torch.triu(torch.ones(max_len, max_len, dtype=torch.bool), diagonal=1)
        self.register_buffer("causal_mask", causal)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bsz, seq_len, _ = x.shape
        qkv = self.qkv_proj(x).view(bsz, seq_len, 3, self.n_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        mask = self.causal_mask[:seq_len, :seq_len].unsqueeze(0).unsqueeze(0)
        scores = scores.masked_fill(mask, float("-inf"))

        attn = self.attn_dropout(F.softmax(scores, dim=-1))
        context = torch.matmul(attn, v).transpose(1, 2).contiguous().view(bsz, seq_len, self.d_model)
        return self.out_proj(context)


class DecoderBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, d_ff: int, max_len: int, dropout: float = 0.1):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.attn = CausalMultiHeadAttention(d_model, n_heads, max_len, dropout)
        self.dropout1 = nn.Dropout(dropout)

        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
        )
        self.dropout2 = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.dropout1(self.attn(self.norm1(x)))
        x = x + self.dropout2(self.ffn(self.norm2(x)))
        return x


class AnatomyDecoderLM(nn.Module):
    """GPT-style causal Decoder-only Transformer supporting temperature, top-k, and top-p sampling."""

    def __init__(
        self,
        vocab_size: int,
        d_model: int = 128,
        n_layers: int = 3,
        n_heads: int = 4,
        d_ff: int = 256,
        max_len: int = 96,
        dropout: float = 0.15,
        pad_id: int = 0,
    ):
        super().__init__()
        self.pad_id = pad_id
        self.max_len = max_len
        self.config = {
            "vocab_size": vocab_size,
            "d_model": d_model,
            "n_layers": n_layers,
            "n_heads": n_heads,
            "d_ff": d_ff,
            "max_len": max_len,
            "dropout": dropout,
            "pad_id": pad_id,
        }
        self.token_emb = nn.Embedding(vocab_size, d_model, padding_idx=pad_id)
        self.pos_emb = nn.Embedding(max_len, d_model)
        self.emb_dropout = nn.Dropout(dropout)
        self.layers = nn.ModuleList(
            [DecoderBlock(d_model, n_heads, d_ff, max_len, dropout) for _ in range(n_layers)]
        )
        self.final_norm = nn.LayerNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        # Tie weights to reduce overfitting on academic-scale corpora
        self.lm_head.weight = self.token_emb.weight

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        bsz, seq_len = input_ids.shape
        pos = torch.arange(seq_len, device=input_ids.device).unsqueeze(0).expand(bsz, seq_len)
        x = self.emb_dropout(self.token_emb(input_ids) + self.pos_emb(pos))
        for layer in self.layers:
            x = layer(x)
        x = self.final_norm(x)
        return self.lm_head(x)

    @torch.no_grad()
    def generate(
        self,
        prompt_ids: List[int],
        max_new_tokens: int = 24,
        temperature: float = 0.8,
        top_k: int = 20,
        top_p: float = 0.9,
        eos_id: int = 3,
        seed: Optional[int] = None,
    ) -> List[int]:
        self.eval()
        device = next(self.parameters()).device
        generator = None
        if seed is not None:
            generator = torch.Generator(device="cpu").manual_seed(seed)

        ids = list(prompt_ids)
        for _ in range(max_new_tokens):
            context = ids[-self.max_len :]
            inp = torch.tensor([context], dtype=torch.long, device=device)
            logits = self.forward(inp)[0, -1, :]

            # Suppress <pad> and <unk> generation
            logits[self.pad_id] = float("-inf")
            logits[1] = float("-inf")

            if temperature <= 0.0:
                next_id = int(torch.argmax(logits).item())
            else:
                scaled = logits / max(temperature, 1e-4)
                if top_k is not None and 0 < top_k < scaled.size(0):
                    top_vals, _ = torch.topk(scaled, top_k)
                    scaled = scaled.masked_fill(scaled < top_vals[-1], float("-inf"))

                probs = F.softmax(scaled, dim=-1)
                if top_p is not None and 0.0 < top_p < 1.0:
                    sorted_probs, sorted_indices = torch.sort(probs, descending=True)
                    cumulative = torch.cumsum(sorted_probs, dim=-1)
                    cutoff = cumulative > top_p
                    cutoff[1:] = cutoff[:-1].clone()
                    cutoff[0] = False
                    sorted_probs = sorted_probs.masked_fill(cutoff, 0.0)
                    sorted_probs = sorted_probs / sorted_probs.sum().clamp(min=1e-8)
                    sample_idx = torch.multinomial(
                        sorted_probs.cpu(), num_samples=1, generator=generator
                    ).item()
                    next_id = int(sorted_indices[sample_idx].item())
                else:
                    next_id = int(
                        torch.multinomial(probs.cpu(), num_samples=1, generator=generator).item()
                    )

            ids.append(next_id)
            if next_id == eos_id:
                break
        return ids

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
