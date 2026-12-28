"""From-scratch Encoder-Decoder Transformer with Cross-Attention for Revision Note Summarization."""

import math
from typing import List, Optional
import torch
import torch.nn as nn
import torch.nn.functional as F

from module_2_transformers.encoder.model import EncoderBlock, SinusoidalPositionalEmbedding


class MultiHeadCrossAttention(nn.Module):
    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.1):
        super().__init__()
        assert d_model % n_heads == 0
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads

        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        self.attn_dropout = nn.Dropout(dropout)

    def forward(
        self,
        query: torch.Tensor,
        memory: torch.Tensor,
        memory_padding_mask: Optional[torch.Tensor] = None,
        causal: bool = False,
    ) -> torch.Tensor:
        bsz, q_len, _ = query.shape
        k_len = memory.size(1)

        q = self.q_proj(query).view(bsz, q_len, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(memory).view(bsz, k_len, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(memory).view(bsz, k_len, self.n_heads, self.head_dim).transpose(1, 2)

        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        if causal:
            mask = torch.triu(torch.ones(q_len, k_len, dtype=torch.bool, device=query.device), diagonal=1)
            scores = scores.masked_fill(mask.unsqueeze(0).unsqueeze(0), float("-inf"))
        if memory_padding_mask is not None:
            scores = scores.masked_fill(memory_padding_mask.unsqueeze(1).unsqueeze(2), float("-inf"))

        attn = self.attn_dropout(F.softmax(scores, dim=-1))
        context = torch.matmul(attn, v).transpose(1, 2).contiguous().view(bsz, q_len, self.d_model)
        return self.out_proj(context)


class Seq2SeqDecoderBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, d_ff: int, dropout: float = 0.1):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.self_attn = MultiHeadCrossAttention(d_model, n_heads, dropout)
        self.dropout1 = nn.Dropout(dropout)

        self.norm2 = nn.LayerNorm(d_model)
        self.cross_attn = MultiHeadCrossAttention(d_model, n_heads, dropout)
        self.dropout2 = nn.Dropout(dropout)

        self.norm3 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
        )
        self.dropout3 = nn.Dropout(dropout)

    def forward(
        self,
        tgt: torch.Tensor,
        memory: torch.Tensor,
        memory_padding_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        tgt = tgt + self.dropout1(self.self_attn(self.norm1(tgt), self.norm1(tgt), causal=True))
        tgt = tgt + self.dropout2(
            self.cross_attn(self.norm2(tgt), memory, memory_padding_mask=memory_padding_mask, causal=False)
        )
        tgt = tgt + self.dropout3(self.ffn(self.norm3(tgt)))
        return tgt


class AnatomySeq2SeqTransformer(nn.Module):
    """Encoder-Decoder Transformer converting anatomy passages into concise revision notes."""

    def __init__(
        self,
        vocab_size: int,
        d_model: int = 128,
        n_layers: int = 2,
        n_heads: int = 4,
        d_ff: int = 256,
        max_len: int = 128,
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
        self.embedding = nn.Embedding(vocab_size, d_model, padding_idx=pad_id)
        self.pos_emb = SinusoidalPositionalEmbedding(d_model, max_len=max_len)
        self.emb_dropout = nn.Dropout(dropout)

        self.encoder_layers = nn.ModuleList(
            [EncoderBlock(d_model, n_heads, d_ff, dropout) for _ in range(n_layers)]
        )
        self.encoder_norm = nn.LayerNorm(d_model)

        self.decoder_layers = nn.ModuleList(
            [Seq2SeqDecoderBlock(d_model, n_heads, d_ff, dropout) for _ in range(n_layers)]
        )
        self.decoder_norm = nn.LayerNorm(d_model)
        self.output_proj = nn.Linear(d_model, vocab_size, bias=False)
        self.output_proj.weight = self.embedding.weight

    def encode(self, src_ids: torch.Tensor):
        src_pad_mask = src_ids == self.pad_id
        x = self.emb_dropout(self.pos_emb(self.embedding(src_ids)))
        for layer in self.encoder_layers:
            x = layer(x, key_padding_mask=src_pad_mask)
        return self.encoder_norm(x), src_pad_mask

    def decode(self, tgt_ids: torch.Tensor, memory: torch.Tensor, src_pad_mask: torch.Tensor):
        y = self.emb_dropout(self.pos_emb(self.embedding(tgt_ids)))
        for layer in self.decoder_layers:
            y = layer(y, memory, memory_padding_mask=src_pad_mask)
        return self.output_proj(self.decoder_norm(y))

    def forward(self, src_ids: torch.Tensor, tgt_ids: torch.Tensor) -> torch.Tensor:
        memory, src_pad_mask = self.encode(src_ids)
        return self.decode(tgt_ids, memory, src_pad_mask)

    @torch.no_grad()
    def summarize(
        self,
        src_ids: List[int],
        bos_id: int = 2,
        eos_id: int = 3,
        max_new_tokens: int = 32,
        temperature: float = 0.0,
    ) -> List[int]:
        self.eval()
        device = next(self.parameters()).device
        src = torch.tensor([src_ids[: self.max_len]], dtype=torch.long, device=device)
        memory, src_pad_mask = self.encode(src)

        generated = [bos_id]
        for _ in range(max_new_tokens):
            tgt = torch.tensor([generated[-self.max_len :]], dtype=torch.long, device=device)
            logits = self.decode(tgt, memory, src_pad_mask)[0, -1, :]
            logits[self.pad_id] = float("-inf")
            logits[1] = float("-inf")
            if temperature <= 0.0:
                next_id = int(torch.argmax(logits).item())
            else:
                probs = F.softmax(logits / max(temperature, 1e-4), dim=-1)
                next_id = int(torch.multinomial(probs, num_samples=1).item())
            if next_id == eos_id:
                break
            generated.append(next_id)
        return generated[1:]

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
