"""Custom Anatomy-domain word-level tokenizer built from scratch (no pretrained vocab)."""

from collections import Counter
import json
from pathlib import Path
import re
from typing import Dict, List, Optional

SPECIAL_TOKENS = ["<pad>", "<unk>", "<bos>", "<eos>", "<sep>"]
PAD_ID = 0
UNK_ID = 1
BOS_ID = 2
EOS_ID = 3
SEP_ID = 4

ANATOMY_ABBREVIATIONS = {
    r"\bav\b": "atrioventricular",
    r"\bsa\b": "sinoatrial",
    r"\bcns\b": "central nervous system",
    r"\bpns\b": "peripheral nervous system",
    r"\bsvc\b": "superior vena cava",
    r"\bivc\b": "inferior vena cava",
    r"\bgi\b": "gastrointestinal",
    r"\bgfr\b": "glomerular filtration rate",
    r"\bcsf\b": "cerebrospinal fluid",
    r"\bnmj\b": "neuromuscular junction",
}

_TOKEN_PATTERN = re.compile(r"<(?:pad|unk|bos|eos|sep)>|[a-z0-9]+(?:[-'][a-z0-9]+)?|[.,;:?!()]")


class AnatomyTokenizer:
    """Domain-normalized tokenizer with special tokens, padding, truncation, and JSON persistence."""

    def __init__(
        self,
        vocab: Optional[Dict[str, int]] = None,
        min_freq: int = 1,
        max_vocab_size: int = 8000,
    ):
        self.min_freq = min_freq
        self.max_vocab_size = max_vocab_size
        self.token_to_id: Dict[str, int] = dict(vocab) if vocab else {t: i for i, t in enumerate(SPECIAL_TOKENS)}
        self.id_to_token: Dict[int, str] = {i: t for t, i in self.token_to_id.items()}

    @property
    def vocab_size(self) -> int:
        return len(self.token_to_id)

    @staticmethod
    def normalize(text: str) -> str:
        out = (text or "").strip().lower()
        out = out.replace("–", "-").replace("—", "-").replace("’", "'")
        for pattern, replacement in ANATOMY_ABBREVIATIONS.items():
            out = re.sub(pattern, replacement, out)
        out = re.sub(r"\s+", " ", out)
        return out

    def tokenize(self, text: str) -> List[str]:
        return _TOKEN_PATTERN.findall(self.normalize(text))

    def fit(self, texts: List[str]) -> "AnatomyTokenizer":
        counter: Counter = Counter()
        for text in texts:
            for tok in self.tokenize(text):
                if tok not in SPECIAL_TOKENS:
                    counter[tok] += 1

        self.token_to_id = {t: i for i, t in enumerate(SPECIAL_TOKENS)}
        for token, freq in counter.most_common(self.max_vocab_size - len(SPECIAL_TOKENS)):
            if freq < self.min_freq:
                break
            self.token_to_id[token] = len(self.token_to_id)
        self.id_to_token = {i: t for t, i in self.token_to_id.items()}
        return self

    def encode(
        self,
        text: str,
        max_len: Optional[int] = None,
        add_bos: bool = False,
        add_eos: bool = False,
        pad_to_max: bool = False,
    ) -> List[int]:
        tokens = self.tokenize(text)
        ids = [self.token_to_id.get(tok, UNK_ID) for tok in tokens]
        if add_bos:
            ids = [BOS_ID] + ids
        if add_eos:
            ids = ids + [EOS_ID]
        if max_len is not None:
            if len(ids) > max_len:
                if add_eos:
                    ids = ids[: max_len - 1] + [EOS_ID]
                else:
                    ids = ids[:max_len]
            if pad_to_max and len(ids) < max_len:
                ids = ids + [PAD_ID] * (max_len - len(ids))
        return ids

    def decode(self, ids: List[int], skip_special: bool = True) -> str:
        tokens: List[str] = []
        for idx in ids:
            tok = self.id_to_token.get(int(idx), "<unk>")
            if skip_special and tok in SPECIAL_TOKENS:
                continue
            tokens.append(tok)
        text = " ".join(tokens)
        text = re.sub(r"\s+([.,;:?!])", r"\1", text)
        return text.strip()

    def save(self, path: str | Path) -> None:
        dest = Path(path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "tokenizer_type": "AnatomyTokenizer",
            "min_freq": self.min_freq,
            "max_vocab_size": self.max_vocab_size,
            "special_tokens": SPECIAL_TOKENS,
            "vocab": self.token_to_id,
        }
        dest.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "AnatomyTokenizer":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(
            vocab=data["vocab"],
            min_freq=data.get("min_freq", 1),
            max_vocab_size=data.get("max_vocab_size", 8000),
        )
