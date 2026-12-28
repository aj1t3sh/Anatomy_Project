"""Model loader and inference manager for all three trained Module 2 PyTorch checkpoints."""

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi import HTTPException, status
import torch
import torch.nn.functional as F

from module_2_transformers.decoder.model import AnatomyDecoderLM
from module_2_transformers.encoder.model import AnatomyEncoderClassifier
from module_2_transformers.encoder_decoder.model import AnatomySeq2SeqTransformer
from module_2_transformers.tokenizer.anatomy_tokenizer import AnatomyTokenizer, BOS_ID, EOS_ID
from module_2_transformers.training.config import select_device
from shared.config import get_settings


class TransformerRegistry:
    def __init__(self, checkpoint_dir: Optional[str] = None):
        self._checkpoint_dir = Path(checkpoint_dir or get_settings().module2_checkpoint_dir)
        self._device = select_device(get_settings().module2_default_device)
        self._encoder = None
        self._encoder_tok = None
        self._encoder_labels = None
        self._decoder = None
        self._decoder_tok = None
        self._seq2seq = None
        self._seq2seq_tok = None

    @property
    def checkpoint_dir(self) -> Path:
        return self._checkpoint_dir

    def _require_exists(self, path: Path, label: str) -> None:
        if not path.exists():
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail=(
                    f"{label} checkpoint not found at {path}. "
                    "Run 'python -m module_2_transformers.training.train_all' first."
                ),
            )

    def _load_encoder(self):
        if self._encoder is None:
            ckpt_path = self._checkpoint_dir / "encoder" / "model.pt"
            tok_path = self._checkpoint_dir / "encoder" / "tokenizer.json"
            self._require_exists(ckpt_path, "Encoder-Only Transformer")
            ckpt = torch.load(ckpt_path, map_location=self._device)
            model = AnatomyEncoderClassifier(**ckpt["model_config"]).to(self._device)
            model.load_state_dict(ckpt["model_state_dict"])
            model.eval()
            self._encoder = model
            self._encoder_tok = AnatomyTokenizer.load(tok_path)
            self._encoder_labels = ckpt["label_maps"]
        return self._encoder, self._encoder_tok, self._encoder_labels

    def _load_decoder(self):
        if self._decoder is None:
            ckpt_path = self._checkpoint_dir / "decoder" / "model.pt"
            tok_path = self._checkpoint_dir / "decoder" / "tokenizer.json"
            self._require_exists(ckpt_path, "Decoder-Only Transformer")
            ckpt = torch.load(ckpt_path, map_location=self._device)
            model = AnatomyDecoderLM(**ckpt["model_config"]).to(self._device)
            model.load_state_dict(ckpt["model_state_dict"])
            model.eval()
            self._decoder = model
            self._decoder_tok = AnatomyTokenizer.load(tok_path)
        return self._decoder, self._decoder_tok

    def _load_seq2seq(self):
        if self._seq2seq is None:
            ckpt_path = self._checkpoint_dir / "encoder_decoder" / "model.pt"
            tok_path = self._checkpoint_dir / "encoder_decoder" / "tokenizer.json"
            self._require_exists(ckpt_path, "Encoder-Decoder Transformer")
            ckpt = torch.load(ckpt_path, map_location=self._device)
            model = AnatomySeq2SeqTransformer(**ckpt["model_config"]).to(self._device)
            model.load_state_dict(ckpt["model_state_dict"])
            model.eval()
            self._seq2seq = model
            self._seq2seq_tok = AnatomyTokenizer.load(tok_path)
        return self._seq2seq, self._seq2seq_tok

    @torch.no_grad()
    def predict_encoder(self, question: str) -> Dict[str, Any]:
        model, tok, label_maps = self._load_encoder()
        ids = tok.encode(question, max_len=model.config["max_len"], pad_to_max=True)
        tensor = torch.tensor([ids], dtype=torch.long, device=self._device)
        sys_logits, diff_logits = model(tensor)
        sys_probs = F.softmax(sys_logits, dim=-1)[0]
        diff_probs = F.softmax(diff_logits, dim=-1)[0]
        sys_idx = int(torch.argmax(sys_probs).item())
        diff_idx = int(torch.argmax(diff_probs).item())
        return {
            "question": question,
            "body_system": label_maps["body_systems"][sys_idx],
            "body_system_confidence": round(float(sys_probs[sys_idx].item()), 4),
            "difficulty": label_maps["difficulties"][diff_idx],
            "difficulty_confidence": round(float(diff_probs[diff_idx].item()), 4),
            "model_name": "AnatomyEncoderClassifier",
        }

    def generate_decoder(
        self,
        prompt: str,
        temperature: float = 0.8,
        top_k: int = 15,
        top_p: float = 0.9,
        max_new_tokens: int = 24,
        seed: Optional[int] = None,
    ) -> Dict[str, Any]:
        model, tok = self._load_decoder()
        formatted = f"context: {prompt.strip()} <sep> question:"
        prompt_ids = tok.encode(formatted, max_len=model.max_len - 8, add_bos=True)
        out_ids = model.generate(
            prompt_ids=prompt_ids,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            eos_id=EOS_ID,
            seed=seed,
        )
        decoded = tok.decode(out_ids)
        generated_q = decoded.split("question:", 1)[1].strip() if "question:" in decoded else decoded
        return {
            "prompt": prompt,
            "generated_question": generated_q,
            "sampling_config": {
                "temperature": temperature,
                "top_k": top_k,
                "top_p": top_p,
                "max_new_tokens": max_new_tokens,
                "seed": seed,
            },
            "model_name": "AnatomyDecoderLM",
        }

    def summarize_seq2seq(
        self,
        passage: str,
        max_new_tokens: int = 36,
        temperature: float = 0.0,
    ) -> Dict[str, Any]:
        model, tok = self._load_seq2seq()
        src_ids = tok.encode(passage, max_len=min(80, model.max_len), add_eos=True)
        out_ids = model.summarize(
            src_ids=src_ids,
            bos_id=BOS_ID,
            eos_id=EOS_ID,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
        )
        note = tok.decode(out_ids)
        if note and not note.lower().startswith("revision note"):
            note = f"Revision Note: {note}"
        return {
            "passage": passage,
            "revision_note": note,
            "model_name": "AnatomySeq2SeqTransformer",
        }

    def list_models(self) -> List[Dict[str, Any]]:
        specs = [
            ("encoder", "AnatomyEncoderClassifier", "Body system & difficulty classification"),
            ("decoder", "AnatomyDecoderLM", "Clinical-correlation follow-up question generation"),
            ("encoder_decoder", "AnatomySeq2SeqTransformer", "Anatomy passage to concise revision note"),
        ]
        items = []
        for folder, name, task in specs:
            base = self._checkpoint_dir / folder
            ckpt_exists = (base / "model.pt").exists()
            eval_path = base / "evaluation_report.json"
            cfg_path = base / "training_config.json"
            eval_data = json.loads(eval_path.read_text(encoding="utf-8")) if eval_path.exists() else {}
            cfg_data = json.loads(cfg_path.read_text(encoding="utf-8")) if cfg_path.exists() else {}
            items.append(
                {
                    "id": folder,
                    "name": name,
                    "task": task,
                    "trained": ckpt_exists,
                    "parameters": eval_data.get("parameters"),
                    "vocab_size": eval_data.get("vocab_size"),
                    "device_trained_on": eval_data.get("device"),
                    "training_duration_seconds": eval_data.get("training_duration_seconds"),
                    "config": cfg_data,
                }
            )
        return items

    def get_training_history(self) -> Dict[str, Any]:
        result: Dict[str, Any] = {}
        for folder in ["encoder", "decoder", "encoder_decoder"]:
            hist_path = self._checkpoint_dir / folder / "training_history.json"
            if hist_path.exists():
                result[folder] = json.loads(hist_path.read_text(encoding="utf-8"))
        return result

    def get_evaluation_report(self) -> Dict[str, Any]:
        comp_path = self._checkpoint_dir / "comparison_report.json"
        if comp_path.exists():
            return json.loads(comp_path.read_text(encoding="utf-8"))
        models: Dict[str, Any] = {}
        for folder in ["encoder", "decoder", "encoder_decoder"]:
            eval_path = self._checkpoint_dir / folder / "evaluation_report.json"
            if eval_path.exists():
                models[folder] = json.loads(eval_path.read_text(encoding="utf-8"))
        return {"models": models}


_registry: Optional[TransformerRegistry] = None


def get_transformer_registry() -> TransformerRegistry:
    global _registry
    if _registry is None:
        _registry = TransformerRegistry()
    return _registry
