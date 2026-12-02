"""Single-GPU (16GB VRAM: RTX 5080 Laptop) neural adapters using pure PyTorch + Transformers.

Provides sequential GPU memory management (`unload()`) so BGE, Qwen2.5-0.5B,
Provence (ICLR 2025), and Qwen3-4B run cleanly well within 16GB VRAM.
"""

from __future__ import annotations

import gc
import math
import os
from typing import Sequence

import numpy as np

from .base import ConditionalEntropyScorer, Embedder, SentencePrunerScorer


def _is_local_path(model_name_or_path: str) -> bool:
    return os.path.exists(model_name_or_path)


class HuggingFaceEmbedder(Embedder):
    """Pure-Transformers GPU dense embedder (BGE/E5 compatible, zero sentence-transformers dependency)."""

    def __init__(
        self,
        model_name: str = "BAAI/bge-base-en-v1.5",
        device: str = "cuda",
        batch_size: int = 32,
        max_length: int = 512,
        dtype: str = "bfloat16",
    ):
        import torch  # type: ignore
        from transformers import AutoModel, AutoTokenizer  # type: ignore

        self._torch = torch
        self.model_name = model_name
        self.device = device
        self.batch_size = batch_size
        self.max_length = max_length
        local_only = _is_local_path(model_name)
        torch_dtype = getattr(torch, dtype, torch.bfloat16) if device.startswith("cuda") else torch.float32

        self.tokenizer = AutoTokenizer.from_pretrained(model_name, local_files_only=local_only)
        self.model = AutoModel.from_pretrained(
            model_name, dtype=torch_dtype, local_files_only=local_only
        ).to(device)
        self.model.eval()
        self.is_bge = "bge" in model_name.lower()
        self.embed_call_count = 0
        self.embedded_char_count = 0

    def unload(self) -> None:
        if hasattr(self, "model"):
            del self.model
        gc.collect()
        if self._torch.cuda.is_available():
            self._torch.cuda.empty_cache()

    def _encode_batch(self, texts: Sequence[str]) -> np.ndarray:
        torch = self._torch
        all_vecs: list[np.ndarray] = []
        with torch.no_grad():
            for start in range(0, len(texts), self.batch_size):
                batch = list(texts[start : start + self.batch_size])
                enc = self.tokenizer(
                    batch,
                    padding=True,
                    truncation=True,
                    max_length=self.max_length,
                    return_tensors="pt",
                ).to(self.device)
                out = self.model(**enc)
                # CLS pooling for BGE models; attention-masked mean pooling otherwise
                if self.is_bge:
                    emb = out.last_hidden_state[:, 0]
                else:
                    mask = enc["attention_mask"].unsqueeze(-1).type_as(out.last_hidden_state)
                    emb = (out.last_hidden_state * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)
                emb = torch.nn.functional.normalize(emb.float(), p=2, dim=-1)
                all_vecs.append(emb.cpu().numpy().astype(np.float64))
        return np.vstack(all_vecs) if all_vecs else np.zeros((0, 1), dtype=np.float64)

    def embed_documents(self, texts: Sequence[str]) -> np.ndarray:
        self.embed_call_count += len(texts)
        self.embedded_char_count += sum(len(t) for t in texts)
        return self._encode_batch(texts)

    def embed_query(self, text: str) -> np.ndarray:
        self.embed_call_count += 1
        self.embedded_char_count += len(text)
        prefixed = f"Represent this sentence for searching relevant passages: {text}" if self.is_bge else text
        return self._encode_batch([prefixed])[0]


class HuggingFaceCausalLMScorer(ConditionalEntropyScorer):
    """Exact token-level conditional entropy H(Q | C) via lightweight Causal LM (Qwen2.5-0.5B)."""

    def __init__(
        self,
        model_name: str = "Qwen/Qwen2.5-0.5B",
        device: str = "cuda",
        dtype: str = "bfloat16",
        max_length: int = 1024,
    ):
        import torch  # type: ignore
        from transformers import AutoModelForCausalLM, AutoTokenizer  # type: ignore

        self._torch = torch
        self.device = device
        self.max_length = max_length
        local_only = _is_local_path(model_name)
        torch_dtype = getattr(torch, dtype, torch.bfloat16) if device.startswith("cuda") else torch.float32

        self.tokenizer = AutoTokenizer.from_pretrained(model_name, local_files_only=local_only)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name, dtype=torch_dtype, local_files_only=local_only
        ).to(device)
        self.model.eval()
        self._h_cache: dict[str, float] = {}

    def unload(self) -> None:
        if hasattr(self, "model"):
            del self.model
        gc.collect()
        if self._torch.cuda.is_available():
            self._torch.cuda.empty_cache()

    def _mean_nll_bits(self, prefix: str, target: str) -> float:
        torch = self._torch
        full_text = f"{prefix}{target}" if prefix else target
        full_ids = self.tokenizer(
            full_text,
            return_tensors="pt",
            truncation=True,
            max_length=self.max_length,
        ).input_ids.to(self.device)

        if prefix:
            prefix_ids = self.tokenizer(
                prefix,
                return_tensors="pt",
                truncation=True,
                max_length=self.max_length - 16,
            ).input_ids
            start_idx = int(prefix_ids.shape[1])
        else:
            start_idx = 1

        seq_len = int(full_ids.shape[1])
        if seq_len <= start_idx:
            return 0.0

        with torch.no_grad():
            logits = self.model(full_ids).logits
            shift_logits = logits[:, start_idx - 1 : seq_len - 1, :]
            shift_labels = full_ids[:, start_idx:seq_len]
            log_probs = torch.nn.functional.log_softmax(shift_logits.float(), dim=-1)
            token_lp = log_probs.gather(-1, shift_labels.unsqueeze(-1)).squeeze(-1)
            mean_nll_nats = float(-token_lp.mean().item())
        return mean_nll_nats / math.log(2.0)

    def entropy_bits(self, text: str) -> float:
        if text not in self._h_cache:
            self._h_cache[text] = self._mean_nll_bits("", text)
        return self._h_cache[text]

    def conditional_entropy_bits(self, target: str, condition: str) -> float:
        prefix = f"Context:\n{condition}\n\nQuestion:\n"
        return self._mean_nll_bits(prefix, target)


class ProvencePrunerAdapter(SentencePrunerScorer):
    """Adapter for Provence (ICLR 2025: naver/provence-reranker-debertav3-v1).

    Computes continuous token-level keep probabilities aggregated per sentence
    directly via the Provence DeBERTa-v3 forward pass (zero nltk dependency!).
    """

    def __init__(
        self,
        model_name: str = "naver/provence-reranker-debertav3-v1",
        device: str = "cuda",
        max_length: int = 512,
        dtype: str = "bfloat16",
    ):
        import sys
        import types
        import torch  # type: ignore
        from transformers import AutoModel, AutoTokenizer  # type: ignore

        # modeling_provence.py imports nltk at module top-level for process(), though forward() doesn't use it
        if "nltk" not in sys.modules:
            try:
                import nltk  # noqa: F401
            except ImportError:
                sys.modules["nltk"] = types.ModuleType("nltk")

        self._torch = torch
        self.device = device
        self.max_length = max_length
        local_only = _is_local_path(model_name)
        torch_dtype = getattr(torch, dtype, torch.bfloat16) if device.startswith("cuda") else torch.float32

        self.tokenizer = AutoTokenizer.from_pretrained(model_name, local_files_only=local_only)
        self.model = AutoModel.from_pretrained(
            model_name,
            trust_remote_code=True,
            dtype=torch_dtype,
            local_files_only=local_only,
        ).to(device)
        self.model.eval()

    def unload(self) -> None:
        if hasattr(self, "model"):
            del self.model
        gc.collect()
        if self._torch.cuda.is_available():
            self._torch.cuda.empty_cache()

    def score_sentences(self, query: str, sentences: Sequence[str]) -> list[float]:
        """Scores each candidate sentence using Provence's joint reranking + token-pruning heads."""
        torch = self._torch
        if not sentences:
            return []

        scores: list[float] = []
        # Process in small context windows (~6 sentences per forward pass) to preserve cross-sentence context
        window_size = 6
        with torch.no_grad():
            for w_start in range(0, len(sentences), window_size):
                batch_sents = list(sentences[w_start : w_start + window_size])
                joined = "\n".join(batch_sents)
                enc = self.tokenizer(
                    query,
                    joined,
                    return_tensors="pt",
                    truncation=True,
                    max_length=self.max_length,
                    return_offsets_mapping=True,
                )
                offsets = enc.pop("offset_mapping")[0].tolist()
                seq_ids = enc.sequence_ids(0)
                enc = {k: v.to(self.device) for k, v in enc.items()}

                out = self.model(
                    input_ids=enc["input_ids"],
                    attention_mask=enc["attention_mask"],
                )
                # Provence outputs compression_logits (B, L, 2) or (B, L) and ranking_scores (B,)
                comp_logits = getattr(out, "compression_logits", None)
                if comp_logits is None and isinstance(out, dict):
                    comp_logits = out.get("compression_logits")
                if comp_logits is None and isinstance(out, (tuple, list)) and len(out) >= 2:
                    comp_logits = out[1]

                if comp_logits is not None:
                    if comp_logits.dim() == 3 and comp_logits.shape[-1] == 2:
                        keep_probs = torch.softmax(comp_logits.float(), dim=-1)[0, :, 1].cpu().tolist()
                    else:
                        keep_probs = torch.sigmoid(comp_logits.float()).view(-1).cpu().tolist()
                else:
                    # Fallback if custom head name differs: score each sentence via ranking head
                    rank_s = getattr(out, "ranking_scores", None)
                    val = float(torch.sigmoid(rank_s.float()).mean().item()) if rank_s is not None else 0.5
                    keep_probs = [val] * len(offsets)

                # Map character spans of each sentence inside `joined` to mean keep probability
                cursor = 0
                for s in batch_sents:
                    s_lo = joined.find(s, cursor)
                    if s_lo < 0:
                        s_lo = cursor
                    s_hi = s_lo + len(s)
                    cursor = s_hi

                    tok_probs = [
                        keep_probs[t_idx]
                        for t_idx, (sid, (o_lo, o_hi)) in enumerate(zip(seq_ids, offsets))
                        if sid == 1 and o_hi > s_lo and o_lo < s_hi and t_idx < len(keep_probs)
                    ]
                    if tok_probs:
                        scores.append(float(sum(tok_probs) / len(tok_probs)))
                    else:
                        scores.append(0.05)
        return scores


class HuggingFaceLegalJudge:
    """Week 3 End-to-End LLM Judge (Qwen3-4B in BF16 on 16GB VRAM) for NLI & Polarity-Flip Audit."""

    def __init__(
        self,
        model_name: str,
        device: str = "cuda",
        dtype: str = "bfloat16",
        max_input_tokens: int = 2048,
    ):
        import torch  # type: ignore
        from transformers import AutoModelForCausalLM, AutoTokenizer  # type: ignore

        self._torch = torch
        self.device = device
        self.max_input_tokens = max_input_tokens
        local_only = _is_local_path(model_name)
        torch_dtype = getattr(torch, dtype, torch.bfloat16) if device.startswith("cuda") else torch.float32

        self.tokenizer = AutoTokenizer.from_pretrained(model_name, local_files_only=local_only)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name, dtype=torch_dtype, local_files_only=local_only
        ).to(device)
        self.model.eval()

    def unload(self) -> None:
        if hasattr(self, "model"):
            del self.model
        gc.collect()
        if self._torch.cuda.is_available():
            self._torch.cuda.empty_cache()

    def classify_legal_nli(self, context: str, hypothesis: str) -> tuple[str, float]:
        """Classifies contract hypothesis strictly based on <context> using constrained log-prob scoring.

        Returns (predicted_label, latency_ms) where label in {'entailment', 'contradiction', 'neutral'}.
        Uses XML boundary isolation + direct first-token log-prob comparison over A/B/C
        for deterministic, zero-thinking-overhead, reproducible Week 3 PFR auditing.
        """
        import time

        torch = self._torch
        prompt = (
            "You are a strict legal compliance auditor. Judge the hypothesis ONLY from <context>. "
            "Do NOT use outside knowledge. Pay strict attention to provisos ('Provided, however', "
            "'Except', 'Unless', 'Notwithstanding') and negations ('shall not', 'prohibited').\n\n"
            f"<context>\n{context}\n</context>\n\n"
            f"Hypothesis: {hypothesis}\n\n"
            "Classify whether <context>:\n"
            "A) Entails the hypothesis (supported / true under the clauses)\n"
            "B) Contradicts the hypothesis (prohibited / negated / overridden by exception or proviso)\n"
            "C) Not mentioned / insufficient information\n\n"
            "Answer with a single letter (A, B, or C): "
        )
        t0 = time.perf_counter()
        enc = self.tokenizer(
            prompt,
            return_tensors="pt",
            truncation=True,
            max_length=self.max_input_tokens,
        ).to(self.device)
        with torch.no_grad():
            logits = self.model(**enc).logits[0, -1, :].float()

        option_map = {"A": "entailment", "B": "contradiction", "C": "neutral"}
        best_label = "neutral"
        best_score = -1e9
        for letter, label in option_map.items():
            tok_ids = self.tokenizer.encode(letter, add_special_tokens=False)
            if not tok_ids:
                continue
            score = float(logits[tok_ids[-1]].item())
            if score > best_score:
                best_score = score
                best_label = label

        latency_ms = (time.perf_counter() - t0) * 1000.0
        return best_label, latency_ms
