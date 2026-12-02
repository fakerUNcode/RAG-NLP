"""Single-GPU (24GB VRAM) neural adapters for BGE-M3, Qwen2.5-0.5B/1.5B, Provence (ICLR 2025), and DashScope.

Imported lazily so offline CPU runs require zero PyTorch/Transformers dependencies.
"""

from __future__ import annotations

import math
from typing import Sequence

import numpy as np

from .base import ConditionalEntropyScorer, Embedder, SentencePrunerScorer


class HuggingFaceEmbedder(Embedder):
    """Single-GPU dense embedder wrapping sentence-transformers (e.g., BAAI/bge-m3)."""

    def __init__(
        self,
        model_name: str = "BAAI/bge-m3",
        device: str = "cuda",
        batch_size: int = 32,
        max_length: int = 1024,
    ):
        from sentence_transformers import SentenceTransformer  # type: ignore

        self.model_name = model_name
        self.batch_size = batch_size
        self.model = SentenceTransformer(model_name, device=device)
        self.model.max_seq_length = max_length
        self.embed_call_count = 0
        self.embedded_char_count = 0

    def unload(self) -> None:
        """Releases GPU VRAM between pipeline stages (for 16GB VRAM GPUs like RTX 5080 Laptop)."""
        import gc
        import torch  # type: ignore

        if hasattr(self, "model"):
            del self.model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def embed_documents(self, texts: Sequence[str]) -> np.ndarray:
        self.embed_call_count += len(texts)
        self.embedded_char_count += sum(len(t) for t in texts)
        vecs = self.model.encode(
            list(texts),
            batch_size=self.batch_size,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return np.asarray(vecs, dtype=np.float64)


class HuggingFaceCausalLMScorer(ConditionalEntropyScorer):
    """Exact token-level conditional entropy H(Q | C) using a lightweight Causal LM (e.g., Qwen2.5-0.5B)."""

    def __init__(
        self,
        model_name: str = "Qwen/Qwen2.5-0.5B",
        device: str = "cuda",
        dtype: str = "float16",
        max_length: int = 2048,
    ):
        import torch  # type: ignore
        from transformers import AutoModelForCausalLM, AutoTokenizer  # type: ignore

        self._torch = torch
        self.device = device
        self.max_length = max_length
        torch_dtype = getattr(torch, dtype, torch.float16) if device.startswith("cuda") else torch.float32
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=torch_dtype).to(device)
        self.model.eval()
        self._h_cache: dict[str, float] = {}

    def unload(self) -> None:
        """Releases GPU VRAM between pipeline stages (for 16GB VRAM GPUs)."""
        import gc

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
            logits = self.model(full_ids).logits  # (1, L, V)
            shift_logits = logits[:, start_idx - 1 : seq_len - 1, :]
            shift_labels = full_ids[:, start_idx:seq_len]
            log_probs = torch.nn.functional.log_softmax(shift_logits, dim=-1)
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

    Produces sentence-level pruning scores that can be directly wrapped by
    ScopeRFMICompressor's Scope-Closure constraint to fix Silent Scope-Breaking.
    """

    def __init__(
        self,
        model_name: str = "naver/provence-reranker-debertav3-v1",
        device: str = "cuda",
        threshold: float = 0.1,
    ):
        from transformers import AutoModel  # type: ignore

        self.model_name = model_name
        self.threshold = threshold
        self.model = AutoModel.from_pretrained(model_name, trust_remote_code=True).to(device)
        self.model.eval()

    def score_sentences(self, query: str, sentences: Sequence[str]) -> list[float]:
        # Provence accepts a joined context and returns pruned output; we score each
        # sentence's survival/rerank utility with context awareness.
        context = "\n".join(sentences)
        output = self.model.process(query, context, threshold=self.threshold)
        pruned_text = output.get("pruned_context", "") if isinstance(output, dict) else str(output)
        base_rerank = float(output.get("reranking_score", 0.5)) if isinstance(output, dict) else 0.5
        scores: list[float] = []
        for s in sentences:
            probe = s.strip()[: min(len(s.strip()), 24)]
            kept = bool(probe and probe in pruned_text)
            scores.append(min(1.0, max(0.05, (0.85 if kept else 0.10) + 0.15 * max(0.0, min(1.0, base_rerank)))))
        return scores


class DashScopeEmbedderAdapter(Embedder):
    """Optional API adapter wrapping langchain_community DashScopeEmbeddings."""

    def __init__(self, model: str = "text-embedding-v4"):
        from langchain_community.embeddings import DashScopeEmbeddings  # type: ignore

        self._client = DashScopeEmbeddings(model=model)
        self.embed_call_count = 0
        self.embedded_char_count = 0

    def embed_documents(self, texts: Sequence[str]) -> np.ndarray:
        self.embed_call_count += len(texts)
        self.embedded_char_count += sum(len(t) for t in texts)
        vecs = np.asarray(self._client.embed_documents(list(texts)), dtype=np.float64)
        norms = np.linalg.norm(vecs, axis=1, keepdims=True)
        norms = np.where(norms > 1e-12, norms, 1.0)
        return vecs / norms
