"""Training & weak-supervision distillation utilities for NeuralScopeGraphParser
(microsoft/deberta-v3-small or answerdotai/ModernBERT-base).

Designed for single-GPU (16GB VRAM) fine-tuning on multi-domain Conditional Scope Graph
annotations (Legal + Clinical + Financial + Technical RFC). PyTorch/Transformers are imported
lazily so CPU-only offline runs remain dependency-free.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Sequence

from scoperf.models import CANONICAL_SCOPE_ROLES

from .prototypes import build_context_window_text, canonical_role_to_id


@dataclass(frozen=True)
class ScopeTrainingExample:
    """Single contextual discourse-unit training sample."""

    doc_id: str
    unit_index: int
    context_text: str  # formatted via build_context_window_text(...)
    canonical_role: str  # one of CANONICAL_SCOPE_ROLES


@dataclass(frozen=True)
class EdgeTrainingExample:
    """Pairwise dependency training sample (operative -> qualifier attachment)."""

    src_text: str
    dst_text: str
    label: int  # 1 = qualifies edge exists, 0 = no edge


def build_training_examples_from_doc(
    doc_id: str,
    unit_texts: Sequence[str],
    canonical_roles: Sequence[str],
) -> list[ScopeTrainingExample]:
    """Converts a sequence of document units and canonical roles into contextual training examples."""
    if len(unit_texts) != len(canonical_roles):
        raise ValueError("unit_texts and canonical_roles must have equal length.")
    return [
        ScopeTrainingExample(
            doc_id=doc_id,
            unit_index=idx,
            context_text=build_context_window_text(unit_texts, idx),
            canonical_role=role,
        )
        for idx, role in enumerate(canonical_roles)
    ]


def _create_edge_head_module(hidden_size: int):
    import torch  # type: ignore
    import torch.nn as nn  # type: ignore

    class ScopeEdgeBilinearHead(nn.Module):
        """Lightweight pairwise edge classifier over [h_src; h_dst; |h_src - h_dst|; h_src * h_dst]."""

        def __init__(self, d_model: int):
            super().__init__()
            self.hidden_size = d_model
            self.net = nn.Sequential(
                nn.Linear(d_model * 4, d_model),
                nn.GELU(),
                nn.Dropout(0.1),
                nn.Linear(d_model, 1),
            )

        def forward(self, h_src, h_dst):
            feat = torch.cat([h_src, h_dst, torch.abs(h_src - h_dst), h_src * h_dst], dim=-1)
            return self.net(feat).squeeze(-1)

        def score_qualifier_prob(self, h_src, h_dst):
            return torch.sigmoid(self.forward(h_src, h_dst))

    return ScopeEdgeBilinearHead(hidden_size)


def load_edge_head(checkpoint_path: str, device: str = "cpu"):
    import torch  # type: ignore

    payload = torch.load(checkpoint_path, map_location=device, weights_only=True)
    head = _create_edge_head_module(int(payload["hidden_size"])).to(device)
    head.load_state_dict(payload["state_dict"])
    head.eval()
    return head


class ScopeParserTrainer:
    """Fine-tunes a lightweight DeBERTa-v3-small or ModernBERT backbone for 5-class Scope Role
    classification and optional pairwise bilinear qualifier-edge scoring.
    """

    def __init__(
        self,
        backbone_name: str = "microsoft/deberta-v3-small",
        device: str = "cuda",
        learning_rate: float = 3e-5,
        weight_decay: float = 0.01,
        max_length: int = 256,
        batch_size: int = 16,
    ):
        self.backbone_name = backbone_name
        self.device = device
        self.learning_rate = learning_rate
        self.weight_decay = weight_decay
        self.max_length = max_length
        self.batch_size = batch_size

    def train_and_save(
        self,
        train_examples: Sequence[ScopeTrainingExample],
        output_dir: str | Path,
        epochs: int = 4,
        val_examples: Optional[Sequence[ScopeTrainingExample]] = None,
        edge_examples: Optional[Sequence[EdgeTrainingExample]] = None,
    ) -> dict[str, float]:
        import torch  # type: ignore
        from transformers import (  # type: ignore
            AutoModelForSequenceClassification,
            AutoTokenizer,
        )

        out_path = Path(output_dir)
        out_path.mkdir(parents=True, exist_ok=True)
        local_only = os.path.exists(self.backbone_name)

        id2label = {i: role for i, role in enumerate(CANONICAL_SCOPE_ROLES)}
        label2id = {role: i for i, role in enumerate(CANONICAL_SCOPE_ROLES)}

        tokenizer = AutoTokenizer.from_pretrained(self.backbone_name, local_files_only=local_only)
        model = AutoModelForSequenceClassification.from_pretrained(
            self.backbone_name,
            num_labels=len(CANONICAL_SCOPE_ROLES),
            id2label=id2label,
            label2id=label2id,
            local_files_only=local_only,
        ).to(self.device)

        # Class-balanced cross-entropy to prevent qualifier/anchor under-representation
        label_counts = [0] * len(CANONICAL_SCOPE_ROLES)
        for ex in train_examples:
            label_counts[canonical_role_to_id(ex.canonical_role)] += 1
        total = max(sum(label_counts), 1)
        weights = [
            (total / (len(CANONICAL_SCOPE_ROLES) * max(c, 1))) if c > 0 else 1.0
            for c in label_counts
        ]
        loss_fn = torch.nn.CrossEntropyLoss(
            weight=torch.tensor(weights, dtype=torch.float32, device=self.device)
        )
        optimizer = torch.optim.AdamW(
            model.parameters(), lr=self.learning_rate, weight_decay=self.weight_decay
        )

        last_loss = 0.0
        model.train()
        for _ in range(epochs):
            epoch_loss = 0.0
            steps = 0
            for start in range(0, len(train_examples), self.batch_size):
                batch = train_examples[start : start + self.batch_size]
                enc = tokenizer(
                    [b.context_text for b in batch],
                    padding=True,
                    truncation=True,
                    max_length=self.max_length,
                    return_tensors="pt",
                ).to(self.device)
                labels = torch.tensor(
                    [canonical_role_to_id(b.canonical_role) for b in batch],
                    dtype=torch.long,
                    device=self.device,
                )
                optimizer.zero_grad()
                logits = model(**enc).logits
                loss = loss_fn(logits, labels)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                epoch_loss += float(loss.item())
                steps += 1
            last_loss = epoch_loss / max(steps, 1)

        val_acc = 0.0
        if val_examples:
            model.eval()
            correct = 0
            with torch.no_grad():
                for start in range(0, len(val_examples), self.batch_size):
                    batch = val_examples[start : start + self.batch_size]
                    enc = tokenizer(
                        [b.context_text for b in batch],
                        padding=True,
                        truncation=True,
                        max_length=self.max_length,
                        return_tensors="pt",
                    ).to(self.device)
                    preds = model(**enc).logits.argmax(dim=-1).cpu().tolist()
                    for pred_id, ex in zip(preds, batch):
                        if pred_id == canonical_role_to_id(ex.canonical_role):
                            correct += 1
            val_acc = correct / max(len(val_examples), 1)

        model.save_pretrained(out_path)
        tokenizer.save_pretrained(out_path)

        # Optional pairwise edge head training over frozen CLS representations
        edge_loss_final = 0.0
        if edge_examples:
            model.eval()
            hidden_size = int(model.config.hidden_size)
            edge_head = _create_edge_head_module(hidden_size).to(self.device)
            edge_opt = torch.optim.AdamW(edge_head.parameters(), lr=1e-3, weight_decay=0.01)
            bce = torch.nn.BCEWithLogitsLoss()

            def _cls_embed(texts: list[str]):
                with torch.no_grad():
                    e = tokenizer(
                        texts,
                        padding=True,
                        truncation=True,
                        max_length=self.max_length,
                        return_tensors="pt",
                    ).to(self.device)
                    o = model(**e, output_hidden_states=True)
                    return o.hidden_states[-1][:, 0].float()

            edge_head.train()
            for _ in range(max(epochs, 3)):
                e_sum = 0.0
                e_steps = 0
                for start in range(0, len(edge_examples), self.batch_size):
                    eb = edge_examples[start : start + self.batch_size]
                    h_s = _cls_embed([x.src_text for x in eb])
                    h_d = _cls_embed([x.dst_text for x in eb])
                    y = torch.tensor([float(x.label) for x in eb], dtype=torch.float32, device=self.device)
                    edge_opt.zero_grad()
                    el = bce(edge_head(h_s, h_d), y)
                    el.backward()
                    edge_opt.step()
                    e_sum += float(el.item())
                    e_steps += 1
                edge_loss_final = e_sum / max(e_steps, 1)

            torch.save(
                {"hidden_size": hidden_size, "state_dict": edge_head.state_dict()},
                out_path / "edge_head.pt",
            )

        summary = {
            "train_loss": round(last_loss, 4),
            "val_accuracy": round(val_acc, 4),
            "edge_loss": round(edge_loss_final, 4),
            "num_train_examples": float(len(train_examples)),
        }
        (out_path / "scope_trainer_meta.json").write_text(
            json.dumps(summary, indent=2), encoding="utf-8"
        )
        return summary
