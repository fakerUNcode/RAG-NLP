"""Dataset loaders for the Legal Compliance Sandbox, LegalBench-RAG, and ContractNLI."""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass
from pathlib import Path

from scoperf.chunking.amrf_chunker import is_proviso_text
from scoperf.models import AtomicUnit, RetrievalQuery


@dataclass
class CorpusDocument:
    doc_id: str
    title: str
    file_path: str
    raw_text: str
    gold_units: list[AtomicUnit]


_LEGAL_H1_RE = re.compile(
    r"^(?:ARTICLE\s+[IVXLC0-9]+[\.:]?\s*\S*|第[一二三四五六七八九十百千0-9]+章\s*\S*|[A-Z][A-Z0-9\s,&/\-]{3,55}$)"
)
_LEGAL_ITEM_RE = re.compile(
    r"^(?:Section\s+\d+(?:\.\d+)*[\.:]?\s*\S*|Clause\s+\d+(?:\.\d+)*[\.:]?\s*\S*|"
    r"第[一二三四五六七八九十百千0-9]+条\s*\S*|\d+(?:\.\d+)*\.\s+[A-Z\u4e00-\u9fff])",
    re.IGNORECASE,
)
_CONSTRAINT_EXTRACT_RE = re.compile(
    r"(?:\b(?:shall\s+not|must\s+not|may\s+not|without\s+prior\s+written\s+consent|prohibited|"
    r"provided,?\s+however|except\s+as|unless\s+otherwise|notwithstanding)\b|"
    r"\b\d+\s+(?:business\s+|calendar\s+)?(?:days?|months?|years?|hours?)\b|\$[\d,]+|\d+%)",
    re.IGNORECASE,
)


def _split_legal_lines_with_offsets(raw_text: str) -> list[tuple[str, int, int]]:
    """Splits a legal document into atomic sentence/clause strings with exact (start, end) char offsets."""
    units: list[tuple[str, int, int]] = []
    pos = 0
    for raw_ln in raw_text.splitlines(keepends=True):
        ln_len = len(raw_ln)
        stripped = raw_ln.strip()
        if not stripped:
            pos += ln_len
            continue
        lead_ws = len(raw_ln) - len(raw_ln.lstrip())
        abs_start = pos + lead_ws
        # If a legal paragraph is long (>240 chars) and contains multiple sentences, split cleanly on sentence ends
        if len(stripped) > 240 and not _LEGAL_H1_RE.match(stripped):
            cur = 0
            for m in re.finditer(r"(?<=[.;!?。；！？])\s+(?=[A-Z0-9\"(]|Provided|Except|Unless|Notwithstanding)", stripped):
                seg = stripped[cur : m.start()].strip()
                if seg:
                    seg_off = stripped.find(seg, cur)
                    units.append((seg, abs_start + seg_off, abs_start + seg_off + len(seg)))
                cur = m.end()
            tail = stripped[cur:].strip()
            if tail:
                seg_off = stripped.find(tail, cur)
                units.append((tail, abs_start + seg_off, abs_start + seg_off + len(tail)))
        else:
            units.append((stripped, abs_start, abs_start + len(stripped)))
        pos += ln_len
    return units


def _annotate_legal_gold_units(doc_id: str, unit_strings: list[str]) -> list[AtomicUnit]:
    """Creates gold discourse boundary & legal scope annotations strictly for evaluation."""
    gold_units: list[AtomicUnit] = []
    cur_h1: tuple[int, str] | None = None
    cur_item: tuple[int, str] | None = None

    for idx, text in enumerate(unit_strings):
        role = "body"
        is_gold_boundary = idx == 0
        is_continuation = False
        parent_idx: int | None = None
        parent_text = ""

        if _LEGAL_H1_RE.match(text):
            role = "h1"
            cur_h1 = (idx, text)
            cur_item = None
            is_gold_boundary = True
        elif _LEGAL_ITEM_RE.match(text):
            role = "item_header"
            cur_item = (idx, text)
            is_gold_boundary = idx > 0 and gold_units[idx - 1].role != "h1"
            if cur_h1 is not None:
                parent_idx, parent_text = cur_h1
        elif is_proviso_text(text):
            role = "proviso"
            is_gold_boundary = False
            is_continuation = True
            if cur_item is not None:
                parent_idx, parent_text = cur_item
            elif cur_h1 is not None:
                parent_idx, parent_text = cur_h1
        else:
            role = "body"
            is_gold_boundary = False
            if cur_item is not None:
                parent_idx, parent_text = cur_item
            elif cur_h1 is not None:
                parent_idx, parent_text = cur_h1

        gold_units.append(
            AtomicUnit(
                unit_id=f"{doc_id}::u{idx:04d}",
                doc_id=doc_id,
                index=idx,
                text=text,
                role=role,
                parent_index=parent_idx,
                parent_text=parent_text,
                is_gold_boundary=is_gold_boundary,
                is_continuation=is_continuation,
            )
        )
    return gold_units


def load_legal_sandbox(sandbox_dir: str | os.PathLike[str]) -> tuple[dict[str, CorpusDocument], list[RetrievalQuery]]:
    """Loads the built-in bilingual legal contract sandbox (MSA/NDA EN + Data Compliance ZH + 24 queries)."""
    base = Path(sandbox_dir)
    doc_specs = [
        ("msa_nda_en", "Master Services Agreement & Mutual NDA (EN)", base / "msa_nda_en.txt"),
        ("data_compliance_zh", "数据合规与云端智能服务协议 (ZH)", base / "data_compliance_zh.txt"),
    ]
    corpus: dict[str, CorpusDocument] = {}
    for doc_id, title, path in doc_specs:
        raw_text = path.read_text(encoding="utf-8")
        units = [ln.strip() for ln in raw_text.splitlines() if ln.strip()]
        gold_units = _annotate_legal_gold_units(doc_id, units)
        corpus[doc_id] = CorpusDocument(
            doc_id=doc_id,
            title=title,
            file_path=str(path),
            raw_text=raw_text,
            gold_units=gold_units,
        )

    raw_queries = json.loads((base / "queries_legal_sandbox.json").read_text(encoding="utf-8"))
    queries: list[RetrievalQuery] = []
    for item in raw_queries:
        is_ood = bool(item.get("is_ood", False))
        doc_id = item.get("doc_id")
        gold_unit_ids: list[str] = []
        if not is_ood and doc_id is not None:
            doc = corpus[doc_id]
            for anchor in item.get("gold_anchors", []):
                matched = [u.unit_id for u in doc.gold_units if anchor in u.text]
                if not matched:
                    raise ValueError(f"Legal anchor '{anchor}' not found in '{doc_id}' for {item['query_id']}")
                for uid in matched:
                    if uid not in gold_unit_ids:
                        gold_unit_ids.append(uid)

        queries.append(
            RetrievalQuery(
                query_id=item["query_id"],
                question=item["question"],
                category=item["category"],
                doc_id=doc_id,
                gold_unit_ids=gold_unit_ids,
                required_parent_texts=item.get("required_parent_texts", []),
                required_proviso_texts=item.get("required_proviso_texts", []),
                required_constraints=item.get("required_constraints", []),
                expected_polarity=item.get("expected_polarity"),
                is_ood=is_ood,
            )
        )
    return corpus, queries


def load_legalbench_rag_subset(
    dataset_dir: str | os.PathLike[str],
    subsets: list[str] | None = None,
    max_queries: int = 200,
    scope_stress_only: bool = False,
) -> tuple[dict[str, CorpusDocument], list[RetrievalQuery]]:
    """Loads downloaded LegalBench-RAG benchmarks + contracts using exact char-span alignment.

    Automatically derives required parent headers, proviso/exception clauses, and
    negation/numerical constraints from each gold span for Scope-Stress evaluation.
    """
    base = Path(dataset_dir)
    corpus_dir = base / "corpus"
    bench_dir = base / "benchmarks"
    if not corpus_dir.exists() or not bench_dir.exists():
        raise FileNotFoundError(
            f"LegalBench-RAG not found at {base}. Run `python scripts/download_legalbench_rag.py` first."
        )

    subsets = subsets or ["contractnli", "cuad"]
    corpus: dict[str, CorpusDocument] = {}
    unit_offsets_by_doc: dict[str, list[tuple[int, int]]] = {}
    queries: list[RetrievalQuery] = []
    per_sub_cap = max(1, max_queries // max(len(subsets), 1))

    for sub in subsets:
        # Prefer deterministic *_dev.json created by download_legalbench_rag.py; fallback to full <sub >.json
        bench_file = bench_dir / f"{sub}_dev.json"
        if not bench_file.exists():
            bench_file = bench_dir / f"{sub}.json"
        if not bench_file.exists():
            continue

        data = json.loads(bench_file.read_text(encoding="utf-8"))
        tests = data.get("tests", data if isinstance(data, list) else [])
        sub_added = 0

        for t_idx, test in enumerate(tests):
            if len(queries) >= max_queries or sub_added >= per_sub_cap:
                break
            q_text = test["query"]
            snippets = test.get("snippets", [])
            gold_uids: list[str] = []
            req_parents: list[str] = []
            req_provisos: list[str] = []
            req_constraints: list[str] = []
            primary_doc_id: str | None = None

            for snip in snippets:
                rel_path = snip["file_path"]
                fpath = corpus_dir / rel_path
                if not fpath.exists():
                    continue
                doc_id = rel_path.replace("/", "__").replace("\\", "__")
                if primary_doc_id is None:
                    primary_doc_id = doc_id

                if doc_id not in corpus:
                    raw = fpath.read_text(encoding="utf-8", errors="ignore")
                    unit_tuples = _split_legal_lines_with_offsets(raw)
                    unit_strs = [t[0] for t in unit_tuples]
                    unit_offsets_by_doc[doc_id] = [(t[1], t[2]) for t in unit_tuples]
                    corpus[doc_id] = CorpusDocument(
                        doc_id=doc_id,
                        title=rel_path,
                        file_path=str(fpath),
                        raw_text=raw,
                        gold_units=_annotate_legal_gold_units(doc_id, unit_strs),
                    )

                span_lo, span_hi = snip["span"]
                doc = corpus[doc_id]
                offsets = unit_offsets_by_doc[doc_id]
                for u, (u_lo, u_hi) in zip(doc.gold_units, offsets):
                    # Check exact character overlap between gold span and unit
                    if u_hi > span_lo and u_lo < span_hi:
                        if u.unit_id not in gold_uids:
                            gold_uids.append(u.unit_id)
                        if u.parent_text and u.parent_text not in req_parents:
                            req_parents.append(u.parent_text)
                        if u.role == "proviso":
                            probe = u.text[: min(len(u.text), 48)]
                            if probe not in req_provisos:
                                req_provisos.append(probe)
                        for m in _CONSTRAINT_EXTRACT_RE.findall(u.text):
                            tok = m.strip()
                            if tok and tok not in req_constraints:
                                req_constraints.append(tok)

            if not gold_uids:
                continue
            if scope_stress_only and not (req_provisos or req_constraints):
                continue

            queries.append(
                RetrievalQuery(
                    query_id=f"{sub}_{t_idx:04d}",
                    question=q_text,
                    category=f"legalbench_{sub}",
                    doc_id=primary_doc_id,
                    gold_unit_ids=gold_uids,
                    required_parent_texts=req_parents[:2],
                    required_proviso_texts=req_provisos[:2],
                    required_constraints=req_constraints[:3],
                    is_ood=False,
                )
            )
            sub_added += 1

    return corpus, queries


def load_contractnli_polarity_set(cnli_dir: str | os.PathLike[str]) -> list[dict]:
    """Loads the Scope-Stress ContractNLI test subset (premise, hypothesis, entailment/contradiction/neutral)."""
    stress_file = Path(cnli_dir) / "scope_stress_test.json"
    if not stress_file.exists():
        raise FileNotFoundError(
            f"ContractNLI scope stress file not found at {stress_file}. "
            "Run `python scripts/download_legalbench_rag.py` first."
        )
    return json.loads(stress_file.read_text(encoding="utf-8"))
