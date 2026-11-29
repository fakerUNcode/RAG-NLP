"""Loads real rag-agent corpora and constructs gold discourse boundary & hierarchy annotations.

IMPORTANT: Gold labels (is_gold_boundary, parent_index, role) are strictly for
evaluation only. Chunkers only receive raw text / unlabeled unit strings.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from pathlib import Path

from rf_rag.models import AtomicUnit


@dataclass
class CorpusDocument:
    doc_id: str
    title: str
    file_path: str
    raw_text: str
    gold_units: list[AtomicUnit]


# Regexes for gold annotation of the known benchmark corpus structure
_CN_MAJOR_RE = re.compile(r"^[一二三四五六七八九十]+、\s*\S+")
_MD_HEADING_RE = re.compile(r"^#{1,3}\s+\S+")
_ITEM_HEADER_RE = re.compile(r"^\d+\.\s+\S+")
_CODE_LINE_RE = re.compile(
    r"^(?:def\s+|class\s+|import\s+|from\s+|if\s+|elif\s+|else:|for\s+|while\s+|"
    r"try:|except|finally:|with\s+|return\b|print\(|@|\s{4,}\S|#\s*[^\u4e00-\u9fff]|"
    r"[a-zA-Z_][a-zA-Z0-9_]*\s*=|'''|\"\"\")"
)
_WASH_CARE_CONTINUATION_RE = re.compile(r"^(?:洗涤|养护|-\s|示例|\s+-)")


def _split_into_atomic_strings(raw_text: str, doc_id: str) -> list[str]:
    """Splits a document into fine-grained atomic discourse strings (sentences/lines/code blocks).

    Code snippets in Python基础语法.txt are kept as line-level atomic units here
    so chunkers are actually tested on whether they preserve code integrity!
    """
    lines = [ln.rstrip() for ln in raw_text.splitlines()]
    units: list[str] = []
    for ln in lines:
        stripped = ln.strip()
        if not stripped:
            continue
        # For narrative/manual lines with multiple Chinese sentences, keep headings/code intact
        # and split long multi-sentence prose by sentence-ending punctuation if appropriate.
        if (
            _CN_MAJOR_RE.match(stripped)
            or _MD_HEADING_RE.match(stripped)
            or _ITEM_HEADER_RE.match(stripped)
            or _CODE_LINE_RE.match(ln)
            or doc_id == "size_guide"
        ):
            units.append(stripped if not ln.startswith("    ") else ln)
        else:
            # Split by Chinese period/semicolon only when sentences are distinct enough
            parts = re.split(r"(?<=[。！？])", stripped)
            parts = [p.strip() for p in parts if p.strip()]
            units.extend(parts if parts else [stripped])
    return units


def _annotate_gold_units(doc_id: str, unit_strings: list[str]) -> list[AtomicUnit]:
    """Produces gold discourse roles, parent anchors, and true semantic chunk boundaries."""
    gold_units: list[AtomicUnit] = []
    current_h1: tuple[int, str] | None = None
    current_h2: tuple[int, str] | None = None
    current_item: tuple[int, str] | None = None
    in_code_run = False

    for idx, text in enumerate(unit_strings):
        stripped = text.strip()
        role = "body"
        is_gold_boundary = idx == 0
        is_continuation = False
        parent_idx: int | None = None
        parent_text = ""

        if _CN_MAJOR_RE.match(stripped) or _MD_HEADING_RE.match(stripped):
            if stripped.startswith("## ") or _CN_MAJOR_RE.match(stripped):
                role = "h1"
                current_h1 = (idx, stripped)
                current_h2 = None
                current_item = None
            else:
                role = "h1"
                current_h1 = (idx, stripped)
                current_h2 = None
                current_item = None
            is_gold_boundary = True
            in_code_run = False
            if current_h1 and current_h1[0] != idx:
                parent_idx, parent_text = current_h1
        elif _ITEM_HEADER_RE.match(stripped):
            role = "item_header"
            current_item = (idx, stripped)
            # In 洗涤养护.txt, 颜色选择.txt, Python基础语法.txt, numbered items denote subtopics
            is_gold_boundary = True
            in_code_run = False
            if current_h1 is not None:
                parent_idx, parent_text = current_h1
        elif _CODE_LINE_RE.match(text):
            role = "code_block"
            is_gold_boundary = False
            is_continuation = in_code_run or (idx > 0)
            in_code_run = True
            if current_item is not None:
                parent_idx, parent_text = current_item
            elif current_h1 is not None:
                parent_idx, parent_text = current_h1
        else:
            in_code_run = False
            if doc_id == "size_guide":
                # Each line in 尺码推荐.txt is an atomic self-contained rule;
                # gold chunks group naturally or per-rule without forced mid-line breaks.
                role = "rule"
                is_gold_boundary = (idx == 0)
            else:
                role = "body"
                is_gold_boundary = False
                if _WASH_CARE_CONTINUATION_RE.match(stripped):
                    is_continuation = True
                if current_item is not None:
                    parent_idx, parent_text = current_item
                elif current_h2 is not None:
                    parent_idx, parent_text = current_h2
                elif current_h1 is not None:
                    parent_idx, parent_text = current_h1

        gold_units.append(
            AtomicUnit(
                unit_id=f"{doc_id}::u{idx:04d}",
                doc_id=doc_id,
                index=idx,
                text=stripped,
                role=role,
                parent_index=parent_idx,
                parent_text=parent_text,
                is_gold_boundary=is_gold_boundary,
                is_continuation=is_continuation,
            )
        )
    return gold_units


def load_rag_benchmark_corpus(repo_root: str | os.PathLike[str]) -> dict[str, CorpusDocument]:
    """Loads the 4 rag-agent domain documents into CorpusDocument objects."""
    root = Path(repo_root)
    doc_specs = [
        ("washing_care", "洗涤养护指南", root / "P4_RAG项目案例" / "data" / "洗涤养护.txt"),
        ("size_guide", "服装尺码推荐", root / "P4_RAG项目案例" / "data" / "尺码推荐.txt"),
        ("color_matching", "服装颜色搭配", root / "P4_RAG项目案例" / "data" / "颜色选择.txt"),
        ("python_basics", "Python基础语法", root / "P3_LangChainRAG开发" / "data" / "Python基础语法.txt"),
    ]

    corpus: dict[str, CorpusDocument] = {}
    for doc_id, title, path in doc_specs:
        raw_text = path.read_text(encoding="utf-8")
        unit_strings = _split_into_atomic_strings(raw_text, doc_id)
        gold_units = _annotate_gold_units(doc_id, unit_strings)
        corpus[doc_id] = CorpusDocument(
            doc_id=doc_id,
            title=title,
            file_path=str(path),
            raw_text=raw_text,
            gold_units=gold_units,
        )
    return corpus
