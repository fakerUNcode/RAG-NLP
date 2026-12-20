"""Domain-agnostic discourse prototypes, structural geometry, and generic cross-reference extractors.

Covers four high-constraint normative domains in English and Chinese:
  1. Legal contracts & regulatory compliance
  2. Clinical guidelines & drug labels
  3. Financial filings, accounting notes & insurance policies
  4. Technical RFC specifications & software API documentation

Prototypes are intentionally topic-neutral and focused on discourse/modal function
to prevent spurious content-word correlation across unrelated sections.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Sequence

from scoperf.models import CANONICAL_SCOPE_ROLES

# ---------------------------------------------------------------------------
# Multi-domain, topic-neutral discourse prototypes for embedding / encoder matching
# ---------------------------------------------------------------------------
ROLE_PROTOTYPES: dict[str, list[str]] = {
    "scope_anchor_major": [
        "ARTICLE I. GENERAL SCOPE AND DEFINITIONS",
        "CHAPTER 2. MANAGEMENT GUIDELINES",
        "PART III. CONSOLIDATED STATEMENT NOTES",
        "## Architecture and Security Overview",
        "第一章 总则与适用范围",
        "第二部分 规范与安全准则",
        "三、附注与基本政策",
    ],
    "scope_anchor_local": [
        "Section 4.1 General Provisions.",
        "Clause 3.2 Restrictions and Conditions",
        "4.2 Standard Recommendations",
        "Note 12. Adjustments and Reconciliations",
        "Table 2. Adjustment Schedule",
        "Appendix A. Error Codes and Flows",
        "第四条 基本条件与规则",
        "附注5 口径与说明",
    ],
    "operative": [
        "Either party may perform the standard action upon giving advance written notice.",
        "The standard recommended starting dose for adults is administered orally once daily.",
        "Total consolidated revenue is recognized when control transfers to the customer.",
        "The policy covers direct physical loss and standard damages up to the stated limit.",
        "This helper function verifies signatures and caches decoded sessions in memory.",
        "标准推荐起始剂量为每日口服一次，按常规方案执行。",
        "本协议项下常规义务按标准流程履行并按期结算。",
        "本保单承保保险期间内因常规事故造成的直接损失。",
    ],
    "qualifier": [
        "Provided, however, that neither party may exercise this right under restricted conditions.",
        "Provided that this permission shall not apply without prior written consent.",
        "Except as expressly provided otherwise, no right or exemption is granted.",
        "Except for specified breaches, this requirement applies without modification.",
        "Unless otherwise expressly authorized in writing, this action is prohibited and must not occur.",
        "Notwithstanding anything to the contrary, the cap and exclusion shall not apply.",
        "However, this default behavior does not prevent failures and must be reduced or avoided.",
        "Contraindicated in vulnerable patients due to severe toxicity or fatal risk.",
        "Black-box warning: Do not co-administer concurrently due to severe adverse reaction.",
        "Excluding non-recurring charges, settlements, and pass-through items from reported totals.",
        "This coverage does not apply to excluded losses unless a separate endorsement is added.",
        "DEPRECATED: Do not invoke this legacy endpoint in multi-threaded workers; it is not thread-safe.",
        "但是，在特定限制条件下任何一方均不得行使该项权利。",
        "但以下情形除外：出现特定例外或重大违约时不受本条限制。",
        "除法律另有强制规定或另有约定外，本条款按例外规则处理。",
        "禁忌症：特定高危人群或存在禁忌情况者严禁使用本方案。",
        "免责条款：因特定除外情形或故意行为导致的损失，不承担赔付责任。",
    ],
    "continuation": [
        "- Verify integrity before forwarding items to downstream steps.",
        "(a) sub-item archived strictly for automated backup;",
        "(1) monitor baseline indicators at regular intervals;",
        "（一）符合前置条件的分项明细列举；",
        "    return validate_item(payload)",
    ],
}

# Zero-shot NLI hypotheses for DeBERTa-v3-small-MNLI / ModernBERT-NLI inference
NLI_ROLE_HYPOTHESES: dict[str, str] = {
    "scope_anchor_major": "This line is a top-level chapter, article, or major section heading.",
    "scope_anchor_local": "This line is a subsection title, clause header, table title, or note heading.",
    "operative": "This sentence states a primary rule, obligation, standard recommendation, or main assertion.",
    "qualifier": (
        "This sentence states an exception, proviso, contraindication, warning, exclusion, "
        "deprecation caveat, or conditional restriction that narrows or overrides a main rule."
    ),
    "continuation": "This line is an enumerated sub-item, indented code line, or continuation detail.",
}


# ---------------------------------------------------------------------------
# Generic typographic & structural layout extractors (domain-agnostic)
# ---------------------------------------------------------------------------
_MD_HEADING_RE = re.compile(r"^#{1,6}\s+\S+")
_MAJOR_OUTLINE_RE = re.compile(
    r"^(?:"
    r"(?:ARTICLE|CHAPTER|PART)\s+[IVXLC0-9]+[\.:\-\s]?"
    r"|第[一二三四五六七八九十百千0-9]+[章编部]"
    r"|[一二三四五六七八九十]+、\s*\S+"
    r")",
    re.IGNORECASE,
)
_LOCAL_OUTLINE_RE = re.compile(
    r"^(?:"
    r"(?:Section|Clause|Note|Table|Appendix|Figure|Rule|Schedule|Exhibit)\s+[A-Z0-9]+(?:\.[A-Z0-9]+)*[\.:\-\s]?"
    r"|第[一二三四五六七八九十百千0-9]+[条款项节](?:之[一二三四五六七八九十])?"
    r"|(?:附注|附录|表|图)\s*[A-Z0-9一二三四五六七八九十]+"
    r"|\d+(?:\.\d+)+\.?\s+\S+"
    r"|\d+\.\s+[A-Z\u4e00-\u9fff]"
    r")",
    re.IGNORECASE,
)
_LIST_CONTINUATION_RE = re.compile(
    r"^(?:[-*•]\s+|\([a-z0-9ivx]+\)\s+|\[[a-z0-9]+\]\s+|（[一二三四五六七八九十0-9]+）|\s{4,}\S)"
)
_CODE_LINE_RE = re.compile(
    r"^(?:def\s+|class\s+|import\s+|from\s+\S+\s+import\b|return\b|async\s+def\s+|"
    r"function\s+|const\s+|let\s+|var\s+|public\s+|private\s+|@\w+|```|\s{4,}\S)"
)

# Generic cross-reference locator syntax across Legal / Medical / Financial / RFC documents
_REF_TOKEN_EN_RE = re.compile(
    r"\b(Article|Chapter|Part|Section|Clause|Note|Table|Appendix|Figure|Rule|Schedule|Exhibit)"
    r"\s+([IVXLC]+|\d+(?:\.\d+)*|[A-Z](?:\.\d+)?)\b",
    re.IGNORECASE,
)
_REF_TOKEN_ZH_RE = re.compile(
    r"(?:第([一二三四五六七八九十百千0-9]+)([章条款节])|(附注|附录|表|图)\s*([A-Z0-9一二三四五六七八九十]+))"
)


_ZH_DIGIT_MAP = {
    "零": 0, "一": 1, "二": 2, "三": 3, "四": 4,
    "五": 5, "六": 6, "七": 7, "八": 8, "九": 9,
}


def _normalize_zh_num(token: str) -> str:
    """Normalizes simple Chinese numerals (e.g. '四' -> '4', '十二' -> '12') for cross-ref matching."""
    t = token.strip()
    if t.isdigit():
        return str(int(t))
    if t == "十":
        return "10"
    if "十" in t and all(ch in _ZH_DIGIT_MAP or ch == "十" for ch in t):
        parts = t.split("十", 1)
        tens = _ZH_DIGIT_MAP.get(parts[0], 1) if parts[0] else 1
        ones = _ZH_DIGIT_MAP.get(parts[1], 0) if parts[1] else 0
        return str(tens * 10 + ones)
    if len(t) == 1 and t in _ZH_DIGIT_MAP:
        return str(_ZH_DIGIT_MAP[t])
    return t.lower()


def _normalize_ref_pair(kind: str, identifier: str) -> str:
    k = kind.strip().lower()
    ident = _normalize_zh_num(identifier) if any("\u4e00" <= c <= "\u9fff" for c in identifier) else identifier.strip().lower()
    return f"{k}:{ident}"


def extract_section_keys(text: str) -> list[str]:
    """Extracts canonical structural anchor keys if `text` introduces a numbered heading/note/table."""
    s = text.strip()
    if not s:
        return []
    keys: list[str] = []

    m_en = _REF_TOKEN_EN_RE.match(s)
    if m_en:
        keys.append(_normalize_ref_pair(m_en.group(1), m_en.group(2)))

    m_zh = _REF_TOKEN_ZH_RE.match(s)
    if m_zh:
        if m_zh.group(1) and m_zh.group(2):
            keys.append(_normalize_ref_pair(m_zh.group(2), m_zh.group(1)))
        elif m_zh.group(3) and m_zh.group(4):
            keys.append(_normalize_ref_pair(m_zh.group(3), m_zh.group(4)))

    m_num = re.match(r"^(\d+(?:\.\d+)+)\b", s)
    if m_num:
        keys.append(f"section:{m_num.group(1).lower()}")

    return list(dict.fromkeys(keys))


def extract_cross_ref_keys(text: str) -> list[str]:
    """Extracts structural cross-references mentioned inside `text` (excluding leading self-anchor)."""
    s = text.strip()
    if not s:
        return []
    own_keys = set(extract_section_keys(s))
    refs: list[str] = []

    for m in _REF_TOKEN_EN_RE.finditer(s):
        key = _normalize_ref_pair(m.group(1), m.group(2))
        if m.start() == 0 and key in own_keys:
            continue
        prefix = s[max(0, m.start() - 6) : m.start()].lower()
        if "this " in prefix and key in own_keys:
            continue
        refs.append(key)

    for m in _REF_TOKEN_ZH_RE.finditer(s):
        if m.group(1) and m.group(2):
            key = _normalize_ref_pair(m.group(2), m.group(1))
        else:
            key = _normalize_ref_pair(m.group(3), m.group(4))
        if m.start() == 0 and key in own_keys:
            continue
        refs.append(key)

    return list(dict.fromkeys(refs))


@dataclass(frozen=True)
class StructuralGeometry:
    """Domain-agnostic typographic and layout features of an atomic unit."""

    is_markdown_heading: bool
    is_major_outline: bool
    is_local_outline: bool
    is_all_caps_title: bool
    is_short_title_like: bool
    is_list_or_indent: bool
    is_code_like: bool
    section_keys: tuple[str, ...]
    cross_ref_keys: tuple[str, ...]


_EXPLICIT_LOCAL_KEYWORD_RE = re.compile(
    r"^(?:Section|Clause|Note|Table|Appendix|Figure|Rule|Schedule|Exhibit|第|附注|附录|表|图|##)",
    re.IGNORECASE,
)
_BARE_NUMBER_PREFIX_RE = re.compile(r"^\d+(?:\.\d+)*\.?\s+")
_OPERATIVE_MODAL_RE = re.compile(
    r"\b(?:shall|must|may|agrees?|covenants?|warrants?|undertakes?|represents?|"
    r"prohibited|forbidden|unless|except|provided|notwithstanding)\b",
    re.IGNORECASE,
)


def extract_structural_geometry(text: str) -> StructuralGeometry:
    """Computes purely format/layout-based features without domain-specific lexical rules."""
    s = text.strip()
    alpha_count = len(re.findall(r"[A-Za-z\u4e00-\u9fff]", s))
    letters = [ch for ch in s if ch.isalpha()]
    upper_ratio = (sum(1 for ch in letters if ch.isupper()) / len(letters)) if letters else 0.0
    is_all_caps = (
        len(letters) >= 4
        and upper_ratio >= 0.85
        and len(s) <= 85
        and not s.endswith((".", ";", "。", "；"))
    )
    is_md = bool(_MD_HEADING_RE.match(s))
    is_major = bool(_MAJOR_OUTLINE_RE.match(s)) or is_all_caps or s.startswith("# ")

    raw_local = (not is_major) and (bool(_LOCAL_OUTLINE_RE.match(s)) or s.startswith("##"))
    is_local = False
    if raw_local and alpha_count >= 2:
        if _EXPLICIT_LOCAL_KEYWORD_RE.match(s):
            is_local = True
        else:
            m_num = _BARE_NUMBER_PREFIX_RE.match(s)
            if m_num:
                after = s[m_num.end() :].lstrip()
                starts_lower = bool(after) and ("a" <= after[0] <= "z")
                ends_clause_punct = s.endswith((";", ",", "；", "，"))
                has_modal = bool(_OPERATIVE_MODAL_RE.search(s))
                if len(s) <= 85 and not starts_lower and not ends_clause_punct and not has_modal:
                    is_local = True
            else:
                is_local = True

    is_short_title = (
        4 <= len(s) <= 68
        and (is_major or is_local or s.endswith((":", "：")))
        and not s.endswith((";", "；"))
    )
    is_list = bool(_LIST_CONTINUATION_RE.match(text))
    is_code = bool(_CODE_LINE_RE.match(text))

    return StructuralGeometry(
        is_markdown_heading=is_md,
        is_major_outline=is_major,
        is_local_outline=is_local,
        is_all_caps_title=is_all_caps,
        is_short_title_like=is_short_title,
        is_list_or_indent=is_list,
        is_code_like=is_code,
        section_keys=tuple(extract_section_keys(s)),
        cross_ref_keys=tuple(extract_cross_ref_keys(s)),
    )


def build_context_window_text(unit_texts: Sequence[str], idx: int, max_neighbor_chars: int = 160) -> str:
    """Builds contextual sequence input `[PREV] ... [CUR] ... [NEXT] ...` for neural scope classifiers."""
    prev_t = unit_texts[idx - 1].strip()[:max_neighbor_chars] if idx > 0 else "<BOS>"
    cur_t = unit_texts[idx].strip()
    next_t = unit_texts[idx + 1].strip()[:max_neighbor_chars] if idx + 1 < len(unit_texts) else "<EOS>"
    return f"[PREV] {prev_t} [CUR] {cur_t} [NEXT] {next_t}"


def canonical_role_to_id(role: str) -> int:
    return CANONICAL_SCOPE_ROLES.index(role) if role in CANONICAL_SCOPE_ROLES else 2


def id_to_canonical_role(idx: int) -> str:
    if 0 <= idx < len(CANONICAL_SCOPE_ROLES):
        return CANONICAL_SCOPE_ROLES[idx]
    return "operative"
