"""Zero-dependency downloader & normalizer for LegalBench-RAG and ContractNLI (Week 1).

Downloads:
  1. Official LegalBench-RAG benchmark JSONs & referenced contract corpus files
     from HuggingFace (`awinml/legalbench-rag`).
  2. Official ContractNLI (`kiddothe2b/contract-nli/contract_nli.zip`) with
     Entailment / Contradiction / Neutral polarity labels and Scope-Stress tags.

Usage:
    python scripts/download_legalbench_rag.py --target data/external/legalbench_rag --subsets contractnli cuad --max-queries-per-subset 100
"""

from __future__ import annotations

import argparse
import concurrent.futures
import io
import json
import os
import re
import urllib.parse
import urllib.request
import zipfile
from collections import Counter
from pathlib import Path

_HF_HOST = os.environ.get("HF_ENDPOINT", "https://huggingface.co").rstrip("/")
HF_LBRAG_BASE = f"{_HF_HOST}/datasets/awinml/legalbench-rag/resolve/main"
HF_CNLI_ZIP = f"{_HF_HOST}/datasets/kiddothe2b/contract-nli/resolve/main/contract_nli.zip"

_PROVISO_RE = re.compile(
    r"\b(?:provided,?\s+however|provided\s+that|except\s+(?:as|for|that|where|when)|"
    r"unless\s+(?:otherwise|prior|expressly)|notwithstanding|subject\s+to)\b",
    re.IGNORECASE,
)
_NEGATION_RE = re.compile(
    r"\b(?:shall\s+not|must\s+not|may\s+not|not\s+grant|no\s+obligation|without\s+prior|prohibit(?:ed)?|forbidden|never)\b",
    re.IGNORECASE,
)
_NUMERICAL_RE = re.compile(
    r"(?:\b\d+\s*(?:business\s+|calendar\s+)?(?:days?|months?|years?|hours?|%|percent)\b|\$[\d,]+)",
    re.IGNORECASE,
)
_HEADER_RE = re.compile(
    r"(?:^|\n)\s*(?:ARTICLE\s+[IVXLC0-9]+|Section\s+\d+(?:\.\d+)*|\d+(?:\.\d+)*\.\s+[A-Z])",
    re.IGNORECASE,
)


def _fetch_bytes(url: str, timeout: int = 30) -> bytes:
    candidates = [url]
    if "huggingface.co" in url and "hf-mirror.com" not in url:
        candidates.append(url.replace("https://huggingface.co", "https://hf-mirror.com"))
    elif "hf-mirror.com" in url:
        candidates.append(url.replace("https://hf-mirror.com", "https://huggingface.co"))
    last_err: Exception | None = None
    for cand in candidates:
        try:
            req = urllib.request.Request(cand, headers={"User-Agent": "ScopeRF-RAG/0.2"})
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return resp.read()
        except Exception as err:
            last_err = err
    assert last_err is not None
    raise last_err


def _tag_scope_features(text: str) -> dict[str, bool]:
    return {
        "has_proviso": bool(_PROVISO_RE.search(text)),
        "has_negation": bool(_NEGATION_RE.search(text)),
        "has_numerical": bool(_NUMERICAL_RE.search(text)),
        "has_section_header": bool(_HEADER_RE.search(text)),
    }


def _select_balanced_tests(tests: list[dict], max_queries: int) -> list[dict]:
    """Deterministically selects up to `max_queries` tests, keeping diverse documents and scope-stress spans."""
    if max_queries <= 0 or len(tests) <= max_queries:
        return tests

    # Group by primary document so we don't download hundreds of giant contracts when 15-25 rich contracts suffice
    by_doc: dict[str, list[dict]] = {}
    for t in tests:
        snips = t.get("snippets", [])
        if not snips:
            continue
        fp = snips[0]["file_path"]
        by_doc.setdefault(fp, []).append(t)

    # Sort documents by (number of scope-stress queries, total queries) descending for rich coverage
    def doc_priority(item: tuple[str, list[dict]]) -> tuple[int, int, str]:
        fp, doc_tests = item
        stress_cnt = sum(
            1
            for t in doc_tests
            if any(
                _PROVISO_RE.search(s.get("answer", "")) or _NEGATION_RE.search(s.get("answer", ""))
                for s in t.get("snippets", [])
            )
        )
        return (stress_cnt, len(doc_tests), fp)

    ranked_docs = sorted(by_doc.items(), key=doc_priority, reverse=True)
    selected: list[dict] = []
    for _, doc_tests in ranked_docs:
        # Within each doc, prioritize scope-stress queries first then general queries
        doc_tests_sorted = sorted(
            doc_tests,
            key=lambda t: (
                any(_PROVISO_RE.search(s.get("answer", "")) for s in t.get("snippets", [])),
                any(_NEGATION_RE.search(s.get("answer", "")) for s in t.get("snippets", [])),
                t.get("query", ""),
            ),
            reverse=True,
        )
        for t in doc_tests_sorted:
            selected.append(t)
            if len(selected) >= max_queries:
                return selected
    return selected


def download_legalbench_rag(
    target_dir: Path,
    subsets: list[str],
    max_queries_per_subset: int,
    workers: int = 8,
) -> dict:
    bench_dir = target_dir / "benchmarks"
    corpus_dir = target_dir / "corpus"
    bench_dir.mkdir(parents=True, exist_ok=True)
    corpus_dir.mkdir(parents=True, exist_ok=True)

    needed_files: set[str] = set()
    subset_stats: dict[str, dict] = {}

    for sub in subsets:
        bench_path = bench_dir / f"{sub}.json"
        raw_url = f"{HF_LBRAG_BASE}/benchmarks/{sub}.json"
        if not bench_path.exists():
            print(f"[LegalBench-RAG] Downloading {sub}.json ...")
            bench_path.write_bytes(_fetch_bytes(raw_url, timeout=60))
        else:
            print(f"[LegalBench-RAG] Using cached {bench_path}")

        data = json.loads(bench_path.read_text(encoding="utf-8"))
        all_tests = data.get("tests", [])
        chosen_tests = _select_balanced_tests(all_tests, max_queries_per_subset)

        # Save deterministic dev subset file alongside full benchmark JSON
        dev_path = bench_dir / f"{sub}_dev.json"
        dev_path.write_text(
            json.dumps({"tests": chosen_tests}, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

        stress_counts = Counter()
        sub_files: set[str] = set()
        for t in chosen_tests:
            ans_concat = " ".join(s.get("answer", "") for s in t.get("snippets", []))
            tags = _tag_scope_features(ans_concat + " " + t.get("query", ""))
            for k, v in tags.items():
                if v:
                    stress_counts[k] += 1
            for s in t.get("snippets", []):
                fp = s["file_path"]
                needed_files.add(fp)
                sub_files.add(fp)

        subset_stats[sub] = {
            "total_available_queries": len(all_tests),
            "selected_dev_queries": len(chosen_tests),
            "unique_corpus_files": len(sub_files),
            "scope_stress_counts": dict(stress_counts),
        }

    # Download unique referenced corpus files in parallel
    to_download = [fp for fp in sorted(needed_files) if not (corpus_dir / fp).exists()]
    print(f"[LegalBench-RAG] Downloading {len(to_download)}/{len(needed_files)} unique corpus files...")

    def _download_one(rel_path: str) -> tuple[str, bool, str]:
        dest = corpus_dir / rel_path
        dest.parent.mkdir(parents=True, exist_ok=True)
        encoded = urllib.parse.quote(rel_path, safe="/")
        url = f"{HF_LBRAG_BASE}/corpus/{encoded}"
        try:
            content = _fetch_bytes(url, timeout=45)
            dest.write_bytes(content)
            return rel_path, True, ""
        except Exception as exc:
            return rel_path, False, str(exc)

    failed: list[tuple[str, str]] = []
    if to_download:
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
            for rel_path, ok, err in pool.map(_download_one, to_download):
                if not ok:
                    failed.append((rel_path, err))

    if failed:
        print(f"[WARN] {len(failed)} corpus files failed to download: {failed[:3]}")

    manifest = {
        "source": "awinml/legalbench-rag",
        "subsets": subset_stats,
        "total_unique_corpus_files": len(needed_files),
        "failed_downloads": len(failed),
    }
    (target_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return manifest


def download_contractnli_polarity(cnli_dir: Path) -> dict:
    """Downloads official ContractNLI zip and extracts Scope-Stress labeled test split for PFR evaluation."""
    cnli_dir.mkdir(parents=True, exist_ok=True)
    jsonl_path = cnli_dir / "contract_nli_v1.jsonl"
    if not jsonl_path.exists():
        print("[ContractNLI] Downloading contract_nli.zip ...")
        raw_zip = _fetch_bytes(HF_CNLI_ZIP, timeout=60)
        with zipfile.ZipFile(io.BytesIO(raw_zip)) as zf:
            jsonl_path.write_bytes(zf.read("contract_nli_v1.jsonl"))
    else:
        print(f"[ContractNLI] Using cached {jsonl_path}")

    split_counts: Counter[str] = Counter()
    test_label_counts: Counter[str] = Counter()
    stress_records: list[dict] = []

    for line in jsonl_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        subset = row.get("subset", "unknown")
        split_counts[subset] += 1
        if subset == "test":
            label = row.get("label", "unknown")
            test_label_counts[label] += 1
            tags = _tag_scope_features(row.get("premise", ""))
            if tags["has_proviso"] or tags["has_negation"] or tags["has_numerical"]:
                stress_records.append(
                    {
                        "premise": row["premise"],
                        "hypothesis": row["hypothesis"],
                        "label": label,
                        "tags": tags,
                    }
                )

    out_stress = cnli_dir / "scope_stress_test.json"
    out_stress.write_text(json.dumps(stress_records, ensure_ascii=False, indent=2), encoding="utf-8")
    summary = {
        "source": "kiddothe2b/contract-nli",
        "split_counts": dict(split_counts),
        "test_label_counts": dict(test_label_counts),
        "scope_stress_test_count": len(stress_records),
    }
    (cnli_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Download LegalBench-RAG and ContractNLI datasets.")
    parser.add_argument("--target", type=str, default="data/external/legalbench_rag")
    parser.add_argument("--contractnli-dir", type=str, default="data/external/contractnli")
    parser.add_argument("--subsets", nargs="+", default=["contractnli", "cuad"])
    parser.add_argument("--max-queries-per-subset", type=int, default=100)
    args = parser.parse_args()

    lbrag_manifest = download_legalbench_rag(
        Path(args.target),
        subsets=args.subsets,
        max_queries_per_subset=args.max_queries_per_subset,
    )
    cnli_summary = download_contractnli_polarity(Path(args.contractnli_dir))

    print("\n=== Download & Normalization Complete ===")
    print(json.dumps({"legalbench_rag": lbrag_manifest, "contractnli": cnli_summary}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
