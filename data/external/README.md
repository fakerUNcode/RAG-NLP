# External Public Legal Benchmarks (`data/external/`)

Large public datasets are excluded from Git via `.gitignore`.
Use `scripts/download_legalbench_rag.py` to fetch and normalize them locally.

## Target Benchmarks for Phase 1 (3-Week Legal Project)

1. **LegalBench-RAG** (`CUAD`, `ContractNLI`, `MAUD`, `PrivacyQA`)
   - Character-level minimal span annotations across real commercial contracts and privacy policies.
   - Official repository / dataset release: search `zeroentropy-ai/legalbenchrag` or HuggingFace mirror.
2. **ContractNLI**
   - NDA contracts with 17 standard legal hypotheses and `Entailment / Contradiction / NotMentioned` labels.
   - Ideal for quantifying **Polarity-Flip Rate (PFR)** after context compression.

## Expected Local Directory After Running Download Script

```text
data/external/
├── legalbench_rag/
│   ├── corpus/           # Raw contract text files
│   └── benchmarks/       # cuad.json, contractnli.json, maud.json, privacy_qa.json
└── contractnli/
    └── processed.json
```
