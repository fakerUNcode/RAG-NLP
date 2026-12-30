# 组员学习文档规划（2026-12-26 至 2027-01-12）

本规划面向 `RAG-NLP`（`ScopeRF-RAG v2.2`）项目组员，目标是在 **2027 年 1 月 13 日之前**完成检索增强生成（RAG）基础原理、本项目核心算法以及核心源码阅读。全周期拆为 **5 个 3 天阶段**，每个阶段严格对应 1 章 `tech-orator v5.1` 学习文档、1 份核心源码精读任务和 1 份结课作业。

> **阅读路标说明**：各章均已按概念重要性做好三级分流——标了“可按需查阅，不影响主线学习”的旁支词可放心略过；主线核心词附有大白话直觉与论文/源码引用；后续章节才展开的概念会做无痛过渡，先留个印象即可。

**元旦放假**：2027 年 1 月 1 日至 1 月 3 日休息 3 天，不安排新章节与新作业截止。**1 月 13 日之后**的科研与开发计划暂定，待 1 月 13 日阶段验收与答疑复盘后另行确认。

---

## 一、 总日历与 5 阶段排期表

| 阶段 | 日期（共 3 天） | 学习文档 | 核心源码精读范围 | 结课作业与截止时间 |
| :--- | :--- | :--- | :--- | :--- |
| **Stage 1** | 2026-12-26 – 12-28 | [Chapter 1：RAG 底层原理与进阶](Chapter1_从零理解RAG底层原理与进阶方法.md) | `chunking/baselines.py`、`retrieval/hybrid_rrf.py`、`compression/baselines.py` | [Stage 1 结课作业](assignments/Stage1_结课作业_RAG底层原理与进阶.md)（12-28 22:00） |
| **Stage 2** | 2026-12-29 – 12-31 | [Chapter 2：问题定义与条件作用域图](Chapter2_问题定义与条件作用域图建模.md) | `models.py`、`scope_graph/prototypes.py`、`scope_graph/parser.py`、`scope_graph/trainer.py` | [Stage 2 结课作业](assignments/Stage2_结课作业_问题定义与条件作用域图.md)（12-31 22:00） |
| **元旦放假** | 2027-01-01 – 01-03 | — | 放假休息，可自由回顾前两章 | 无作业截止 |
| **Stage 3** | 2027-01-04 – 01-06 | [Chapter 3：AMRF 切分与混合检索](Chapter3_AMRF切分与父锚点混合检索.md) | `chunking/amrf_chunker.py`、`retrieval/hybrid_rrf.py`、`backends/local_offline.py` | [Stage 3 结课作业](assignments/Stage3_结课作业_AMRF切分与混合检索.md)（01-06 22:00） |
| **Stage 4** | 2027-01-07 – 01-09 | [Chapter 4：ScopeRF 门控闭包压缩](Chapter4_ScopeRF门控闭包压缩算法.md) | `compression/scope_rf_mic.py`、`compression/baselines.py` | [Stage 4 结课作业](assignments/Stage4_结课作业_ScopeRF门控闭包压缩.md)（01-09 22:00） |
| **Stage 5** | 2027-01-10 – 01-12 | [Chapter 5：评测体系与四层实证](Chapter5_评测体系_四层实证与上手复现.md) | `benchmark/metrics.py`、`benchmark/legal_loader.py`、`backends/gpu_neural.py`、`tests/` | [Stage 5 结课作业](assignments/Stage5_结课作业_评测实证与全链路复现.md)（01-12 22:00） |
| **阶段验收** | 2027-01-13 及以后 | 暂定 | 组织验收与答疑复盘，后续任务另定 | 暂定 |

---

## 二、 阶段时间线示意图

```mermaid
flowchart LR
    S1["Stage 1: 12.26-12.28"] --> S2["Stage 2: 12.29-12.31"]
    S2 --> H["元旦放假: 1.1-1.3"]
    H --> S3["Stage 3: 1.4-1.6"]
    S3 --> S4["Stage 4: 1.7-1.9"]
    S4 --> S5["Stage 5: 1.10-1.12"]
    S5 --> M["1.13 验收与后续暂定"]
```

---

## 三、 每个 3 天阶段的推荐学习节奏

为了兼顾理解深度与源码阅读效率，建议每个阶段固定按“原理 → 源码 → 作业”三步推进：

1. **第 1 天（吃透原理与手算，约 1.5–2 小时）**：通读对应 Chapter 文档，亲手把核心主公式的 2 组对比算例算一遍。不要死背术语，重点回答“它解决什么故障，去掉它会怎样”。
2. **第 2 天（带着问题读源码，约 1.5–2 小时）**：对照章节末尾的“核心源码精读清单”，打开对应 `.py` 文件，逐个定位核心类与方法。在纸上或笔记里写下关键边界条件和默认参数。
3. **第 3 天（完成结课作业并自查，约 30–45 分钟）**：闭卷完成 6 道选择题和 2 道简答题（不含代码题）。做完后再对照文档末尾的参考答案查漏补缺。

---

## 四、 核心源码阅读总清单（全部位于仓库内）

| 阶段 | 源码文件 | 必读类 / 函数 |
| :--- | :--- | :--- |
| Stage 1 | [chunking/baselines.py](../../src/scoperf/chunking/baselines.py) | `FixedCharChunker`、`SymmetricSemanticChunker` |
| Stage 1 | [retrieval/hybrid_rrf.py](../../src/scoperf/retrieval/hybrid_rrf.py) | `HybridRRFRetriever.retrieve` |
| Stage 1 | [compression/baselines.py](../../src/scoperf/compression/baselines.py) | `AbsoluteEntropyCompressor`、`IsolatedMICompressor` |
| Stage 2 | [models.py](../../src/scoperf/models.py) | `ScopeEdge`、`ConditionalScopeGraph`、`ReceptiveFieldMetadata` |
| Stage 2 | [scope_graph/prototypes.py](../../src/scoperf/scope_graph/prototypes.py) | `ROLE_PROTOTYPES`、`extract_structural_geometry`、`extract_cross_ref_keys` |
| Stage 2 | [scope_graph/parser.py](../../src/scoperf/scope_graph/parser.py) | `_SparsePrototypeIndex`、`PrototypeScopeGraphParser`、`_assemble_scope_graph_from_predictions`、`NeuralScopeGraphParser` |
| Stage 2 | [scope_graph/trainer.py](../../src/scoperf/scope_graph/trainer.py) | `ScopeParserTrainer` |
| Stage 3 | [chunking/amrf_chunker.py](../../src/scoperf/chunking/amrf_chunker.py) | `AMRFChunker._compute_directional_rf_vector`、`chunk_with_graph`、`_finalize_chunks_and_graph` |
| Stage 3 | [retrieval/hybrid_rrf.py](../../src/scoperf/retrieval/hybrid_rrf.py) | `HybridRRFRetriever._indexable_text`、`index`、`retrieve` |
| Stage 3 | [backends/local_offline.py](../../src/scoperf/backends/local_offline.py) | `LocalTfidfSvdEmbedder`、`BM25Retriever`、`InterpolatedNgramEntropyScorer` |
| Stage 4 | [compression/scope_rf_mic.py](../../src/scoperf/compression/scope_rf_mic.py) | `_compute_raw_relevance`、`_compute_confidence_gate`、`_unit_utility_weights`、`_closure_bundle`、`_feasible_bundle`、`_run_ranking_preserving_pass`、`_run_greedy_pass` |
| Stage 4 | [compression/baselines.py](../../src/scoperf/compression/baselines.py) | `extract_candidate_units`、`ExternalPrunerBaseline` |
| Stage 5 | [benchmark/metrics.py](../../src/scoperf/benchmark/metrics.py) | `compute_pk_and_windowdiff`、`compute_chunking_metrics`、`compute_retrieval_metrics`、`compute_compression_metrics` |
| Stage 5 | [benchmark/legal_loader.py](../../src/scoperf/benchmark/legal_loader.py) | `load_legal_sandbox`、`load_legalbench_rag_subset`、`load_contractnli_polarity_set` |
| Stage 5 | [backends/gpu_neural.py](../../src/scoperf/backends/gpu_neural.py) | `HuggingFaceEmbedder`、`HuggingFaceCausalLMScorer`、`ProvencePrunerAdapter`、`HuggingFaceLegalJudge` |
| Stage 5 | [test_legal_scoperf.py](../../tests/test_legal_scoperf.py)、[test_scope_formalization.py](../../tests/test_scope_formalization.py) | 全量 12 项零回归测试 |

---

## 五、 结课作业要求与提交规范

1. **统一题型**：每个阶段均为 **6 道选择题 + 2 道简答题**（满分 `100` 分：4 道单选 + 2 道多选，每题 `10` 分共 `60` 分；2 道原理解析、数值手算或案例分析简答，每题 `20` 分共 `40` 分），全题库不含代码核验与终端实操题。
2. **完成方式**：新建独立 Markdown 回答文件，建议命名为 `StageX_姓名.md`，不要直接覆盖原题干文档。
3. **自查规则**：参考答案放在每份作业末尾，请先独立作答，再核对采分要点并标记错题原因。
4. **Stage 5 动手拓展（可选）**：学有余力的组员可在本机运行 `python -m unittest discover -s tests -v` 与 `python scripts/run_convincing_stress_cases.py` 加深直观印象，但不作为作业必考项或评分依据。
5. **验收标准**：全部 5 份作业在 **2027-01-12 22:00** 前完成；1 月 13 日组织统一复盘抽查，重点考察能否用自己的话讲清算法动机与源码边界。

---

## 六、 1 月 13 日之后的安排说明

2027 年 1 月 13 日及之后的实验、模型微调或新任务排期**目前暂定**。待阶段验收结束后，将结合组员掌握情况与项目进展另行发布下一阶段规划。
