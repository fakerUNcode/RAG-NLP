# RAG-NLP 分阶段学习文档总路线图（从零基础到 ScopeRF-RAG v2.2）

> 本目录是 `RAG-NLP`（`ScopeRF-RAG v2.2`）仓库的**分阶段学习文档体系**。整套笔记采用“先打地基、再立问题、后拆公式、最后验数据”的四章递进结构：第 1 章重构自仓库早期归档的 `RAG项目复盘.md`，带你从零透彻理解检索增强生成（RAG）的底层原理与常见进阶技巧；第 2 至第 4 章则一步步走进本项目 `ScopeRF-RAG v2.2` 的具体研究内容、核心算法推导、四层实证证据与动手复现实践。

---

## 学习路线图

```text
[阶段一 · 地基篇] Chapter 1：从零理解 RAG 底层原理与进阶方法
    │  核心问题：大模型为什么需要“开卷考试”？原生与进阶 RAG 各自卡在哪里？
    │  关键收获：切分 / 向量化 / 流形假说 / HNSW / 语义切分 / BM25+RRF / 动态 K / HyDE / 互信息
    ▼
[阶段二 · 破题与建模篇] Chapter 2：问题定义与条件作用域图建模
    │  核心问题：通用 RAG 搬到法律、医疗、金融等强约束文档上为何会“结论反转”？
    │  关键收获：静默作用域破坏（SSB）/ 条件作用域图（CSG）/ 五类标准角色 / 去正则化可插拔解析器
    ▼
[阶段三 · 核心算法篇] Chapter 3：ScopeRF 核心算法——切分、检索与门控压缩
    │  核心问题：怎样用一张作用域图打通入库切分与推理压缩，同时避免干扰句劫持预算？
    │  关键收获：AMRF 延迟池化与 MAD 阈值 / 父锚点混合检索 / 香农留存自信息 + 凸锐化 + 保序置信度门控闭包
    ▼
[阶段四 · 实证与实战篇] Chapter 4：评测体系、四层实证与上手复现
       核心问题：这些机制在真实公开基准与单卡 RTX 5080 上到底提升了多少、代价是什么？
       关键收获：全链路指标与 PFR 裁判 / 四层证据因果归因 / 诚实边界与负结果修复 / CPU & GPU 一键复现
```

---

## 分章导航与阅读建议

| 阶段 | 章节文档 | 主要内容与前置要求 | 对应仓库源码 |
| :--- | :--- | :--- | :--- |
| **Stage 1（地基篇）** | [Chapter1_从零理解RAG底层原理与进阶方法.md](Chapter1_从零理解RAG底层原理与进阶方法.md) | 零基础友好。由原 `RAG项目复盘.md` 全面重写，包含四层底层原理、四大工程进阶、反幻觉与多轮对话、面试高频追问，以及引出本项目的三大数学前沿。 | [chunking/baselines.py](../../src/scoperf/chunking/baselines.py)、[retrieval/hybrid_rrf.py](../../src/scoperf/retrieval/hybrid_rrf.py)、[compression/baselines.py](../../src/scoperf/compression/baselines.py) |
| **Stage 2（破题与建模篇）** | [Chapter2_问题定义与条件作用域图建模.md](Chapter2_问题定义与条件作用域图建模.md) | 建议先读完 Chapter 1。拆解高约束规范文档的静默作用域破坏失效，并从零讲清条件作用域图及去正则化原型/神经两套解析器。 | [models.py](../../src/scoperf/models.py)、[scope_graph/prototypes.py](../../src/scoperf/scope_graph/prototypes.py)、[scope_graph/parser.py](../../src/scoperf/scope_graph/parser.py)、[scope_graph/trainer.py](../../src/scoperf/scope_graph/trainer.py) |
| **Stage 3（核心算法篇）** | [Chapter3_ScopeRF核心算法_切分检索与门控压缩.md](Chapter3_ScopeRF核心算法_切分检索与门控压缩.md) | 核心硬核章。对 `AMRFChunker`、`HybridRRFRetriever` 与 `ScopeRFMICompressor v2.2` 的每条核心公式做四问讲透、对比数值手算与参数作用总表。 | [chunking/amrf_chunker.py](../../src/scoperf/chunking/amrf_chunker.py)、[retrieval/hybrid_rrf.py](../../src/scoperf/retrieval/hybrid_rrf.py)、[compression/scope_rf_mic.py](../../src/scoperf/compression/scope_rf_mic.py) |
| **Stage 4（实证与实战篇）** | [Chapter4_评测体系_四层实证与上手复现.md](Chapter4_评测体系_四层实证与上手复现.md) | 实验与动手章。讲清反循环评测指标、四层实测证据（含 RTX 5080 v2.2 终验与负结果修复）、适用边界，并提供 10 秒 CPU 与 16 GB GPU 实操步骤。 | [benchmark/metrics.py](../../src/scoperf/benchmark/metrics.py)、[backends/gpu_neural.py](../../src/scoperf/backends/gpu_neural.py)、[scripts/](../../scripts/) |

---

## 本系列学习文档与其他项目文档的分工

| 文档类别 | 路径 | 面向读者与职责定位 |
| :--- | :--- | :--- |
| **分阶段学习笔记（本目录）** | `docs/learning/`（Chapter 1–4） | 面向零基础初学者与想吃透算法机制的读者，重直觉、类比、公式手算、面试追问与渐进式理解。 |
| **项目使用与一键配置手册** | [../PROJECT_GUIDE.md](../PROJECT_GUIDE.md) | 面向开发者，提供环境搭建、Python SDK 调用示例与 AI 编程助手一键配置 Prompt。 |
| **实验与验证深度报告** | [../ScopeRF-RAG_实验与验证深度报告.md](../ScopeRF-RAG_实验与验证深度报告.md) | 面向科研复盘与审稿视角，汇总完整消融矩阵、McNemar 检验、Bootstrap 置信区间与反循环审计细节。 |
| **课程结题正式报告** | [../../deliverables/ScopeRF-RAG_项目结题报告.md](../../deliverables/ScopeRF-RAG_项目结题报告.md) | 面向课程评审提交的正式学术报告终稿（另附 PDF 与 LaTeX 排版稿）。 |
| **零代码离线交互演示台** | [../../deliverables/ScopeRF-RAG_原理交互演示台.html](../../deliverables/ScopeRF-RAG_原理交互演示台.html) | 双击即可在浏览器直观拖拽滑块、观察切分能量与置信度门控闭包变化。 |
