# 3 周可执行计划：法律合同与合规条款 RAG 初始项目定型

> **阶段目标**：3 周内交付一个**代码规范、基准扎实、单卡 GPU 可一键复现、已跑出清晰 SOTA 对比与失败案例剖析**的法律合同与合规条款 RAG 初始研究项目（`ScopeRF-RAG v0.1`），为后续抽象发表论文打牢实验与工程底座。

---

## Week 1：基准固化与离线/数据管道打通（Day 1 – Day 7）

- **Day 1–2（目录定型与沙盒验证 — 本次已完成）**
  - 完成项目目录重构（`src/scoperf`、`configs/`、`data/legal_sandbox/`、`scripts/`、`tests/`）。
  - 在内置中英文法律沙盒（`msa_nda_en.txt` + `data_compliance_zh.txt`，24 题）上验证离线快跑闭环与单元测试 100% 通过。
- **Day 3–5（接入国际公开基准 LegalBench-RAG / ContractNLI）**
  - 运行并完善 `scripts/download_legalbench_rag.py`，拉取 `LegalBench-RAG`（优先 `CUAD` 与 `ContractNLI` 子集，各抽样 200–500 条作为开发/验证集）。
  - 为 `ContractNLI` 样本自动标注结构化作用域属性（条款头、是否包含 `unless / except / provided / shall not` 但书或否定词、是否有期限/金额数值），构建 **Legal Scope-Stress Subset（法律作用域压力测试集）**。
- **Day 6–7（Week 1 验收门禁 — ✅ 已达成）**
  - ✅ 数据加载器加载 14 份真实商业合同（5,476 单元）与 200 题 `LegalBench-RAG`（`contractnli` + `cuad`）仅耗时 **0.18 秒**（远低于 10 秒门禁），并同步接入 962 条 `ContractNLI` 极性 Scope-Stress 测试样本。
  - ✅ 已跑通离线基准验收表（`configs/legalbench_rag_offline.json`）：`AMRF(LP)` 相比 `FixedChar(360)` 将跨度完整率从 `12.2%` 提升至 **`77.1%`**、跨条款污染降至 **`0.0%`**、`Hybrid RRF Hit@5` 翻倍（`5.5% -> 12.0%`）；在 45% 压缩预算下，`ScopeRF-MIC` 相比 `IsolatedMI` 将父锚点闭合率 `SCR` 提升 **2.2x**（`12.1% -> 26.8%`）、但书留存率 `ESR` 提升 **3.1x**（`1.4% -> 4.3%`）。

---

## Week 2：RTX 5080 Laptop（16GB 显存）神经基线与 `ScopeRF-RAG` 核心实验（Day 8 – Day 14）

- **Day 8–9（16GB 显存 GPU 环境就绪与强基线复现）**
  - 在 RTX 5080 Laptop 上按 `requirements-gpu.txt` 安装 CUDA 12.8+ PyTorch 与推理依赖。
  - 使用 `configs/legal_gpu_16gb.json`（BF16 + `sequential_gpu_offload: true`，峰值显存 < 8GB）跑通真实神经后端（`src/scoperf/backends/gpu_neural.py`）：
    - Embedding：`BAAI/bge-m3`（或 `bge-large-en-v1.5`）
    - SLM 条件互信息打分：`Qwen/Qwen2.5-0.5B` / `Qwen/Qwen2.5-1.5B`
    - 2025 SOTA 压缩基线：`naver/provence-reranker-debertav3-v1`（ICLR 2025）与 `LLMLingua-2`
- **Day 10–12（核心创新验证与正交叠加实验）**
  - **主实验 1（切分对比）**：`FixedChar` vs `SymSemantic` vs `LateChunking` vs `AMRF(LP)`。
  - **主实验 2（压缩对比，预算 $r \in \{0.30, 0.45, 0.60\}$）**：`NoCompression` vs `AbsEntropy` vs `LLMLingua-2` vs `IsolatedMI (Qwen-0.5B)` vs `Provence (ICLR 2025)` vs **`ScopeRF-MIC`** vs **`Provence + ScopeRF 闭合层`**。
  - **关键观察点**：重点绘制 **Compression Ratio vs. ESR（但书留存率）/ SCR（父条款闭合率）** 的 Pareto 曲线，验证 `Provence` / `LLMLingua-2` 在高压缩率下出现的“静默作用域破坏”现象，以及 `ScopeRF` 的修复幅度。
- **Day 13–14（Week 2 验收门禁）**
  - ✅ 在同等压缩预算（如 45% 保留率）下，`ScopeRF-MIC` 或 `Provence + ScopeRF` 在 `SCR` 与 `ESR` 上相对原始 `Provence` / `IsolatedMI` 取得明显且稳定的提升（目标 +10% 以上绝对增益，且延迟增量可控）。

---

## Week 3：端到端生成忠实度评测、案例剖析与 v0.1 定型（Day 15 – Day 21）

- **Day 15–17（下游 LLM 生成与极性反转审计）**
  - 接入 `Qwen2.5-7B-Instruct`（或 DeepSeek/Qwen API），将压缩前后上下文喂入统一带 XML 隔离与强制溯源的 Prompt 模板。
  - 在 `ContractNLI` 与法律合规问答题上评测：
    1. **Answer Accuracy / NLI Entailment-Contradiction 准确率**
    2. **PFR（Polarity-Flip Rate）**：原始全量上下文答对，但经过某压缩器压缩后**答案极性反转**的样本占比。
    3. **端到端延迟与显存开销**（Indexing 耗时 + Retrieval 耗时 + Compression 耗时 + Generator TTFT 加速比）。
- **Day 18–19（定性错误分析与论文级素材沉淀）**
  - 挑选 5–8 个最具代表性的真实合同切片对比案例（例如：`Provence`/`IsolatedMI` 删掉 `Provided, however` 或 `Section 4.2` 导致 LLM 误判违约，而 `ScopeRF-RAG` 完整保留并正确拒答/附条件作答）。
  - 整理成结构化实验报告 `outputs/legal_v01_report.md` 与可视化图表（Pareto 曲线、按条款类型分解柱状图）。
- **Day 20–21（Week 3 验收门禁与项目定型）**
  - ✅ 所有核心实验可通过单条 CLI 命令 + 配置文件复现，随机种子与依赖版本完全锁定。
  - ✅ 形成完整的 **“现象（Silent Scope-Breaking）→ 方法（ScopeRF-RAG）→ 证据（LegalBench-RAG + ContractNLI 量化+案例）”** 闭环，做好向 Phase 2 跨领域论文抽象的接口准备。
