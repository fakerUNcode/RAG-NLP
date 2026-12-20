# ScopeRF-RAG

**Scope-Preserving Unified Receptive Field for High-Constraint Normative RAG**

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](pyproject.toml)
[![License: MIT](https://img.shields.io/badge/License-MIT-22C55E.svg)](LICENSE)
[![Version](https://img.shields.io/badge/Version-v0.2.0-0EA5E9.svg)](pyproject.toml)
[![Core Tests](https://img.shields.io/badge/Unit_Tests-12_Passing-10B981.svg)](tests/)

**ScopeRF-RAG** 面向法律合同、医疗临床指南、金融财报与保险条款、技术 RFC/API 规范等**高约束非单调规范性文档**，解决主流 RAG 切分器与上下文压缩器（如 `LLMLingua-2`、`EXIT`、`Provence (ICLR 2025)`）在紧预算下广泛存在的 **静默作用域破坏（Silent Scope-Breaking, SSB）** 问题——即保留主干规则句，却误删上位限定头、但书/禁忌反转句或跨块引用细则，导致下游大模型输出流畅但真值极性完全反转。

---

## 核心架构（v2.0 形式化升级）

```text
原始规范文档 D = (u_1, ..., u_N)
   │
   ▼  [阶段一 · 入库构图] AMRFChunker + 可插拔 ScopeGraphParser (Prototype / DeBERTa-v3-small / ModernBERT)
      1) O(N) 单次编码延迟池化 + 非重叠双尺度定向感受野散度 (r=1, r=3)
      2) 连续概率边界能量 E(i) 与抗极值 MAD 自适应阈值（彻底移除领域硬编码正则）
      3) 生成文档级 ConditionalScopeGraph：块内 parent_of / qualifies + 跨块 refers_to 引用边
   │
   ▼  [检索期] HybridRRFRetriever（稠密向量 + BM25 + RRF k=60 + 父头增强索引）
   │
   ▼  [阶段二 · 推理压缩] ScopeRFMICompressor（独立 SLM MI 模式 或 零训练外挂 Provence / EXIT）
      1) 统一信息论比特尺度：SLM 条件互信息 I_RF(Q; u) / 外部概率剪枝器香农留存自信息 -log2(1 - p)
      2) 自适应相关性置信度门控 tau_rel（根治强干扰下加性偏置噪声劫持）
      3) 双路闭包束预算子模贪心 argmax(F(S_density), F(S_gain)) + 1-hop 跨块引用闭合
   │
   ▼  作用域完整的高密度 <context> -> 下游 LLM 忠实推理
```

---

## 实验验证总览（严格区分四层证据边界）

我们坚持**反循环论证与透明评测原则**，完整数据、统计检验与失败边界详见 [实验与验证深度报告](docs/ScopeRF-RAG_实验与验证深度报告.md)：

1. **证据层 1｜真实公开基准全 4 子集反循环实测（Apple M1 Pro 本机实跑，`scripts/run_real_public_benchmark.py`）**
   - **`LegalBench-RAG` 全 4 子集（`CUAD / ContractNLI / MAUD / PrivacyQA`，37 份真实文档、18,420 单元、600 题，纯官方人工字符跨度、零正则伪金标）**：`AMRF v2 (LP)` 将多句官方证据原子完整率由 `FixedChar` 的 `0.7%`、`SymSemantic` 的 `11.8%` 提升至 **`17.1%`（24.4× 固定切分）**，混合检索 `Recall@5`（`4.4%`）与 `NDCG@5`（`0.0242`，+77% vs FixedChar）双双居首，并无监督抽出 **`920` 条真实限定边** 与 **`2,864` 条真实跨块引用边**。
   - **完整组件消融与扩展性**：真实合同 $N=100 \to 2{,}400$ 实测 $O(N)$ 延迟池化减少 **`5.0×` 编码次数**、提速 **`3.50×–3.95×`**；5 组跨度门控超参 $(\tau_{\text{abs}}, \tau_{\text{frac}})$ 安全率全稳在 **`90.2%`**；双路子模贪心较单路密度贪心净增 **`+4.5 pp`**（`74.5% → 79.0%`）。
   - **诚实边界发现（适用前提）**：在真实 `LegalBench-RAG` 与零假标题 `ContractNLI`（$N=257$）上，弱离线 N-gram 打分器下 `v2` 虽稳定优于 `v1` 旧加性偏置，但因词袋模型缺乏语义区分度、假阳性闭包消耗预算而落后于 `IsolatedMI`（$p=0.024$），实证确立了“ScopeRF 闭包解码层需搭配具备语义区分力的神经打分器”的工程前提。
2. **证据层 2｜$N = 1{,}000$ 跨领域无循环压力基准（本地 CPU 10 秒一键复现，`seed=2026`）**
   - **高干扰 4 领域消融（Suite A，$N = 400$，法律/医疗/金融/RFC 各 100 题，$r = 0.40$）**：作用域安全率从 `RawPruner` 的 **`9.2%`**、`v1 旧加性偏置` 的 **`23.2%`** 跃升至 **`v2 置信度门控双路子模` 的 `90.2%`**（`[87.5%, 93.0%]`，McNemar `268 胜 0 负`，$p = 4.2 \times 10^{-81}$）；极紧预算 $r = 0.30$ 下干扰劫持率由 `88.0%` 降至 **`23.8%`**。
   - **无 `Section` 标题凌乱正文（Suite B，$N = 200$，$r = 0.35$）**：安全率由 `12.0%` 提升至 **`91.5%`**（$p = 2.7 \times 10^{-48}$）；**四领域跨块 1-hop 引用闭合（Suite C，$N = 200$）**：被引用细则留存率由 `7.0%` 提升至 **`100.0%`**（$p = 2.0 \times 10^{-56}$）；**维基百科无退化对照（Suite D，$N = 200$）**：**`0.0%` 退化**，延迟仅增 `+0.08 ms`。
   - *边界透明声明*：该本地 CPU 压力基准采用标定参数化剪枝模拟器测试 `AMRF v2 + ScopeRF-MIC v2` 的算法机制行为，同时真实暴露了离线原型解析器在隐式条件句上约 `8.5%` 的漏检天花板。
3. **证据层 3｜单卡 RTX 5080（16 GB）真实神经模型实测（Phase 1 归档）**
   - 在真实 `LegalBench-RAG`（`BAAI/bge-base-en-v1.5` + `Qwen2.5-0.5B` + `Provence ICLR 2025`）上，外挂 `ScopeRF` 将官方人工标注跨度留存率 `EvidRet` 由 `35.1%` 提升至 **`42.3%`**；端到端 `Qwen3-4B` 推理加速 **`1.69×`**。同时在报告中诚实复盘了 Phase 1 的 4 项评测局限与旧加性偏置负结果。
4. **证据层 4｜单卡 RTX 5080（Studio `621.47`）零假标题 $N = 207$ 实测终验（v2.2）**
   - 升级为**保序置信度门控闭包**（启用凸锐化 `score_sharpening=2.0` + 关闭误伤性 `redundancy_penalty=0.0` + 消除裸编号假锚点）后，已在 RTX 5080 上跑完 [scripts/run_rigorous_gpu_eval.py](scripts/run_rigorous_gpu_eval.py)（汇总见 [deliverables/rigorous_gpu_verification_v2_summary.json](deliverables/rigorous_gpu_verification_v2_summary.json)）：
     - **`N=207` 零人工标题 `ContractNLI`**：`ScopeRF-MIC-v2` 较修复前提升 **`+4.8 pp`（`52.2% → 57.0%`）**、PFR 降 **`-9.9 pp`（`29.0% → 19.1%`）**；`Provence+ScopeRF-v2-Gated` 取得 **`64.7%` / PFR `13.0%`**（胜 `v1-Legacy` 11-6，与 `Provence-Raw` 持平 PFR 且统计无退化 $p = 0.6875$）。
     - **同套 `Stage A/B/C` 复跑**：`AMRF v2.2` 完整率 **`87.3%`**、`Dense Hit@5 = 17.5% / NDCG@5 = 0.052` 居首；真实 `LegalBench-RAG`（19 题）上 `Provence+ScopeRF v2.2` 但书留存率由 `36.4%` 提升至 **`45.5%`**（`EvidRet 48.4% → 49.7%`）；48 题 `ContractNLI` 较 Phase 1 Acc **`60.4% → 62.5%`**、PFR **`17.9% → 10.7%`**。
   - **课程仓截断说明**：本仓库（`RAG-NLP`）已作为课程结题交付物完整归档（终版报告见 [deliverables/ScopeRF-RAG_项目结题报告.pdf](deliverables/ScopeRF-RAG_项目结题报告.pdf)）；后续 ACL/EMNLP 独立科研阶段（P1–P3）已迁至独立仓库 `ScopeRF-RAG-Research`。

---

## 30 秒快速开始

```bash
# 1. 创建虚拟环境并安装核心包（仅依赖 numpy，零外部下载）
python3 -m venv .venv
source .venv/bin/activate
pip install -i https://pypi.tuna.tsinghua.edu.cn/simple -e .

# 2. 运行全量回归与形式化单元测试
python -m unittest discover -s tests -v

# 3. 运行 N=1,000 跨领域无循环压力基准（约 10 秒）
python scripts/run_convincing_stress_cases.py

# 4. 运行双语法律沙盒端到端基线
python scripts/run_legal_prototype.py --config configs/legal_sandbox_offline.json
```

### 一键配置 Prompt（复制给 AI 编程助手）

> 直接粘贴至 Antigravity / Cursor / Claude Code / Codex 即可自动完成本地配置与验证（GPU 完整版 Prompt 见 [docs/PROJECT_GUIDE.md](docs/PROJECT_GUIDE.md)）：

```text
请帮我在当前仓库创建 `.venv` 虚拟环境，优先用清华源执行 `pip install -e .`（不下载大模型权重），然后依次运行 `python -m unittest discover -s tests -v`、`python scripts/run_legal_prototype.py --config configs/legal_sandbox_offline.json` 和 `python scripts/run_convincing_stress_cases.py`，最后向我汇总测试通过情况与 N=1,000 基准核心指标。
```

---

## 核心文档导航

- **RTX 5080 主机接续任务交接文档（GPU P0–P3 计划与一键接续 Prompt）**：[docs/HANDOFF_RTX5080_TASKS.md](docs/HANDOFF_RTX5080_TASKS.md)
- **项目使用指南与一键配置 Prompt（CPU / GPU / SDK / FAQ）**：[docs/PROJECT_GUIDE.md](docs/PROJECT_GUIDE.md)
- **完整实验、反循环审计与跨领域验证深度报告（v2.0）**：[docs/ScopeRF-RAG_实验与验证深度报告.md](docs/ScopeRF-RAG_实验与验证深度报告.md)
- **顶会投稿科研规划与 12 周路线图（ACL / EMNLP / NAACL）**：[docs/research_roadmap.md](docs/research_roadmap.md)
- **开源贡献指南与评测诚信规范**：[CONTRIBUTING.md](CONTRIBUTING.md)
- **开源许可证**：[LICENSE](LICENSE)（MIT）

---

## 仓库目录结构

```text
RAG-NLP/
├── README.md                              # 项目主页、架构总览与快速复现
├── LICENSE                                # MIT 开源许可证
├── CONTRIBUTING.md                        # 贡献规范与反循环评测准则
├── pyproject.toml                         # 包元数据与可选依赖分组 ([gpu], [api], [dev])
├── requirements-gpu.txt                   # 单卡 16GB GPU (RTX 5080 / 4090 / A100) 依赖
├── configs/                               # 离线沙盒 / LegalBench-RAG / 单卡 GPU 配置
├── data/
│   ├── legal_sandbox/                     # 内置中英文双语法律合规沙盒（24 题）
│   └── external/                          # 公开基准（LegalBench-RAG / ContractNLI）下载说明
├── docs/
│   ├── PROJECT_GUIDE.md                   # 完整使用指南、SDK 示例与一键配置 Prompt
│   ├── ScopeRF-RAG_实验与验证深度报告.md   # 三层证据实验报告与方法论诚实审计
│   └── research_roadmap.md                # ACL/EMNLP/NAACL 顶会 12 周科研路线图
├── src/scoperf/
│   ├── models.py                          # ConditionalScopeGraph / ScopeEdge / 五类规范角色
│   ├── backends/                          # 离线代理后端 & 单卡 16GB GPU 神经适配器
│   ├── scope_graph/                       # 离线双视角原型解析器 + DeBERTa/ModernBERT 解析与训练器
│   ├── chunking/                          # FixedChar / SymSemantic / 去正则化 AMRFChunker
│   ├── retrieval/                         # HybridRRFRetriever (Dense + BM25 + RRF)
│   ├── compression/                       # AbsEntropy / IsolatedMI / Provence 包装 & ScopeRF-MIC v2
│   └── benchmark/                         # 数据加载器与 F1 / Pk / WD / SCR / ESR / Safe 评测指标
├── scripts/
│   ├── run_real_public_benchmark.py       # 本机真实 LegalBench-RAG 全 4 子集 + ContractNLI + 消融脚本
│   ├── run_convincing_stress_cases.py     # N=1,000 无循环跨领域压力基准（自带 McNemar + Bootstrap CI）
│   ├── run_rigorous_gpu_eval.py           # 单卡 GPU 零假标题 N=300 ContractNLI 反循环终验脚本
│   ├── run_legal_prototype.py             # 配置驱动法律原型实验入口
│   ├── run_gpu_week2_week3.py             # RTX 5080 三阶段实验归档复现脚本
│   ├── download_legalbench_rag.py         # 零额外依赖公开基准下载与标准化脚本
│   └── live_demo_server.py                # 本地实时交互式算法演示服务
├── tests/                                 # 零回归单元测试与 v2.0 形式化专项测试
└── deliverables/                          # 阶段汇报报告、演示台与历史 GPU 结果归档
```

---

## Citation

如果本项目对你的研究或工程实践有所帮助，欢迎引用：

```bibtex
@misc{scoperf_rag_2026,
  title        = {ScopeRF-RAG: Conditional Scope Graphs and Confidence-Gated Submodular Compression for High-Constraint Normative RAG},
  author       = {ScopeRF-RAG Contributors},
  year         = {2026},
  howpublished = {\url{https://github.com/your-org/ScopeRF-RAG}},
  note         = {v0.2.0}
}
```
