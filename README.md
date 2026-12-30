# ScopeRF-RAG

**Scope-Preserving Unified Receptive Field for High-Constraint Normative RAG**

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](pyproject.toml)
[![License: MIT](https://img.shields.io/badge/License-MIT-22C55E.svg)](LICENSE)
[![Version](https://img.shields.io/badge/Version-v2.2_Course_Final-0EA5E9.svg)](pyproject.toml)
[![Core Tests](https://img.shields.io/badge/Unit_Tests-12_Passing-10B981.svg)](tests/)

**ScopeRF-RAG** 面向法律合同、医疗临床指南、金融保险条款与技术 API 规范等**高约束非单调规范性文档**，用于解决主流 RAG 切分器与上下文压缩器（如 `LLMLingua-2`、`EXIT`、`Provence (ICLR 2025)`）在紧预算下广泛存在的 **静默作用域破坏（Silent Scope-Breaking, SSB）** 问题——即保留主干规则句，却误删上位限定头、但书/例外反转句或跨块引用细则，导致大模型输出流畅但结论极性完全反转。

> **仓库归档说明**：本仓库（`RAG-NLP`）为课程项目结题终版（v2.2），包含完整代码、实测数据、交互演示与结题报告交付物；后续面向顶会（ACL/EMNLP）的独立科研阶段（P1–P3）已迁至独立仓库 `ScopeRF-RAG-Research`。

---

## 核心架构（v2.2 保序置信度门控闭包）

```text
原始规范文档 D = (u_1, ..., u_N)
   │
   ▼  [阶段一 · 入库构图] AMRFChunker + ScopeGraphParser (Prototype / DeBERTa-v3 / ModernBERT)
      1) O(N) 单次编码延迟池化 + 非重叠双尺度定向感受野散度 (r=1, r=3)
      2) 连续概率边界能量 E(i) + 抗极值 MAD 自适应阈值（无领域硬编码正则）
      3) 构建文档级 ConditionalScopeGraph：块内 parent_of / qualifies + 跨块 refers_to 引用边
   │
   ▼  [检索期] HybridRRFRetriever（稠密向量 + BM25 + RRF k=60 + 父头增强索引）
   │
   ▼  [阶段二 · 推理压缩] ScopeRFMICompressor（独立 SLM MI 或零训练外挂 Provence / EXIT）
      1) 统一信息论比特尺度：SLM 条件互信息 / 外部剪枝器香农留存自信息 -log2(1 - p)
      2) 保序置信度门控闭包（凸锐化 score_sharpening=2.0 + 平滑密度代价 + 禁用误伤冗余惩罚）
      3) 双路闭包束预算子模贪心 + 1-hop 跨块引用闭合
   │
   ▼  作用域完整的高密度 <context> -> 下游 LLM 忠实推理
```

---

## 一、环境安装

### 1. 基础 CPU 离线环境（推荐，仅依赖 `numpy`，10 秒完成）

适合运行单元测试、本地实时交互演示、离线沙盒与 `N=1,000` 跨领域压力基准，无需下载任何大模型权重。

**Windows (PowerShell)：**

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -i https://pypi.tuna.tsinghua.edu.cn/simple -e .
```

**macOS / Linux / WSL2：**

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -i https://pypi.tuna.tsinghua.edu.cn/simple -e .
```

### 2. 可选：单卡 16 GB GPU 神经模型环境（RTX 5080 / 4080 / 4090 / A100）

如需复现 `BAAI/bge-m3`、`Qwen/Qwen2.5-0.5B`、`Provence (ICLR 2025)` 与 `Qwen/Qwen3-4B` 的真实 GPU 评测：

```bash
# 1) 安装支持当前显卡的 PyTorch（RTX 5080 Blackwell sm_120 需 CUDA 12.8+）
pip install --pre torch --index-url https://download.pytorch.org/whl/cu128

# 2) 使用清华镜像安装神经模型与评测依赖
pip install -i https://pypi.tuna.tsinghua.edu.cn/simple -r requirements-gpu.txt
pip install -e . --no-deps
```

国内拉取 Hugging Face 公开数据集或模型权重前，建议设置镜像环境变量：

- Windows PowerShell：`$env:HF_ENDPOINT="https://hf-mirror.com"`
- Linux / macOS / WSL2：`export HF_ENDPOINT=https://hf-mirror.com`

---

## 二、交互演示

项目提供两种开箱即用的可视化演示方式：

### 方式 1：本地实时算法演示服务（调用真实 Python 引擎）

在浏览器中实时输入条款文本、切换切分器与压缩预算，后端直接运行 `AMRFChunker`、`ConditionalScopeGraph` 与 `ScopeRFMICompressor` 并实时返回可视化对比结果：

- **Windows**：直接双击根目录 [启动实时算法演示.bat](启动实时算法演示.bat)，或在终端执行：

```powershell
python scripts/live_demo_server.py --port 18765
```

- **macOS / Linux**：

```bash
bash scripts/run_live_demo.sh
```

启动后自动打开 `http://127.0.0.1:18765`（仅启动后端服务而不自动拉起浏览器时，可追加 `--no-browser` 参数）。

### 方式 2：零依赖单文件离线交互台（无需安装 Python）

直接用任意现代浏览器双击打开 [deliverables/ScopeRF-RAG_原理交互演示台.html](deliverables/ScopeRF-RAG_原理交互演示台.html)，即可交互式体验作用域破缺现象、AMRF 边界能量曲线与置信度门控闭包压缩机制。

---

## 三、实验复现指南

按算力需求分为三个层级，全部命令均可在仓库根目录直接运行：

### Level 1｜10 秒 CPU 离线复现（无需网络与 GPU）

```bash
# 1. 运行中英文双语法律合规沙盒（24 题端到端切分 + 检索 + 压缩）
python scripts/run_legal_prototype.py --config configs/legal_sandbox_offline.json

# 2. 运行 N=1,000 跨领域无循环压力基准（seed=2026，含 McNemar 检验与 Bootstrap 95% CI）
python scripts/run_convincing_stress_cases.py
```

沙盒结果写入 `outputs/`；`N=1,000` 压力基准约 10 秒完成，输出 4 套套件（Suite A–D）的完整安全率、干扰劫持率与显著性检验结果。

### Level 2｜公开数据集下载与真实基准复现

```bash
# 1. 下载并标准化 LegalBench-RAG 与 ContractNLI 公开数据集（国内镜像）
# Windows PowerShell 请先执行: $env:HF_ENDPOINT="https://hf-mirror.com"
HF_ENDPOINT=https://hf-mirror.com python scripts/download_legalbench_rag.py \
  --subsets contractnli cuad --max-queries-per-subset 100

# 2. 运行真实 LegalBench-RAG 全 4 子集 + 扩展性与组件消融评测
python scripts/run_real_public_benchmark.py
```

### Level 3｜单卡 16 GB GPU 完整神经模型复现（RTX 5080 约 7.5 分钟）

```bash
# 1. 零人工标题 ContractNLI 反循环终验（v2.2 保序置信度门控闭包，Qwen3-4B 裁判）
HF_ENDPOINT=https://hf-mirror.com python scripts/run_rigorous_gpu_eval.py \
  --max-cnli 300 --budget 0.45 --device cuda --dtype bfloat16 \
  --judge-model Qwen/Qwen3-4B

# 2. 完整三阶段 GPU 实验（Stage A 法律沙盒 + Stage B 真实 LegalBench-RAG + Stage C 48 题 ContractNLI）
HF_ENDPOINT=https://hf-mirror.com python scripts/run_gpu_week2_week3.py
```

RTX 5080（NVIDIA Studio `621.47` + CUDA 12.8）实测结果已直接归档至 [deliverables/rigorous_gpu_verification_v2_summary.json](deliverables/rigorous_gpu_verification_v2_summary.json) 与 [deliverables/week2_week3_gpu_rtx5080_results.json](deliverables/week2_week3_gpu_rtx5080_results.json)。

---

## 四、测试说明

运行全量单元测试与 v2.2 零回归门禁（仅需 CPU，耗时小于 2 秒）：

```bash
python -m unittest discover -s tests -v
```

| 测试文件 | 覆盖范围 | 关键验证目标 |
| :--- | :--- | :--- |
| [tests/test_legal_scoperf.py](tests/test_legal_scoperf.py) | 基础核心流水线与双语沙盒 | `AMRFChunker` 非对称切分、`HybridRRFRetriever` 混合检索、端到端沙盒冒烟与指标计算 |
| [tests/test_scope_formalization.py](tests/test_scope_formalization.py) | v2.2 形式化组件与零回归防线 | MAD 边界自适应阈值、置信度门控双路子模闭包、1-hop 跨块引用闭合、凸锐化防短碎片堆砌、编号正文条款防误判锚点 |

**预期输出**：最后一行显示 `Ran 12 tests in <0.5s` 与 `OK`（全部 12 项测试通过）。

---

## 五、核心实验结果与报告交付物

### 四层证据实测摘要

| 证据层 | 评测基准与环境 | 核心实测结论 |
| :--- | :--- | :--- |
| **层 1｜真实公开基准** | `LegalBench-RAG` 全 4 子集（37 文档 / 18,420 单元 / 600 题，纯官方人工标注） | `AMRF v2` 官方多句证据完整率达 **17.1%**（固定切分 0.7% 的 **24.4x**），混合检索 `Recall@5=4.4%`、`NDCG@5=0.0242`（+77%）居首；无监督抽取 920 条限定边与 2,864 条跨块引用边 |
| **层 2｜跨领域压力基准** | `N=1,000`（法律/医疗/金融/RFC + 无标题正文 + 跨块引用 + Wiki 对照，CPU 10 秒复现） | Suite A 作用域安全率由 `9.2%` 提升至 **91.5%**（v2.2）；Suite B 无标题正文 **91.5%**；Suite C 跨块引用留存 **100.0%**；Suite D Wiki 对照 **0.0% 退化**（+0.08 ms） |
| **层 3｜GPU Phase 1 归档** | RTX 5080（`bge-base` + `Qwen2.5-0.5B` + `Provence` + `Qwen3-4B`） | 真实 `LegalBench-RAG` 证据留存率 `35.1% -> 42.3%`，`Qwen3-4B` 推理加速 **1.69x**；并诚实记录了旧版加性偏置在强干扰下的局限 |
| **层 4｜GPU v2.2 终验** | RTX 5080 零人工标题 `ContractNLI`（`N=207`）+ 全流程复跑（7.5 分钟） | `ScopeRF-MIC-v2` 准确率较修复前提升 **+4.8 pp**（`52.2% -> 57.0%`）、极性翻转率 PFR 下降 **-9.9 pp**（`29.0% -> 19.1%`）；`Provence+ScopeRF-v2-Gated` 达 **64.7% / PFR 13.0%**（11 胜 6 负优于旧版）；`LegalBench-RAG` 但书留存率由 `36.4%` 提升至 **45.5%** |

### 报告与交付物清单

| 类别 | 文件路径 | 说明 |
| :--- | :--- | :--- |
| **课程结题报告（终版）** | [deliverables/ScopeRF-RAG_项目结题报告.pdf](deliverables/ScopeRF-RAG_项目结题报告.pdf) / [.md](deliverables/ScopeRF-RAG_项目结题报告.md) | 9 页 A4 排版课程提交版终稿，涵盖背景动机、v2.2 算法推导、四层实测、失败边界与个人/分工总结 |
| **实验与验证深度报告** | [docs/ScopeRF-RAG_实验与验证深度报告.md](docs/ScopeRF-RAG_实验与验证深度报告.md) | 完整数据表、McNemar/Bootstrap 统计检验、组件消融与反循环方法论审计 |
| **分阶段学习文档** | [docs/learning/README.md](docs/learning/README.md) | 按 `tech-orator v5.1` 重写的 5 章教程（Chapter 1–5）、组员日程规划 [STUDY_PLAN.md](docs/learning/STUDY_PLAN.md)（12.26–1.12，元旦 1.1–1.3 放假）及 `assignments/` 5 份结课作业 |
| **汇报答辩 PPT** | [deliverables/7 面向法律合规 RAG 的作用域保真局部感受野切分与压缩研究.pptx](deliverables/7%20面向法律合规%20RAG%20的作用域保真局部感受野切分与压缩研究.pptx) | 机制优先答辩演示文稿（另附 [旁注知识点版](deliverables/7%20面向法律合规%20RAG%20的作用域保真局部感受野切分与压缩研究_旁注知识点版.pptx) 供答辩备考） |
| **7 分钟答辩演讲稿** | [deliverables/ScopeRF-RAG_7分钟演讲稿.pdf](deliverables/ScopeRF-RAG_7分钟演讲稿.pdf) / [.md](deliverables/ScopeRF-RAG_7分钟演讲稿.md) | 与答辩 PPT 逐页对齐的口播逐字稿 |
| **GPU 实测汇总数据** | [deliverables/rigorous_gpu_verification_v2_summary.json](deliverables/rigorous_gpu_verification_v2_summary.json) | RTX 5080 v2.2 终验结构化指标存档（含 Phase 1 历史存档 `week2_week3_gpu_rtx5080_results.json`） |
| **工程与科研文档** | [docs/PROJECT_GUIDE.md](docs/PROJECT_GUIDE.md) / [docs/research_roadmap.md](docs/research_roadmap.md) / [docs/research/README.md](docs/research/README.md) / [CONTRIBUTING.md](CONTRIBUTING.md) | 完整使用指南、SDK 调用示例、顶会 12 周科研路线图、衍生 RAG 算法问题谱系与反循环评测规范 |

---

## 六、仓库目录结构

```text
RAG-NLP/
├── README.md                              # 项目主页：安装、演示、复现、测试与报告导航
├── 启动实时算法演示.bat                    # Windows 双击一键启动本地实时演示服务
├── pyproject.toml                         # 核心包元数据与可选依赖分组 ([gpu], [api], [dev])
├── requirements-gpu.txt                   # 单卡 16 GB GPU 神经模型依赖清单
├── LICENSE / CONTRIBUTING.md              # MIT 许可证与反循环评测贡献规范
├── configs/                               # 离线沙盒 / LegalBench-RAG / 单卡 GPU 配置
├── data/
│   ├── legal_sandbox/                     # 内置中英文双语法律合规沙盒（24 题）
│   └── external/                          # 公开基准（LegalBench-RAG / ContractNLI）下载说明
├── src/scoperf/
│   ├── models.py                          # ConditionalScopeGraph / ScopeEdge / 五类规范角色
│   ├── backends/                          # 离线代理后端 & 单卡 16 GB GPU 神经适配器
│   ├── scope_graph/                       # 离线双视角原型解析器 + DeBERTa/ModernBERT 训练与推理
│   ├── chunking/                          # FixedChar / SymSemantic / 去正则化 AMRFChunker
│   ├── retrieval/                         # HybridRRFRetriever (Dense + BM25 + RRF)
│   ├── compression/                       # AbsEntropy / IsolatedMI / Provence 包装 & ScopeRF-MIC v2.2
│   └── benchmark/                         # 数据加载器与 F1 / Pk / WD / SCR / ESR / Safe 评测指标
├── scripts/                               # 实时演示、公开基准下载、离线压测与 GPU 评测脚本
├── tests/                                 # 12 项核心与 v2.2 形式化零回归单元测试
├── docs/
│   ├── learning/                          # tech-orator v5.1 5 章学习文档、STUDY_PLAN.md 与 assignments/ 结课作业
│   ├── research/                          # 衍生 RAG 算法问题谱系与后续立项专题分析
│   └── ...                                # 实验深度报告、使用指南与科研路线图
└── deliverables/                          # 课程结题报告 PDF/MD、答辩 PPT、演讲稿、交互台与 GPU 结果
```

### AI 编程助手一键配置 Prompt

直接复制以下指令给 Antigravity / Cursor / Claude Code / Codex，即可自动完成环境搭建与离线复现验证：

```text
请帮我在当前仓库创建 `.venv` 虚拟环境，优先使用清华源执行 `pip install -e .`（不下载大模型权重），然后依次运行 `python -m unittest discover -s tests -v`、`python scripts/run_legal_prototype.py --config configs/legal_sandbox_offline.json` 和 `python scripts/run_convincing_stress_cases.py`，最后向我汇总测试通过情况与 N=1,000 基准核心指标。
```

---


## Citation

如果本项目对你的研究或工程实践有所帮助，欢迎引用：

```bibtex
@misc{scoperf_rag_2026,
  title        = {ScopeRF-RAG: Conditional Scope Graphs and Confidence-Gated Submodular Compression for High-Constraint Normative RAG},
  author       = {ScopeRF-RAG Contributors},
  year         = {2026},
  howpublished = {\url{https://github.com/fakerUNcode/RAG-NLP}},
  note         = {v2.2}
}
```
