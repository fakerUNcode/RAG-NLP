# ScopeRF-RAG: Scope-Preserving Unified Receptive Field for Legal & Normative RAG

本项目面向**强结构、强约束规范性文档 RAG**（Phase 1 聚焦**法律合同与合规条款**，Phase 2 抽象为通用顶会级科研成果），解决 2024–2026 年主流切分器与压缩器（如 `LLMLingua-2`、`EXIT`、`Provence (ICLR 2025)`）在高压缩率下广泛存在的 **静默作用域破坏（Silent Scope-Breaking）** 问题——即保留主干义务/权利句却误删上位条款头或但书/例外条款（`Provided, however` / `Except` / `但……除外`），导致下游 LLM 结论极性反转。

---

## 核心科研文档

- **总科研路线图与国际 SOTA 调研**：[docs/research_roadmap.md](docs/research_roadmap.md)
- **3 周初始项目定型计划（法律合同与合规条款 RAG）**：[docs/week1_to_week3_plan.md](docs/week1_to_week3_plan.md)
- **前期 RAG 底层原理复盘归档**：[docs/RAG项目复盘.md](docs/RAG项目复盘.md)

---

## 项目目录结构

```text
RAG-NLP/
├── README.md                              # 项目总览与快速复现指南
├── pyproject.toml                         # 包定义与可选依赖分组 ([gpu], [api], [dev])
├── requirements-gpu.txt                   # 单卡 16GB 显存 (RTX 5080 Laptop) 神经基线环境依赖
├── configs/
│   ├── legal_sandbox_offline.json         # 零 API 离线法律沙盒快跑配置
│   ├── legalbench_rag_offline.json        # Week 1 真实 LegalBench-RAG 开发集离线验收配置
│   └── legal_gpu_16gb.json                # RTX 5080 Laptop 16GB (BGE-M3 + Qwen2.5-0.5B + Provence) 配置
├── docs/
│   ├── research_roadmap.md                # 国际前沿调研与 Phase 1 → Phase 2 科研规划
│   ├── week1_to_week3_plan.md             # 3 周定型初始项目可执行清单与验收门禁
│   └── RAG项目复盘.md                      # 历史项目复盘文档
├── data/
│   ├── legal_sandbox/                     # 内置中英文合同/合规条款沙盒与 24 题压力测试集
│   └── external/                          # LegalBench-RAG / ContractNLI 外部基准存放说明
├── src/scoperf/                           # 核心科研框架源码包
│   ├── models.py                          # ScopeEdge / ReceptiveFieldMetadata / Chunk 数据模型
│   ├── backends/                          # 离线代理后端 & 单卡 GPU (BGE/Qwen/Provence) 适配器
│   ├── chunking/                          # FixedChar / SymSemantic / AMRFChunker (含作用域图提取)
│   ├── retrieval/                         # HybridRRFRetriever (Dense + BM25 + RRF)
│   ├── compression/                       # AbsEntropy / IsolatedMI / Provence 包装 & ScopeRF-MIC
│   └── benchmark/                         # F1/Pk/WD/SCR/ESR/Scope-Safe 评测指标与加载器
├── scripts/
│   ├── run_legal_prototype.py             # 法律合同与合规条款主实验脚本 (--config 切换离线/GPU)
│   ├── run_legacy_benchmark.py            # 原 rag-agent 60 题基准回归脚本
│   └── download_legalbench_rag.py         # ContractNLI / LegalBench-RAG 下载转换脚本
├── tests/                                 # 单元测试（法律作用域闭合、外部 Pruner 修复、历史回归）
├── outputs/                               # 实验输出 JSON 与报告目录（不提交大文件）
└── rag-agent/                             # 上游原始 RAG 案例仓库（Git Submodule）
```

---

## 快速复现

### 1. 离线快速验证（零外部 API，CPU 秒级跑通）
```bash
# 运行全部单元测试
python -m unittest discover -s tests -v

# 运行法律合同与合规条款初始项目主实验（含切分、检索、压缩消融与案例）
python scripts/run_legal_prototype.py --config configs/legal_sandbox_offline.json

# 运行原 rag-agent 60 题基准回归实验
python scripts/run_legacy_benchmark.py
```

### 2. Week 1 真实公开基准接入与离线验收（LegalBench-RAG + ContractNLI）
```bash
# 1) 零额外依赖下载 LegalBench-RAG (contractnli + cuad) 与官方 ContractNLI 极性集
python scripts/download_legalbench_rag.py --target data/external/legalbench_rag --subsets contractnli cuad --max-queries-per-subset 150

# 2) 运行 Week 1 真实公开基准开发集评测（切分、检索、压缩与 Scope-Stress 子集）
python scripts/run_legal_prototype.py --config configs/legalbench_rag_offline.json
```

### 3. 单卡 16GB 显存（RTX 5080 Laptop）真实神经基线复现（Week 2）
```bash
# 1) 先安装支持 Blackwell (sm_120) 的 CUDA 12.8+ PyTorch，再安装依赖
pip install -r requirements-gpu.txt

# 2) 运行单卡 16GB 显存全量实验（BF16 + 顺序显存卸载，峰值 < 8GB VRAM）
python scripts/run_legal_prototype.py --config configs/legal_gpu_16gb.json
```
