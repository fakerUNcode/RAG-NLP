# ScopeRF-RAG 项目使用指南与一键配置 Prompt

本指南提供从零环境搭建到完整实验复现、Python SDK 集成、实时交互演示以及单卡 16 GB GPU 神经验证的全流程手册，并附带可直接粘贴给 AI 编程助手（Antigravity / Cursor / Claude Code / Codex）的**一键配置 Prompt**。

---

## 一、 一键配置 Prompt（直接复制给 AI 编程助手）

### Prompt A：零 GPU 本地 CPU 一键配置与 $N = 1{,}000$ 跨领域基准复现

将下方整段提示词直接复制给任意 AI 编程助手，即可在 macOS / Linux / Windows 上自动完成虚拟环境初始化、依赖安装、单元测试和全部离线基准复现：

```text
请帮我在当前目录配置并验证 ScopeRF-RAG 项目的本地 CPU 运行环境（不下载大模型权重）：
1. 检查 Python 版本（要求 >= 3.10），在仓库根目录创建虚拟环境 `.venv` 并激活。
2. 优先使用境内镜像源安装核心依赖：
   pip install -i https://pypi.tuna.tsinghua.edu.cn/simple -e .
3. 依次执行以下验证命令并向我汇报核心指标结果：
   - 单元测试：python -m unittest discover -s tests -v
   - 双语法律沙盒全流程：python scripts/run_legal_prototype.py --config configs/legal_sandbox_offline.json
   - N=1,000 无循环跨领域压力基准：python scripts/run_convincing_stress_cases.py
4. 若全部通过，告诉我如何启动本地交互式算法演示服务（scripts/live_demo_server.py）。
```

### Prompt B：单卡 16 GB+ GPU / 云卡反循环真实神经实验一键配置

将下方提示词复制给拥有 CUDA GPU（如 RTX 5080 / 4090 / A100）的开发环境 AI 助手：

```text
请帮我在当前 CUDA GPU 环境配置 ScopeRF-RAG v2.0 并执行反循环真实神经模型评测：
1. 检查 `nvidia-smi` 显存与 CUDA 版本；如在境内网络，设置：
   export HF_ENDPOINT=https://hf-mirror.com
2. 创建并激活 `.venv` 后，先安装匹配当前 CUDA 版本的 PyTorch（RTX 5080 Blackwell 需 CUDA 12.8+），再通过清华源安装：
   pip install -i https://pypi.tuna.tsinghua.edu.cn/simple -r requirements-gpu.txt
   pip install --no-deps -e .
3. 下载公开基准 LegalBench-RAG 与 ContractNLI 极性集（请先向我确认磁盘空间后再下载）：
   python scripts/download_legalbench_rag.py --target data/external/legalbench_rag --subsets contractnli cuad --max-queries-per-subset 200
4. 先运行单元测试 `python -m unittest discover -s tests -v` 确认零回归。
5. 执行零假标题、大样本反循环 GPU 终验脚本（BF16 顺序卸载，峰值显存 < 10 GB）：
   python scripts/run_rigorous_gpu_eval.py --max-cnli 300 --budget 0.45 --embed-model BAAI/bge-m3 --judge-model Qwen/Qwen2.5-7B-Instruct
6. 完成后汇总 `outputs/rigorous_gpu_verification_v2.json` 中的 Accuracy、PFR、95% Bootstrap CI 与 McNemar 检验 p 值。
```

---

## 二、 环境要求与手动安装

### 2.1 最低离线 CPU 环境（30 秒跑通）

- **操作系统**：macOS / Linux / Windows 10/11
- **Python**：`>= 3.10`（已在 Python 3.12 与 Python 3.14 下实测通过）
- **核心依赖**：仅需 `numpy>=1.26.0`（零外部 API、零模型下载）

```bash
git clone <your-repo-url> RAG-NLP
cd RAG-NLP
python3 -m venv .venv
source .venv/bin/activate        # Windows PowerShell: .venv\Scripts\Activate.ps1

# 境内推荐清华镜像源
pip install -i https://pypi.tuna.tsinghua.edu.cn/simple -e .
```

### 2.2 单卡 16 GB GPU 神经环境（RTX 5080 / 4080 / 4090 / A100）

```bash
# 1. 若使用 RTX 5080（Blackwell sm_120），请先安装 CUDA 12.8+ PyTorch：
pip install torch --index-url https://download.pytorch.org/whl/cu128

# 2. 安装神经推理与压缩基线依赖（Transformers / Provence / BGE / Qwen）
pip install -i https://pypi.tuna.tsinghua.edu.cn/simple -r requirements-gpu.txt
pip install --no-deps -e .

# 3. 境内网络推荐配置 HuggingFace 镜像与自定义缓存目录（避免占满系统盘）
export HF_ENDPOINT=https://hf-mirror.com
export HF_HOME=/path/to/large_disk/hf_cache
```

---

## 三、 四大核心使用场景

### 场景 1：零成本本地快速复现（单元测试 + 沙盒 + $N = 1{,}000$ 压力基准）

```bash
# 1. 运行全量回归与 v2.0 形式化单元测试（应全通过）
python -m unittest discover -s tests -v

# 2. 运行双语法律沙盒全流程（切分 -> 混合检索 -> 作用域压缩 -> OOD 诊断）
python scripts/run_legal_prototype.py --config configs/legal_sandbox_offline.json

# 3. 运行 N=1,000 无循环跨领域压力基准（输出 outputs/convincing_stress_cases_v2.json）
python scripts/run_convincing_stress_cases.py
```

### 场景 2：启动本地实时算法交互演示台

仓库内置零第三方前端依赖的本地 Web 演示服务，可直观对比切分能量曲线、作用域图边以及压缩前后对比：

```bash
# macOS / Linux
bash scripts/run_live_demo.sh

# 或直接运行 Python 服务（默认端口 8765）
python scripts/live_demo_server.py
```

### 场景 3：单卡 16 GB GPU 真实神经基准评测

```bash
# 1. 下载 LegalBench-RAG 与 ContractNLI 公开测试集
python scripts/download_legalbench_rag.py \
  --target data/external/legalbench_rag \
  --subsets contractnli cuad \
  --max-queries-per-subset 200

# 2. 运行反循环、零假标题大样本 GPU 终验（N=300，自动算 McNemar 与 95% CI）
python scripts/run_rigorous_gpu_eval.py \
  --max-cnli 300 \
  --budget 0.45 \
  --embed-model BAAI/bge-m3 \
  --mi-model Qwen/Qwen2.5-0.5B \
  --pruner-model naver/provence-reranker-debertav3-v1 \
  --judge-model Qwen/Qwen2.5-7B-Instruct
```

> **环境变量覆盖**：你也可以通过 `SCOPERF_EMBED_MODEL`、`SCOPERF_MI_MODEL`、`SCOPERF_PRUNER_MODEL`、`SCOPERF_JUDGE_MODEL` 指向本地已下载的模型目录，实现完全断网运行。

### 场景 4：作为 Python SDK 接入你自己的 RAG 流水线

#### A. 离线原型模式（领域无关：支持法律 / 医疗 / 金融 / RFC）

```python
from scoperf.backends.local_offline import InterpolatedNgramEntropyScorer, LocalTfidfSvdEmbedder
from scoperf.chunking import AMRFChunker
from scoperf.compression import ScopeRFMICompressor

units = [
    "Section 2.1 Adult Anticoagulant Dosing",
    "The standard adult dose is 20 mg orally once daily with food as detailed in Table 2.",
    "Contraindicated in pregnant patients and individuals with severe hepatic impairment.",
    "Table 2. Renal Impairment Dose Adjustment",
    "For eGFR between 15 and 29 mL/min, reduce daily maintenance dose to 10 mg.",
]

embedder = LocalTfidfSvdEmbedder(max_dim=64).fit(units)
scorer = InterpolatedNgramEntropyScorer().fit(units)

# 1. 切分并输出文档级条件作用域图（含块内 parent/qualifies 与跨块 refers_to 边）
chunker = AMRFChunker(embedder=embedder)
chunks, scope_graph = chunker.chunk_with_graph("clinical_doc", units)
print(scope_graph.to_dict())

# 2. 置信度门控 + 双路闭包束子模压缩 + 1-hop 跨块闭合
compressor = ScopeRFMICompressor(
    scorer=scorer,
    budget_ratio=0.55,
    enable_confidence_gate=True,
    enforce_anchor_closure=True,
    enforce_proviso_closure=True,
    enforce_cross_ref_closure=True,
)
compressed_context = compressor.compress("What dose applies at eGFR 20 mL/min?", chunks)
print(compressed_context)
```

#### B. 挂载轻量神经作用域解析器（`DeBERTa-v3-small` / `ModernBERT`）与外部剪枝器（`Provence`）

```python
from scoperf.backends.gpu_neural import HuggingFaceEmbedder, ProvencePrunerAdapter
from scoperf.chunking import AMRFChunker
from scoperf.compression import ScopeRFMICompressor
from scoperf.scope_graph import NeuralScopeGraphParser

# 支持三种模式："classifier"（微调 5 分类）| "zero_shot_nli" | "encoder_prototype"
neural_parser = NeuralScopeGraphParser(
    model_name_or_path="microsoft/deberta-v3-small",
    mode="encoder_prototype",
    device="cuda",
    dtype="bfloat16",
)
embedder = HuggingFaceEmbedder(model_name="BAAI/bge-m3", device="cuda")
chunks, graph = AMRFChunker(embedder=embedder, scope_parser=neural_parser).chunk_with_graph("doc_01", units)

# 免训练外挂于 Provence (ICLR 2025) 之上
provence = ProvencePrunerAdapter(model_name="naver/provence-reranker-debertav3-v1", device="cuda")
safe_compressor = ScopeRFMICompressor(
    external_pruner=provence,
    budget_ratio=0.45,
    enable_confidence_gate=True,
    enforce_anchor_closure=True,
    enforce_proviso_closure=True,
    enforce_cross_ref_closure=True,
)
purified_ctx = safe_compressor.compress("Your normative query here", chunks)
```

#### C. 微调自定义跨领域神经作用域解析器（`ScopeParserTrainer`）

```python
from scoperf.scope_graph.trainer import ScopeParserTrainer, build_training_examples_from_doc

examples = build_training_examples_from_doc(
    doc_id="train_01",
    unit_texts=units,
    canonical_roles=["scope_anchor_local", "operative", "qualifier", "scope_anchor_local", "operative"],
)
trainer = ScopeParserTrainer(backbone_name="microsoft/deberta-v3-small", device="cuda")
summary = trainer.train_and_save(examples, output_dir="outputs/scope_parser_deberta", epochs=4)
print(summary)
```

---

## 四、 常见问题排查（FAQ）

1. **`ModuleNotFoundError: No module named 'numpy'`**：请确认已激活 `.venv`（运行 `.venv/bin/python` 而非系统自带 Python）。
2. **`Provence` 模型加载报 `nltk` 缺失**：[src/scoperf/backends/gpu_neural.py](../src/scoperf/backends/gpu_neural.py) 已内置无 `nltk` 依赖的直接前向打分适配，无需额外下载 `nltk_data`。
3. **16 GB 显存防 OOM**：运行 `run_rigorous_gpu_eval.py` 或 `run_gpu_week2_week3.py` 时，脚本默认采用 `bfloat16` + 阶段性 `unload()` 卸载策略（Stage A 卸载 Embedder → Stage B 加载并卸载 MI + Provence → Stage C 加载裁判 LLM），全流程峰值显存严格低于 10 GB。
4. **单元测试中出现 `skipped 'LegalBench-RAG not downloaded locally'`**：属于正常现象——未下载外部数据集时，离线核心测试全部运行并跳过外部下载依赖项；运行 `scripts/download_legalbench_rag.py` 后该测试会自动激活。
