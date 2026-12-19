# RTX 5080 主机接续任务交接文档（ScopeRF-RAG v2.0）

> **交接日期**：2026 年 12 月 19 日  
> **前置完成端**：Apple M1 Pro（16 GB 统一内存，CPU 离线验证、算法重构、文档与开源规范化）  
> **接续目标端**：Windows 11 + WSL2 Ubuntu 24.04 / NVIDIA GeForce RTX 5080 Laptop GPU（16 GB VRAM，Blackwell `sm_120`，CUDA 12.8+）  
> **目标分支约定**：始终从最新 `main` 拉取，在 `pre-commit` 分支提交并通过 GitHub PR（Squash & Merge）合入 `main`，**严禁直推 `main`**。

---

## 一、 当前仓库已完成状态快照（5080 主机无需重做）

在切换回 RTX 5080 之前，本仓库已完成 **ScopeRF-RAG v2.0** 的全部算法核心修补、本机可运行大样本验证与开源规范化，具体包括：

1. **算法内核形式化升级（已完成并通过 10/10 单元测试，0 skipped）**：
   - **去正则化与领域无关条件作用域图（`ConditionalScopeGraph`）**：彻底清理 `src/scoperf/chunking/amrf_chunker.py` 中的硬编码领域正则，抽象为五类规范话语角色与三类依赖边（块内 `parent_of` / `qualifies` + 跨块 `refers_to`），新增可插拔 `ScopeGraphParser` 接口（[src/scoperf/scope_graph/parser.py](../src/scoperf/scope_graph/parser.py) 已实现离线双视角原型解析器与支持 `DeBERTa-v3-small / ModernBERT` 的三模式神经解析器，[src/scoperf/scope_graph/trainer.py](../src/scoperf/scope_graph/trainer.py) 已实现微调与双线性边头训练器）。
   - **压缩优化修补（修复 Phase 1 `Provence + ScopeRF` 强干扰负结果）**：[src/scoperf/compression/scope_rf_mic.py](../src/scoperf/compression/scope_rf_mic.py) 默认取消固定加性偏置（`+0.18 / +0.14`），升级为 **香农留存自信息 $-\log_2(1 - p)$ 统一比特尺度 + 自适应相关性置信度门控 $\tau_{\text{rel}}$ + 双路闭包束预算子模贪心 + 1-hop 跨块引用闭合**。
   - **大语料离线向量化加速**：[src/scoperf/backends/local_offline.py](../src/scoperf/backends/local_offline.py) 升级为确定性随机截断 SVD，`18,420` 单元秒级拟合。
2. **本机已跑完的三层基线与消融验证**：
   - **真实 `LegalBench-RAG` 全 4 子集（`CUAD / ContractNLI / MAUD / PrivacyQA`，37 份真实文档、18,420 单元、600 题）**：零循环纯官方跨度原子完整率 `0.7% → 11.8% → 17.1%`，混合检索 `Recall@5` 与 `NDCG@5` 双居首，真实抽出 `920` 条限定边与 `2,864` 条跨块引用边（[scripts/run_real_public_benchmark.py](../scripts/run_real_public_benchmark.py)）。
   - **全套算法组件消融**：$O(N)$ 延迟池化在真实合同上实测 `5.0×` 编码次数削减与 `3.50×–3.95×` 提速；5 组门控超参敏感性安全率全稳 `90.2%`；双路子模贪心较单路密度净增 `+4.5 pp`；并诚实定位了“弱离线 N-gram 打分器下不宜强行展开闭包”的适用前提边界。
   - **$N = 1{,}000$ 跨领域无循环压力基准**：覆盖法律/医疗/金融/RFC/维基百科，验证高干扰下 `v2` 相对 `v1 旧加性偏置`（`90.2% vs 23.2%`，$p = 4.2 \times 10^{-81}$）与 `RawPruner`（`9.2%`）的压倒性统计显著性（[scripts/run_convincing_stress_cases.py](../scripts/run_convincing_stress_cases.py)）。
3. **文档、脚本与开源规范已齐备**：
   - 反循环 GPU 终验脚本已就绪：[scripts/run_rigorous_gpu_eval.py](../scripts/run_rigorous_gpu_eval.py)（零人工 `Section` 假标题、默认 $N = 300$ 真实 `ContractNLI`、自带 McNemar 与 1,000 次 Bootstrap 95% CI）。
   - [scripts/run_gpu_week2_week3.py](../scripts/run_gpu_week2_week3.py) 已清除 旧版个人本机路径 硬编码路径，支持通过环境变量 `SCOPERF_*` 或 `.hf_cache/` 自动定位本地模型。
   - 顶会 12 周路线图（[docs/research_roadmap.md](research_roadmap.md)）、终版实验深度报告（[docs/ScopeRF-RAG_实验与验证深度报告.md](ScopeRF-RAG_实验与验证深度报告.md)）、项目指南（[docs/PROJECT_GUIDE.md](PROJECT_GUIDE.md)）、`LICENSE`、`CONTRIBUTING.md` 均已合入 `main`。

---

## 二、 5080 主机 AI 助手一键接续 Prompt（直接复制使用）

在 RTX 5080 主机（WSL2 Ubuntu 24.04）拉取仓库后，将下面整段提示词直接粘贴给 AI 编程助手，即可无缝接手剩余 GPU 任务：

```text
请先完整阅读仓库中的 `docs/HANDOFF_RTX5080_TASKS.md`、`docs/research_roadmap.md` 和 `docs/ScopeRF-RAG_实验与验证深度报告.md`，了解 ScopeRF-RAG v2.0 在 M1 Pro 上已完成的全部改造与本机待执行的 GPU 任务。

请按以下顺序在当前 RTX 5080 (16GB VRAM) 环境中接续推进：
1. 同步最新 `main` 并切到 `pre-commit` 分支，确认 `python -m unittest discover -s tests -v` 全部通过。
2. 检查本地已缓存的 HuggingFace 模型（`.hf_cache/` 及 `~/.cache/huggingface/hub/`）与 `data/external/` 数据集；如需下载缺失模型或数据集，先向我列出下载源（优先 `HF_ENDPOINT=https://hf-mirror.com`）、预计体积与目标路径，获确认后再下载。
3. 优先执行 **P0 门禁 M1 验证**：
   - 运行 `scripts/run_rigorous_gpu_eval.py --max-cnli 300 --budget 0.45`（零人工 Section 假标题、真实 ContractNLI N=300、同台对比 Provence 原版 / v1 旧加性偏置 / v2 置信度门控 + McNemar 检验与 95% Bootstrap CI）；
   - 重跑 `scripts/run_gpu_week2_week3.py` 对比 Phase 1 历史 48 题的翻盘幅度。
4. 向我如实汇报 P0 实测主表（包括正结果、若存在的负结果及显存/耗时），确认达到门禁 M1 后再依次推进 P1（多模型与 LLMLingua-2/EXIT 补齐）、P2（DeBERTa-v3-small / ModernBERT 弱监督蒸馏与 4 折 LODO 迁移）和 P3（4+1 跨领域收官与实验报告回填）。
```

---

## 三、 RTX 5080 剩余任务清单（按 P0 → P3 优先级排序）

### P0（最高优先级｜门禁 M1：验证 v2.0 在真实神经模型上彻底翻盘）

**目标**：用**零人工假标题、大样本（$N = 300$）、真实神经模型**正面回答师生与顶会审稿人最核心的质疑——`Provence + ScopeRF (v2 置信度门控双路)` 在真实商业保密协议上能否稳定打赢旧版 `v1` 与原版 `Provence`？

1. **检查/准备公开数据集**（若 `data/external/` 为空，约 20 MB 纯文本）：
   ```bash
   export HF_ENDPOINT=https://hf-mirror.com
   python scripts/download_legalbench_rag.py \
     --target data/external/legalbench_rag \
     --subsets contractnli cuad maud privacy_qa \
     --max-queries-per-subset 200
   ```
2. **执行零假标题 $N = 300$ 反循环 GPU 终验**（BF16 顺序卸载，峰值显存 `< 10 GB`，预计 6–12 分钟）：
   ```bash
   # 如本地已有缓存目录，可通过环境变量直接指向离线路径（避免重复下载）
   # export SCOPERF_EMBED_MODEL=.hf_cache/bge-m3
   # export SCOPERF_MI_MODEL=.hf_cache/qwen2.5-0.5b
   # export SCOPERF_PRUNER_MODEL=.hf_cache/provence-debertav3
   # export SCOPERF_JUDGE_MODEL=/path/to/Qwen2.5-7B-Instruct

   python scripts/run_rigorous_gpu_eval.py \
     --max-cnli 300 \
     --budget 0.45 \
     --embed-model BAAI/bge-m3 \
     --mi-model Qwen/Qwen2.5-0.5B \
     --pruner-model naver/provence-reranker-debertav3-v1 \
     --judge-model Qwen/Qwen2.5-7B-Instruct \
     --output outputs/rigorous_gpu_verification_v2_qwen7b.json
   ```
3. **同步复跑 Phase 1 对比脚本**（用同一 48 题直接对比 Phase 1 历史 `week2_week3_gpu_rtx5080_results.json`，量化 v1 → v2 同题翻盘幅度）：
   ```bash
   python scripts/run_gpu_week2_week3.py
   ```
4. **门禁 M1 验收标准**：
   - `Provence+ScopeRF-v2-Gated` 在 $N = 300$ 零假标题 `ContractNLI` 上的 **NLI 准确率** 与 **PFR** 全面优于 `Provence+ScopeRF-v1-Legacy`；
   - 相比原版 `Provence-Raw`，`v2` 取得正向增益（理想目标 McNemar $p < 0.05$）；若在某类样本上仍未反超，**必须抽样做误差归因剖析**（检查是否是 `PrototypeScopeGraphParser` 的 ~8.5% 漏检还是 `tau_rel` 门限偏紧），切忌通过改测试集凑分数。

---

### P1（高优先级｜多模型、多档预算与全量 SOTA 基线补齐）

**目标**：满足 ACL / EMNLP / NAACL 长文主表对**多下游 LLM、强检索器与 2024–2025 压缩基线**的评审门槛。

1. **多下游模型复核**：在同一 `scripts/run_rigorous_gpu_eval.py` 上切换至少 2 个不同家族/规模的裁判模型（4-bit 量化或 BF16）：
   - `Qwen/Qwen2.5-7B-Instruct`
   - `meta-llama/Llama-3.1-8B-Instruct`（或 `Qwen/Qwen3-4B`）
   - 可选：抽样 100 题调用强闭源 API（`DeepSeek` / `GPT-4o-mini`）验证强模型同样无法免疫 SSB。
2. **多档预算帕累托扫描**：在 `--budget` 取 `0.30 / 0.45 / 0.60` 三档下记录 Accuracy、PFR 与推理加速比。
3. **补齐压缩与切分强基线**：
   - 在 `src/scoperf/backends/gpu_neural.py` 中新增 `LLMLingua2PrunerAdapter`（`microsoft/llmlingua-2-xlm-roberta-large-meetingbank`）与 `EXITPrunerAdapter`（ACL 2025），验证 ScopeRF v2 门控闭包层作为 **Training-Free Plug-in** 对三款 SOTA 压缩器（`Provence` / `EXIT` / `LLMLingua-2`）的普适正交增益；
   - 将 `LegalBench-RAG` 全 4 子集检索器由 `bge-base-en-v1.5` 升级为 `BAAI/bge-m3`（+ 可选 `BAAI/bge-reranker-v2-m3`），并补齐 `Late Chunking` 与 `Meta-Chunking` 切分对照。

---

### P2（核心论文创新点｜轻量神经作用域解析器微调与 4 折 LODO 跨领域迁移，门禁 M2）

**目标**：用可训练的轻量 Transformer 替代离线原型解析器，消除离线原型在隐式条件句上约 `8.5%` 的漏检，彻底堵死审稿人“依赖启发式原型”的质疑。

1. **复用已有训练与推理框架**（无需重写）：
   - 训练器：[src/scoperf/scope_graph/trainer.py](../src/scoperf/scope_graph/trainer.py)（`ScopeParserTrainer` + 类别均衡交叉熵 + `ScopeEdgeBilinearHead`）
   - 推理器：[src/scoperf/scope_graph/parser.py](../src/scoperf/scope_graph/parser.py)（`NeuralScopeGraphParser`，支持 `classifier` / `zero_shot_nli` / `encoder_prototype`）
2. **执行步骤**：
   - 先跑零样本基线：`NeuralScopeGraphParser("MoritzLaurer/DeBERTa-v3-small-mnli-fever-docnli-ling-2c", mode="zero_shot_nli")` 测出零训练起点；
   - 构造法律 / 医疗 / 金融 / RFC 四个领域的弱监督训练集（共约 6,000–8,000 上下文窗口单元，严格按文档隔离防泄漏）+ 300 条跨领域人工复核金标验证集；
   - 微调 `microsoft/deberta-v3-small`（约 44M，16 GB 显存几分钟可完训）与 `answerdotai/ModernBERT-base`（约 149M），执行 **4 折留一领域零样本迁移（LODO）**；
   - **门禁 M2**：跨领域人工金标上 `qualifier` 角色 F1 $\ge 0.85$，且 LODO 零样本迁移显著优于 `PrototypeScopeGraphParser`。

---

### P3（顶会收官｜4+1 跨领域公开基准全量实验与报告回填，门禁 M3）

1. **接入跨领域真实数据集**（参照 [docs/research_roadmap.md](research_roadmap.md) 第三节）：
   - 法律：`LegalBench-RAG` 全 4 子集 + `ContractNLI`（$\ge 300$ 题）
   - 医疗：`MIRAGE / MedRAG` + `ClinicalTrials Eligibility NLI` + `FDA DailyMed` 禁忌症（$\ge 200$ 题）
   - 金融与隐私：`FinanceBench` + `PolicyQA / PrivacyQA`（$\ge 200$ 题）
   - 技术规范：`IETF RFC`（`MUST / EXCEPT / UNLESS`）+ `CodeRAG/API`（$\ge 150$ 题）
   - 通用无退化对照：`Natural Questions / HotpotQA` 200 题（掉点 `< 0.5%`）
2. **回填最终实验报告与论文图表**：
   - 将 GPU 实测结果归档至 `deliverables/`（小型摘要 JSON 与矢量图表，不提交大型权重/缓存）；
   - 更新 [docs/ScopeRF-RAG_实验与验证深度报告.md](ScopeRF-RAG_实验与验证深度报告.md) 证据层 4 与 `README.md`；
   - 跑通 `doc_audit.py audit-md` 与 `python -m unittest discover -s tests -v`。

---

## 四、 RTX 5080（16 GB VRAM）运行与工程治理注意事项

1. **显存预算与防 OOM**：
   - 16 GB 显存务必保持 BF16 + 阶段顺序卸载（Stage A 卸载 `bge-m3` → Stage B 加载并卸载 `Qwen0.5B` + `Provence` → Stage C 加载 7B/8B 裁判 LLM；若跑 7B/8B 显存紧张，启用 4-bit NF4 `bitsandbytes` 量化，占用约 `5.5 GB`）。
2. **下载源与存储规范**：
   - 优先使用境内镜像：`pip -i https://pypi.tuna.tsinghua.edu.cn/simple` 与 `export HF_ENDPOINT=https://hf-mirror.com`；
   - 大模型权重与外部数据集统一落盘至非系统盘或 `.hf_cache/`（已被 `.gitignore` 忽略），**下载前务必向用户确认预计体积与目标路径**；
   - 严禁提交 `.pt`、`.bin`、`.safetensors`、`data/external/*` 或 `.env` 凭证文件。
3. **Git 提交规范**：
   - 提交邮箱保持 `162013739+fakerUNcode@users.noreply.github.com`；
   - 所有改动在 `pre-commit` 分支提交并推送，通过 GitHub PR（Squash & Merge）合入 `main`，再 `git checkout main && git pull --ff-only origin main`。

---

## 五、 5080 跑完后的最小回传清单

完成 P0（或 P1–P3）后，请将以下产出提交回仓库并更新至 `main`：

- [ ] `deliverables/rigorous_gpu_verification_v2_summary.json`（仅保留汇总指标与代表性案例，避免超大文件）
- [ ] 更新 [docs/ScopeRF-RAG_实验与验证深度报告.md](ScopeRF-RAG_实验与验证深度报告.md) 第四/五节，用真实 GPU $N = 300$ 数据补齐证据层 4
- [ ] 更新 [README.md](../README.md) 实验总览中的证据层 4 数据
- [ ] 全量单元测试 `python -m unittest discover -s tests -v` 100% 通过
