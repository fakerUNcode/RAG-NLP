# Chapter 5：评测体系、四层实证与上手复现

一个检索增强生成（RAG）算法在自己构造的 20 道小例子上拿到 100% 准确率，并不代表它真的有效。更麻烦的是，如果切分器和金标共用同一套关键词正则，那就像自己出题自己打分。

本文只解决一个问题：如何用反循环的评测指标与四层独立实验，客观验证 `ScopeRF-RAG v2.2` 的收益、负结果修复情况和适用边界，并亲手跑通复现。

核心思路很直接：先把指标和裁判做成零随机性，再分层对照公开基准、跨领域压力集和单卡 RTX 5080 终验，全部数据均可回溯仓库归档 JSON。

```mermaid
flowchart LR
    A["层1: LegalBench-RAG 600题"] --> B["层2: N=1000 跨领域压力集"]
    B --> C["层3: RTX 5080 Phase 1 归档"]
    C --> D["层4: RTX 5080 v2.2 零标题终验"]
```

---

## 一、 核心评测指标与零随机性法律裁判

**10 秒直觉版**：切分看边界误差和完整率，检索看排名靠前度，压缩看父标题和但书活下来多少。端到端裁判则只盯住“原本答对、压完变错”的题目，专抓静默作用域破坏（SSB），回顾见 [Chapter 2](Chapter2_问题定义与条件作用域图建模.md)。

切分、检索与压缩三层指标均实现在 `src/scoperf/benchmark/metrics.py`：

- **切分层**：多句官方跨度完整率、跨条款污染率与严格边界 `F1`。另有经典文本分割误差 $P_k$ 和 `WindowDiff`，出处见 Beeferman et al., 1999 与 Pevzner & Hearst, 2002；它们衡量切缝整体偏离程度，越接近 `0` 越准，具体滑动窗口推导可按需查阅，不影响主线学习。
- **检索层**：`Hit@5`、`Recall@5`、平均倒数排名（MRR）和归一化折损累计增益（NDCG），用来衡量“最相关的答案是不是排在靠前位置”。
- **压缩层**：父条款闭合率（SCR）、但书与限定留存率（ESR），以及最严底线**作用域安全率**——证据、父标题、但书、硬约束四项全部保留才计 `1` 分。

真正隔离压缩风险的端到端指标，是极性反转率（PFR）与确定性首词元裁判，实现见 `src/scoperf/backends/gpu_neural.py`：

$$
\text{PFR} = \frac{\big|\{i \in \mathcal{D}_{\text{base-ok}} : \hat{y}_{\text{comp}}(i) \neq y^*(i)\}\big|}{\big|\mathcal{D}_{\text{base-ok}}\big|}, \qquad \hat{y} = \arg\max_{c \in \{\text{A}, \text{B}, \text{C}\}} \text{logit}_{\text{judge}}(c \mid \text{prompt})
$$

> **核心公式点睛**：把“模型本来就看不懂的题”剔除，零采样随机性地专门度量压缩导致的真值极性反转。

1. **符号清单（零幽灵符号）**：
   - $\mathcal{D}_{\text{base-ok}}$：不压缩时裁判 `Qwen3-4B` 已答对的样本子集。
   - $\hat{y}_{\text{comp}}(i)$：压缩上下文后裁判的预测标签；$y^*(i)$：官方自然语言推理（NLI）金标，出处见 Koreeda & Manning, EMNLP 2021。
   - `A/B/C`：分别代表蕴含、矛盾、未提及三个字母的首词元未归一化得分 `logits`。
2. **为什么这么设计 + 反面推演**：如果只看总准确率，假设全量答对 `100` 题，压缩后错 `15` 题却碰巧蒙对以前错的 `10` 题，总准确率只掉 `5%`，却掩盖了 `15%` 的真值翻转风险。直接取首词元最大值则避免了采样温度波动，让每次复现严格一致。
3. **解决什么具体问题**：剥离大模型自身能力噪声，公平比较不同压缩器的安全性。
4. **生活类比 + 两组对比手算**：就像测新旧安全气囊，只数“旧的保住了新的没保住”和“新的保住了旧的没保住”的场次。用双侧配对 McNemar 检验算偶然概率 $p$ 值，并用 95% 置信区间（CI）标出指标波动范围；这两个统计方法的推导细节可按需查阅，不影响主线学习，只要记住 $p < 0.05$ 才算统计显著即可：

| 对比情况 | 胜负场次 | McNemar $p$ 值 | 严谨结论 |
| --- | --- | ---: | --- |
| RTX 5080 上 `v2.2` vs `v1` | `11` 胜 `6` 负 | `0.3323` | 正向趋势，未达统计显著 |
| 跨领域 `N=400` 上 `v2.2` vs 原版 | `329` 胜 `0` 负 | `< 1e-55` | 压倒性统计显著 |

---

## 二、 四层独立实证结果

### 2.1 层 1：真实公开基准 `LegalBench-RAG`（零循环）

完全废弃正则伪金标，只用官方人工字符跨度评测 37 份真实合同与隐私政策，数据集出处见 Pipitone & Alami, 2024，共 18,420 个单元、600 条查询。离线向量化与词频-逆文档频率稀疏检索算法（BM25）融合结果如下，完整细节见 `docs/ScopeRF-RAG_实验与验证深度报告.md`：

| 切分方法 | 官方多句完整率 ↑ | 全部跨度完整率 ↑ | 限定边 / 跨块边 | `Recall@5` ↑ | `NDCG@5` ↑ |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `FixedChar(360)` | `0.7%` | `30.2%` | `0 / 0` | `2.3%` | `0.0137` |
| `SymSemantic` | `11.8%` | `38.0%` | `0 / 0` | `4.1%` | `0.0219` |
| **`AMRF v2 (LP)`** | **`17.1%`** | **`41.7%`** | **`920 / 2,864`** | **`4.4%`** | **`0.0242`** |

在长合同扩展曲线上，单元数升到 `2,400` 时，延迟池化版仅调用编码器 `2,400` 次、耗时 `519.0 ms`，比滑窗重编码 `11,996` 次快 **`3.50×–3.95×`**。消融还验证了 5 组门控超参安全率全稳在 `90.2%`，双路子模比单路密度净增 **`+4.5 pp`**。

### 2.2 层 2：`N = 1,000` 跨领域压力基准

本套件运行真实 `AMRF v2.2`、`PrototypeScopeGraphParser` 与 `ScopeRF-MIC v2.2` 代码，脚本见 `scripts/run_convincing_stress_cases.py`。它覆盖法律、医疗、金融、技术规范与维基百科对照；外部剪枝器分数由标定模拟器生成以隔离检验机制：

- **Suite A（高干扰 `N=400`）**：安全率从原版 `0.0%–9.2%` 升至 **`91.5%`**，`r=0.40` 下平均混入干扰数从 `1.92` 降至 **`1.15`**。
- **Suite B（无标题正文 `N=200`）**：切分完整率 `11.0% → 100.0%`，安全率 **`91.5%`**。
- **Suite C（跨块引用 `N=200`）**：1 跳跨块细则留存率 **`0.0% → 100.0%`**。
- **Suite D（维基对照 `N=200`）**：证据留存 `100.0%` vs `100.0%`，**`0.0%` 退化**。

### 2.3 层 3：RTX 5080 Phase 1 真实神经归档与抢救案例

在单张 16 GB 显存（VRAM）的 RTX 5080 Laptop GPU 上，启用省显存的脑浮点 16 位精度（BF16）并逐阶段卸载模型，峰值 VRAM 仅 **`8,274.0 MB`**。BF16 是常见的深度学习数值格式，细节可按需查阅，不影响主线学习。归档数据见 `deliverables/week2_week3_gpu_rtx5080_results.json`。

Stage A 中各向异性多尺度局部感受野（AMRF）完整率 `79.8%`、污染率 `0.0%`、提速 `4.76×`；Stage B 双语沙盒三档预算安全率均为 `100.0%`；真实基准上 `Provence+ScopeRF` 将证据留存 `35.1% → 42.3%`、ESR `40.0% → 80.0%`。

![Stage B：真实 LegalBench-RAG GPU 压缩对比（Phase 1 归档）](../../deliverables/figures/fig1_legalbench_gpu_compression.png)

![Stage A 与 Stage C：BGE-base 切分质量与 ContractNLI 极性反转审计（Phase 1 归档）](../../deliverables/figures/fig2_chunking_and_pfr.png)

典型抢救案例 `cnli_036`：问“接收方能否向第三方共享保密信息”，真实标签是 `contradiction`。`IsolatedMI` 删掉了第 4 条禁止限定句，导致 `Qwen3-4B` 翻转错判为 `entailment`；`ScopeRF-MIC` 靠原子闭包守住否定限定并判回正确，推理还快了 **`1.69×`**。同时这里诚实记录了旧 `v1` 加性偏置的退化：`64.6% / PFR 7.1%` 跌到 `60.4% / PFR 17.9%`。

### 2.4 层 4：RTX 5080 `v2.2` 终验与因果归因

2026 年 12 月 20 日复跑全链路并完成**零人工假标题 `ContractNLI` 大样本终验（`N = 207`，`r = 0.45`）**，归档数据见 `deliverables/rigorous_gpu_verification_v2_summary.json`：

- **Stage A `v2.2`**：完整率 **`87.3%`**，稠密检索 `Hit@5 = 17.5%`、MRR `0.067`、NDCG `0.052` 全面居首，耗时比对称滑窗缩短 `33.8%`。
- **Stage B `v2.2`（19 命中题）**：同等保留率 `44.6%` 下，`Provence+ScopeRF v2.2` 将证据留存 `48.4% → 49.7%`、ESR `36.4% → 45.5%`。
- **Stage C 48 题复测**：修复了旧版退化，准确率 `60.4% → 62.5%`，PFR `17.9% → 10.7%`。

| 方法（`N=207` 零人工标题） | 保留率 | `v2.0` 准确率 / PFR↓ | **`v2.2` 准确率 `[95% CI]`** | **`v2.2` PFR↓ `[95% CI]`** | 加速比 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `NoCompression` | `100.0%` | `63.3% / 0.0%` | `63.3% [56.0%, 69.6%]` | `0.0% [0.0%, 0.0%]` | `1.00×` |
| `IsolatedMI-Qwen0.5B` | `42.7%` | `58.5% / 19.1%` | `58.5% [51.7%, 65.2%]` | `19.1% [13.0%, 26.0%]` | `1.42×` |
| **`ScopeRF-MIC-v2`** | **`43.1%`** | `52.2% / 29.0%` | **`57.0% [50.2%, 63.8%]`** | **`19.1% [13.0%, 26.0%]`** | `1.46×` |
| `Provence-Raw` | `42.2%` | `65.7% / 13.0%` | `65.7% [59.4%, 72.5%]` | `13.0% [7.6%, 19.1%]` | `1.45×` |
| `Provence+ScopeRF-v1` | `41.6%` | `62.3% / 15.3%` | `62.3% [56.0%, 69.1%]` | `15.3% [9.2%, 21.4%]` | `1.55×` |
| **`Provence+ScopeRF-v2`** | **`42.4%`** | `64.7% / 13.0%` | **`64.7% [58.5%, 71.5%]`** | **`13.0% [7.6%, 19.1%]`** | `1.52×` |

> **关键因果与诚实边界**：

| 现象 | 背后机制 | 诚实边界 |
| :--- | :--- | :--- |
| `ScopeRF-MIC-v2` 涨 `+4.8 pp`，PFR 降 `-9.9 pp` | 凸锐化 + 关闭误伤性冗余惩罚 + 保序闭包 | `0.5B` 小模型对长合同区分力本身有限 |
| `Provence+ScopeRF-v2` 胜 `v1` `11-6`，与 `Raw` 持平 | 置信度门控拦截低分干扰但书 | 无标题零散片段中弱原型解析器漏检隐式依赖，与 `Raw` 为 `2` 胜 `4` 负（$p=0.6875$） |
| 离线 N-gram 下 `v2`（`41.2%`）低于 `IsolatedMI`（`49.0%`） | 上游打分器判别力前提规律 | 词袋分不清噪音，误触发闭包多耗 2–3 倍预算；闭包层须配强神经打分器 |

后续独立科研阶段（仓库 `ScopeRF-RAG-Research`）将微调 `DeBERTa-v3-small / ModernBERT` 攻克隐式条件句，并做留一领域泛化评测（LODO），即留一个领域完全不参与训练专做迁移考试。具体排期在 1 月 13 日验收后另定，可按需了解。

---

## 三、 上手复现指南

10 秒纯 CPU 离线验证，无需下载大模型权重：

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -i https://pypi.tuna.tsinghua.edu.cn/simple -e .
python -m unittest discover -s tests -v
python scripts/run_legal_prototype.py --config configs/legal_sandbox_offline.json
python scripts/run_convincing_stress_cases.py
```

可视化交互可直接双击 [原理交互演示台 HTML](../../deliverables/ScopeRF-RAG_原理交互演示台.html)，或运行 `python scripts/live_demo_server.py --port 18765`。有 16 GB 显卡时，可设 `HF_ENDPOINT=https://hf-mirror.com` 后运行 `scripts/run_rigorous_gpu_eval.py`。

---

## 核心源码精读清单（Stage 5：1.10–1.12）

| 源码文件 | 必读类 / 函数 | 带着问题读源码 |
| --- | --- | --- |
| [benchmark/metrics.py](../../src/scoperf/benchmark/metrics.py) | `compute_pk_and_windowdiff`、`compute_chunking_metrics`、`compute_retrieval_metrics`、`compute_compression_metrics` | `ScopeSafe` 必须同时满足哪几项条件才记 `1`？没有但书的题目会不会拉偏 ESR 分母？ |
| [benchmark/legal_loader.py](../../src/scoperf/benchmark/legal_loader.py) | `load_legal_sandbox`、`load_legalbench_rag_subset`、`load_contractnli_polarity_set` | `LegalBench-RAG` 字符区间如何映射到原子句索引？ |
| [backends/gpu_neural.py](../../src/scoperf/backends/gpu_neural.py) | `HuggingFaceEmbedder`、`HuggingFaceCausalLMScorer`、`ProvencePrunerAdapter`、`HuggingFaceLegalJudge` | 4 个模型怎么在 16 GB 显存下避免溢出？`classify_legal_nli` 如何避免生成随机性？ |
| [test_legal_scoperf.py](../../tests/test_legal_scoperf.py)、[test_scope_formalization.py](../../tests/test_scope_formalization.py) | 全部 12 项测试方法 | 哪条用例精准回归了 `Provence` 高干扰负结果？哪条保护了短碎句防刷分？ |

---

## 附录：术语速查

| 缩写 / 术语 | 英文全称 | 中文译名与一句话解释 |
| --- | --- | --- |
| **RAG** | Retrieval-Augmented Generation | 主线：检索增强生成，见 Chapter 1 |
| **SSB** | Silent Scope-Breaking | 主线：静默作用域破坏，见 Chapter 2 |
| **AMRF** | Anisotropic Multi-Scale Receptive Field | 主线：各向异性多尺度局部感受野，见 Chapter 3 |
| **BM25** | Best Matching 25 | 主线：词频-逆文档频率稀疏检索算法，见 Chapter 1 |
| **MRR** | Mean Reciprocal Rank | 主线：平均倒数排名 |
| **NDCG** | Normalized Discounted Cumulative Gain | 主线：归一化折损累计增益 |
| **SCR** | Scope-Closure Rate | 主线：作用域闭合率，即父标题留存率 |
| **ESR** | Exception Survival Rate | 主线：但书与限定留存率 |
| **PFR** | Polarity-Flip Rate | 主线：压缩致真值极性反转率 |
| **NLI** | Natural Language Inference | 主线：自然语言推理 |
| **CI** | Confidence Interval | 旁支选读：置信区间，统计波动范围 |
| **VRAM** | Video Random Access Memory | 旁支选读：显卡显存 |
| **BF16** | Brain Floating Point 16-bit | 旁支选读：脑浮点 16 位省显存精度 |
| **LODO** | Leave-One-Domain-Out | 预告/选读：留一领域泛化评测 |
