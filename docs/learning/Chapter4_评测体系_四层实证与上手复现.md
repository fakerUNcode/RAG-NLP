# Chapter 4：评测体系、四层实证与上手复现

> **文档说明**：本章是分阶段学习系列的第四阶段（实证与实战篇）。承接 [Chapter 3](Chapter3_ScopeRF核心算法_切分检索与门控压缩.md) 的算法推导，本章带你读懂反循环评测指标体系、核验 **四层独立实证证据**（含单卡 RTX 5080 上的真实神经模型终验与负结果修复历程）、认清框架的诚实适用边界，最后亲手在自己的电脑上跑通测试、交互演示与实验复现。文中所有数据均严格取自仓库归档报告与 JSON 实测文件。

## 术语对照

| 缩写 | 英文全称 | 中文译名 |
|---|---|---|
| RAG | Retrieval-Augmented Generation | 检索增强生成 |
| SSB | Silent Scope-Breaking | 静默作用域破坏 |
| AMRF | Anisotropic Multi-Scale Receptive Field | 各向异性多尺度局部感受野 |
| SCR | Scope-Closure Rate | 作用域闭合率（父条款锚点留存率） |
| ESR | Exception Survival Rate | 但书与限定留存率 |
| PFR | Polarity-Flip Rate | 压缩致真值极性反转率 |
| NLI | Natural Language Inference | 自然语言推理 |
| MRR | Mean Reciprocal Rank | 平均倒数排名 |
| NDCG | Normalized Discounted Cumulative Gain | 归一化折损累计增益 |
| CI | Confidence Interval | 置信区间 |
| VRAM | Video Random Access Memory | 显卡显存 |
| BF16 | Brain Floating Point 16-bit | 脑浮点 16 位精度 |
| LODO | Leave-One-Domain-Out | 留一领域泛化评测 |

---

## 一、 全局主线定位：我们在解决什么问题？如何用反循环证据验证？

- **课题总目标（终极问题）**：证明并定量边界化 `ScopeRF-RAG v2.2` 在高约束规范文档上的真实收益——既不能靠“自己出题自己考”的循环伪金标自嗨，也不能靠挑几个漂亮案例掩盖强干扰负结果。
- **承接上一阶段的待验证假设**：[Chapter 3](Chapter3_ScopeRF核心算法_切分检索与门控压缩.md) 推导了三项关键设计——`AMRF v2.2` 延迟池化定向切分、自适应置信度门控与保序原子闭包压缩。本章必须正面回答三个拷问：**① 在纯官方人工标注基准上有效吗？② 在大样本跨领域与无标题正文上稳吗？③ 真实大模型裁判上的极性反转到底修没修好？**
- **本章核心方法（四层递进证据体系）**：
  1. **层 1（CPU 本机实跑｜真实公开基准）**：`LegalBench-RAG` 全 4 子集（37 份真实合同与隐私政策 / 18,420 单元 / 600 题，纯官方字符跨度）+ 扩展曲线与消融；
  2. **层 2（CPU 10 秒复现｜$N = 1{,}000$ 跨领域压力基准）**：法律/医疗/金融/技术规范 + 维基百科无退化对照 + 统计显著性检验；
  3. **层 3（RTX 5080 Phase 1 历史归档）**：首次跑通真实神经链路并诚实暴露 `v1` 旧加性偏置负结果；
  4. **层 4（RTX 5080 `v2.2` 终验）**：零人工标题 `ContractNLI`（$N = 207$）大样本对比与 Stage A/B/C 复跑，定量确认修复成效与弱原型边界。
- **本章完成后推进到哪里（启下）**：完成本章后，你不仅吃透了当前课程终版（`v2.2`）的全部代码与实测，还能直接上手本地复现并理解后续独立科研仓库（`ScopeRF-RAG-Research`）的顶会攻关方向。

---

## 二、 全链路评测指标与确定性法律裁判

为了把切分、检索、压缩和端到端推理的每一丝得失都量清楚，项目在 `src/scoperf/benchmark/metrics.py` 中定义了四组指标。

### 2.1 核心指标公式

$$
\text{SCR} = \frac{1}{|\mathcal{Q}|} \sum_{q \in \mathcal{Q}} \frac{|\text{命中父标题}(q)|}{|\text{必选父标题}(q)|}, \qquad \text{ESR} = \frac{1}{|\mathcal{Q}_{\text{prov}}|} \sum_{q \in \mathcal{Q}_{\text{prov}}} \frac{|\text{命中但书}(q)|}{|\text{必选但书}(q)|}
$$

$$
\text{ScopeSafe} = \frac{1}{|\mathcal{Q}|} \sum_{q \in \mathcal{Q}} \mathbb{I}\Big[\text{证据全留}(q) \land \text{父标题全留}(q) \land \text{但书全留}(q) \land \text{硬约束全留}(q)\Big]
$$

$$
\text{PFR} = \frac{\big|\{i \in \mathcal{D}_{\text{base-ok}} : \hat{y}_{\text{comp}}(i) \neq y^*(i)\}\big|}{\big|\mathcal{D}_{\text{base-ok}}\big|}, \qquad \hat{y} = \arg\max_{c \in \{\text{A}, \text{B}, \text{C}\}} \text{logit}_{\text{judge}}(c \mid \text{prompt})
$$

| 环节 | 指标名称 | 方向 | 物理含义与设立原因 |
| :--- | :--- | :---: | :--- |
| **切分** | 严格边界 `F1` / $P_k$ / `WindowDiff` | `F1` ↑ / 误差 ↓ | 衡量预测切缝与真实章节边界的对齐精度（$P_k$ 越接近 0 越准） |
| **切分** | 跨度完整率（`Span Integrity`） | ↑ | 多句官方证据或“主句+但书”不被劈断在同一块内的比例 |
| **切分** | 跨界污染率（`Contamination`） | ↓ | 前一条款正文混入后一条款新标题的串味块比例 |
| **检索** | `Hit@5` / `Recall@5` / MRR（Mean Reciprocal Rank，平均倒数排名）/ NDCG（Normalized Discounted Cumulative Gain，归一化折损累计增益） | ↑ | 不仅看前 5 块里搜没搜到，更看最相关的黄金证据是不是排在靠前位置 |
| **压缩** | SCR（Scope-Closure Rate，作用域闭合率） / ESR（Exception Survival Rate，但书与限定留存率） | ↑ | 分别度量父条款头存活率与反转但书存活率，精准抓出“孤儿条款” |
| **压缩** | 作用域安全率（`ScopeSafe`） | ↑ | 最严底线：证据、父标题、但书、硬约束 **4 项全留** 才计 1 分 |
| **端到端** | PFR（Polarity-Flip Rate，压缩致真值极性反转率） | ↓ | 仅统计“**全量不压缩时裁判已答对，但压缩后却答错**”的占比，专门隔离压缩造成的 SSB（Silent Scope-Breaking，静默作用域破坏） |

> **四问讲透（为什么端到端裁判用 `A/B/C` 首词元确定性 logits，且必须报 PFR（Polarity-Flip Rate，压缩致真值极性反转率）与 McNemar 检验？）**：

1. **它是什么（零幽灵符号清单）**：$\mathcal{D}_{\text{base-ok}}$ 是全量不压缩时 `Qwen3-4B` 已判对的题目子集；$\hat{y}_{\text{comp}}(i)$ 是压缩后裁判给出的预测；$y^*(i)$ 是官方 NLI（Natural Language Inference，自然语言推理）标签（`A`=蕴含、`B`=矛盾、`C`=未提及）；logits 取模型末尾输出在三个选项字母上的未归一化对数概率最大值。
2. **为什么这么设计，如果只看总准确率会怎样？（反面推演）**：如果大模型本来就看不懂某条复杂合同（不压缩也答错），算在压缩头上是冤枉它；反过来，若全量答对 `100` 题、压缩后错 `15` 题却碰巧蒙对以前错的 `10` 题，总准确率只掉 `5%`，**掩盖了 `15%` 的真实极性反转风险！** 同时，直接读首词元 logits 彻底消除了采样温度波动，保证每次复现结果严格一致。
3. **它到底解决了什么问题？**：剥离大模型自身能力噪声，零随机性锁定“压缩破坏真值”的净代价；再用配对 **McNemar 检验**（只看两方法一赢一输的分歧题）与 1,000 次 **Bootstrap 95% CI（Confidence Interval，置信区间）** 防止拿 1–2 题的随机波动吹牛。
4. **对比数值手算与生活类比**：类比新旧两款安全气囊做同车碰撞测试——只数“旧的破了新的没破”和“新的破了旧的没破”的场次。若 `v2.2` 比 `v1` 有 **`11` 胜 `6` 负**，配对差值虽然正向，但精确双侧 McNemar $p = 0.3323 > 0.05$，按严谨科研标准就**只能如实写“正向趋势、尚未达统计显著”**；而在 $N=400$ 高干扰套件上 `329` 胜 `0` 负时，$p < 10^{-55}$，才堪称压倒性显著！

---

## 三、 四层独立实证结果与科学因果归因

### 3.1 证据层 1：真实公开基准 `LegalBench-RAG` 全 4 子集（零循环论证）

完全废弃任何自造正则伪金标，直接用官方人工标注的字符区间 `[span_lo, span_hi]` 在 **37 份真实商业合同/并购协议/隐私政策（18,420 单元、600 条查询）** 上评测（离线 TF-IDF-SVD + BM25 混合检索）：

| 切分方法（CPU 本机实跑，600 题） | 官方多句跨度完整率 ↑ | 全部跨度完整率 ↑ | 抽出限定边 / 跨块边 | 混合 `Recall@5` ↑ | 混合 `NDCG@5` ↑ |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `FixedChar(360)` | `0.7%` | `30.2%` | `0 / 0` | `2.3%` | `0.0137` |
| `SymSemantic(buf=1, p=80)` | `11.8%` | `38.0%` | `0 / 0` | `4.1%` | `0.0219` |
| **`AMRF v2 (LP)`** | **`17.1%`（`24.4×`）** | **`41.7%`** | **`920 / 2,864`** | **`4.4%`** | **`0.0242`** |

同时，真实长合同 $O(N)$ 扩展曲线实测（$N = 100 \to 2{,}400$ 单元）验证了延迟池化威力：在 $N = 2{,}400$ 时，重编码版调用编码器 **`11,996` 次（耗时 `1,814.6 ms`）**，而 `AMRF LP` 仅调用 **`2,400` 次（耗时 `519.0 ms`）**，全区间稳定提速 **`3.50×–3.95×`**。

组件消融也给出干净证据：在 $N = 400$ 上扫描 5 组门控超参 $(\tau_{\text{abs}}, \tau_{\text{frac}}) \in \{(0.15, 0.30) \dots (0.35, 0.60)\}$，安全率**全部稳定在 `90.2%`**（零超参脆弱性）；双路子模贪心相比单路密度贪心带来 **`+4.5 pp`** 纯算法净增益（`74.5% → 79.0%`）。

### 3.2 证据层 2：$N = 1{,}000$ 无循环跨领域压力基准（`seed=2026`）

> **透明性边界声明**：本套件运行了完全真实的 `AMRF v2.2`、`PrototypeScopeGraphParser` 与 `ScopeRF-MIC v2.2` 代码，覆盖法律、医疗、金融、技术规范与维基百科对照；外部剪枝器分数由标定参数模拟器生成，用于隔离检验压缩优化机制（真实神经网络验证见 3.3 与 3.4）。

| 压力套件与样本量 | 对比基线 → `ScopeRF v2.2` | 核心客观指标 | 统计检验 |
| :--- | :--- | :--- | :--- |
| **Suite A（$N=400$）**：高干扰 4 领域均衡 | `RawPruner`（`0.0%–9.2%`）→ `v2.2` | 作用域安全率 **`91.5%`**；`r=0.40` 平均干扰句由 `1.92` 降至 **`1.15`** | vs `Raw`：`329 胜 0 负`；vs `v1`：`193 胜 0 负` |
| **Suite B（$N=200$）**：无 `Section` 标题凌乱正文 | `RawPruner` → `v2.2` | 切分完整率 `11.0% → 100.0%`；安全率 **`91.5%`** | `159 胜 0 负`（$p = 2.74 \times 10^{-48}$） |
| **Suite C（$N=200$）**：跨块 1-hop 引用闭合 | 关闭跨块 → 开启 1-hop 闭合 | 细则留存率 **`0.0% → 100.0%`**（v2.0 基准为 `7.0% → 100.0%`） | $p = 2.04 \times 10^{-56}$ |
| **Suite D（$N=200$）**：通用维基百科对照 | `RawPruner` → `v2.2`（`r=0.45`） | 证据留存 `100.0%` vs `100.0%`（**`0.0%` 退化**，延迟 `+0.01–0.08 ms`） | 保序零退化定理验证 |

### 3.3 证据层 3：RTX 5080（16 GB）Phase 1 真实神经模型归档与抢救案例

在单张 **NVIDIA GeForce RTX 5080 Laptop GPU（16 GB）** 上开启 BF16（Brain Floating Point 16-bit，脑浮点 16 位精度）与**三阶段顺序显存卸载**（跑完一阶段立刻清空显存再装下一模型），全程峰值 VRAM（Video Random Access Memory，显卡显存）仅 **`8,274.0 MB`（占用率 50.8%）**，零显存溢出：

- **Stage A（`bge-base-en-v1.5`，峰值 `528.6 MB`）**：AMRF（Anisotropic Multi-Scale Receptive Field，各向异性多尺度局部感受野）跨度完整率 `79.8%`（vs 对称语义 `49.5%`、固定切分 `11.9%`），污染率 `0.0%`，耗时 `2.47 s` vs `11.75 s`（快 **`4.76×`**）。
- **Stage B（`Qwen2.5-0.5B` + `Provence`，峰值 `2,113.2 MB`）**：双语法律沙盒（`r=0.45`）下，绝对熵安全率仅 `15.4%`、原版 `Provence` 仅 `23.1%`，而 `ScopeRF-MIC` 与 `Provence+ScopeRF` 在 `0.30 / 0.45 / 0.60` 全三档均达 **`100.0%`**（外挂仅增 **`1.9 ms`**）；真实 `LegalBench-RAG` 上 `Provence+ScopeRF` 将官方证据留存 `35.1% → 42.3%`、SCR（Scope-Closure Rate，作用域闭合率）`39.3% → 71.4%`、ESR（Exception Survival Rate，但书与限定留存率）`40.0% → 80.0%`。
- **Stage C（`Qwen3-4B`，峰值 `8,274.0 MB`）**：48 题 `ContractNLI` 上，独立 `ScopeRF-MIC` 达 **`64.6%`**（反超全量 `58.3%`），延迟 `142.4 ms → 84.5 ms`（加速 **`1.69×`**）。同时诚实记录了 **Phase 1 最大负结果**：旧版加性偏置外挂 `Provence+ScopeRF` 反而从原版 `64.6% / PFR 7.1%` 退化至 `60.4% / PFR 17.9%`！

![Stage B：真实 LegalBench-RAG GPU 压缩对比（Phase 1 归档基线）](../../deliverables/figures/fig1_legalbench_gpu_compression.png)

![Stage A 与 Stage C：BGE-base 切分质量与 ContractNLI 端到端极性反转审计（Phase 1 归档）](../../deliverables/figures/fig2_chunking_and_pfr.png)

**真实端到端抢救案例（`cnli_036` / `cnli_037`）**：样本 `cnli_036` 提问“接收方能否向第三方共享部分保密信息？”，真实标签为 `contradiction`（协议第 4 条明令禁止）。在 45% 预算下，无闭包的 `IsolatedMI` 留下一堆含 `Confidential Information` 的干扰句却删掉了严格保密限定，导致 `Qwen3-4B` **极性翻转**错判为 `entailment`；而 `ScopeRF-MIC` 通过原子闭包锁住父条款头与否定限定，准确判回 `contradiction` 且推理提速 `1.69×`！

### 3.4 证据层 4：RTX 5080 `v2.2` 终验（修复负结果与零人工标题大样本检验）

升级 `v2.2`（凸锐化 + 置信度门控 + 关闭误伤性冗余惩罚 + 保序闭包 + 收紧长编号正文锚点）后，2026 年 12 月 20 日在同一张 RTX 5080（Studio `621.47` + CUDA 12.8）上完成了全链路复跑与 **零人工标题 $N = 207$ 大样本 `ContractNLI` 终验**：

1. **Stage A（`v2.2` 去正则化后）**：`AMRF v2.2` 跨度完整率达 **`87.3%`**（vs `SymSemantic` `61.0%`、`FixedChar` `22.5%`），污染率 `2.0%` 最低，稠密检索 `Hit@5`（**`17.5%`**）、MRR（Mean Reciprocal Rank，平均倒数排名，`0.067`）与 NDCG（Normalized Discounted Cumulative Gain，归一化折损累计增益，`0.052`）全面居首，切分耗时较对称滑窗缩短 `33.8%`（`5.03 s → 3.33 s`）。
2. **Stage B（真实 `LegalBench-RAG` 19 命中题，`r=0.45`）**：在完全相同保留率（`44.6%`）与更低延迟（`110.3 ms` vs `112.4 ms`）下，`Provence+ScopeRF v2.2` 较原版提升证据留存（`48.4% → 49.7%`）与但书留存 ESR（Exception Survival Rate，但书与限定留存率，`36.4% → 45.5%`，**`+9.1 pp`**）。
3. **Stage C 48 题复测**：取消旧版加性偏置后，`Provence+ScopeRF` 修复了 Phase 1 退化——准确率 **`60.4% → 62.5%`（`+2.1 pp`）**，PFR（Polarity-Flip Rate，压缩致真值极性反转率）**`17.9% → 10.7%`（`-7.2 pp`）**。
4. **零人工假标题 `ContractNLI` 终验（$N = 207$，`r = 0.45`，`Qwen3-4B`）**：

| 压缩方法（$N=207$，零人工标题） | 保留率 | `v2.0` 修复前准确率 / PFR（Polarity-Flip Rate，压缩致真值极性反转率）↓ | **`v2.2` 准确率 `[95% CI]`** | **`v2.2` PFR↓ `[95% CI]`** | 加速比 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `NoCompression`（全量基准） | `100.0%` | `63.3% / 0.0%` | `63.3% [56.0%, 69.6%]` | `0.0% [0.0%, 0.0%]` | `1.00×` |
| `IsolatedMI-Qwen0.5B` | `42.7%` | `58.5% / 19.1%` | `58.5% [51.7%, 65.2%]` | `19.1% [13.0%, 26.0%]` | `1.42×` |
| **`ScopeRF-MIC-v2 (Qwen0.5B)`** | **`43.1%`** | `52.2% / 29.0%` | **`57.0% [50.2%, 63.8%]`（`+4.8 pp`）** | **`19.1% [13.0%, 26.0%]`（`-9.9 pp`）** | `1.46×` |
| `Provence-Raw`（原版基线） | `42.2%` | `65.7% / 13.0%` | **`65.7% [59.4%, 72.5%]`** | **`13.0% [7.6%, 19.1%]`** | `1.45×` |
| `Provence+ScopeRF-v1-Legacy` | `41.6%` | `62.3% / 15.3%` | `62.3% [56.0%, 69.1%]` | `15.3% [9.2%, 21.4%]` | `1.55×` |
| **`Provence+ScopeRF-v2-Gated`** | **`42.4%`** | `64.7% / 13.0%` | **`64.7% [58.5%, 71.5%]`** | **`13.0% [7.6%, 19.1%]`** | `1.52×` |

> **科学因果解释与诚实边界**：

| 观测到的实验现象 | 背后的算法机制 | 底层因果与诚实代价边界 |
| :--- | :--- | :--- |
| `ScopeRF-MIC-v2` 准确率回升 `+4.8 pp`、PFR（Polarity-Flip Rate，压缩致真值极性反转率）下降 `-9.9 pp` | 凸锐化 + 关闭误伤性词汇冗余惩罚 + 保序闭包 | 阻止了低分短碎句堆积与高频法律词误扣第二条黄金句；但 `0.5B` 小模型本身在无标题长合同上的区分力有限 |
| `Provence+ScopeRF-v2-Gated` 胜旧版 `11-6`、PFR（Polarity-Flip Rate，压缩致真值极性反转率）与 `Raw` 持平（`13.0%`） | 自适应置信度门控取代固定加性偏置 | 拦截了低分干扰但书劫持预算；与 `Raw` 仅 `2 胜 4 负`（$p=0.6875$），统计无显著退化，但受限于无标题片段中弱原型解析器漏检隐式依赖 |
| 离线弱 N-gram 打分器下 `v2`（`41.2%`）反低于 `IsolatedMI`（`49.0%`） | **上游打分器判别力前提规律** | 词袋打分器无法区分干扰段与真实前提，连 `AbsEntropy` 都达 `50.2%`；误触发后闭包多耗 `2×–3×` 预算，说明**闭包层必须搭配强神经打分器使用** |

---

## 四、 诚实局限与下一步科研路线

站在课程结题 `v2.2` 的坚实基线上，后续独立科研阶段（已迁至独立仓库 `ScopeRF-RAG-Research`）正集中攻克三项关键边界：

1. **升级轻量神经作用域解析器**：微调 `DeBERTa-v3-small` / `ModernBERT` 替代离线原型词袋，攻克无标题正文约 `8.5%` 的隐式条件句漏检，并做 4 折 LODO（Leave-One-Domain-Out，留一领域泛化评测）。
2. **明确强神经打分器搭配前提**：在 `bge-m3` 强检索器、`Provence`/`EXIT`/`LLMLingua-2` 神经剪枝器组合上复验大样本端到端显著反超（目标 $p < 0.05$）。
3. **跨领域多裁判模型验证**：将法律实验扩展到医疗（`MIRAGE / FDA`）、金融（`FinanceBench`）、技术规范（`IETF RFC`）及 `Qwen2.5-7B / Llama-3.1-8B` 多裁判交叉验证。

---

## 五、 零基础动手复现与实操清单

### 5.1 10 秒 CPU 离线体验（无需显卡、零模型下载）

```bash
# 1. 创建虚拟环境并用清华镜像安装核心依赖（仅依赖 numpy）
python3 -m venv .venv
source .venv/bin/activate     # Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -i https://pypi.tuna.tsinghua.edu.cn/simple -e .

# 2. 运行全部 12 项核心与 v2.2 零回归单元测试（预期耗时 < 1 秒，OK）
python -m unittest discover -s tests -v

# 3. 跑通中英文双语法律合规沙盒（24 题端到端切分 + 检索 + 压缩）
python scripts/run_legal_prototype.py --config configs/legal_sandbox_offline.json

# 4. 复现 N=1,000 跨领域无循环压力基准（约 10 秒，输出 McNemar 与 95% CI）
python scripts/run_convincing_stress_cases.py
```

### 5.2 可视化交互演示（强烈推荐动手拖拽感受）

- **零依赖单文件离线演示台**：双击打开 [deliverables/ScopeRF-RAG_原理交互演示台.html](../../deliverables/ScopeRF-RAG_原理交互演示台.html)；
- **本地实时 Python 引擎演示服务**：运行 `python scripts/live_demo_server.py --port 18765`（Windows 可直接双击根目录 `启动实时算法演示.bat`），在浏览器输入任意条款观察切分能量与门控闭包实时变化。

### 5.3 单卡 16 GB GPU 神经模型复现（可选）

```bash
# 国内镜像加速拉取 LegalBench-RAG 与 ContractNLI 公开数据集
# Windows PowerShell: $env:HF_ENDPOINT="https://hf-mirror.com"
HF_ENDPOINT=https://hf-mirror.com python scripts/download_legalbench_rag.py \
  --subsets contractnli cuad --max-queries-per-subset 100

# 复现零人工标题 ContractNLI N=207 v2.2 终验（Qwen3-4B 裁判）
HF_ENDPOINT=https://hf-mirror.com python scripts/run_rigorous_gpu_eval.py \
  --max-cnli 300 --budget 0.45 --device cuda --dtype bfloat16 \
  --judge-model Qwen/Qwen3-4B
```

---

## 六、 源码导航索引与全仓库报告总览

| 类别 | 路径 | 说明 |
| :--- | :--- | :--- |
| 评测指标与数据加载 | [benchmark/metrics.py](../../src/scoperf/benchmark/metrics.py)、[benchmark/legal_loader.py](../../src/scoperf/benchmark/legal_loader.py) | 边界 F1 / $P_k$ / SCR（Scope-Closure Rate，作用域闭合率） / ESR（Exception Survival Rate，但书与限定留存率） / ScopeSafe 计算与三大数据集标准化 |
| 单卡 16 GB GPU 神经后端 | [backends/gpu_neural.py](../../src/scoperf/backends/gpu_neural.py) | BF16（Brain Floating Point 16-bit，脑浮点 16 位精度）顺序卸载、`bge-base`、`Qwen2.5-0.5B`、`Provence`、`Qwen3-4B` 裁判 |
| 压力基准与终验脚本 | [run_convincing_stress_cases.py](../../scripts/run_convincing_stress_cases.py)、[run_rigorous_gpu_eval.py](../../scripts/run_rigorous_gpu_eval.py) | $N=1{,}000$ 跨领域基准与零人工标题 GPU 终验复现入口 |
| GPU 实测原始存档 | [rigorous_gpu_verification_v2_summary.json](../../deliverables/rigorous_gpu_verification_v2_summary.json)、[week2_week3_gpu_rtx5080_results.json](../../deliverables/week2_week3_gpu_rtx5080_results.json) | 本章引用的全部 RTX 5080 实测 JSON 存档 |
| 单元测试套件 | [test_legal_scoperf.py](../../tests/test_legal_scoperf.py)、[test_scope_formalization.py](../../tests/test_scope_formalization.py) | 12 项核心流水线与 v2.2 形式化零回归测试 |
| 进阶深度报告 | [ScopeRF-RAG_实验与验证深度报告.md](../ScopeRF-RAG_实验与验证深度报告.md)、[ScopeRF-RAG_项目结题报告.md](../../deliverables/ScopeRF-RAG_项目结题报告.md) | 完整消融矩阵、审稿级反循环分析与正式结题报告 |
