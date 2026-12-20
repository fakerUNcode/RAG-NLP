# 面向高约束法律合规文档的作用域保真检索增强框架（ScopeRF-RAG）项目报告

| 项目信息 | 内容 |
| :--- | :--- |
| 项目名称 | 面向高约束法律合规文档的作用域保真局部感受野 RAG 切分与上下文压缩研究（ScopeRF-RAG） |
| 完成日期 | 2026 年 12 月 |
| 实验平台 | NVIDIA GeForce RTX 5080 Laptop GPU（16 GB 显存），WSL Ubuntu 24.04，PyTorch 2.8.0 + CUDA 12.8 |
| 涉及数据集 | LegalBench-RAG（CUAD、ContractNLI）、ContractNLI 极性测试集、自建中英文双语法律合规沙盒 |
| GitHub 开源仓库 | [https://github.com/fakerUNcode/RAG-NLP](https://github.com/fakerUNcode/RAG-NLP) |
| 百度网盘打包归档 | [https://pan.baidu.com/s/52NqKxAqIjhXprzvyvaPqbA](https://pan.baidu.com/s/52NqKxAqIjhXprzvyvaPqbA)（永久有效，无需密码） |

---

## 摘要

检索增强生成（RAG）已在企业知识问答中广泛落地，但在法律合同、合规条例等高约束规范性文档中，现有“入库切分”与“推理压缩”彼此割裂的流水线频繁触发一类隐蔽错误——静默作用域破坏（Silent Scope-Breaking）：切分或删句阶段保留了主干权利/义务条款，却误将上位章节头或“但是……除外”（Proviso/Exception）等反转限定句切离或裁掉，导致下游大语言模型在表达流畅的前提下输出截然相反的结论。

围绕这一问题，本项目提出作用域保真统一局部感受野框架 **ScopeRF-RAG**，并历经架构重构与反循环审计迭代至 **v2.2 结题终版**。入库阶段，设计各向异性多尺度局部感受野切分算法 **AMRF** 与领域无关条件作用域图（Conditional Scope Graph, CSG），通过非重叠双尺度定向窗口、可插拔作用域解析器（`PrototypeScopeGraphParser` / `NeuralScopeGraphParser`）与中位数绝对偏差（MAD）自适应阈值精确定位条款边界，利用单次编码延迟池化将向量计算复杂度压至 $O(N)$，并无监督抽提块内父子/限定边（`parent_of`、`qualifies`）与跨块引用边（`refers_to`）；推理阶段，设计**保序置信度门控闭包压缩算法 ScopeRF-MIC v2.2**，将轻量语言模型计算的条件互信息扩展至“父标题 + 候选句”联合感受野，对外部概率剪枝器引入香农留存自信息统一比特尺度与凸锐化，仅在种子句通过自适应置信度门控 $\tau_{\text{rel}}$ 且存在作用域依赖时原子拉入闭包束，从而消除旧版加性偏置噪声劫持与冗余惩罚误伤。在单张 16 GB 显存的 RTX 5080 Laptop GPU（Studio `621.47` + CUDA 12.8）上，基线与 v2.2 实测表明：在真实 `LegalBench-RAG`（`bge-base-en-v1.5`）上，AMRF v2.2 跨度完整率达 **87.3%**，稠密检索 `Hit@5`（**17.5%**）、`MRR@5`（**0.067**）与 `NDCG@5`（**0.052**）全面居首；在裁去约 55% 上下文的真实合同命中集上，外挂 `ScopeRF v2.2` 将 `Provence (ICLR 2025)` 的证据留存率由 48.4% 提升至 **49.7%**、但书留存率由 36.4% 提升至 **45.5%**；在 `ContractNLI` 48 题复测中，将旧版外挂的准确率从 60.4% 提升至 **62.5%**、极性反转率（PFR）从 17.9% 降至 **10.7%**（降幅 7.2 pp）；在零人工标题 $N = 207$ 大样本反循环终验中，`Provence+ScopeRF-v2-Gated` 取得 **64.7%** 准确率与 **13.0%** PFR（较旧版 `v1-Legacy` 11 胜 6 负，PFR 下降 2.3 pp；与原版 `Provence-Raw` 统计无显著差异，$p=0.6875$），并完整定位了无标题弱原型解析器的边界。报告同时归档了 $N = 1{,}000$ 跨领域无循环压力基准（Suite A 安全率 **91.5%**、跨块 1-hop 闭合 **100.0%**、维基百科对照 **0.0%** 退化）与开源工程成果，为后续独立科研阶段奠定可复现基线。

**关键词**：检索增强生成；文本切分；上下文压缩；局部感受野；条件互信息；法律合规问答

---

## 团队成员与任务分工

| 序号  | 姓名  | 角色定位          | 核心职责与具体交付                                                                                                                               |
| :---: | :---: | :------------- | :--------------------------------------------------------------------------------------------------------------------------------------- |
|  1  | 王朝廷 | 项目统筹与架构设计     | 调研 2024–2026 年 RAG 切分与压缩领域前沿进展，界定“静默作用域破坏”问题；设计切分—压缩统一数据契约（`ScopeEdge`、`ReceptiveFieldMetadata`），统筹模块集成与版本迭代。                           |
|  2  | 钟执法 | 入库切分算法实现      | 设计并实现各向异性多尺度局部感受野切分器（`AMRFChunker`）、边界能量公式、MAD 动态阈值及 $O(N)$ 延迟池化优化；复现固定字数切分与对称滑窗语义切分基线。                                                 |
|  3  | 郭宇浩 | 上下文压缩算法实现     | 设计并实现基于条件互信息的感受野联合打分与图闭包约束子模背包贪心（`ScopeRFMICompressor`）；开发绝对熵、孤立互信息基线及针对 `Provence (ICLR 2025)` 的免训练外挂适配层。                              |
|  4  | 邱昱杰 | 数据构建与评测体系     | 构建中英文双语法律合同沙盒与 24 题压力集；完成 `LegalBench-RAG` 与 `ContractNLI` 的下载脚本及字符级跨度对齐解析；实现 $P_k$、WindowDiff、SCR、ESR、Scope-Safe Rate、PFR 评测指标与单元测试套件。 |
|  5  | 张文皓 | GPU 推理部署与实验执行 | 搭建 WSL CUDA 12.8 神经推理环境，实现面向 16 GB 显存的 BF16 阶段顺序卸载机制（`BGE-base`、`Qwen2.5-0.5B`、`Provence`、`Qwen3-4B`）；执行三阶段全量对比与消融实验并记录显存及延迟数据。         |
|  6  | 薛圣涛 | 误差分析、可视化与汇报   | 梳理端到端问答抢救案例与强干扰边界负结果成因；绘制实验对比图表，完成汇报 PPT、7 分钟展示演讲稿及本项目结题报告的统稿与校对。                                                                       |

---

## 一、背景痛点

### 1.1 长文档检索增强为何依赖“切分—向量化—压缩”

尽管现代大语言模型（LLM）的上下文窗口已扩展至数十万词元，在面向合同库、规章制度等大规模文档集合的问答场景下，仍无法直接将全量文本送入模型，原因集中于两点：

1. **向量表征的信息稀释**：检索环节需借助嵌入模型（Embedding Model）将一段文本压缩为固定维度（如 768 维或 1536 维）的稠密向量。若未做切分便将整份数十页的合同映射为单一向量，池化操作会抹平各条款的局部区分度，导致具体查询难以在向量空间命中目标条文。
2. **注意力计算开销与中间遗忘**：自注意力机制的计算与显存复杂度随输入长度呈平方级增长，且长上下文普遍存在“首尾敏感、中间遗忘（Lost in the Middle）”现象。多篇召回片段叠加带来的无关文本不仅拉高响应延迟，也会稀释生成阶段对关键约束的注意力权重。

因此，工业与学术界普遍采用“**入库期切分并向量化（Indexing） → 检索期多路召回（Retrieval） → 推理前上下文压缩（Compression） → 生成作答（Generation）**”的四段式流水线。

### 1.2 法律合同场景的典型失效：静默作用域破坏

在一般百科问答中，相邻句子间语义相对独立；但在商业合同、保密协议（NDA）与数据合规条例中，一条规定的真实法律效力往往由“**父级章节限定 + 主干权利/义务 + 但书/例外反转子句 + 数值/否定约束**”共同决定。以本项目双语法律沙盒中的《第四条 提前解约》（对应英文主服务协议 `Section 4.1 Termination for Convenience`）为例：

> **第四条 提前解约**  
> （主干条款）任何一方提前 60 天书面通知对方，均可无故解除本协议。  
> （反转但书）**但是**，在协议生效后的前 12 个月锁定期内，任何一方均**不得**行使无故提前解除权。

传统切分器与压缩器处理此类条款时，极易产生两类失误：

- **入库期边界失真**：固定字数切分会在主干条款与“但是”之间机械截断，将其拆入两张彼此孤立的文本卡片；而基于对称滑动窗口（拼合前一句、当前句、后一句）的语义切分，会在新条款标题处将上一条的尾部混入新条款向量，造成跨条款语义“串味”，且固定百分位数阈值（如 80% 分位）在同构条款清单上容易强行制造伪断点。
- **压缩期局部短视**：无论是按绝对困惑度剪枝，还是使用小语言模型按单句互信息打分，乃至 ICLR 2025 提出的联合重排剪枝模型 Provence，在删减字符时均未感知入库期的条款层级与但书依赖关系。当压缩预算收紧至 45% 左右时，系统往往保留词面高度重合的主干句（“提前 60 天可解约”），却将字数较短、缺乏主语的父标题或但书（“前 12 个月锁定期不得解约”）当作低分句删掉。

一旦用户询问“协议生效第 6 个月能否提前 60 天通知解约”，下游模型拿到残缺上下文后会顺理成章地给出“可以解约”的错误回答。此类错误表面上语法通顺、引文看似有据，实则真值极性完全反转，本文将这一现象界定为**静默作用域破坏（Silent Scope-Breaking, SSB）**。

表 1 总结了 2024–2026 年主流切分与压缩工作在法律高约束场景下的机制覆盖与缺口。

**表 1：2024–2026 年主流 RAG 切分与压缩方法在高约束法律场景下的对比**

| 代表工作 | 所属环节 | 核心机制 | 高约束法律场景下的主要缺口 |
| :--- | :--- | :--- | :--- |
| FixedChar / RecursiveSplitter | 入库切分 | 按固定字符长度与标点递归截断 | 频繁劈开主条款与但书、割裂嵌套条文 |
| SymSemantic (buffer=1, p=80) | 入库切分 | 对称三句滑窗重编码 + 80% 分位数截断 | 标题边界左右互染串味；滑窗重编码耗时高 |
| Late Chunking (2024/2025) | 入库切分 | 长文先整体编码再按边界池化 | 缓解指代漂移，但未向压缩阶段暴露作用域图 |
| LumberChunker (EMNLP 2024) | 入库切分 | 迭代调用 LLM 判定叙事主题转折 | 面向叙事文本，调用成本高且未显式建模但书边 |
| LLMLingua-2 (ACL 2024) | 上下文压缩 | 蒸馏词级分类器逐词删减 | 易误删短小但决定真值极性的否定词与限定头 |
| Provence (ICLR 2025) | 重排与压缩 | DeBERTa-v3 单次前向联合重排与句级剪枝 | 速度快、通用 QA 强，但逐句剪枝缺乏作用域闭合保证 |
| **ScopeRF-RAG（本项目）** | **切分 + 压缩联合** | **定向多尺度切分构图 + 作用域闭合子模压缩** | **打通入库结构图与推理压缩约束，支持外挂 Provence** |

### 1.3 问题形式化界定

给定一篇由有序原子文本单元（句子或条文行）组成的文档 $D = (u_1, u_2, \dots, u_N)$，本项目需协同求解两个关联子问题：

1. **作用域保真切分与构图**：将 $D$ 划分为有序不重叠的文本块集合 $\mathcal{C} = \{C_1, \dots, C_M\}$，在最小化跨条款污染和切分误差（$P_k$、WindowDiff）的同时，为每个文本块无监督抽提内部作用域有向边集合 $E_m \subseteq \{(\text{src}, \text{dst}, \text{rel})\}$，其中关系类型 $\text{rel} \in \{\text{parent\_of}, \text{proviso\_of}\}$。
2. **作用域闭合上下文压缩**：面对用户查询 $Q$ 与检索返回的 Top-$K$ 文本块展开后的候选句集合 $U$，在给定字符预算 $B = r \cdot \sum_{u \in U} \text{len}(u)$（压缩保留率 $r \in (0, 1)$）内选出子集 $S \subseteq U$，最大化 $S$ 对 $Q$ 的信息增益并抑制冗余，同时满足闭包约束：若 $u \in S$，则其依赖的父条款锚点与绑定但书集合 $\mathcal{A}_{\text{scope}}(u)$ 也须完整保留在 $S$ 中。

---

## 二、架构与创新点

### 2.1 总体架构

为消除切分与压缩之间的信息断层，ScopeRF-RAG 以显式作用域元数据（`ReceptiveFieldMetadata`）作为中枢契约，将原本割裂的入库切分与推理压缩打通为一个闭环系统：

```text
原始规范文档 D = (u_1, ..., u_N)
   │
   ▼  [阶段一 · 入库期] AMRF-Chunker
      1) 单次编码原子单元得向量 e_1..e_N (O(N) 延迟池化)
      2) 计算非重叠微/宏双尺度余弦散度 + 结构偏置 -> 边界能量 E(i)
      3) 基于 MAD 动态阈值 τ 切分，无监督生成 ScopeEdge (parent_of / proviso_of)
   │
   ▼  索引存储：Chunk(text, units, ReceptiveFieldMetadata[parent_header, scope_edges])
   │
   ▼  [检索期] HybridRRFRetriever（稠密向量 + BM25 关键词 + RRF k=60 融合召回 Top-K）
   │
   ▼  [阶段二 · 推理期] ScopeRF-MIC（或作为外挂层包裹 Provence）
      1) 计算感受野联合条件互信息 I_RF(Q; u)（或读取 Provence 句级保留概率）
      2) 沿 ScopeEdge 构造双向原子闭包束 A_scope(u) = {u, parent(u), proviso(u)}
      3) 预算 B 内执行带 Jaccard 去冗余的贪心背包选择，按原文序重组输出
   │
   ▼  提纯且作用域完整的 <context> -> 下游 LLM 推理作答
```

框架在工程层面对模型后端完全解耦：嵌入后端（`Embedder`）、条件熵打分后端（`ConditionalEntropyScorer`）与外部剪枝接口（`SentencePrunerScorer`）均通过抽象基类隔离，同一套算法代码既可在普通 CPU 上离线秒级验证，也可在单张 16 GB 显存 GPU 上无缝切换至真实神经模型。

### 2.2 核心创新点

1. **切分—压缩统一的作用域局部感受野抽象**：不同于现有工作仅优化单点环节（如 Late Chunking 优化“切分→向量”、Provence 优化“重排→剪枝”），本项目首次将入库期条款层级与但书反转关系编码为轻量 `ScopeEdge` 元数据，并直接作为推理期压缩的图闭包硬约束，从机制上根治静默作用域破坏。
2. **各向异性多尺度切分与 $O(N)$ 延迟池化（AMRF）**：以非重叠左右定向窗口（同时融合 $r=1$ 细节与 $r=3$ 段落双尺度）取代对称滑窗，结合章节起始正偏置、但书强粘连负偏置与抗极值 MAD 动态阈值，实现跨条款零串味与但书完整保留；每句仅编码一次并在内存按距离指数衰减累加，将编码复杂度由滑窗重算降至 $O(N)$。
3. **感受野联合互信息与免训练正交外挂压缩（ScopeRF-MIC）**：以小语言模型计算的“父标题 + 候选句”联合条件互信息替代绝对熵，克服生僻无关句干扰与短但书主语缺失问题；在字符预算内以图闭包束执行带 `Jaccard` 惩罚的子模背包贪心，且打分接口完全解耦，可免训练外挂至 ICLR 2025 压缩器 `Provence` 之上。

---

## 三、模块设计

系统源码统一位于 `src/scoperf/`，按职责划分为五个核心功能模块。

### 3.1 数据契约与作用域图模块（`models.py`）

该模块定义了全流水线共享的不可变数据结构：

- `AtomicUnit`：最小文本单元（单句、条款行、但书或代码块），记录 `unit_id`、`index`、`text`、`role` 与无监督推断的 `parent_text`（评测金标字段严格隔离，不向切分器暴露）。
- `ScopeEdge(src_unit_index, dst_unit_index, relation)`：描述同一文本块内两句话的有向逻辑依赖，核心包含 `parent_of`（父条款标题管辖正文）与 `proviso_of`（但书/例外句限制或反转主干句）。
- `ReceptiveFieldMetadata` 与 `Chunk`：每个入库文本块除正文 `text` 外，均携带 `section_path`、`parent_header`、`boundary_energies` 及 `scope_edges`，确保结构信息完整透传至检索与压缩阶段。

### 3.2 入库切分模块：`AMRFChunker`（`chunking/amrf_chunker.py`）

本模块处理的最小对象 $i$ 是文档中的一条原子句或条文行，经嵌入模型编码为归一化向量 $\mathbf{e}_i \in \mathbb{R}^d$（`bge-base-en-v1.5` 下 $d=768$）。对每个候选切分位置 $(i \mid i+1)$，计算边界能量 $E(i)$ 与动态切分红线 $\tau$：

$$E(i) = \lambda D_{\text{fine}}(i) + (1 - \lambda) D_{\text{macro}}(i) + \gamma S_{\text{onset}}(i+1) - \eta S_{\text{bind}}(i, i+1)$$

$$\tau = \max\Big(E_{\text{floor}}, \; \text{median}(E) + k \cdot 1.4826 \cdot \text{MAD}(E)\Big)$$

其中默认参数为 $\lambda=0.60$、$\gamma=0.45$、$\eta=0.35$、$k=1.15$、$E_{\text{floor}}=0.38$。内部拆解为三步执行逻辑：

1. **非重叠定向窗口与双尺度余弦散度**：计算 $D_r(i) = 1 - \cos(\mathbf{v}_{L,r}(i), \mathbf{v}_{R,r}(i+1))$ 时，左向量仅聚合当前句往前 $[i-r+1 \dots i]$，右向量仅聚合往后 $[i+1 \dots i+r]$，遇章节标题硬截断。同时计算 $r=1$（紧邻 1 句细节）与 $r=3$（前后 3 句段落语境）的双尺度散度并加权融合。
2. **结构偏置与 MAD 鲁棒阈值**：基于无监督中英文规范模式识别，遇到 `ARTICLE`、`Section`、`第X条` 等起始行赋予 $S_{\text{onset}} \in \{0.9, 1.0\}$ 推高切分；遇到 `Provided, however`、`Except`、`Notwithstanding`、`但是……除外` 等但书句或连续代码行赋予 $S_{\text{bind}} = 1.35$ 强力扣分粘连。阈值采用中位数绝对偏差 $\text{MAD}(E) = \text{median}(|E - \text{median}(E)|)$ 乘以 $1.4826$ 并设底线 $E_{\text{floor}}$，防止在费率表或尺码表等平坦清单上误切。
3. **延迟池化 Late-Pooling 与作用域构图**：每句仅调用 1 次编码器得 $\mathbf{e}_j$，窗口向量按距离衰减权重 $w_s = 0.65^s$（距离 0、1、2 句权重为 `1.00 / 0.65 / 0.42`）在内存累加归一化，复杂度降至 $O(N)$。切分完毕后顺次扫描各块内角色，自动写入 `ScopeEdge(parent_of)` 与 `ScopeEdge(proviso_of)`。

表 2 展示了整篇阈值 $\tau \approx 0.42$ 条件下，三类典型合同边界的数值验算结果。

**表 2：三类典型法律合同边界的 AMRF 边界能量数值验算（$\tau \approx 0.42$）**

| 边界两侧文本对象 | 双尺度语义散度 | 结构偏置 / 胶水项 | 边界能量 $E(i)$ | 切分判决与输出 |
| :--- | :---: | :---: | :---: | :--- |
| `Section 4.1` 尾部 → `Section 4.2` 标题 | `0.48` | `+0.405`（新条款起始） | `0.885` | `0.885 > 0.42`，精准切开 |
| 解约主干句 → `Provided, however` 锁定期但书 | `0.36` | `-0.473`（但书强粘连） | `-0.113` | `-0.113 < 0.42`，粘连并记录 `proviso_of` |
| 同构规则清单相邻两行（尺码/费率行） | `0.09` | `-0.175`（同构规则绑定） | `-0.085` | `-0.085 < 0.38`，保持整表不乱切 |

同目录下的 `chunking/baselines.py` 实现了 `FixedCharChunker`（模拟机械字符切分）与 `SymmetricSemanticChunker`（`buffer=1` 对称滑窗 + 80% 分位数），供消融与对比实验直接调用。

### 3.3 混合检索模块：`HybridRRFRetriever`（`retrieval/hybrid_rrf.py`）

针对法律合同同时存在“语义改写”与“条款编号、金额、专有名词精确匹配”的双重需求，检索模块采用稠密向量与 Okapi BM25 稀疏检索双路召回，并通过倒数秩融合（RRF，$k=60$）消除两路分数尺度不可通约的问题：

$$\text{RRF}(d) = \frac{1}{60 + \text{rank}_{\text{dense}}(d)} + \frac{1}{60 + \text{rank}_{\text{bm25}}(d)}$$

建索引时，若某文本块携带 `rf_meta.parent_header` 且正文尚未包含该标题，索引器自动将父标题拼接至待索引文本头部，在不破坏原文切片的前提下增强跨段落召回精度。

### 3.4 上下文压缩模块：`ScopeRFMICompressor v2.2`（`compression/scope_rf_mic.py`）

检索返回的 Top-$K$ 文本块被展开为候选句集合 $U$，与用户提问 $Q$、已选集合 $S$ 和字符预算 $B$ 共同作为压缩器输入。v2.2 统一了轻量语言模型条件互信息与外部概率剪枝器（`Provence` / `EXIT`）的信息论量纲，并引入置信度门控与保序原子闭合：

$$I(Q; x) = \max\Big(0, \; H(Q) - H(Q \mid x)\Big), \qquad w_{\text{pruner}}(u) = \Big(-\log_2\big(1 - \text{clip}(p(u), 0, 1-\varepsilon)\big)\Big)^{\gamma}$$

$$\tau_{\text{rel}} = \max\Big(\tau_{\text{abs}}, \; \tau_{\text{frac}} \cdot \max_{v \in U} s_0(v)\Big), \qquad g(u) = \mathbb{I}\big[s_0(u) \ge \tau_{\text{rel}}\big]$$

模块包含四项核心子机制：

1. **感受野联合条件互信息与统一比特尺度**：绝对熵 $H(u)$ 只衡量文本自身生僻度，会误留无关专业术语；条件互信息 $I(Q; x)$ 借助轻量因果语言模型（`Qwen2.5-0.5B`）计算前置 $x$ 前后预测 $Q$ 的平均词元负对数似然差（单位：`bits`），并通过与父标题拼接共算 $I_{\text{RF}}$（$w_{\text{rf}}=0.55$）补齐无主短句主语。对于外部概率剪枝器，将保留概率 $p(u) \in [0, 1]$ 映射为香农留存自信息 $-\log_2(1 - p)$ 并施以凸锐化（$\gamma = 2.0$），避免大量低分短碎句累加挤出长黄金条款。
2. **自适应相关性置信度门控**：彻底废弃旧版固定的加性奖励偏置（`+0.18 / +0.14`）。仅当种子句原始相关性得分 $s_0(u) \ge \tau_{\text{rel}}$ 时才开启其作用域原子闭包束 $\mathcal{A}_{\text{scope}}(u)$；低置信度干扰句严格退化为单句 `{u}`，不再借道但书边劫持预算。
3. **保序原子闭包选择（默认关闭误伤性冗余惩罚）**：法医级误差归因显示，在术语高度复现的法律合同中，默认开启词汇 `Jaccard` 冗余惩罚（`0.25`）会扣减第二条同主题黄金证据句分数，反而把零词重叠的跑题条款放进上下文。因此 v2.2 默认设 `redundancy_penalty=0.0`，严格按基础权重降序遍历候选句，仅在命中高置信度且存在作用域依赖时原子拉入父锚点、绑定但书与 1-hop 跨块引用（`refers_to`）；当文档无作用域边时，选择结果在数学上严格退化为上游基线（零退化定理）。同时保留双路预算子模贪心接口供消融实验复现。
4. **可插拔外部剪枝适配**：通过 `external_pruner` 接口支持零训练外挂至 `Provence (ICLR 2025)` 等强神经剪枝器。同目录 `compression/baselines.py` 配套实现了 `NoCompression`、`AbsoluteEntropyCompressor`、`IsolatedMICompressor` 与 `ExternalPrunerBaseline`。

### 3.5 多维评测与验证模块（`benchmark/` 与 `tests/`）

- **数据加载器（`benchmark/legal_loader.py`）**：统一加载自建双语法律沙盒（`load_legal_sandbox`）、`LegalBench-RAG` 官方字符跨度标注（`load_legalbench_rag_subset`，按 `[span_lo, span_hi]` 精确映射原子单元并自动抽提父标题、但书与约束词）以及 `ContractNLI` 极性测试集（`load_contractnli_polarity_set`）。
- **指标引擎（`benchmark/metrics.py`）**：计算切分层严格边界 `F1`、经典分割误差 `Pk` 与 `WindowDiff`、条款跨度完整率（`Span Integrity`）与跨条款污染率（`Contamination`）；检索层 `Hit@K`、`Recall@K`、`MRR@K`、`NDCG@K`；压缩层 `Kept Ratio`、`EvidRet`、**父条款闭合率（SCR）**、**但书留存率（ESR）**与**作用域安全率（Scope-Safe Rate）**。
- **回归测试（`tests/test_legal_scoperf.py`、`tests/test_scope_formalization.py`）**：覆盖沙盒锚点完整性、但书边抽提、高干扰 `Provence` 负结果修复、四领域 `CSG` 与跨块 1-hop 引用闭合、可插拔神经解析器契约、短碎句刷分回归保护以及保序零退化定理验证（Windows 与 WSL2 双端 **12/12 项测试全部通过**）。

---

## 四、配置复现

### 4.1 软硬件环境与 16 GB 显存调度方案

- **操作系统与运行环境**：Windows 11 + WSL2（Ubuntu 24.04），Python 3.12，PyTorch `2.8.0+cu128`，Transformers `4.56.1`。选用 WSL2 的原因是该环境已原生配置 `CUDA 12.8` 工具链与适配 Blackwell 架构的 PyTorch 依赖。
- **硬件规格**：单张个人笔记本显卡 **NVIDIA GeForce RTX 5080 Laptop GPU（16,303 MiB 显存）**。
- **单卡 16 GB 显存防 OOM 策略**：在 `src/scoperf/backends/gpu_neural.py` 中，全部模型统一使用 `bfloat16` 精度，并在每个阶段结束后调用 `unload()` 释放模型引用与 `torch.cuda.empty_cache()`。三阶段实测峰值显存与耗时如表 3 所示，全流程峰值显存严格低于 `8.28 GB`（占用率约 50.8%）。

**表 3：单卡 RTX 5080（16 GB）三阶段神经模型配置与显存实测**

| 实验阶段 | 使用模型与精度 | 承担任务 | 实测峰值显存 | 阶段耗时 |
| :--- | :--- | :--- | :---: | :---: |
| Stage A | `BAAI/bge-base-en-v1.5`（BF16） | 法律文档入库向量化与检索 | `528.6 MB` | `34.12 s` |
| Stage B | `Qwen/Qwen2.5-0.5B` + `naver/provence-reranker-debertav3-v1`（BF16） | 条件互信息打分与 ICLR 2025 神经剪枝 | `2,113.2 MB` | `84.15 s` |
| Stage C | `Qwen/Qwen3-4B`（BF16） | `<context>` XML 隔离法律 NLI 裁判与 PFR 审计 | `8,274.0 MB` | `32.22 s` |

### 4.2 数据集准备与配置文件说明

实验覆盖三类数据集：
1. **双语法律合规沙盒（内置于 `data/legal_sandbox/`）**：英文主服务与保密协议（`msa_nda_en.txt`，46 单元、10 条但书）、中文数据合规协议（`data_compliance_zh.txt`，26 单元、5 条但书）及 24 条细粒度问答（含 3 条域外 OOD 查询）。
2. **LegalBench-RAG（CUAD + ContractNLI 子集）**：由 `scripts/download_legalbench_rag.py` 从 HuggingFace（`awinml/legalbench-rag`）零额外依赖下载并标准化，开发集覆盖 14 份真实商业合同（GPU 主实验加载 8 份长合同、120 条真实查询）。
3. **ContractNLI 极性审计集**：由同一脚本从 `kiddothe2b/contract-nli` 提取官方测试集并筛选含但书/否定/数值约束的 Scope-Stress 样本（共 962 条），GPU Stage C 从中构造 48 条平衡的 `Entailment / Contradiction` 强干扰多段合同上下文（每条真实前提混入 3 段其他合同条款）。

项目提供三套 JSON 配置文件驱动不同算力下的实验复现（表 4）：

**表 4：三套实验配置文件运行模式与核心参数说明**

| 配置文件 | 运行模式 | 目标数据集 | 核心参数配置 |
| :--- | :--- | :--- | :--- |
| `configs/legal_sandbox_offline.json` | 离线 CPU | 双语法律沙盒（24 题） | `local_tfidf_svd (max_dim=256)`、`interpolated_ngram`、`budget_ratios=[0.35, 0.45, 0.60]` |
| `configs/legalbench_rag_offline.json` | 离线 CPU | LegalBench-RAG（200 题） | `subsets=["contractnli", "cuad"]`、`top_k=5`、`k_rrf=60`、`default_budget=0.45` |
| `configs/legal_gpu_16gb.json` | 单卡 GPU | LegalBench-RAG + ContractNLI | `device="cuda"`、`sequential_gpu_offload=true`、`vram_budget_gb=16`、`dtype="bfloat16"` |

### 4.3 核心代码索引与一键复现命令

项目核心源码与实验脚本入口见表 5。

**表 5：项目核心源码与脚本模块索引**

| 路径 | 职责说明 |
| :--- | :--- |
| `src/scoperf/models.py` | 定义 `ScopeEdge`、`ReceptiveFieldMetadata`、`AtomicUnit`、`Chunk`、`RetrievalQuery` |
| `src/scoperf/chunking/amrf_chunker.py` | AMRF 定向多尺度切分、MAD 阈值、Late-Pooling 与作用域边抽提 |
| `src/scoperf/retrieval/hybrid_rrf.py` | 稠密 + BM25 双路检索与 RRF（$k=60$）融合及父头增强索引 |
| `src/scoperf/compression/scope_rf_mic.py` | ScopeRF-MIC 联合条件互信息、原子束背包贪心与 `Provence` 外挂适配 |
| `src/scoperf/backends/gpu_neural.py` | 16 GB 显存纯 Transformers BF16 后端与 `unload()` 卸载调度 |
| `scripts/download_legalbench_rag.py` | 零依赖下载并标准化 LegalBench-RAG 与 ContractNLI |
| `scripts/run_legal_prototype.py` | 配置驱动的离线/GPU 法律原型实验入口 |
| `scripts/run_gpu_week2_week3.py` | RTX 5080 单卡 Stage A / B / C 全量实验与 PFR 审计一键脚本 |

复现步骤如下：

```bash
# 1. 运行全量单元测试（验证基础功能与零回归）
python -m unittest discover -s tests -v

# 2. 下载并标准化 LegalBench-RAG 与 ContractNLI 公开数据集（离线沙盒可跳过本步）
python scripts/download_legalbench_rag.py --target data/external/legalbench_rag --subsets contractnli cuad --max-queries-per-subset 100

# 3. 离线 CPU 快速复现双语沙盒与 LegalBench-RAG 开发集基线
python scripts/run_legal_prototype.py --config configs/legal_sandbox_offline.json
python scripts/run_legal_prototype.py --config configs/legalbench_rag_offline.json

# 4. 单卡 16 GB GPU（WSL CUDA 12.8）复现 Stage A / B / C 完整神经实验（约 2.5 分钟）
python scripts/run_gpu_week2_week3.py
```

- **运行稳定性验证**：更新为 NVIDIA Studio 驱动 `621.47`（Blackwell `sm_120` 原生编译）与 Intel 核显 `32.0.101.9261` 后，全流程连续运行 7 分 35 秒（同时完成 $N=207$ 大样本终验与 Stage A/B/C 复跑），Windows 系统日志 `nvlddmkm / Display / DxgKrnl / WHEA` 报错 **0 条**。

原始实验输出完整归档于 `deliverables/week2_week3_gpu_rtx5080_results.json`（Phase 1 历史存档）与 `deliverables/rigorous_gpu_verification_v2_summary.json`（v2.2 RTX 5080 终验汇总）。

---

## 五、结果讨论

### 5.1 入库切分质量与编码效率对比（Stage A）

表 6 汇总了三种切分方法在 LegalBench-RAG 真实商业合同上配合 `BAAI/bge-base-en-v1.5` 的实测结果。

**表 6：LegalBench-RAG 真实商业合同入库切分质量与检索效果对比（Stage A，v2.2 RTX 5080 实测）**

| 切分方法 | 边界严格 F1 ↑ | $P_k$ 误差 ↓ | 跨度完整率 ↑ | 跨条款污染率 ↓ | Dense `Hit@5 / NDCG@5` ↑ | 切分耗时 ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `FixedChar(360)` | `5.8%` | `0.735` | `22.5%` | `2.5%` | `10.8% / 0.027` | `0.01 s` |
| `SymSemantic(buf=1, p=80)` | `5.1%` | `0.739` | `61.0%` | `3.9%` | `16.7% / 0.050` | `5.03 s` |
| **`AMRF v2.2 (LP, aniso, ms)`** | **`17.4%`** | **`0.680`** | **`87.3%`** | **`2.0%`** | **`17.5% / 0.052`** | **`3.33 s`** |

结果表明，传统对称滑窗语义切分在真实商业合同上的严格边界 F1 反低于机械切分（`5.1%` vs `5.8%`），跨条款污染率升至 `3.9%`。AMRF v2.2 去除领域硬编码正则后，将跨度完整率提升至 **87.3%**，跨条款污染率优于全部基线，并使稠密检索 `Hit@5`（**17.5%**）、`MRR@5`（**0.067**）与 `NDCG@5`（**0.052**）全面居首（命中查询由 14 题增至 19 题）；得益于 $O(N)$ 延迟池化，切分耗时较对称滑窗缩短 **33.8%**。同时，在 Phase 1 存档配置（`deliverables/week2_week3_gpu_rtx5080_results.json`）下，AMRF v1 完整率为 `79.8%`、污染率 `0.0%`、抽提出 86 条但书边，两个版本均大幅优于固定与对称语义基线。

### 5.2 上下文压缩保真度对比（Stage B）

表 7 展示了双语法律沙盒（英文主服务协议，$r=0.45$）上的压缩保真度对比，表 8 展示了真实 LegalBench-RAG 命中查询（$r=0.45$，裁去约 56% 文本）上的实测结果。

**表 7：双语法律沙盒（EN，$r=0.45$）上下文压缩保真度与耗时对比（Stage B）**

| 压缩方法（双语沙盒 EN，$r=0.45$） | 实际保留率 | 证据留存 EvidRet ↑ | 父闭合 SCR ↑ | 但书留存 ESR ↑ | 作用域安全 Safe ↑ | 单问耗时 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `NoCompression`（全量基准） | `100.0%` | `100.0%` | `100.0%` | `100.0%` | `100.0%` | `0.0 ms` |
| `AbsEntropy-Qwen0.5B` | `43.9%` | `23.1%` | `92.3%` | `20.0%` | `15.4%` | `0.4 ms` |
| `IsolatedMI-Qwen0.5B` | `44.4%` | `100.0%` | `69.2%` | `100.0%` | `69.2%` | `198.5 ms` |
| **`ScopeRF-MIC-Qwen0.5B`** | **`44.1%`** | **`100.0%`** | **`100.0%`** | **`100.0%`** | **`100.0%`** | `329.5 ms` |
| `Provence-ICLR25`（原版） | `44.2%` | `100.0%` | `23.1%` | `100.0%` | `23.1%` | `50.0 ms` |
| **`Provence + ScopeRF`（外挂）** | **`43.8%`** | **`100.0%`** | **`100.0%`** | **`100.0%`** | **`100.0%`** | **`51.9 ms`** |

在更极限的 `r=0.30`（裁去 71% 文本）预算下，沙盒中 `AbsEntropy` 安全率跌至 `0.0%`，原版 `Provence` 安全率为 `46.2%`，而 `ScopeRF-MIC` 与 `Provence + ScopeRF` 在 `0.30 / 0.45 / 0.60` 全三档预算下均保持 **100.0%** 作用域安全率，且 `Provence + ScopeRF` 相比原版仅增加 **`1.9 ms`** 延迟。

**表 8：真实 LegalBench-RAG 命中查询（$r=0.45$，19 题，v2.2 实测）上下文压缩保真度对比（Stage B）**

| 压缩方法（真实 LegalBench-RAG，$r=0.45$） | 实际保留率 | 证据留存 EvidRet ↑ | 父闭合 SCR ↑ | 但书留存 ESR ↑ | 作用域安全 Safe ↑ | 单问耗时 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `AbsEntropy-Qwen0.5B` | `43.6%` | `25.6%` | `50.0%` | `36.4%` | `0.0%` | `182.3 ms` |
| `IsolatedMI-Qwen0.5B` | `44.7%` | `17.8%` | `7.9%` | `18.2%` | `0.0%` | `440.5 ms` |
| **`ScopeRF-MIC-Qwen0.5B (v2.2)`** | **`44.6%`** | `14.7%` | **`39.5%`** | **`27.3%`** | `0.0%` | `722.3 ms` |
| `Provence-ICLR25`（原版） | `44.6%` | `48.4%` | `42.1%` | `36.4%` | `10.5%` | `112.4 ms` |
| **`Provence + ScopeRF (v2.2 外挂)`** | **`44.6%`** | **`49.7%`** | **`42.1%`** | **`45.5%`** | **`10.5%`** | **`110.3 ms`** |

![入库切分完整率与真实 LegalBench-RAG 压缩对比](figures/fig_showcase_chunking.png)

**图 1：入库切分跨度完整率与真实 LegalBench-RAG 压缩保真度对比（Phase 1 归档基线）**

如图 1 与表 8 所示，在真实商业合同命中集（v2.2，19 题）上，孤立互信息 `IsolatedMI` 将父闭合率压至 `7.9%`、但书留存率压至 `18.2%`；接入作用域闭合后的 `ScopeRF-MIC v2.2` 分别恢复至 **`39.5%`** 与 **`27.3%`**。正交外挂效果稳健：将 `ScopeRF v2.2` 套在 `Provence (ICLR 2025)` 之上，在完全相同的保留率（`44.6%` vs `44.6%`）与更低耗时（`110.3 ms` vs `112.4 ms`）下，证据留存率由 `48.4%` 升至 **`49.7%`**，但书留存率由 `36.4%` 提升至 **`45.5%`（+9.1 pp）**，父闭合与安全率与原版持平。

### 5.3 端到端法律问答与极性反转审计（Stage C）

在 48 条真实 ContractNLI 多段强干扰样本上，使用 `Qwen3-4B`（XML 边界隔离提示词 + 选项 `A/B/C` 首词元确定性对数概率判决）开展端到端审计，结果如表 9 与图 2 所示。

**表 9：ContractNLI 强干扰样本端到端 Qwen3-4B 准确率与 PFR 对比（Stage C，$N=48$，$r=0.45$，Phase 1 → v2.2）**

| 压缩方案（ContractNLI，$r=0.45$） | 保留比例 | Phase 1 准确率 / PFR↓ | **v2.2 准确率 / PFR↓** | 反转数变化（/28） | 加速比 (v2.2) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `NoCompression`（全量输入） | `100.0%` | `58.3% / 0.0%` | `58.3% / 0.0%` | `0 → 0` | `1.00×` |
| `AbsEntropy-Qwen0.5B` | `39.9%` | `52.1% / 21.4%` | `52.1% / 21.4%` | `6 → 6` | `1.50×` |
| `IsolatedMI-Qwen0.5B` | `43.1%` | `62.5% / 14.3%` | `62.5% / 14.3%` | `4 → 4` | `1.50×` |
| `ScopeRF-MIC-Qwen0.5B` | `42.7%` | `64.6% / 10.7%` | `58.3% / 17.9%` | `3 → 5` | `1.47×` |
| `Provence-ICLR25`（原版） | `42.1%` | `64.6% / 7.1%` | `64.6% / 7.1%` | `2 → 2` | `1.49×` |
| **`Provence + ScopeRF`** | **`41.8%`** | `60.4% / 17.9%` | **`62.5% / 10.7%`** | **`5 → 3（-7.2 pp）`** | `1.48×` |

![ContractNLI 端到端 Qwen3-4B 准确率与极性反转率对比](figures/fig_showcase_end2end.png)

**图 2：ContractNLI 端到端 Qwen3-4B 问答准确率与极性反转率（PFR）对比（Phase 1 归档基线）**

同题 48 样本对比显示，取消固定加性偏置并引入置信度门控与保序闭包后，**`Provence + ScopeRF` 显著修复了 Phase 1 的退化**——准确率由 `60.4%` 提升至 **`62.5%`（+2.1 pp）**，极性反转率由 `17.9%` 降至 **`10.7%`（-7.2 pp，误翻转减少 2 题）**。此外，Phase 1 归档的典型抢救案例 `cnli_036` 与 `cnli_037`（保密协议第 4 条禁止向第三方共享及复制）直观验证了：孤立打分误删约束子句会使 `Qwen3-4B` 将 `contradiction` 误判为 `entailment`，而原子闭包束可完整保留否定限定并维持正确判决。

### 5.4 反循环大样本与跨领域压力验证（RTX 5080 v2.2 终验）

为回应“48 题样本量偏小且人工拼接 `Section 1–4` 标题”的方法论质疑，本项目进一步执行了两项反循环终验：

1. **零人工假标题 `ContractNLI` 大样本 GPU 终验（$N=207$，`scripts/run_rigorous_gpu_eval.py`）**：直接拼接真实合同原始段落（零人工 `Section` 标题），在 RTX 5080（Studio `621.47`）上同台对比 `v1-Legacy` 旧加性偏置与 `v2.2` 保序置信度门控闭包，并计算精确双侧 McNemar 检验与 1,000 次配对 Bootstrap 95% 置信区间（表 10）。

**表 10：零人工假标题真实 ContractNLI（$N=207$，$r=0.45$）RTX 5080 终验主表（v2.0 → v2.2）**

| 压缩方法（$N=207$，零人工标题） | 保留率 | v2.0 准确率 / PFR↓ | **v2.2 准确率 [95% CI]** | **v2.2 PFR↓ [95% CI]** | 反转数（/131） | 加速比 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `NoCompression`（全量基准） | `100.0%` | `63.3% / 0.0%` | `63.3% [56.0%, 69.6%]` | `0.0% [0.0%, 0.0%]` | `0 / 131` | `1.00×` |
| `IsolatedMI-Qwen0.5B` | `42.7%` | `58.5% / 19.1%` | `58.5% [51.7%, 65.2%]` | `19.1% [13.0%, 26.0%]` | `25 / 131` | `1.42×` |
| **`ScopeRF-MIC-v2 (Qwen0.5B)`** | **`43.1%`** | `52.2% / 29.0%` | **`57.0% [50.2%, 63.8%]`** | **`19.1% [13.0%, 26.0%]`** | **`25 / 131`** | `1.46×` |
| `Provence-Raw`（原版基线） | `42.2%` | `65.7% / 13.0%` | **`65.7% [59.4%, 72.5%]`** | **`13.0% [7.6%, 19.1%]`** | `17 / 131` | `1.45×` |
| `Provence+ScopeRF-v1-Legacy` | `41.6%` | `62.3% / 15.3%` | `62.3% [56.0%, 69.1%]` | `15.3% [9.2%, 21.4%]` | `20 / 131` | `1.55×` |
| **`Provence+ScopeRF-v2-Gated`** | **`42.4%`** | `64.7% / 13.0%` | **`64.7% [58.5%, 71.5%]`** | **`13.0% [7.6%, 19.1%]`** | **`17 / 131`** | `1.52×` |

统计检验表明：（a）在修复了凸锐化、移除误伤性词汇冗余惩罚与改用保序闭包后，`ScopeRF-MIC-v2` 准确率由修复前的 `52.2%` 回升至 **`57.0%`（+4.8 pp）**，极性反转率由 `29.0%` 骤降至 **`19.1%`（-9.9 pp，与 `IsolatedMI` 持平）**；（b）`Provence+ScopeRF-v2-Gated` 相比旧版 `v1-Legacy` 取得 **11 胜 6 负**（准确率 `+2.4 pp`，PFR `-2.3 pp`，$p = 0.3323$）；（c）与强基线 `Provence-Raw` 对比仅 **2 胜 4 负**（$p = 0.6875$），PFR 完全持平（`13.0%`），在无人工标题前提下统计无显著退化。

2. **$N = 1{,}000$ 跨领域无循环压力基准（`scripts/run_convincing_stress_cases.py`）**：覆盖法律、医疗、金融、RFC/API 四大高约束领域与通用维基百科对照（`seed=2026`，外部剪枝器采用标定参数模拟器以隔离检验算法机制），实测结果验证：Suite A（$N=400$ 高干扰）在 `r=0.30 / 0.40 / 0.50` 全三档预算下，`v2.2` 作用域安全率均稳定在 **`91.5%`**（vs `RawPruner` `0.0%–9.2%`、`v1-Legacy` `43.2%–44.8%`，McNemar $p < 10^{-55}$），且关闭词汇冗余惩罚后 `r=0.40` 平均混入干扰数由 `1.92` 降至 **`1.15`**；Suite B（$N=200$ 无标题正文）安全率达 **`91.5%`**；Suite C（$N=200$ 跨块 1-hop 引用）细则留存率由 **`0.0%` 升至 `100.0%`**；Suite D（$N=200$ 维基百科开放域对照）退化率为 **`0.0%`**（延迟仅 `+0.01 ms`）。

### 5.5 局限性讨论与项目总结

综合三套真实公开基准与 $N = 1{,}000$ 压力基准，本课程项目已完成预期闭环并诚实定位了三项适用边界（将作为课程结题后**独立科研阶段**的核心攻关目标）：

1. **无标题弱原型解析器的隐式条件句漏检**：离线 `PrototypeScopeGraphParser` 在隐式转折句上仍存在约 `8.5%` 的漏检，且在缺乏标题结构的 `ContractNLI` 零散片段中可触发的真实跨句依赖较少，限制了端到端统计显著反超空间。后续科研阶段将通过微调轻量神经解析器（`DeBERTa-v3-small` / `ModernBERT`）并执行留一领域（LODO）迁移评测解决。
2. **上游语义打分器强弱前提**：离线 N-gram 与 `0.5B` 小模型对长复杂法律条款的语义区分力有限，闭包扩张必须搭配具备可靠判别力的神经剪枝器（`Provence` / `EXIT` / `LLMLingua-2`）方可充分发挥收益。
3. **跨领域多模型验证扩展**：当前课程实验主要聚焦法律合规领域与单卡 `Qwen3-4B` 裁判；后续独立科研仓库（`ScopeRF-RAG-Research`）将接入医疗（`MIRAGE / FDA`）、金融（`FinanceBench`）、技术规范（`IETF RFC`）及 `Qwen2.5-7B / Llama-3.1-8B` 多模型审计。

整体而言，本项目围绕高约束法律合规文档的静默作用域破坏问题，在单卡 16 GB 显存条件下打通了从切分构图、混合检索、保序置信度门控压缩到反循环大模型极性审计的完整工程与验证闭环，如实呈现了全部正结果、负结果修复历程及工程适用边界，圆满达成课程阶段目标。

---

## 六、参考文献

1. Beeferman, D., Berger, A., & Lafferty, J. (1999). Statistical models for text segmentation. *Machine Learning*, 34(1–3), 177–210.
2. Pevzner, L., & Hearst, M. A. (2002). A critique and improvement of an evaluation metric for text segmentation. *Computational Linguistics*, 28(1), 19–36.
3. Cormack, G. V., Clarke, C. L., & Buettcher, S. (2009). Reciprocal rank fusion outperforms condorcet and individual rank learning methods. In *Proceedings of SIGIR 2009* (pp. 758–759).
4. Koreeda, Y., & Manning, C. D. (2021). ContractNLI: A dataset for document-level natural language inference for contracts. In *Findings of EMNLP 2021* (pp. 1907–1919).
5. Pan, Z., Wu, Q., Jiang, H., Xia, M., Luo, X., Zhang, J., Lin, Q., Rühle, V., Yang, Y., Lin, C.-Y., Zhao, H. V., Qiu, L., & Zhang, D. (2024). LLMLingua-2: Data distillation for efficient and faithful task-agnostic prompt compression. In *Findings of ACL 2024*.
6. Duarte, A. V., Marques, J., Graça, M., Freire, M., Li, L., & Oliveira, A. L. (2024). LumberChunker: Long-form narrative document segmentation. In *Findings of EMNLP 2024*.
7. Pipitone, N., & Alami, G. H. (2024). LegalBench-RAG: A benchmark for retrieval-augmented generation in the legal domain. *arXiv preprint arXiv:2408.10343*.
8. Chirkova, N., Formal, T., Nikoulina, V., & Clinchant, S. (2025). Provence: Efficient and robust context pruning for retrieval-augmented generation. In *Proceedings of ICLR 2025*.
