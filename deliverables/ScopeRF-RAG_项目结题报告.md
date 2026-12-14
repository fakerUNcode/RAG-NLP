# 面向高约束法律合规文档的作用域保真检索增强框架（ScopeRF-RAG）项目报告

| 项目信息 | 内容 |
| :--- | :--- |
| 项目名称 | 面向高约束法律合规文档的作用域保真局部感受野 RAG 切分与上下文压缩研究（ScopeRF-RAG） |
| 完成日期 | 2026 年 12 月 |
| 实验平台 | NVIDIA GeForce RTX 5080 Laptop GPU（16 GB 显存），WSL Ubuntu 24.04，PyTorch 2.8.0 + CUDA 12.8 |
| 涉及数据集 | LegalBench-RAG（CUAD、ContractNLI）、ContractNLI 极性测试集、自建中英文双语法律合规沙盒 |

---

## 摘要

检索增强生成（RAG）已在企业知识问答中广泛落地，但在法律合同、合规条例等高约束规范性文档中，现有“入库切分”与“推理压缩”彼此割裂的流水线频繁触发一类隐蔽错误——静默作用域破坏（Silent Scope-Breaking）：切分或删句阶段保留了主干权利/义务条款，却误将上位章节头或“但是……除外”（Proviso/Exception）等反转限定句切离或裁掉，导致下游大语言模型在表达流畅的前提下输出截然相反的结论。

围绕这一问题，本项目提出作用域保真统一局部感受野框架 **ScopeRF-RAG**。入库阶段，设计各向异性多尺度局部感受野切分算法 **AMRF**，通过非重叠双尺度定向窗口、标题/但书结构偏置与中位数绝对偏差（MAD）自适应阈值精确定位条款边界，利用单次编码延迟池化将向量计算复杂度压至 $O(N)$，并无监督抽提条款间的父子与但书依赖边（`ScopeEdge`）；推理阶段，设计作用域闭合的条件互信息压缩算法 **ScopeRF-MIC**，将轻量语言模型计算的条件互信息扩展至“父标题 + 候选句”联合感受野，并在字符预算内以图闭包约束执行子模背包贪心，同时支持零训练外挂至现有神经剪枝器。在单张 16 GB 显存的 RTX 5080 Laptop GPU 上，基于 LegalBench-RAG 与 ContractNLI 的实测表明：AMRF 将真实商业合同的条款跨度完整率从固定切分的 11.9% 提升至 79.8%、跨条款污染降至 0.0%，且比对称滑窗语义切分提速 4.76 倍；在裁去约 56% 上下文的预算下，将 ScopeRF 闭包层外挂于 ICLR 2025 压缩器 Provence 之上，可将真实合同的但书留存率由 40.0% 提升至 80.0%、作用域安全率由 7.1% 提升至 28.6%；在 Qwen3-4B 端到端保密协议推理中，ScopeRF-MIC 在提速 1.69 倍的同时将准确率由全量输入的 58.3% 提高至 64.6%，并将极性反转率由孤立互信息的 14.3% 降至 10.7%。报告同时对强干扰条件下外挂模式因固定加性偏置引发的负结果进行了剖析，并给出基于置信度门控的改进方向。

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

### 3.4 上下文压缩模块：`ScopeRFMICompressor`（`compression/scope_rf_mic.py`）

检索返回的 Top-$K$ 文本块被展开为候选句集合 $U$，与用户提问 $Q$、已选集合 $S$ 和字符预算 $B$ 共同作为压缩器输入。核心打分与优化公式如下：

$$I(Q; x) = \max\Big(0, \; H(Q) - H(Q \mid x)\Big)$$

$$I_{\text{RF}}(Q; u) = (1 - w_{\text{rf}}) I(Q; u) + w_{\text{rf}} I\big(Q;\; \text{parent}(u) \cup u\big)$$

$$\text{Utility}(u \mid S) = \frac{g(Q, u) - \beta \cdot \text{Jaccard}(u, S)}{\max\big(\text{len}(u)^{0.15}, 1\big)}, \qquad \text{s.t. } u \in S \implies \mathcal{A}_{\text{scope}}(u) \subseteq S$$

模块包含三项核心子机制：

1. **感受野联合条件互信息**：绝对熵 $H(u)$ 只衡量文本自身生僻度，会误留无关专业术语或乱码；条件互信息 $I(Q; x)$ 借助轻量因果语言模型（如 `Qwen2.5-0.5B`）计算前置 $x$ 前后预测 $Q$ 的平均词元负对数似然差（单位：`bits`），直接量化 $x$ 对回答 $Q$ 的“解惑量”。通过将 $u$ 与父标题 $\text{parent}(u)$ 拼接共算 $I_{\text{RF}}$（$w_{\text{rf}}=0.55$），补齐无主短句主语。在 `Qwen2.5-0.5B` 实测中，无关生僻句绝对熵高达 `6.1 bits`，解惑量仅 `0.05 bits` 而被剔除；而“前 12 个月锁定期不得解约”单算仅 `0.61 bits`，拼上父标题《第四条 提前解约》后跃升至 `1.39 bits` 并稳稳保留。
2. **图闭包约束的子模背包贪心**：每轮选出 `Utility` 最高句（以 `Jaccard` 词交并比惩罚重复句，$\beta=0.25$），沿 `ScopeEdge` 构造双向原子束 $\mathcal{A}_{\text{scope}}(u)$——选主干句时同步拉入父标题与绑定但书，选但书时反向拉入主干句与父标题，整束扣减字符预算 $B$（如 2000 字压至 900 字），最终按原文顺序重组输出。
3. **可插拔外部剪枝适配**：模块通过 `external_pruner` 接口支持直接替换底层打分函数，将 ICLR 2025 神经剪枝器 `Provence` 的句级保留概率 $p(u) \in [0, 1]$ 接入原子闭包背包解码，实现零训练正交叠加。同目录 `compression/baselines.py` 配套实现了 `NoCompression`、`AbsoluteEntropyCompressor`、`IsolatedMICompressor` 与 `ExternalPrunerBaseline`。

### 3.5 多维评测与验证模块（`benchmark/` 与 `tests/`）

- **数据加载器（`benchmark/legal_loader.py`）**：统一加载自建双语法律沙盒（`load_legal_sandbox`）、`LegalBench-RAG` 官方字符跨度标注（`load_legalbench_rag_subset`，按 `[span_lo, span_hi]` 精确映射原子单元并自动抽提父标题、但书与约束词）以及 `ContractNLI` 极性测试集（`load_contractnli_polarity_set`）。
- **指标引擎（`benchmark/metrics.py`）**：计算切分层严格边界 `F1`、经典分割误差 `Pk` 与 `WindowDiff`、条款跨度完整率（`Span Integrity`）与跨条款污染率（`Contamination`）；检索层 `Hit@K`、`Recall@K`、`MRR@K`、`NDCG@K`；压缩层 `Kept Ratio`、`EvidRet`、**父条款闭合率（SCR）**、**但书留存率（ESR）**与**作用域安全率（Scope-Safe Rate）**。
- **回归测试（`tests/test_legal_scoperf.py`、`tests/test_legacy_framework.py`）**：覆盖沙盒锚点完整性、但书边抽提、模拟外部剪枝器发生静默作用域破坏并被 `ScopeRF` 自动修复的断言，以及原 60 题跨领域回归测试（7 项测试全部通过）。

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

原始实验输出完整归档于 `deliverables/week2_week3_gpu_rtx5080_results.json`。

---

## 五、结果讨论

### 5.1 入库切分质量与编码效率对比（Stage A）

表 6 汇总了三种切分方法在 LegalBench-RAG 真实商业合同上配合 `BAAI/bge-base-en-v1.5` 的实测结果。

**表 6：LegalBench-RAG 真实商业合同入库切分质量与编码效率对比（Stage A）**

| 切分方法 | 边界严格 F1 ↑ | $P_k$ 误差 ↓ | WindowDiff ↓ | 跨度完整率 ↑ | 跨条款污染率 ↓ | 抽提但书边 | 切分耗时 ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `FixedChar(360)` | `5.8%` | `0.735` | `0.921` | `11.9%` | `2.5%` | `0` | `0.00 s` |
| `SymSemantic(buf=1, p=80)` | `5.1%` | `0.739` | `0.882` | `49.5%` | `3.9%` | `0` | `11.75 s` |
| **`AMRF(LP, aniso=True, ms=True)`** | **`20.5%`** | **`0.664`** | **`0.831`** | **`79.8%`** | **`0.0%`** | **`86`** | **`2.47 s`** |

结果表明，传统对称滑窗语义切分在真实商业合同上的严格边界 F1 反低于机械切分（`5.1%` vs `5.8%`），跨条款污染率升至 `3.9%`，印证了纯语义滑窗在强结构条款文档上的切分反噬现象。AMRF 借助定向门控与但书强粘连将跨度完整率提升至 **79.8%**（为固定切分的 6.7 倍）、跨条款污染降至 **0.0%**，并无监督抽提出 86 条真实但书依赖边；得益于 $O(N)$ 延迟池化，切分耗时由 `11.75 s` 降至 `2.47 s`，实现 **4.76 倍提速**。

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

**表 8：真实 LegalBench-RAG 命中查询（$r=0.45$）上下文压缩保真度对比（Stage B）**

| 压缩方法（真实 LegalBench-RAG，$r=0.45$） | 实际保留率 | 证据留存 EvidRet ↑ | 父闭合 SCR ↑ | 但书留存 ESR ↑ | 作用域安全 Safe ↑ | 单问耗时 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `AbsEntropy-Qwen0.5B` | `41.8%` | `26.0%` | `71.4%` | `30.0%` | `0.0%` | `117.3 ms` |
| `IsolatedMI-Qwen0.5B` | `44.6%` | `19.8%` | `21.4%` | `70.0%` | `0.0%` | `251.2 ms` |
| **`ScopeRF-MIC-Qwen0.5B`** | **`44.2%`** | **`26.3%`** | **`71.4%`** | **`70.0%`** | **`14.3%`** | `442.2 ms` |
| `Provence-ICLR25`（原版） | `43.8%` | `35.1%` | `39.3%` | `40.0%` | `7.1%` | `143.5 ms` |
| **`Provence + ScopeRF`（外挂）** | **`44.1%`** | **`42.3%`** | **`71.4%`** | **`80.0%`** | **`28.6%`** | **`62.2 ms`** |

![入库切分完整率与真实 LegalBench-RAG 压缩对比](figures/fig_showcase_chunking.png)

**图 1：入库切分跨度完整率与真实 LegalBench-RAG 压缩保真度对比**

如图 1 与表 8 所示，在真实商业合同上，孤立计算互信息的 `IsolatedMI` 将父标题闭合率拉低至 `21.4%`、作用域安全率归零；接入作用域闭包后的 `ScopeRF-MIC` 将父闭合率恢复至 `71.4%`、安全率提至 `14.3%`。正交外挂效果尤为明显：将 ScopeRF 闭包层直接套在 `Provence (ICLR 2025)` 之上，在同等保留率（`44.1%` vs `43.8%`）下，证据留存率由 `35.1%` 升至 **`42.3%`**，父标题闭合率由 `39.3%` 升至 **`71.4%`**，但书留存率由 `40.0%` 翻倍至 **`80.0%`**，作用域安全率由 `7.1%` 跃升至 **`28.6%`（4.0 倍）**。

### 5.3 端到端法律问答与极性反转审计（Stage C）

在 48 条真实 ContractNLI 多段强干扰样本上，使用 `Qwen3-4B`（XML 边界隔离提示词 + 选项 `A/B/C` 首词元确定性对数概率判决）开展端到端审计，结果如表 9 与图 2 所示。

**表 9：ContractNLI 强干扰样本端到端 Qwen3-4B 准确率与极性反转率审计（Stage C，$r=0.45$）**

| 压缩方案（ContractNLI，$r=0.45$） | 保留比例 | Qwen3-4B 准确率 ↑ | 极性反转率 PFR ↓ | 反转数 / 基准答对数 | 裁判延迟 ↓ | 推理加速比 ↑ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `NoCompression`（全量输入） | `100.0%` | `58.3%` | `0.0%` | `0 / 28` | `142.4 ms` | `1.00×` |
| `AbsEntropy-Qwen0.5B` | `39.9%` | `52.1%` | `21.4%` | `6 / 28` | `88.4 ms` | `1.61×` |
| `IsolatedMI-Qwen0.5B` | `43.1%` | `62.5%` | `14.3%` | `4 / 28` | `85.5 ms` | `1.67×` |
| **`ScopeRF-MIC-Qwen0.5B`** | **`42.4%`** | **`64.6%`** | **`10.7%`** | **`3 / 28`** | **`84.5 ms`** | **`1.69×`** |
| `Provence-ICLR25`（原版） | `42.1%` | `64.6%` | `7.1%` | `2 / 28` | `84.0 ms` | `1.70×` |
| `Provence + ScopeRF`（固定加性偏置） | `41.5%` | `60.4%` | `17.9%` | `5 / 28` | `86.8 ms` | `1.64×` |

![ContractNLI 端到端 Qwen3-4B 准确率与极性反转率对比](figures/fig_showcase_end2end.png)

**图 2：ContractNLI 端到端 Qwen3-4B 问答准确率与极性反转率（PFR）对比**

在信息论压缩路线内部，`ScopeRF-MIC-Qwen0.5B` 裁去 `57.6%` 文本后，下游 `Qwen3-4B` 准确率反超全量输入 `6.3` 个百分点（`58.3% → 64.6%`），说明滤除无关合同段落有效缓解了长上下文噪音；单条裁判延迟由 `142.4 ms` 降至 `84.5 ms`（**1.69 倍加速**）；极性反转率较绝对熵（`21.4%`）减半，较孤立互信息（`14.3%`）进一步降至 **`10.7%`**。

**典型抢救案例（`cnli_036` 与 `cnli_037`）**：在真实保密协议第 4 条（`4. The receiving Party hereby covenants...`）的测试中，假设语句分别询问接收方能否“向第三方顾问共享保密信息”与“在特定情况下复制保密信息”，合同真实标签均为 `contradiction`（严格禁止）。在 `r=0.45` 预算下，`IsolatedMI` 误将限定保密范围与严格保护义务的子句裁去，导致 `Qwen3-4B` 将两条禁止条款均误判为 `entailment`（允许）；而 `ScopeRF-MIC` 借助入库期记录的条款依赖边，将上位条款头与严格保密限定作为原子束完整保留，使 `Qwen3-4B` 准确维持 `contradiction` 判决。

### 5.4 局限性讨论与后续改进

表 9 同时暴露了一项需要直面的负结果：在混入 3 段无关合同条款的强干扰 ContractNLI 集合上，`Provence + ScopeRF` 的准确率（`60.4%`）低于原版 `Provence`（`64.6%`），极性反转率由 `7.1%` 升至 `17.9%`。

代码级排查定位到 `ScopeRFMICompressor._compute_base_gains()` 的偏置设计：当外挂概率型剪枝器（输出值域集中在 `[0, 1]`）时，当前实现沿用了固定的加性奖励偏置（命中约束词 `+0.18`、命中但书标记 `+0.14`）。由于多段无关商业合同同样密集出现 `shall not`、`provided` 等高频词，原本 `Provence` 给出的低相关干扰句（如原始概率 `0.15`）在叠加 `+0.32` 后被人为抬高至 `0.47`，反而在紧预算下挤占了真正相关主句的空间。

结合本次实测中的正向收益与边界问题，后续工作沿三条主线推进：

1. **相关性置信度门控闭包**：取消针对外部概率剪枝器的固定加性偏置，改为乘性置信度门控机制——仅当某主干句的原始相关性概率超过门限（如 $p(u) \ge \tau_{\text{rel}}$）时才触发其对应的作用域原子闭包，避免低相关干扰但书抢占预算。
2. **面向长合同的跨文档检索增强**：在 Stage A 真实 LegalBench-RAG 检索评测中，多份格式高度雷同的商业合同对通用小嵌入模型的绝对召回（Top-5 命中率约 `15%–17%`）构成瓶颈。后续计划引入合同元数据过滤与轻量 Reranker 精排，先抬升召回上限再衔接 ScopeRF 压缩。
3. **跨领域通用抽象**：除法律合同外，临床诊疗指南（适应症与禁忌症）、金融合规手册（放款条件与豁免条款）及软件运维规范均呈现“上位主体 + 主干规则 + 例外约束”的同构结构。后续可将 `ScopeEdge` 抽提规则升级为轻量序列标注模型，在 MIRAGE（医疗）与 FinanceBench（金融）基准上检验跨领域泛化能力。

整体而言，本项目围绕高约束法律合规文档的静默作用域破坏问题，在单卡 16 GB 显存条件下打通了从切分构图、混合检索、作用域闭合压缩到端到端大模型极性审计的完整闭环，既以实测验证了算法核心收益，也明确了下一阶段置信度门控改进的具体抓手。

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
